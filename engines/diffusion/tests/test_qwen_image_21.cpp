#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include "core/ggml_extend_backend.h"
#include "model/diffusion/qwen_image_2_1.h"
#include "model/diffusion/qwen_image_2_1_coreml_runner.hpp"
#include "model/vae/wan_vae.hpp"
#include "runtime/denoiser.hpp"

static void require(bool condition, const char* message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

static void test_attention_head_size() {
    const std::string prefix = "model.diffusion_model";
    String2TensorStorage weights;
    require(Qwen::QwenImage21Config::detect_from_weights(weights, prefix).head_dim == 128,
            "default attention head size");
    auto& norm_q  = weights[prefix + ".transformer_blocks.0.attn.norm_q.weight"];
    norm_q.n_dims = 1;
    norm_q.ne[0]  = 128;
    require(Qwen::QwenImage21Config::detect_from_weights(weights, prefix).head_dim == 128,
            "checkpoint attention head size");
    for (int64_t head_dim : {-128, 0, 64, 256}) {
        norm_q.ne[0]  = head_dim;
        bool rejected = false;
        try {
            Qwen::QwenImage21Config::detect_from_weights(weights, prefix);
        } catch (const std::runtime_error& error) {
            rejected = std::string(error.what()) == "Qwen Image 2.1: unsupported attention head size";
        }
        require(rejected, "invalid attention head size must fail before model construction");
    }
}

// Inspect dependencies, not just the output shape: the erroneous temporal
// convolution also produces one frame, but corrupts the decoded image.
static bool depends_on(ggml_tensor* tensor, ggml_tensor* parameter, std::set<ggml_tensor*>& visited) {
    if (tensor == parameter)
        return true;
    if (tensor == nullptr || !visited.insert(tensor).second)
        return false;
    for (auto source : tensor->src) {
        if (depends_on(source, parameter, visited))
            return true;
    }
    return false;
}

static void test_first_frame_upsampling() {
    ggml_context* ctx = ggml_init({32 * 1024 * 1024, nullptr, true});
    require(ctx != nullptr, "graph context");
    GGMLRunnerContext runner;
    runner.ggml_ctx = ctx;
    // Exercise the flag installed on Qwen's actual decoder blocks, and retain
    // the existing Wan video behavior with a separate default resampler.
    WAN::WanVAE vae(true, VERSION_QWEN_IMAGE_2_1);
    std::vector<GGMLBlock*> blocks;
    vae.get_all_blocks(blocks);
    int checked = 0;
    for (auto block : blocks) {
        auto resample = dynamic_cast<WAN::Resample*>(block);
        if (!resample)
            continue;
        resample->init(ctx);
        std::map<std::string, ggml_tensor*> params;
        resample->get_param_tensors(params);
        auto time_weight = params.find("time_conv.weight");
        if (time_weight == params.end())
            continue;
        auto x = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 2, 2, 1, params.at("resample.1.bias")->ne[0]);
        std::vector<ggml_tensor*> cache(1, nullptr);
        int index   = 0;
        auto output = resample->forward(&runner, x, 1, cache, index, 0);
        std::set<ggml_tensor*> visited;
        require(!depends_on(output, time_weight->second, visited), "Qwen image must skip temporal convolution");
        require(output->ne[2] == 1 && index == 1, "Qwen first-frame shape and cache index");
        ++checked;
    }
    require(checked == 3, "all three Qwen temporal upsamplers checked");
    WAN::Resample wan(4, "upsample3d", true);
    wan.init(ctx);
    std::map<std::string, ggml_tensor*> params;
    wan.get_param_tensors(params);
    auto x = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 2, 2, 1, 4);
    std::vector<ggml_tensor*> cache(1, nullptr);
    int index   = 0;
    auto output = wan.forward(&runner, x, 1, cache, index, 0);
    std::set<ggml_tensor*> visited;
    require(depends_on(output, params.at("time_conv.weight"), visited), "Wan video temporal convolution preserved");
    require(output->ne[2] == 1 && index == 1, "Wan first-frame shape preserved");
    ggml_free(ctx);
}

// The prefix copy for the Core ML denoiser checks the destination's capacity and the cache type.
static void test_coreml_prefix_copy() {
    constexpr int64_t hidden = 8, prefix = 3, n = hidden * prefix;
    ggml_backend_t backend = sd_backend_cpu_init();
    require(backend != nullptr, "CPU backend");
    ggml_context* ctx = ggml_init({4 * ggml_tensor_overhead(), nullptr, true});
    ggml_tensor* f32  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, hidden, prefix);
    ggml_tensor* f16  = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, hidden, prefix);
    ggml_tensor* q8   = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, 32, prefix);
    ggml_tensor* wide = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 2 * hidden, prefix);
    ggml_backend_buffer_t buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
    require(buffer != nullptr, "prefix tensors");
    std::vector<float> values(n);
    for (int64_t i = 0; i < n; ++i)
        values[i] = 0.25f * static_cast<float>(i);
    ggml_backend_tensor_set(f32, values.data(), 0, n * sizeof(float));
    std::vector<ggml_fp16_t> half(n);
    ggml_fp32_to_fp16_row(values.data(), half.data(), n);
    ggml_backend_tensor_set(f16, half.data(), 0, n * sizeof(uint16_t));

    std::vector<uint16_t> dst(n + 1, 0);
    using Runner = QwenImage21CoreMLRunner;
    require(Runner::read_prefix(f32, hidden, prefix, dst.data(), n), "F32 prefix copy");
    require(std::memcmp(dst.data(), half.data(), n * sizeof(uint16_t)) == 0, "F32 prefix converts to half");
    std::fill(dst.begin(), dst.end(), 0);
    require(Runner::read_prefix(f16, hidden, prefix, dst.data(), n), "F16 prefix copy");
    require(std::memcmp(dst.data(), half.data(), n * sizeof(uint16_t)) == 0 && dst[n] == 0, "F16 prefix copied as is");
    // A smaller or larger destination, a tensor wider than the model, and a quantized cache are all refused.
    require(!Runner::read_prefix(f16, hidden, prefix, dst.data(), n - 1), "short destination");
    require(!Runner::read_prefix(f16, hidden, prefix, dst.data(), n + 1), "long destination");
    require(!Runner::read_prefix(wide, hidden, prefix, dst.data(), n), "wider prefix");
    require(!Runner::read_prefix(q8, 32, prefix, dst.data(), 32 * prefix), "quantized prefix");
    require(!Runner::read_prefix(nullptr, hidden, prefix, dst.data(), n), "missing prefix");
    require(Runner::prefix_type_supported(GGML_TYPE_F16) && Runner::prefix_type_supported(GGML_TYPE_F32) &&
                !Runner::prefix_type_supported(GGML_TYPE_Q8_0),
            "copyable prefix types");
    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
    ggml_backend_free(backend);
}

// SDCPP_QWEN21_CAPTURE_DIR writes a new folder, checks every write and writes the manifest last.
static void test_coreml_capture() {
    namespace fs   = std::filesystem;
    using Runner   = QwenImage21CoreMLRunner;
    const fs::path root = fs::temp_directory_path() / ("sd-qwen21-capture-test-" + std::to_string(std::rand()));
    fs::remove_all(root);
    const std::vector<Runner::CaptureFile> files = {Runner::capture_file("a.f32", "abcd", 4)};
    std::string error;

    require(Runner::write_capture(root / "ok", files, "{}", &error), "capture into a new folder");
    require(fs::file_size(root / "ok" / "a.f32") == 4 && fs::exists(root / "ok" / "manifest.json"), "capture files");
    require(!Runner::write_capture(root / "ok", files, "{}", &error), "an existing folder is refused");
    require(error.find("already exists") != std::string::npos, "existing folder error");

    std::ofstream(root / "file") << "x";
    require(!Runner::write_capture(root / "file" / "sub", files, "{}", &error), "uncreatable folder");

    const std::vector<Runner::CaptureFile> unwritable = {Runner::capture_file("missing/a.f32", "abcd", 4)};
    require(!Runner::write_capture(root / "failed", unwritable, "{}", &error), "failed write");
    require(error.find("could not write") != std::string::npos, "failed write error");
    require(!fs::exists(root / "failed" / "manifest.json"), "no manifest after a failed write");

    std::vector<Runner::CaptureFile> prefix_files;
    auto read = [](int layer, bool is_v, uint16_t* dst, size_t count) {
        std::fill(dst, dst + count, static_cast<uint16_t>(layer));
        return !(layer == 1 && is_v);
    };
    require(!Runner::append_prefix_files(2, 4, read, prefix_files), "an unreadable prefix fails the capture");
    prefix_files.clear();
    require(Runner::append_prefix_files(1, 4, read, prefix_files) && prefix_files.size() == 2 &&
                prefix_files[1].name == "prefix_v_0.f16" && prefix_files[1].bytes.size() == 8,
            "prefix files");
    fs::remove_all(root);
}

// The Core ML prefix function's inputs for text, a 2x2 reference, text, a 2x4 reference, text and the target.
static void test_coreml_prefix_inputs() {
    using Runner      = QwenImage21CoreMLRunner;
    auto slots        = sd::Tensor<int32_t>::from_vector({0, 1, 0, 2, 2, 0});
    auto layout       = Qwen::QwenImage21Layout::build(6, slots, {{2, 2}, {2, 4}, {4, 4}});
    const int64_t p   = layout.prefix_length, text = 6, pairs = 2;
    std::vector<sd::Tensor<float>> refs = {sd::Tensor<float>({2, 2, 64, 1}), sd::Tensor<float>({4, 2, 64, 1})};
    for (auto& ref : refs) {
        const int64_t tokens = ref.shape()[0] * ref.shape()[1];
        for (int64_t c = 0; c < 64; ++c)
            for (int64_t t = 0; t < tokens; ++t)
                ref.data()[c * tokens + t] = static_cast<float>(c * 1000 + t);
    }
    const int64_t total = static_cast<int64_t>(layout.positions.size());
    sd::Tensor<float> pe({4 * pairs * total});
    for (int64_t i = 0; i < pe.numel(); ++i)
        pe.data()[i] = static_cast<float>(i);
    Runner::PrefixBuffers b;
    require(p == 15 && Runner::build_prefix_buffers(layout, text, refs, pe, pairs, b), "prefix inputs");
    const std::vector<int32_t> index = {0, 6, 7, 8, 9, 2, 10, 11, 12, 13, 14, 15, 16, 17, 5};
    require(b.index == index, "prefix rows: text from the context, references after it");
    require(b.ref_count == 12 && b.ref_tokens[5 * 64 + 3] == 3001.f && b.ref_tokens[0] == 0.f,
            "reference tokens in token-major order");
    auto open = [&](int64_t q, int64_t k) { return b.mask[q * p + k] == 0; };
    require(open(0, 0) && !open(0, 1), "text attends causally");
    require(open(1, 4) && !open(1, 5) && open(2, 1), "a reference attends to its whole segment");
    require(open(5, 0) && open(5, 5) && !open(5, 6), "later text attends to earlier segments");
    require(open(14, 14) && open(14, 0), "the last text token attends to the whole prefix");
    require(b.cos.size() == static_cast<size_t>(p * pairs) && b.cos[1] == 4.f && b.sin[1] == 6.f, "prefix RoPE");
    std::vector<sd::Tensor<float>> no_refs;
    auto plain = Qwen::QwenImage21Layout::build(3, {}, {{4, 4}});
    require(Runner::build_prefix_buffers(plain, 3, no_refs, pe, pairs, b) && b.ref_count == 1 &&
                (b.index == std::vector<int32_t>{0, 1, 2}),
            "text-to-image prefix");
    require(!Runner::build_prefix_buffers(layout, text, no_refs, pe, pairs, b), "missing references fail");
}

int main() {
    test_attention_head_size();
    test_coreml_prefix_inputs();
    test_first_frame_upsampling();
    test_coreml_prefix_copy();
    test_coreml_capture();
    auto text = Qwen::QwenImage21Layout::build(3, {}, {{4, 4}});
    require(text.prefix_length == 3 && text.positions.size() == 19, "text and target token layout");
    auto slots = sd::Tensor<int32_t>::from_vector({0, 1, 0, 2, 2, 0});
    auto edit  = Qwen::QwenImage21Layout::build(6, slots, {{2, 2}, {2, 4}, {4, 4}});
    require(edit.prefix_length == 15 && edit.positions.size() == 31, "ordered reference layout");
    require(edit.segments[1].image_index == 0 && edit.segments[3].image_index == 1, "reference order");
    bool rejected = false;
    try {
        Qwen::QwenImage21Layout::build(6, slots, {{2, 4}, {2, 4}, {4, 4}});
    } catch (const std::runtime_error&) {
        rejected = true;
    }
    require(rejected, "mismatched vision and VAE tokens must fail");
    FluxScheduler qwen(1024, VERSION_QWEN_IMAGE_2_1);
    auto sigmas = qwen.get_sigmas(30, 0, 1, nullptr);
    require(sigmas.size() == 31 && sigmas.front() == 1.f && sigmas.back() == 0.f, "sigma endpoints");
    require(std::abs(sigmas[29] - 0.02f) < 1e-6f, "official terminal shift");
    for (size_t i = 1; i < sigmas.size(); ++i)
        require(sigmas[i] < sigmas[i - 1], "monotone sigma schedule");
    FluxScheduler flux(1024);
    require(flux.shift_terminal == 0.f && flux.max_image_seq_len == 4096, "FLUX defaults preserved");
    require(!sd_ctx_uses_reference_images(nullptr) && sd_ctx_get_image_channels(nullptr) == 0, "null capability query");
    std::puts("Qwen Image 2.1 configuration, layout, VAE and schedule tests passed");
}
