#ifndef __SD_MODEL_DIFFUSION_QWEN_IMAGE_2_1_COREML_RUNNER_HPP__
#define __SD_MODEL_DIFFUSION_QWEN_IMAGE_2_1_COREML_RUNNER_HPP__

#include <algorithm>
#include <cinttypes>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "model/diffusion/qwen_image_2_1.hpp"
#ifdef SD_USE_COREML
#include "qwen_image_coreml.h"
#endif

// Qwen-Image-2.1 on Core ML (coreml_diffusion_path).
// Every step attends to the prefix (prompt and reference images), whose K/V do not depend on the step. An export
// that takes the prefix computes them on Core ML in the first step of each sampling run and runs every step; GGML then
// does not load the denoiser, and sizes or prefix lengths outside the export fail.
// An export without the prefix inputs (--no-prefix) has GGML compute the first step of each run and cache its K/V, which
// are copied to Core ML once; the later steps run there. Sizes and prefix lengths the export does not take, prefix
// caches in other types than F16 and F32, and runs without a prefix cache use GGML throughout.
// The prefix K/V on Core ML are released when sampling ends.
// SDCPP_QWEN21_CAPTURE_DIR writes the first cached-prefix GGML step (inputs, prefix and output) to that new
// folder for script/coreml/export_qwen_image_21_coreml.py to check against.
struct QwenImage21CoreMLRunner : public Qwen::QwenImage21Runner {
    struct CaptureFile {
        std::string name;
        std::vector<char> bytes;
    };

    // The prefix of one sampling run as the Core ML step takes it.
    struct PrefixBuffers {
        std::vector<float> ref_tokens;  // [ref_count, 64]
        int64_t ref_count = 0;
        std::vector<int32_t> index;  // [P]: row in the context, or text_tokens + row in ref_tokens
        std::vector<uint16_t> mask;  // [P, P] additive, IEEE half
        std::vector<float> cos, sin;  // [P, 64]
    };

    bool coreml_requested = false;
    bool coreml_computes_prefix = false;
    std::string coreml_path;
#ifdef SD_USE_COREML
    QwenImageCoreMLModel* coreml = nullptr;
#endif
    bool captured = false;

    QwenImage21CoreMLRunner(ggml_backend_t backend,
                            const String2TensorStorage& weights,
                            const std::string& prefix,
                            std::shared_ptr<RunnerWeightManager> weight_manager,
                            const char* model_args,
                            const char* coreml_model_path)
        : Qwen::QwenImage21Runner(backend, weights, prefix, weight_manager, model_args) {
        coreml_requested = coreml_model_path && coreml_model_path[0] != '\0';
        if (!coreml_requested)
            return;
        coreml_path = coreml_model_path;
#ifdef SD_USE_COREML
        const int64_t start_ms = ggml_time_ms();
        std::string error;
        coreml = qwen_image_coreml_open(coreml_model_path, &error);
        if (coreml == nullptr) {
            LOG_ERROR("Core ML Qwen-Image-2.1 model load failed: %s", error.c_str());
        } else if (!qwen_image_coreml_check_dims(coreml, config.num_layers, config.hidden_size, config.head_dim,
                                                 config.in_channels, &error)) {
            LOG_ERROR("Core ML Qwen-Image-2.1 model does not match the weights: %s", error.c_str());
            qwen_image_coreml_close(coreml);
            coreml = nullptr;
        } else {
            coreml_computes_prefix = qwen_image_coreml_computes_prefix(coreml);
            LOG_INFO("Using Core ML Qwen-Image-2.1 denoiser: %s (opened in %.2f s)%s", coreml_model_path,
                     (ggml_time_ms() - start_ms) / 1000.0,
                     coreml_computes_prefix ? "; GGML does not load the denoiser" : "");
        }
#else
        LOG_ERROR("coreml_diffusion_path requires a build with SD_COREML=ON");
#endif
    }

    ~QwenImage21CoreMLRunner() override {
#ifdef SD_USE_COREML
        qwen_image_coreml_close(coreml);
#endif
    }

    bool is_coreml_requested() const { return coreml_requested; }
    bool is_coreml_ready() const {
#ifdef SD_USE_COREML
        return coreml != nullptr;
#else
        return false;
#endif
    }

    // Whether Core ML runs every step, so the GGML denoiser weights are not needed.
    bool computes_prefix() const { return coreml_computes_prefix; }

    void get_param_tensors(std::map<std::string, ggml_tensor*>& tensors, const std::string& prefix) override {
        if (!coreml_computes_prefix)
            Qwen::QwenImage21Runner::get_param_tensors(tensors, prefix);
    }

    // Builds the Core ML prefix inputs for layout: the reference latents' tokens, each prefix token's row, the
    // attention mask (text attends causally within its segment, images to their whole segment, every token to all
    // earlier segments) and the prefix tokens' RoPE from pe, the whole sequence's [[cos, -sin], [sin, cos]].
    static bool build_prefix_buffers(const Qwen::QwenImage21Layout& layout,
                                     int64_t text_tokens,
                                     const std::vector<sd::Tensor<float>>& refs,
                                     const sd::Tensor<float>& pe,
                                     int64_t pairs,
                                     PrefixBuffers& out) {
        const int64_t p = layout.prefix_length;
        if (p <= 0 || pe.numel() < 4 * p * pairs)
            return false;
        std::vector<int64_t> offsets;
        int64_t count = 0;
        for (const auto& ref : refs) {
            offsets.push_back(count);
            count += ref.shape()[0] * ref.shape()[1];
        }
        out.ref_count = std::max<int64_t>(count, 1);
        out.ref_tokens.assign(out.ref_count * 64, 0.f);
        for (size_t r = 0; r < refs.size(); ++r) {
            const int64_t tokens = refs[r].shape()[0] * refs[r].shape()[1];
            const float* data    = refs[r].data();
            for (int64_t c = 0; c < 64; ++c) {
                for (int64_t t = 0; t < tokens; ++t)
                    out.ref_tokens[(offsets[r] + t) * 64 + c] = data[c * tokens + t];
            }
        }
        out.index.clear();
        const uint16_t blocked = ggml_fp32_to_fp16(-60000.f);
        out.mask.assign(p * p, blocked);
        for (const auto& segment : layout.segments) {
            if (segment.start >= p)
                continue;
            if (segment.end > p)
                return false;
            const bool text = segment.image_index < 0;
            if (!text && segment.image_index >= static_cast<int>(refs.size()))
                return false;
            for (int64_t q = segment.start; q < segment.end; ++q) {
                const int64_t j = q - segment.start;
                out.index.push_back(static_cast<int32_t>(text ? segment.context_start + j
                                                              : text_tokens + offsets[segment.image_index] + j));
                for (int64_t k = 0; k < (text ? q + 1 : segment.end); ++k)
                    out.mask[q * p + k] = 0;
            }
        }
        if (static_cast<int64_t>(out.index.size()) != p)
            return false;
        split_rope(pe, p, pairs, out.cos, out.sin);
        return true;
    }

    static bool prefix_type_supported(ggml_type type) { return type == GGML_TYPE_F16 || type == GGML_TYPE_F32; }

    // Reads a cached prefix tensor ([hidden, P], F32 or F16) as IEEE half floats in its own element order into
    // dst, which holds capacity values.
    static bool read_prefix(ggml_tensor* tensor, int64_t hidden_size, int64_t prefix_length, uint16_t* dst,
                            size_t capacity) {
        const int64_t n = hidden_size * prefix_length;
        if (tensor == nullptr || n <= 0 || ggml_nelements(tensor) != n || static_cast<size_t>(n) != capacity ||
            !prefix_type_supported(tensor->type))
            return false;
        if (tensor->type == GGML_TYPE_F16) {
            ggml_backend_tensor_get(tensor, dst, 0, n * sizeof(uint16_t));
            return true;
        }
        std::vector<float> values(n);
        ggml_backend_tensor_get(tensor, values.data(), 0, n * sizeof(float));
        ggml_fp32_to_fp16_row(values.data(), reinterpret_cast<ggml_fp16_t*>(dst), n);
        return true;
    }

    ggml_tensor* prefix_tensor(const Qwen::QwenImage21PrefixCache& cache, int layer, bool is_v) {
        return get_cache_tensor_by_name(cache.name + "." + std::to_string(layer) + (is_v ? ".v" : ".k"));
    }

    // rope_pe holds [[cos, -sin], [sin, cos]] per token and frequency.
    static void split_rope(const sd::Tensor<float>& pe, int64_t tokens, int64_t pairs, std::vector<float>& cos,
                           std::vector<float>& sin) {
        cos.resize(tokens * pairs);
        sin.resize(tokens * pairs);
        const float* values = pe.data();
        for (int64_t i = 0; i < tokens * pairs; ++i) {
            cos[i] = values[4 * i + 0];
            sin[i] = values[4 * i + 2];
        }
    }

    static CaptureFile capture_file(const std::string& name, const void* data, size_t bytes) {
        const char* begin = static_cast<const char*>(data);
        return {name, std::vector<char>(begin, begin + bytes)};
    }

    // Appends every layer's prefix K and V as prefix_<k|v>_<layer>.f16; false when one cannot be read.
    static bool append_prefix_files(int layers,
                                    size_t values_per_tensor,
                                    const std::function<bool(int layer, bool is_v, uint16_t* dst, size_t count)>& read,
                                    std::vector<CaptureFile>& files) {
        std::vector<uint16_t> half(values_per_tensor);
        for (int i = 0; i < layers; ++i) {
            for (bool is_v : {false, true}) {
                if (!read(i, is_v, half.data(), half.size()))
                    return false;
                files.push_back(capture_file(std::string("prefix_") + (is_v ? "v" : "k") + "_" + std::to_string(i) + ".f16",
                                             half.data(), half.size() * sizeof(uint16_t)));
            }
        }
        return true;
    }

    // Writes files into dir, which must not exist yet, and manifest.json after all of them, so a folder without a
    // manifest is an incomplete capture.
    static bool write_capture(const std::filesystem::path& dir,
                              const std::vector<CaptureFile>& files,
                              const std::string& manifest,
                              std::string* error) {
        std::error_code ec;
        if (std::filesystem::exists(dir, ec) || ec) {
            *error = dir.string() + " already exists; captures go to a new folder";
            return false;
        }
        if (!std::filesystem::create_directories(dir, ec) || ec) {
            *error = "could not create " + dir.string() + (ec ? ": " + ec.message() : "");
            return false;
        }
        auto write = [&](const std::string& name, const char* data, size_t bytes) {
            std::ofstream file(dir / name, std::ios::binary);
            file.write(data, static_cast<std::streamsize>(bytes));
            file.close();
            if (file.fail())
                *error = "could not write " + (dir / name).string();
            return !file.fail();
        };
        for (const CaptureFile& f : files) {
            if (!write(f.name, f.bytes.data(), f.bytes.size()))
                return false;
        }
        return write("manifest.json", manifest.data(), manifest.size());
    }

    void capture(const std::filesystem::path& dir,
                 const DiffusionParams& inputs,
                 float timestep,
                 const Qwen::QwenImage21PrefixCache& cache,
                 const std::vector<float>& cos,
                 const std::vector<float>& sin,
                 const sd::Tensor<float>& output) {
        const auto& x = *inputs.x;
        std::vector<CaptureFile> files;
        files.push_back(capture_file("latent.f32", x.data(), x.numel() * sizeof(float)));
        files.push_back(capture_file("timestep.f32", &timestep, sizeof(float)));
        files.push_back(capture_file("rope_cos.f32", cos.data(), cos.size() * sizeof(float)));
        files.push_back(capture_file("rope_sin.f32", sin.data(), sin.size() * sizeof(float)));
        files.push_back(capture_file("output.f32", output.data(), output.numel() * sizeof(float)));
        auto read = [&](int layer, bool is_v, uint16_t* dst, size_t count) {
            return read_prefix(prefix_tensor(cache, layer, is_v), config.hidden_size, cache.prefix_length, dst, count);
        };
        if (!append_prefix_files(config.num_layers, static_cast<size_t>(config.hidden_size * cache.prefix_length), read,
                                 files)) {
            LOG_ERROR("Qwen-Image-2.1: could not read the cached prefix (%s); nothing captured",
                      ggml_type_name(cache.type));
            return;
        }
        // The Core ML prefix inputs, for checking an export's prefix against GGML's.
        Qwen::QwenImage21Layout layout;
        const std::vector<sd::Tensor<float>>* refs = nullptr;
        PrefixBuffers prefix;
        if (!prepare_layout(inputs, layout, refs) ||
            !build_prefix_buffers(layout, inputs.context->shape()[1], *refs, rope_pe(layout, false), config.head_dim / 2,
                                  prefix)) {
            LOG_ERROR("Qwen-Image-2.1: could not build the prefix inputs; nothing captured");
            return;
        }
        const auto& context = *inputs.context;
        files.push_back(capture_file("context.f32", context.data(), context.numel() * sizeof(float)));
        files.push_back(capture_file("ref_tokens.f32", prefix.ref_tokens.data(), prefix.ref_tokens.size() * sizeof(float)));
        files.push_back(capture_file("prefix_index.i32", prefix.index.data(), prefix.index.size() * sizeof(int32_t)));
        files.push_back(capture_file("prefix_mask.f16", prefix.mask.data(), prefix.mask.size() * sizeof(uint16_t)));
        files.push_back(capture_file("prefix_rope_cos.f32", prefix.cos.data(), prefix.cos.size() * sizeof(float)));
        files.push_back(capture_file("prefix_rope_sin.f32", prefix.sin.data(), prefix.sin.size() * sizeof(float)));
        const std::string manifest = "{\"latent\": [1, " + std::to_string(x.shape()[2]) + ", " +
                                     std::to_string(x.shape()[1]) + ", " + std::to_string(x.shape()[0]) +
                                     "], \"prefix_length\": " + std::to_string(cache.prefix_length) +
                                     ", \"layers\": " + std::to_string(config.num_layers) +
                                     ", \"text_tokens\": " + std::to_string(context.shape()[1]) +
                                     ", \"ref_count\": " + std::to_string(prefix.ref_count) + "}\n";
        std::string error;
        if (!write_capture(dir, files, manifest, &error)) {
            LOG_ERROR("Qwen-Image-2.1 capture failed: %s", error.c_str());
            return;
        }
        LOG_INFO("Qwen-Image-2.1: captured a cached-prefix step to %s", dir.string().c_str());
    }

    bool compute_cached_prefix_step(const sd::Tensor<float>& x,
                                    const sd::Tensor<float>& timesteps,
                                    const Qwen::QwenImage21PrefixCache& cache,
                                    const sd::Tensor<float>& pe,
                                    sd::Tensor<float>& result) override {
        const int64_t w = x.shape()[0], h = x.shape()[1], tokens = w * h, pairs = config.head_dim / 2;
        const char* capture_dir = std::getenv("SDCPP_QWEN21_CAPTURE_DIR");
        if (capture_dir && capture_dir[0] != '\0' && !captured) {
            // Run this step on GGML and record it once compute() has its output.
            captured          = true;
            pending           = std::make_unique<PendingCapture>();
            pending->cache    = cache;
            pending->timestep = timesteps.data()[0];
            split_rope(pe, tokens, pairs, pending->cos, pending->sin);
            return false;
        }
#ifdef SD_USE_COREML
        if (coreml == nullptr || pe.numel() != 4 * tokens * pairs)
            return false;
        if (!prefix_type_supported(cache.type) || !qwen_image_coreml_supports(coreml, h, w, cache.prefix_length)) {
            LOG_DEBUG("Core ML Qwen-Image-2.1: no function for a %" PRId64 "x%" PRId64 " image with a %" PRId64
                      "-token %s prefix; using GGML",
                      w * 16, h * 16, cache.prefix_length, ggml_type_name(cache.type));
            return false;
        }
        std::string error;
        if (!qwen_image_coreml_has_prefix(coreml, cache.name, cache.prefix_length)) {
            // The prefix was just stored by a GGML step; copy it once per sampling run.
            const int64_t start_ms = ggml_time_ms();
            auto fill              = [&](int layer, bool is_v, uint16_t* dst, size_t count) {
                return read_prefix(prefix_tensor(cache, layer, is_v), config.hidden_size, cache.prefix_length, dst, count);
            };
            if (!qwen_image_coreml_store_prefix(coreml, cache.name, cache.prefix_length, fill, &error)) {
                LOG_ERROR("Core ML Qwen-Image-2.1: %s", error.c_str());
                return true;
            }
            LOG_DEBUG("Core ML Qwen-Image-2.1: copied a %" PRId64 "-token prefix in %lld ms", cache.prefix_length,
                      static_cast<long long>(ggml_time_ms() - start_ms));
        }
        std::vector<float> cos, sin;
        split_rope(pe, tokens, pairs, cos, sin);
        sd::Tensor<float> output(x.shape());
        const int64_t start_ms = ggml_time_ms();
        if (!qwen_image_coreml_predict(coreml, cache.name, x.data(), h, w, timesteps.data()[0], cos.data(), sin.data(),
                                       output.data(), &error)) {
            LOG_ERROR("Core ML Qwen-Image-2.1 prediction failed: %s", error.c_str());
            return true;
        }
        for (int64_t i = 0; i < output.numel(); ++i) {
            if (!std::isfinite(output.data()[i])) {
                LOG_ERROR("Core ML Qwen-Image-2.1 returned a non-finite value");
                return true;
            }
        }
        LOG_DEBUG("Core ML Qwen-Image-2.1 step took %lld ms", static_cast<long long>(ggml_time_ms() - start_ms));
        result = std::move(output);
        return true;
#else
        (void)result;
        return false;
#endif
    }

    void prefix_cache_stored(const Qwen::QwenImage21PrefixCache& cache) override {
#ifdef SD_USE_COREML
        // prefix ids repeat across generations, so a new prefix always replaces the copied one.
        if (coreml != nullptr)
            qwen_image_coreml_drop_prefix(coreml, cache.name);
#else
        (void)cache;
#endif
    }

    void runner_end() override {
#ifdef SD_USE_COREML
        const size_t released = qwen_image_coreml_drop_prefixes(coreml);
        if (released > 0)
            LOG_DEBUG("Core ML Qwen-Image-2.1: released %zu cached prefix(es)", released);
#endif
        Qwen::QwenImage21Runner::runner_end();
    }

    struct PendingCapture {
        Qwen::QwenImage21PrefixCache cache;
        float timestep = 0.f;
        std::vector<float> cos, sin;
    };
    std::unique_ptr<PendingCapture> pending;

    // Every step on Core ML: a run's first step also computes the prefix K/V, which later steps attend to.
    sd::Tensor<float> compute_on_coreml(const DiffusionParams& inputs) {
#ifdef SD_USE_COREML
        Qwen::QwenImage21Layout layout;
        const std::vector<sd::Tensor<float>>* refs = nullptr;
        if (!prepare_layout(inputs, layout, refs))
            return {};
        const auto& x       = *inputs.x;
        const auto& context = *inputs.context;
        const int64_t w = x.shape()[0], h = x.shape()[1], pairs = config.head_dim / 2;
        if (measure_mode_enabled())
            return sd::Tensor<float>(x.shape());
        if (!qwen_image_coreml_supports(coreml, h, w, layout.prefix_length)) {
            LOG_ERROR("Core ML Qwen-Image-2.1 was not exported for a %" PRId64 "x%" PRId64 " image with a %" PRId64
                      "-token prompt and references",
                      w * 16, h * 16, layout.prefix_length);
            return {};
        }
        const auto* extra = std::get_if<QwenImage21DiffusionExtra>(&inputs.extra);
        const bool reuse  = prefix_cache_enabled && extra != nullptr && extra->prefix_id != 0;
        const std::string key = "qwen_image_2_1.prefix." + (reuse ? std::to_string(extra->prefix_id) : std::string("uncached")) +
                                ".circular." + std::to_string(circular_x_enabled) + std::to_string(circular_y_enabled);
        std::string error;
        PrefixBuffers prefix;
        QwenImageCoreMLPrefixInputs in;
        const bool compute_prefix = !reuse || !qwen_image_coreml_has_prefix(coreml, key, layout.prefix_length);
        if (compute_prefix) {
            if (!build_prefix_buffers(layout, context.shape()[1], *refs, rope_pe(layout, false), pairs, prefix)) {
                LOG_ERROR("Core ML Qwen-Image-2.1: invalid prefix layout");
                return {};
            }
            in.context       = context.data();
            in.text_tokens   = context.shape()[1];
            in.context_dim   = context.shape()[0];
            in.ref_tokens    = prefix.ref_tokens.data();
            in.ref_count     = prefix.ref_count;
            in.index         = prefix.index.data();
            in.mask          = prefix.mask.data();
            in.rope_cos      = prefix.cos.data();
            in.rope_sin      = prefix.sin.data();
            in.prefix_length = layout.prefix_length;
        }
        std::vector<float> cos, sin;
        split_rope(rope_pe(layout, true), w * h, pairs, cos, sin);
        sd::Tensor<float> output(x.shape());
        const int64_t start_ms = ggml_time_ms();
        const bool ok = qwen_image_coreml_predict(coreml, key, x.data(), h, w, inputs.timesteps->data()[0], cos.data(),
                                                  sin.data(), output.data(), &error, compute_prefix ? &in : nullptr);
        if (!reuse)
            qwen_image_coreml_drop_prefix(coreml, key);
        if (!ok) {
            LOG_ERROR("Core ML Qwen-Image-2.1 prediction failed: %s", error.c_str());
            return {};
        }
        for (int64_t i = 0; i < output.numel(); ++i) {
            if (!std::isfinite(output.data()[i])) {
                LOG_ERROR("Core ML Qwen-Image-2.1 returned a non-finite value");
                return {};
            }
        }
        LOG_DEBUG("Core ML Qwen-Image-2.1 step took %lld ms%s", static_cast<long long>(ggml_time_ms() - start_ms),
                  compute_prefix ? ", computing the prefix" : "");
        return output;
#else
        (void)inputs;
        return {};
#endif
    }

    sd::Tensor<float> compute(int n_threads, const DiffusionParams& inputs) override {
        if (coreml_computes_prefix)
            return compute_on_coreml(inputs);
        auto output = Qwen::QwenImage21Runner::compute(n_threads, inputs);
        if (pending) {
            if (!output.empty())
                capture(std::getenv("SDCPP_QWEN21_CAPTURE_DIR"), inputs, pending->timestep, pending->cache,
                        pending->cos, pending->sin, output);
            pending.reset();
        }
        return output;
    }
};

#endif
