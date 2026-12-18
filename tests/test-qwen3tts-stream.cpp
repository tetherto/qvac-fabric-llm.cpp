#include "gguf.h"
#include "llama.h"
#include "mtmd.h"
#include "mtmd-graph.h"
#include "mtmd-subcontext.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <memory>
#include <string_view>
#include <vector>

static constexpr size_t codebooks = 16;
static constexpr size_t samples_per_frame = 1920;
static constexpr size_t whole_frames = 20;

static int decode(mtmd_context * ctx, mtmd_gen_state * state, int32_t * codes, size_t n_codes, mtmd_gen_out & out) {
    auto inp = mtmd_gen_inp_default(ctx);
    inp.type = MTMD_GEN_PROCESS_TYPE_GEN_WAV;
    inp.codes = codes;
    inp.n_codes = n_codes;
    return mtmd_gen_audio_process(ctx, state, &inp, &out);
}

static std::vector<int32_t> sample_greedy(mtmd_context * ctx, uint32_t seed, std::vector<float> & hidden) {
    auto params = mtmd_gen_state_params_default();
    params.seed = seed;
    std::unique_ptr<mtmd_gen_state, decltype(&mtmd_gen_state_free)> state(mtmd_gen_state_init(ctx, params), mtmd_gen_state_free);
    if (!state) {
        return {};
    }
    auto input = mtmd_gen_inp_default(ctx);
    input.code0 = 0;
    input.embd = hidden.data();
    input.temp = 0.0f;
    mtmd_gen_out out{};
    if (mtmd_gen_audio_process(ctx, state.get(), &input, &out) != 0 || out.n_codes != codebooks) {
        return {};
    }
    return {out.codes, out.codes + out.n_codes};
}

static bool test_cdf_draw(ggml_backend_dev_t device) {
    constexpr int capacity = 16;
    ggml_backend_ptr backend(ggml_backend_dev_init(device, nullptr));
    if (!backend) {
        return false;
    }
    ggml_context_ptr ctx(ggml_init({ggml_tensor_overhead() * capacity + ggml_graph_overhead_custom(capacity, false),
                                    nullptr, true}));
    auto * graph = ggml_new_graph_custom(ctx.get(), capacity, false);
    const std::array<float, 5> probs = {0.0f, 0.25f, 0.0f, 0.5f, 0.25f};
    auto * input = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, probs.size());
    auto * draw = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, 1);
    auto * diff = ggml_sub(ctx.get(), ggml_cumsum(ctx.get(), input), draw);
    auto * above = ggml_sum(ctx.get(), ggml_step(ctx.get(), diff));
    auto * scaled = ggml_scale_bias(ctx.get(), above, -1.0f, (float) probs.size());
    auto * index = ggml_cast(ctx.get(), ggml_clamp(ctx.get(), scaled, 0.0f, (float) probs.size() - 1), GGML_TYPE_I32);
    ggml_build_forward_expand(graph, index);
    ggml_backend_buffer_ptr buffer(ggml_backend_alloc_ctx_tensors(ctx.get(), backend.get()));
    if (!buffer) {
        return false;
    }
    ggml_backend_tensor_set(input, probs.data(), 0, sizeof(probs));
    for (const float value : {0.0f, 0.125f, 0.25f, 0.5f, 0.75f, 1.0f}) {
        ggml_backend_tensor_set(draw, &value, 0, sizeof(value));
        if (ggml_backend_graph_compute(backend.get(), graph) != GGML_STATUS_SUCCESS) {
            return false;
        }
        int32_t result = -1;
        ggml_backend_tensor_get(index, &result, 0, sizeof(result));
        if (result != (value < 0.25f ? 1 : value < 0.75f ? 3 : 4)) {
            return false;
        }
    }
    return true;
}

static bool test_greedy_sampling(mtmd_context * ctx, int n_embd) {
    std::vector<float> hidden(n_embd, 0.125f);
    const auto codes = sample_greedy(ctx, 17, hidden);
    std::vector<float> other_hidden(n_embd);
    for (int i = 0; i < n_embd; ++i) {
        other_hidden[i] = std::sin((float) i);
    }
    const auto other_codes = sample_greedy(ctx, 17, other_hidden);
    return !codes.empty() && !other_codes.empty() && codes != other_codes && codes == sample_greedy(ctx, 29, hidden);
}

static bool test_decoder_chunks(mtmd_context * ctx, double max_relative_rmse) {
    const auto params = mtmd_gen_state_params_default();
    std::unique_ptr<mtmd_gen_state, decltype(&mtmd_gen_state_free)> one_shot(mtmd_gen_state_init(ctx, params), mtmd_gen_state_free);
    std::unique_ptr<mtmd_gen_state, decltype(&mtmd_gen_state_free)> streaming(mtmd_gen_state_init(ctx, params), mtmd_gen_state_free);
    if (!one_shot || !streaming) {
        return false;
    }

    std::vector<int32_t> codes(whole_frames * codebooks);
    for (size_t i = 0; i < codes.size(); ++i) {
        codes[i] = (int32_t) i;
    }

    mtmd_gen_out out{};
    if (decode(ctx, one_shot.get(), codes.data(), codes.size(), out) != 0 ||
            out.n_samples != whole_frames * samples_per_frame) {
        std::fprintf(stderr, "Qwen3-TTS one-shot decode failed\n");
        return false;
    }
    const std::vector<float> expected(out.audio, out.audio + out.n_samples);
    if (decode(ctx, streaming.get(), codes.data(), codebooks - 1, out) == 0) {
        std::fprintf(stderr, "Qwen3-TTS accepted an incomplete frame\n");
        return false;
    }

    size_t offset = 0;
    double squared_error = 0.0;
    double signal_energy = 0.0;
    for (size_t frames : {size_t{4}, size_t{8}, size_t{7}, size_t{1}}) {
        if (decode(ctx, streaming.get(), codes.data() + offset * codebooks, frames * codebooks, out) != 0 ||
                out.n_samples != frames * samples_per_frame) {
            std::fprintf(stderr, "Qwen3-TTS decode failed for %zu frames at offset %zu\n", frames, offset);
            return false;
        }
        for (size_t i = 0; i < out.n_samples; ++i) {
            const double ref = expected[offset * samples_per_frame + i];
            const double error = out.audio[i] - ref;
            squared_error += error * error;
            signal_energy += ref * ref;
        }
        offset += frames;
    }
    const double relative_rmse = std::sqrt(squared_error / signal_energy);
    std::fprintf(stderr, "Qwen3-TTS streaming relative RMSE: %.6g (limit %.6g)\n", relative_rmse, max_relative_rmse);
    return offset == whole_frames && relative_rmse < max_relative_rmse;
}

static bool test_predictor_graph_reuse(mtmd_context * ctx, int n_embd) {
    constexpr std::array<int32_t, 3> semantic_codes{13, 37, 17};
    auto state_params = mtmd_gen_state_params_default();
    state_params.seed = 4242;
    const auto new_state = [&]() {
        return std::unique_ptr<mtmd_gen_state, decltype(&mtmd_gen_state_free)>(
            mtmd_gen_state_init(ctx, state_params), mtmd_gen_state_free);
    };
    auto cached_state = new_state();
    auto rebuilt_state = new_state();
    auto other_state = new_state();
    if (!cached_state || !rebuilt_state || !other_state) {
        return false;
    }

    std::vector<float> hidden(n_embd, 0.125f);
    auto input = mtmd_gen_inp_default(ctx);
    input.embd = hidden.data();
    std::array<std::vector<int32_t>, semantic_codes.size()> expected_codes;
    std::array<std::vector<float>, semantic_codes.size()> expected_hidden;
    for (size_t frame = 0; frame < semantic_codes.size(); ++frame) {
        input.code0 = semantic_codes[frame];
        mtmd_gen_out output{};
        if (mtmd_gen_audio_process(ctx, cached_state.get(), &input, &output) != 0 ||
                output.n_codes != codebooks || !output.embd) {
            return false;
        }
        expected_codes[frame].assign(output.codes, output.codes + output.n_codes);
        expected_hidden[frame].assign(output.embd, output.embd + n_embd);
        if (decode(ctx, cached_state.get(), expected_codes[frame].data(), codebooks, output) != 0) {
            return false;
        }
    }

    for (size_t frame = 0; frame < semantic_codes.size(); ++frame) {
        input.code0 = semantic_codes[frame];
        auto greedy = input;
        greedy.temp = 0.0f;
        mtmd_gen_out output{};
        if (mtmd_gen_audio_process(ctx, other_state.get(), &greedy, &output) != 0 ||
                mtmd_gen_audio_process(ctx, rebuilt_state.get(), &input, &output) != 0 ||
                output.n_codes != codebooks || !output.embd) {
            return false;
        }
        if (!std::equal(expected_codes[frame].begin(), expected_codes[frame].end(), output.codes) ||
                !std::equal(expected_hidden[frame].begin(), expected_hidden[frame].end(), output.embd)) {
            std::fprintf(stderr, "Qwen3-TTS predictor cache changed the output of frame %zu\n", frame);
            return false;
        }
    }
    return true;
}

static bool test_predictor_cache_eviction() {
    bool retained = true;
    auto release = [&] { retained = false; };
    auto allocate = [&] { return !retained; };
    const bool first_attempt = allocate();
    const bool recovered = mtmd_qwen3tts_retry_allocation(first_attempt, retained, release, allocate);
    if (first_attempt || !recovered || retained) {
        return false;
    }
    return !mtmd_qwen3tts_retry_allocation(false, retained, release, allocate);
}

static bool test_memory_estimate(const char * projector) {
    auto params = mtmd_context_params_default();
    params.use_gpu = false;
    params.skip_audio = true;
    params.warmup = false;
    params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    const auto estimate = mtmd_get_memory_usage(projector, params);

    const auto cpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    mtmd_model_params model_params;
    model_params.no_alloc = true;
    model_params.skip_audio = params.skip_audio;
    auto models = mtmd_model_load(projector, model_params, ggml_backend_dev_buffer_type(cpu));
    if (!models.gen_a || models.gen_a->proj_type != PROJECTOR_TYPE_QWEN3TTS_GEN) {
        return false;
    }
    const auto & model = *models.gen_a;
    mtmd_backends backends(nullptr, 1, model.max_nodes, nullptr, nullptr);
    mtmd_subctx_params sub_params{};
    sub_params.flash_attn_type = MTMD_FLASH_ATTN_TYPE_DISABLED;
    mtmd_subcontext context(model, backends, sub_params);
    auto predictor = backends.create_scheduler(model.max_nodes);
    if (!predictor) {
        return false;
    }

    mtmd_image_f32_batch batch;
    batch.is_audio = true;
    batch.entries.emplace_back().set_size({1, 1}, false, true);
    auto predictor_graph = mtmd_get_graph_builder(&context, batch);
    if (!ggml_backend_sched_reserve(predictor.get(), predictor_graph->build())) {
        return false;
    }
    std::vector<uint8_t> decoder_meta(context.buf_compute_meta.size());
    const std::vector<int32_t> codes(model.hparams.wav_tfm_swa * codebooks);
    mtmd_subctx_encode_params decoder;
    decoder.gen_process = MTMD_SUBCTX_GEN_PROCESS_GEN_WAV;
    decoder.codes = &codes;
    auto decoder_graph = mtmd_get_graph_builder(&context, batch, &decoder, &decoder_meta);
    if (!ggml_backend_sched_reserve(backends.sched.get(), decoder_graph->build())) {
        return false;
    }

    const size_t predictor_bytes = ggml_backend_sched_get_buffer_size(predictor.get(), backends.backend_cpu);
    const size_t decoder_bytes = ggml_backend_sched_get_buffer_size(backends.sched.get(), backends.backend_cpu);
    size_t reference_bytes = 0;
    if (model.has_ref_encoder()) {
        const int max_samples = mtmd_hparams::qwen3tts_max_ref_seconds * model.hparams.audio_sample_rate;
        batch.entries.front().set_size({max_samples, 1}, true, true);
        mtmd_subctx_encode_params reference;
        reference.gen_process = MTMD_SUBCTX_GEN_PROCESS_TOKENIZE;
        auto reference_graph = mtmd_get_graph_builder(&context, batch, &reference, &decoder_meta);
        std::vector<size_t> sizes(backends.ptrs.size());
        auto probe = backends.create_scheduler(model.max_nodes);
        if (!probe || !ggml_backend_sched_reserve_size(probe.get(), reference_graph->build(), sizes.data())) {
            return false;
        }
        reference_bytes = sizes.front();
        if (reference_bytes == 0) {
            return false;
        }
    }
    const size_t both = model.mem_weights.at(cpu) + predictor_bytes + std::max({predictor_bytes, decoder_bytes, reference_bytes});
    const auto actual = estimate.backend_mem_usage.find(cpu);
    return predictor_bytes > 0 && decoder_bytes > 0 && actual != estimate.backend_mem_usage.end() && actual->second >= both;
}

static bool test_reference_codebook_shapes(const char * projector) {
    ggml_context * tensor_ctx = nullptr;
    std::unique_ptr<gguf_context, decltype(&gguf_free)> original(
        gguf_init_from_file(projector, {true, &tensor_ctx}), gguf_free);
    ggml_context_ptr tensors(tensor_ctx);
    if (!original) {
        return false;
    }
    if (!ggml_get_tensor(tensors.get(), "a.gen.enc.quant.rest.codebook.weight")) {
        return true; // Speaker-embedding-only projector.
    }

    const char * names[] = {
        "a.gen.wav.quant.first.codebook.weight",
        "a.gen.wav.quant.rest.codebook.weight",
        "a.gen.wav.quant.rest.codebook.weight",
    };
    const int axes[] = {1, 1, 2};
    ggml_context_ptr replacement(ggml_init({ggml_tensor_overhead(), nullptr, true}));
    const auto timestamp = std::chrono::steady_clock::now().time_since_epoch().count();
    const auto path = std::filesystem::temp_directory_path() / ("qwen3tts-codebook-shape-" + std::to_string(timestamp) + ".gguf");
    struct RemoveFile {
        const std::filesystem::path & path;
        ~RemoveFile() {
            std::error_code error;
            std::filesystem::remove(path, error);
        }
    } remove_file{path};

    mtmd_model_params params;
    params.no_alloc = true;
    const auto cpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    for (size_t i = 0; i < std::size(names); ++i) {
        std::unique_ptr<gguf_context, decltype(&gguf_free)> header(gguf_init_empty(), gguf_free);
        gguf_set_kv(header.get(), original.get());
        ggml_reset(replacement.get());
        for (auto * tensor = ggml_get_first_tensor(tensors.get()); tensor; tensor = ggml_get_next_tensor(tensors.get(), tensor)) {
            if (std::string_view(tensor->name) == names[i]) {
                std::array<int64_t, GGML_MAX_DIMS> extents;
                std::copy_n(tensor->ne, extents.size(), extents.begin());
                extents[axes[i]] /= 2;
                auto * smaller = ggml_new_tensor(replacement.get(), tensor->type, ggml_n_dims(tensor), extents.data());
                gguf_add_tensor(header.get(), ggml_set_name(smaller, tensor->name));
            } else {
                gguf_add_tensor(header.get(), tensor);
            }
        }
        if (!gguf_write_to_file(header.get(), path.string().c_str(), true)) {
            return false;
        }
        try {
            mtmd_model_load(path.string().c_str(), params, ggml_backend_dev_buffer_type(cpu));
            return false;
        } catch (const std::runtime_error & e) {
            if (std::string_view(e.what()).find("unexpected reference encoder shape") == std::string_view::npos) {
                return false;
            }
        }
    }
    return true;
}

static bool test_qkv_packing_retry() {
    std::vector<bool> attempts;
    int retries = 0;
    const auto report_retry = [&](const mtmd_qwen3tts_packed_alloc_error &) { ++retries; };
    const bool recovered = mtmd_load_with_optional_qkv_packing([&](bool pack) {
        attempts.push_back(pack);
        if (pack) {
            throw mtmd_qwen3tts_packed_alloc_error("simulated failure allocating packed projector weights");
        }
        return true;
    }, report_retry);
    if (!recovered || attempts != std::vector<bool>{true, false} || retries != 1) {
        return false;
    }

    attempts.clear();
    try {
        mtmd_load_with_optional_qkv_packing([&](bool pack) -> bool {
            attempts.push_back(pack);
            throw mtmd_backend_alloc_error("simulated failure allocating required projector weights");
        }, report_retry);
    } catch (const mtmd_backend_alloc_error &) {
        return attempts == std::vector<bool>{true} && retries == 1;
    }
    return false;
}

int main() {
    if (!test_qkv_packing_retry()) {
        std::fprintf(stderr, "Qwen3-TTS projector did not retry without optional QKV packing\n");
        return 1;
    }
    if (!test_predictor_cache_eviction()) {
        std::fprintf(stderr, "Qwen3-TTS allocation did not recover after predictor cache eviction\n");
        return 1;
    }
    const char * model_path = std::getenv("QWEN3_TTS_TEST_MODEL");
    const char * mmproj_path = std::getenv("QWEN3_TTS_TEST_MMPROJ");
    if (!model_path || !mmproj_path) {
        std::fprintf(stderr, "Set QWEN3_TTS_TEST_MODEL and QWEN3_TTS_TEST_MMPROJ to run the codec test\n");
        return 77;
    }

    ggml_backend_load_all();
    llama_backend_init();
    if (const auto * name = std::getenv("QWEN3_TTS_TEST_DEVICE")) {
        auto * device = ggml_backend_dev_by_name(name);
        if (device && std::string_view(ggml_backend_reg_name(ggml_backend_dev_backend_reg(device))) == "CUDA" &&
                !test_cdf_draw(device)) {
            std::fprintf(stderr, "Qwen3-TTS CUDA sampling chose the wrong CDF interval\n");
            return 1;
        }
    }
    if (!test_memory_estimate(mmproj_path)) {
        std::fprintf(stderr, "Qwen3-TTS memory estimate did not cover the shared peak and cached predictor\n");
        return 1;
    }
    if (!test_reference_codebook_shapes(mmproj_path)) {
        std::fprintf(stderr, "Qwen3-TTS did not reject an incompatible decoder codebook\n");
        return 1;
    }
    auto model_params = llama_model_default_params();
    model_params.n_gpu_layers = 0;
    std::unique_ptr<llama_model, decltype(&llama_model_free)> model(
        llama_model_load_from_file(model_path, model_params), llama_model_free);
    if (!model) {
        return 1;
    }

    auto ctx_params = mtmd_context_params_default();
    ctx_params.use_gpu = std::getenv("QWEN3_TTS_TEST_GPU") != nullptr;
    if (const char * device = std::getenv("QWEN3_TTS_TEST_DEVICE")) {
        ctx_params.device = ggml_backend_dev_by_name(device);
        if (!ctx_params.device) {
            std::fprintf(stderr, "Qwen3-TTS test device unavailable: %s\n", device);
            return 1;
        }
        ctx_params.use_gpu = true;
        ctx_params.backend_device = device;
    }
    ctx_params.skip_audio = true;
    ctx_params.audio_code_predictor_coreml_model = "";
    mtmd::context_ptr ctx(mtmd_init_from_file(mmproj_path, model.get(), ctx_params));
    if (!ctx || mtmd_gen_audio_get_info(ctx.get()).type != MTMD_GEN_AUDIO_TYPE_QWEN3TTS) {
        return 1;
    }
    auto * registry = ctx_params.device ? ggml_backend_dev_backend_reg(ctx_params.device) : nullptr;
    const std::string_view backend = registry ? ggml_backend_reg_name(registry) : "";
    // CUDA and Vulkan can select different GEMM kernels for one-shot and streamed batches.
    const double max_relative_rmse = backend == "CUDA" || backend == "Vulkan" ? 0.015 : 0.01;
    const int n_embd = llama_model_n_embd(model.get());
    return test_greedy_sampling(ctx.get(), n_embd) && test_decoder_chunks(ctx.get(), max_relative_rmse) &&
           test_predictor_graph_reuse(ctx.get(), n_embd) ? 0 : 1;
}
