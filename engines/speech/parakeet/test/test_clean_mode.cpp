// Model-free checks of TranscribePsy2 Clean Mode: the low-rank term the encoder
// graph adds equals the matmul with the adapter folded into the weight, a
// verbatim load leaves the adapter tensors without memory, a block binds every
// adapted site, and a GGUF without the adapter is rejected.
//
// Exit 0 on success; non-zero with FAIL lines otherwise.

#include "clean_mode.h"
#include "parakeet/engine.h"
#include "parakeet_ctc.h"

#include "ggml-cpu.h"
#include "ggml.h"
#include "gguf.h"

#include <cmath>
#include <cstdio>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

constexpr int kInputs = 6;
constexpr int kOutputs = 5;
constexpr int kRank = 2;
constexpr int kFrames = 4;
constexpr int kLayer = 3;
constexpr int kThreads = 1;
constexpr float kTolerance = 1e-5f;
constexpr size_t kContextBytes = 16u * 1024u * 1024u;
constexpr const char * kArchitectureKey = "general.architecture";
constexpr const char * kParakeetArchitecture = "parakeet-ctc";
constexpr const char * kUnrelatedTensor = "cleanup.weight";
constexpr const char * kEncoderTensor = "encoder.blk.0.ff1.linear1.weight";
constexpr const char * kAdapterTensor = "clean.blk.0.ff1.linear1.down";

int g_failures = 0;

void expect(bool condition, const char * what) {
    std::printf("[%s] %s\n", condition ? "ok  " : "FAIL", what);
    if (!condition) ++g_failures;
}

void fill(ggml_tensor * tensor, float phase) {
    float * values = ggml_get_data_f32(tensor);
    for (int64_t index = 0; index < ggml_nelements(tensor); ++index) {
        values[index] = std::sin(phase + 0.37f * static_cast<float>(index));
    }
}

ggml_tensor * filled_matrix(ggml_context * ctx, int columns, int rows, float phase) {
    ggml_tensor * tensor = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, columns, rows);
    fill(tensor, phase);
    return tensor;
}

float folded_weight(const float * weight, const float * down, const float * up, int output, int input) {
    float value = weight[output * kInputs + input];
    for (int rank = 0; rank < kRank; ++rank) {
        value += up[output * kRank + rank] * down[rank * kInputs + input];
    }
    return value;
}

ggml_tensor * fold(ggml_context * ctx, ggml_tensor * weight, const parakeet::LowRankUpdate & update) {
    ggml_tensor * folded = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, kInputs, kOutputs);
    float * values = ggml_get_data_f32(folded);
    for (int index = 0; index < kInputs * kOutputs; ++index) {
        values[index] = folded_weight(ggml_get_data_f32(weight), ggml_get_data_f32(update.down),
                                      ggml_get_data_f32(update.up), index / kInputs, index % kInputs);
    }
    return folded;
}

float largest_difference(ggml_tensor * left, ggml_tensor * right) {
    float largest = 0.0f;
    for (int64_t index = 0; index < ggml_nelements(left); ++index) {
        largest = std::max(largest, std::fabs(ggml_get_data_f32(left)[index] - ggml_get_data_f32(right)[index]));
    }
    return largest;
}

void low_rank_update_matches_folded_weight() {
    ggml_context * ctx = ggml_init({kContextBytes, nullptr, false});
    ggml_tensor * weight = filled_matrix(ctx, kInputs, kOutputs, 0.1f);
    ggml_tensor * x = filled_matrix(ctx, kInputs, kFrames, 0.7f);
    const parakeet::LowRankUpdate update{filled_matrix(ctx, kInputs, kRank, 1.3f),
                                         filled_matrix(ctx, kRank, kOutputs, 2.9f)};
    ggml_tensor * product = ggml_mul_mat(ctx, weight, x);
    ggml_tensor * adapted = parakeet::add_low_rank_update(ctx, product, update, x);
    ggml_tensor * reference = ggml_mul_mat(ctx, fold(ctx, weight, update), x);
    ggml_cgraph * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, adapted);
    ggml_build_forward_expand(graph, reference);
    ggml_graph_compute_with_ctx(ctx, graph, kThreads);
    expect(largest_difference(adapted, reference) < kTolerance,
           "the low-rank term equals the matmul with the adapter folded into the weight");
    expect(largest_difference(product, reference) > kTolerance, "the adapter changes the product");
    expect(parakeet::add_low_rank_update(ctx, product, parakeet::LowRankUpdate{}, x) == product,
           "an absent adapter leaves the verbatim product untouched");
    ggml_free(ctx);
}

ggml_tensor * named_tensor(ggml_context * ctx, const std::string & name) {
    ggml_tensor * tensor = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1);
    ggml_set_name(tensor, name.c_str());
    return tensor;
}

void verbatim_load_leaves_adapter_without_memory() {
    ggml_context * ctx = ggml_init({kContextBytes, nullptr, true});
    ggml_tensor * adapter = named_tensor(ctx, kAdapterTensor);
    ggml_tensor * encoder = named_tensor(ctx, kEncoderTensor);
    ggml_tensor * unrelated = named_tensor(ctx, kUnrelatedTensor);
    parakeet::leave_clean_mode_tensors_unallocated(ctx);
    expect(adapter->data != nullptr, "a verbatim load marks the adapter tensors as allocated elsewhere");
    expect(encoder->data == nullptr && unrelated->data == nullptr,
           "a verbatim load leaves every other tensor to the weight allocation");
    ggml_free(ctx);
}

std::string site_stem(const parakeet::CleanModeSite & site) {
    return std::string(parakeet::kCleanModeBlockPrefix) + std::to_string(kLayer) + "." + site.name;
}

void add_block_tensors(ggml_context * ctx, const char * omitted_site) {
    for (const parakeet::CleanModeSite & site : parakeet::kCleanModeSites) {
        named_tensor(ctx, site_stem(site) + parakeet::kCleanModeDownSuffix);
        if (omitted_site == nullptr || std::string(omitted_site) != site.name) {
            named_tensor(ctx, site_stem(site) + parakeet::kCleanModeUpSuffix);
        }
    }
}

bool block_matches_named_tensors(ggml_context * ctx, const parakeet::CleanModeBlock & block) {
    bool matches = true;
    for (const parakeet::CleanModeSite & site : parakeet::kCleanModeSites) {
        const parakeet::LowRankUpdate & update = block.*site.update;
        matches = matches &&
            update.down == ggml_get_tensor(ctx, (site_stem(site) + parakeet::kCleanModeDownSuffix).c_str()) &&
            update.up == ggml_get_tensor(ctx, (site_stem(site) + parakeet::kCleanModeUpSuffix).c_str()) &&
            update.down != nullptr && update.up != nullptr;
    }
    return matches;
}

bool block_load_names_missing_tensor(ggml_context * ctx, const std::string & missing) {
    try {
        parakeet::load_clean_mode_block(ctx, kLayer);
    } catch (const std::runtime_error & error) {
        return std::string(error.what()).find(missing) != std::string::npos;
    }
    return false;
}

void block_binds_every_adapted_site() {
    ggml_context * complete = ggml_init({kContextBytes, nullptr, true});
    add_block_tensors(complete, nullptr);
    expect(block_matches_named_tensors(complete, parakeet::load_clean_mode_block(complete, kLayer)),
           "a block binds the down and up tensors of all eleven sites");
    ggml_free(complete);

    const parakeet::CleanModeSite & omitted = parakeet::kCleanModeSites.back();
    ggml_context * incomplete = ggml_init({kContextBytes, nullptr, true});
    add_block_tensors(incomplete, omitted.name);
    expect(block_load_names_missing_tensor(incomplete, site_stem(omitted) + parakeet::kCleanModeUpSuffix),
           "a missing adapter tensor is reported by name");
    ggml_free(incomplete);
}

std::string write_gguf(bool with_adapter_key) {
    const std::filesystem::path path = std::filesystem::temp_directory_path() /
        (with_adapter_key ? "parakeet-clean-mode-key.gguf" : "parakeet-clean-mode-none.gguf");
    gguf_context * context = gguf_init_empty();
    gguf_set_val_str(context, kArchitectureKey, kParakeetArchitecture);
    if (with_adapter_key) gguf_set_val_u32(context, parakeet::kCleanModeRankKey, kRank);
    const bool written = gguf_write_to_file(context, path.string().c_str(), false);
    gguf_free(context);
    return written ? path.string() : std::string();
}

bool has_clean_mode(const std::string & path) {
    gguf_context * context = gguf_init_from_file(path.c_str(), {true, nullptr});
    const bool found = context != nullptr && parakeet::gguf_has_clean_mode(context);
    if (context) gguf_free(context);
    return found;
}

bool engine_refuses_clean_mode(const std::string & path, parakeet::CoremlOptions::Use coreml_use) {
    parakeet::EngineOptions options;
    options.model_gguf_path = path;
    options.clean_mode = true;
    options.coreml.use = coreml_use;
    try {
        parakeet::Engine engine(options);
    } catch (const std::runtime_error & error) {
        return std::string(error.what()).find("Clean Mode") != std::string::npos;
    }
    return false;
}

void gguf_without_adapter_is_rejected() {
    const std::string verbatim = write_gguf(false);
    const std::string adapted = write_gguf(true);
    expect(!verbatim.empty() && !adapted.empty(), "the synthetic GGUFs are written");
    expect(!has_clean_mode(verbatim) && has_clean_mode(adapted),
           "the adapter is detected by its rank key");
    parakeet::ParakeetCtcModel model;
    expect(parakeet::load_from_gguf(verbatim, model, kThreads, 0, false, "cpu", {}, false, true) ==
               parakeet::kGgufLoadNoCleanMode,
           "a Clean Mode load of a GGUF without the adapter returns kGgufLoadNoCleanMode");
    expect(engine_refuses_clean_mode(verbatim, parakeet::CoremlOptions::Use::automatic),
           "the engine refuses Clean Mode for a GGUF without the adapter");
    parakeet::CoremlOptions required_coreml;
    required_coreml.use = parakeet::CoremlOptions::Use::require;
    expect(parakeet::load_from_gguf(adapted, model, kThreads, 0, false, "cpu", required_coreml, false, true) ==
               parakeet::kGgufLoadCleanModeNeedsGgml,
           "a Clean Mode load that requires Core ML returns kGgufLoadCleanModeNeedsGgml");
    expect(engine_refuses_clean_mode(adapted, parakeet::CoremlOptions::Use::require),
           "the engine refuses Clean Mode together with a required Core ML sidecar");
    std::filesystem::remove(verbatim);
    std::filesystem::remove(adapted);
}

}  // namespace

int main() {
    low_rank_update_matches_folded_weight();
    verbatim_load_leaves_adapter_without_memory();
    block_binds_every_adapted_site();
    gguf_without_adapter_is_rejected();
    if (g_failures != 0) {
        std::printf("%d check(s) failed\n", g_failures);
        return 1;
    }
    std::printf("all Clean Mode checks passed\n");
    return 0;
}
