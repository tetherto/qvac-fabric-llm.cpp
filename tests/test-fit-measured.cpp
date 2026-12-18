// common_fit_params_measured must report what common_get_device_memory_data
// reports for the parameters the fit leaves in place, on every outcome, and a
// no-alloc context must report the memory an allocated one holds once it decodes.

#include "../common/common.h"
#include "../common/fit.h"
#include "llama-cpp.h"

#include <atomic>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

static int failures = 0;

// every probe builds a context, and every context build logs this line
static std::atomic<int> contexts_built{0};

static void count_contexts(ggml_log_level, const char * text, void *) {
    if (std::strstr(text, "constructing llama_context") != nullptr) {
        contexts_built++;
    }
}

static void expect(const char * label, bool ok) {
    if (!ok) {
        fprintf(stderr, "FAIL %s\n", label);
        failures++;
    }
}

// free memory moves between probes, so only the demand and the model figures are compared
static void expect_matches_probe(const char * label, const char * path,
        const llama_model_params & mparams, const llama_context_params & cparams,
        const common_fit_measurement & measurement) {
    std::vector<ggml_backend_dev_t> devs;
    uint32_t n_layer = 0;
    uint32_t n_layer_skip = 0;
    uint32_t n_ctx_train = 0;
    uint32_t n_expert = 0;
    const common_device_memory_data_vec probe = common_get_device_memory_data(
        {path}, &mparams, &cparams, devs, n_layer, n_layer_skip, n_ctx_train, n_expert, GGML_LOG_LEVEL_ERROR);

    bool same = measurement.measured && measurement.memory.size() == probe.size() && measurement.devs == devs &&
        measurement.n_layer == n_layer && measurement.n_layer_skip == n_layer_skip && measurement.n_ctx_train == n_ctx_train && measurement.n_expert == n_expert;
    for (size_t i = 0; same && i < probe.size(); i++) {
        same = measurement.memory[i].total == probe[i].total && measurement.memory[i].model == probe[i].model &&
            measurement.memory[i].context == probe[i].context && measurement.memory[i].compute == probe[i].compute &&
            measurement.memory[i].model_copied == probe[i].model_copied &&
            measurement.memory[i].model_wrapped == probe[i].model_wrapped;
    }
    expect(label, same);
}

static bool any_shares_host_memory(const std::vector<ggml_backend_dev_t> & devs) {
    for (ggml_backend_dev_t dev : devs) {
        ggml_backend_dev_props props;
        ggml_backend_dev_get_props(dev, &props);
        if (props.memory_unified || ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_IGPU) {
            return true;
        }
    }
    return false;
}

// the memory breakdown of a context that enables two layer inputs after it is created, as a caller of
// llama_set_embeddings_layer_inp does, with their device copy when `dev` is set; an allocated context decodes
// one full batch first, the first decode being where it reserves for the layer inputs
static std::vector<common_memory_breakdown_row> layer_inp_breakdown(const char * path, bool no_alloc, bool dev) {
    // both without mmap, as common_fit_measure loads a model it measures: a mapped model buffer is laid out
    // over the file instead
    auto mparams = llama_model_default_params();
    mparams.no_alloc  = no_alloc;
    mparams.load_mode = LLAMA_LOAD_MODE_NONE;
    auto cparams = llama_context_default_params();
    cparams.n_ctx    = 256;
    cparams.n_batch  = 64;
    cparams.n_ubatch = 64;
    llama_model_ptr model(llama_model_load_from_file(path, mparams));
    if (!model) {
        return {};
    }
    llama_context_ptr ctx(llama_init_from_model(model.get(), cparams));
    if (!ctx) {
        return {};
    }
    // layer 0's input is the token embedding, which every architecture records; the last layer's is a second,
    // distinct output. Enabling one at a time resizes the device copy between them
    const uint32_t n_layer = llama_model_n_layer(model.get());
    llama_set_embeddings_layer_inp_dev(ctx.get(), dev);
    llama_set_embeddings_layer_inp(ctx.get(), 0, true);
    if (n_layer > 1) {
        llama_set_embeddings_layer_inp(ctx.get(), n_layer - 1, true);
    }
    if (!no_alloc) {
        const int32_t n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model.get()));
        std::vector<llama_token> tokens(cparams.n_batch);
        for (size_t i = 0; i < tokens.size(); i++) {
            tokens[i] = (llama_token) (i % n_vocab);
        }
        common_batch batch = common_batch_get_one(ctx.get(), tokens.data(), (int32_t) tokens.size());
        if (llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get()) != 0) {
            return {};
        }
    }
    return common_memory_breakdown_rows(ctx.get());
}

// ggml-vulkan's pinned host buffer allocation adds 32 bytes to the size asked for, which a no-alloc
// measurement cannot see
static const size_t VULKAN_PINNED_HOST_PADDING = 32;

// a value of the Host row may hold the pinned padding more than measured, every other value must match exactly
static bool same_bytes(common_memory_breakdown_row::kind_t kind, size_t measured, size_t held) {
    const size_t slack = kind == common_memory_breakdown_row::HOST ? VULKAN_PINNED_HOST_PADDING : 0;
    return held >= measured && held - measured <= slack;
}

static bool same_breakdown(const std::vector<common_memory_breakdown_row> & a,
        const std::vector<common_memory_breakdown_row> & b) {
    bool same = !a.empty() && a.size() == b.size();
    for (size_t i = 0; same && i < a.size(); i++) {
        const auto kind = a[i].kind;
        same = kind == b[i].kind && a[i].name == b[i].name && same_bytes(kind, a[i].model, b[i].model) &&
            same_bytes(kind, a[i].context, b[i].context) && same_bytes(kind, a[i].compute, b[i].compute);
        if (!same) {
            fprintf(stderr, "  %s: model %zu/%zu context %zu/%zu compute %zu/%zu (measured/decoded)\n",
                a[i].name.c_str(), a[i].model, b[i].model, a[i].context, b[i].context, a[i].compute, b[i].compute);
        }
    }
    return same;
}

static common_params_fit_status fit(const char * path, llama_model_params & mparams, llama_context_params & cparams,
        size_t margin, common_fit_measurement & measurement) {
    static std::vector<float> split(llama_max_devices(), 0.0f);
    static std::vector<llama_model_tensor_buft_override> overrides(llama_max_tensor_buft_overrides());
    std::vector<size_t> margins(llama_max_devices(), margin);
    overrides[0] = { nullptr, nullptr };
    mparams.tensor_split          = split.data();
    mparams.tensor_buft_overrides = overrides.data();
    return common_fit_params_measured({path}, &mparams, &cparams, split.data(), overrides.data(), margins.data(),
        0, nullptr, false, GGML_LOG_LEVEL_ERROR, &measurement);
}

int main(int argc, char ** argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: %s <model.gguf>\n", argv[0]);
        return 1;
    }
    const char * path = argv[1];
    llama_backend_init();

    {
        auto mparams = llama_model_default_params();
        auto cparams = llama_context_default_params();
        common_fit_measurement measurement;
        contexts_built = 0;
        llama_log_set(count_contexts, nullptr);
        const auto status = fit(path, mparams, cparams, 0, measurement);
        llama_log_set(nullptr, nullptr);
        expect("a fit with room succeeds", status == COMMON_PARAMS_FIT_STATUS_SUCCESS);
        expect("a fit with room builds the model once", contexts_built == 1);
        expect_matches_probe("a fit with room measures its parameters", path, mparams, cparams, measurement);
    }

    {
        // building the context rescales the training context, which the automatic context then follows
        auto mparams = llama_model_default_params();
        auto cparams = llama_context_default_params();
        cparams.rope_scaling_type = LLAMA_ROPE_SCALING_TYPE_YARN;
        cparams.rope_freq_scale   = 0.25f;
        cparams.n_ctx             = 0;
        common_fit_measurement measurement;
        const auto status = fit(path, mparams, cparams, 0, measurement);
        expect("a rescaled fit with room succeeds", status == COMMON_PARAMS_FIT_STATUS_SUCCESS);
        expect("a rescaled fit uses the rescaled context", cparams.n_ctx == measurement.n_ctx_train);
        expect_matches_probe("a rescaled fit measures its parameters", path, mparams, cparams, measurement);
    }

    {
        auto mparams = llama_model_default_params();
        auto cparams = llama_context_default_params();
        cparams.n_ctx = 512;
        common_fit_measurement measurement;
        const auto status = fit(path, mparams, cparams, SIZE_MAX / 4, measurement);
        if (measurement.devs.empty()) {
            expect("a fit without room fails without a device", status == COMMON_PARAMS_FIT_STATUS_FAILURE);
        } else if (any_shares_host_memory(measurement.devs)) {
            expect("a fit without room fails when the host shares device memory", status == COMMON_PARAMS_FIT_STATUS_FAILURE);
        } else {
            expect("a fit without room reduces the placement", status == COMMON_PARAMS_FIT_STATUS_SUCCESS &&
                mparams.n_gpu_layers != llama_model_default_params().n_gpu_layers);
        }
        expect_matches_probe("a reduced fit measures its parameters", path, mparams, cparams, measurement);
    }

    {
        auto mparams = llama_model_default_params();
        auto cparams = llama_context_default_params();
        mparams.n_gpu_layers = 99;
        cparams.n_ctx = 512;
        common_fit_measurement measurement;
        const auto status = fit(path, mparams, cparams, SIZE_MAX / 4, measurement);
        expect("a pinned placement without room fails", status == COMMON_PARAMS_FIT_STATUS_FAILURE);
        expect_matches_probe("a failed fit measures the restored parameters", path, mparams, cparams, measurement);
    }

    {
        auto mparams = llama_model_default_params();
        auto cparams = llama_context_default_params();
        common_fit_measurement measurement;
        measurement.measured = true;
        const auto status = fit("/nonexistent-fit-test/model.gguf", mparams, cparams, 0, measurement);
        expect("an unreadable model is an error", status == COMMON_PARAMS_FIT_STATUS_ERROR);
        expect("an error measures nothing", !measurement.measured && measurement.memory.empty());
    }

    // what a measurement reports for a context must be what the context holds once it runs: the compute buffers
    // of backends sharing a buffer type are counted once, and layer inputs enabled after creation are reserved for
    expect("a no-alloc context with layer inputs measures what decoding holds",
        same_breakdown(layer_inp_breakdown(path, true, false), layer_inp_breakdown(path, false, false)));
    expect("a no-alloc context with device layer inputs measures what decoding holds",
        same_breakdown(layer_inp_breakdown(path, true, true), layer_inp_breakdown(path, false, true)));

    llama_backend_free();
    return failures == 0 ? 0 : 1;
}
