#include "llama-coreml-ffn.h"
#include "ggml.h"
#include "ggml-backend.h"
#include "gguf.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <filesystem>
#include <random>
#include <string>
#include <vector>

static void check(bool ok, const char * message) {
    if (!ok) { throw std::runtime_error(message); }
}

static void fill_tensor(ggml_tensor * tensor, void *) {
    std::vector<float> data(ggml_nelements(tensor), strstr(tensor->name, "norm") ? 1.0f : 0.01f);
    ggml_backend_tensor_set(tensor, data.data(), 0, data.size() * sizeof(float));
}

static void check_context_lifecycle() {
    auto * meta = gguf_init_empty();
    gguf_set_val_str(meta, "general.architecture", "qwen35");
    gguf_set_val_str(meta, "tokenizer.ggml.model", "none");
    for (auto field : {std::make_pair("context_length", 128u), {"embedding_length", 32u}, {"block_count", 2u},
            {"feed_forward_length", 64u}, {"vocab_size", 32u}, {"attention.head_count", 4u}, {"attention.head_count_kv", 2u},
            {"attention.key_length", 8u}, {"attention.value_length", 8u}, {"ssm.conv_kernel", 4u}, {"ssm.inner_size", 64u},
            {"ssm.state_size", 16u}, {"ssm.time_step_rank", 4u}, {"ssm.group_count", 2u}, {"full_attention_interval", 2u}}) {
        gguf_set_val_u32(meta, ("qwen35." + std::string(field.first)).c_str(), field.second);
    }
    gguf_set_val_f32(meta, "qwen35.attention.layer_norm_rms_epsilon", 1e-6f);
    const int32_t sections[] = {2, 1, 1, 0};
    gguf_set_arr_data(meta, "qwen35.rope.dimension_sections", GGUF_TYPE_INT32, sections, 4);
    ggml_context * tensors = ggml_init({ggml_tensor_overhead() * 64, nullptr, true});
    auto add = [&](const std::string & name, int64_t n0, int64_t n1 = 1) {
        auto * tensor = ggml_new_tensor_2d(tensors, GGML_TYPE_F32, n0, n1);
        ggml_set_name(tensor, name.c_str());
        gguf_add_tensor(meta, tensor);
    };
    add("token_embd.weight", 32, 32);
    add("output_norm.weight", 32);
    add("output.weight", 32, 32);
    for (int i = 0; i < 2; ++i) {
        const auto p = "blk." + std::to_string(i) + ".";
        add(p + "attn_norm.weight", 32);
        add(p + "post_attention_norm.weight", 32);
        add(p + "ffn_gate.weight", 32, 64);
        add(p + "ffn_up.weight", 32, 64);
        add(p + "ffn_down.weight", 64, 32);
        if (i == 0) {
            add(p + "attn_qkv.weight", 32, 128);
            add(p + "attn_gate.weight", 32, 64);
            add(p + "ssm_conv1d.weight", 4, 128);
            add(p + "ssm_dt.bias", 4);
            add(p + "ssm_a", 4);
            add(p + "ssm_beta.weight", 32, 4);
            add(p + "ssm_alpha.weight", 32, 4);
            add(p + "ssm_norm.weight", 16);
            add(p + "ssm_out.weight", 64, 32);
        } else {
            add(p + "attn_q.weight", 32, 64);
            add(p + "attn_k.weight", 32, 16);
            add(p + "attn_v.weight", 32, 16);
            add(p + "attn_output.weight", 32, 32);
            add(p + "attn_q_norm.weight", 8);
            add(p + "attn_k_norm.weight", 8);
        }
    }
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    auto * model = llama_model_init_from_user(meta, fill_tensor, nullptr, mp);
    gguf_free(meta);
    ggml_free(tensors);
    check(model, "synthetic model load");
    auto cp = llama_context_default_params();
    cp.n_ctx = 128;
    cp.n_batch = cp.n_ubatch = 32;
    cp.op_offload = false;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    auto * ctx = llama_init_from_model(model, cp);
    check(ctx, "synthetic context creation");
    auto params = llama_coreml_ffn_default_params();
    params.cache_dir = ".";
    char error[256];
    for (int iteration = 0; iteration < 3; ++iteration) {
        check(llama_set_coreml_ffn(ctx, nullptr, error, sizeof(error)), "disable must invalidate old graphs safely");
        check(!llama_set_coreml_ffn(ctx, &params, error, sizeof(error)) && error[0], "ineligible configuration rejected");
        llama_memory_clear(llama_get_memory(ctx), true);
        llama_token tokens[] = {1, 2, 3, 4};
        check(llama_decode(ctx, llama_batch_get_one(tokens, 4)) == 0, "failed configuration must preserve ordinary inference");
        check(llama_get_logits_ith(ctx, -1), "ordinary logits after reconfiguration");
    }
    // with Metal offload the context reaches the compute buffer check, which private buffers fail
    cp.op_offload = true;
    auto * offload = llama_init_from_model(model, cp);
    check(offload, "offload context creation");
    // the device hands out its private type without unified memory or with GGML_METAL_SHARED_BUFFERS_DISABLE (unless _ENABLE)
    ggml_backend_dev_t metal = ggml_backend_dev_by_name("MTL0");
    const bool private_buffers = metal && std::string(ggml_backend_buft_name(ggml_backend_dev_buffer_type(metal))) == "MTL0_Private";
    error[0] = '\0';
    check(!llama_set_coreml_ffn(offload, &params, error, sizeof(error)) && error[0], "synthetic model rejected with offload");
    check((strstr(error, "shared Metal compute buffers") != nullptr) == (private_buffers && llama_supports_coreml_ffn()),
        "private Metal compute buffers rejected, shared ones passed on");
    llama_free(offload);
    llama_free(ctx);
    llama_model_free(model);
}

// sidecar memory estimate from a metadata-only GGUF of the given shape
static size_t estimate(const char * arch, uint32_t hidden, uint32_t channels, uint32_t n_layer, int32_t metal, int32_t packages,
        int32_t min_tokens) {
    auto * meta = gguf_init_empty();
    gguf_set_val_str(meta, "general.architecture", arch);
    gguf_set_val_u32(meta, (std::string(arch) + ".embedding_length").c_str(), hidden);
    gguf_set_val_u32(meta, (std::string(arch) + ".feed_forward_length").c_str(), channels);
    gguf_set_val_u32(meta, (std::string(arch) + ".block_count").c_str(), n_layer);
    // the shared- and private-buffer runs of this test can run at once
    const std::string path = (std::filesystem::temp_directory_path() /
        ("coreml-ffn-estimate-" + std::to_string(std::random_device{}()) + ".gguf")).string();
    const bool written = gguf_write_to_file(meta, path.c_str(), true);
    gguf_free(meta);
    check(written, "write the estimate GGUF");
    const llama_coreml_ffn_params params = {nullptr, metal, packages, min_tokens};
    const size_t bytes = llama_coreml_ffn_memory_estimate(path.c_str(), &params);
    std::remove(path.c_str());
    return bytes;
}

static void check_memory_estimate() {
    const size_t overhead = size_t(192) << 20;
    const bool on = llama_supports_coreml_ffn();
    // int8 gate, up and down weights of the Core ML channels, once per loaded program
    const size_t q2b = size_t(24) * 4096 * 2048 * 3;
    check(estimate("qwen35", 2048, 6144, 24, 2048, 1, 32) == (on ? 2 * q2b + overhead : 0), "2B with both programs");
    check(estimate("qwen35", 2048, 6144, 24, 2048, 1, 256) == (on ? q2b + overhead : 0), "2B with the 512-row program only");
    check(estimate("qwen35", 2560, 9216, 32, 2560, 1, 256) == (on ? size_t(32) * 6656 * 2560 * 3 + overhead : 0),
        "4B with the 64-row program only");
    check(estimate("qwen35", 5120, 17408, 64, 8192, 2, 256) == (on ? size_t(64) * 9216 * 5120 * 3 + overhead : 0),
        "Qwen3.8-27B with two packages");
    check(estimate("llama", 2048, 6144, 24, 2048, 1, 32) == 0 && estimate("qwen35", 2048, 8192, 24, 2048, 1, 32) == 0 &&
        estimate("qwen35", 2048, 6144, 24, 6144, 1, 32) == 0, "unsupported models and splits reserve nothing");
    const llama_coreml_ffn_params params = {nullptr, 2048, 1, 32};
    check(llama_coreml_ffn_memory_estimate("missing.gguf", &params) == 0 && llama_coreml_ffn_memory_estimate(nullptr, &params) == 0,
        "missing files reserve nothing");
}

int main() {
    try {
        check_memory_estimate();
        const auto params = llama_coreml_ffn_default_params();
        check(!params.cache_dir && params.min_tokens == 256 && ((params.metal_channels == 8192 && params.n_packages == 2) ||
            (params.metal_channels == 11264 && params.n_packages == 1)), "default parameters");
        char error[64] = {};
        check(!llama_set_coreml_ffn(nullptr, &params, error, sizeof(error)) && error[0], "null context error");
        check(!llama_set_coreml_ffn(nullptr, &params, nullptr, 0), "null error buffer");
        char tiny[1] = {'x'};
        check(!llama_set_coreml_ffn(nullptr, nullptr, tiny, sizeof(tiny)) && tiny[0] == '\0', "bounded error buffer");
        llama_backend_init();
        // the private-buffers variant needs the Metal device
        if (getenv("GGML_METAL_SHARED_BUFFERS_DISABLE") && !ggml_backend_dev_by_name("MTL0")) {
            llama_backend_free();
            fprintf(stderr, "Metal unavailable\n");
            return 77;
        }
        check_context_lifecycle();
        llama_backend_free();
        printf("Core ML FFN public API contracts passed (available=%d)\n", llama_supports_coreml_ffn());
        return 0;
    } catch (const std::exception & e) { fprintf(stderr, "%s\n", e.what()); return 1; }
}
