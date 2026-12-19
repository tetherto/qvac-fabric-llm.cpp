#include "common.h"
#include "fit.h"
#include "speculative.h"
#include "../src/llama-context.h"
#include "../ggml/src/ggml-backend-impl.h"
#include <set>
#include "log.h"
#include "ggml-backend.h"
#include "ggml.h"
#include "gguf.h"
#include "ggml-cpp.h"
#include "llama.h"
#include "llama-cpp.h"
#include "uint8-buff-stream.h"
#include "../src/llama-ext.h"
#include "../src/llama-arch.h"
#include "../src/llama-model-saver.h"
#include "../src/llama-model.h"
#include "../src/llama-memory-hybrid-idx.h"
#ifdef LLAMA_TEST_VK_QWEN4_ORDER
int test_vk_qwen4_order(ggml_cgraph * graph, int kv, const char * module);
int test_vk_qwen4_indexer_shape(ggml_cgraph * graph, int n, bool expect_fast, int n_out, int layers, int rows_max, const char * module);
int test_vk_qwen4_hc_gemm(ggml_cgraph * graph, int n_tokens, const char * module);
int test_vk_order_identity(ggml_cgraph * graph, const char * fixture, int width, bool require_deps, const char * module);
int test_vk_alloc_dep_nodes(ggml_cgraph * graph, const char * label, const char * module, std::vector<ggml_op> & order);
#endif

#include <algorithm>
#include <bitset>
#include <cinttypes>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <fstream>
#include <initializer_list>
#include <memory>
#include <random>
#include <regex>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

static bool arch_matches(const std::string & filter, llm_arch arch) {
    if (filter.empty()) {
        return true;
    }
    return std::regex_search(llama_arch_name(arch), std::regex(filter));
}

// normalized mean squared error = mse(a, b) / mse(a, 0)
static double nmse(const std::vector<float> & a, const std::vector<float> & b) {
    GGML_ASSERT(a.size() == b.size());
    double mse_a_b = 0.0;
    double mse_a_0 = 0.0;

    for (size_t i = 0; i < a.size(); i++) {
        float a_i = a[i];
        float b_i = b[i];

        mse_a_b += (a_i - b_i) * (a_i - b_i);
        mse_a_0 += a_i * a_i;
    }

    return mse_a_b / mse_a_0;
}

static std::vector<float> get_tensor_f32(const ggml_tensor * tensor) {
    std::vector<float> data(ggml_nelements(tensor));
    if (tensor->type == GGML_TYPE_F32) {
        ggml_backend_tensor_get(tensor, data.data(), 0, ggml_nbytes(tensor));
    } else {
        GGML_ASSERT(tensor->type == GGML_TYPE_F16);
        std::vector<ggml_fp16_t> data_f16(data.size());
        ggml_backend_tensor_get(tensor, data_f16.data(), 0, ggml_nbytes(tensor));
        ggml_fp16_to_fp32_row(data_f16.data(), data.data(), data.size());
    }
    return data;
}

struct tensor_data_params {
    size_t seed;
    float  stdev;
};

// fills the values of one tensor, the name carries whatever the property needs
typedef void (*tensor_filler)(std::vector<float> & dst, const char * name, const tensor_data_params & params);

// a pool of normal draws, generated once and reused for every model
static std::vector<float> g_normal_pool;
static const size_t NORMAL_POOL_SIZE = 16 * 1024 * 1024;

// fill the pool once; each tensor copies a slice of it
static void init_normal_pool(const size_t seed, const float stdev) {
    g_normal_pool.resize(NORMAL_POOL_SIZE);
    std::mt19937 gen(seed);
    std::normal_distribution<float> dist(0.0f, stdev);
    for (float & v : g_normal_pool) {
        v = dist(gen);
    }
}

// a normal draw keyed on a name, so that tensors which share a draw ask for the same key
static void fill_normal(std::vector<float> & dst, const char * key, const tensor_data_params &) {
    const size_t n = dst.size();
    const size_t pool_size = g_normal_pool.size();
    const size_t start = std::hash<std::string>{}(key) % pool_size;

    // copy a cyclic slice of the pool, so a tensor larger than the pool still fills
    size_t i = 0;
    size_t pos = start;
    while (i < n) {
        const size_t chunk = std::min(pool_size - pos, n - i);
        std::memcpy(dst.data() + i, g_normal_pool.data() + pos, chunk * sizeof(float));
        i += chunk;
        pos = 0;
    }
}

// Mamba A must be negative (state decay)
static void fill_ssm_a(std::vector<float> & dst, const char * name, const tensor_data_params & params) {
    fill_normal(dst, name, params);
    for (float & v : dst) {
        v = -fabsf(v);
    }
}

// RoPE factors divide the frequencies, a value close to 0 gives angles too large for F32 sin/cos to stay accurate
static void fill_rope_factors(std::vector<float> & dst, const char * name, const tensor_data_params & params) {
    fill_normal(dst, name, params);
    for (float & v : dst) {
        v = 1.0f + fabsf(v);
    }
}

// FFN act scales divide the activation, a value close to 0 overflows the F16 staging of the Metal mul-mat kernel
static void fill_ffn_act(std::vector<float> & dst, const char * name, const tensor_data_params & params) {
    fill_normal(dst, name, params);
    for (float & v : dst) {
        v = copysignf(1.0f + fabsf(v), v);
    }
}

// a norm preserving residual gate holds alpha^2 + beta^2 == 1, and the conversion resolves both from one raw weight
// the alpha and the beta of a block share that weight, so the key drops the suffix and keeps the block
static void fill_resid_gate(std::vector<float> & dst, const char * name, const tensor_data_params & params) {
    const char * suffix = strstr(name, "_resid_");
    const bool is_beta = strstr(suffix, "_resid_beta") != nullptr;
    fill_normal(dst, std::string(name, suffix - name).c_str(), params);
    for (float & v : dst) {
        const float beta = 1.0f / (1.0f + expf(-v));
        v = is_beta ? beta : sqrtf(1.0f - beta*beta);
    }
}

// a random router bias can tie within the noise between the backends, a ramp keeps the top-k selection the same
static void fill_exp_probs_b(std::vector<float> & dst, const char *, const tensor_data_params &) {
    for (size_t i = 0; i < dst.size(); i++) {
        dst[i] = 2.0f*i;
    }
}

// a tensor whose values hold a property of their own, matched on a substring of its name, first match wins
static const struct { const char * match; tensor_filler fill; } TENSOR_FILLERS[] = {
    { "ssm_a",        fill_ssm_a        },
    { "_resid_",      fill_resid_gate   },
    { "exp_probs_b",  fill_exp_probs_b  },
    { "ffn.act",      fill_ffn_act      },
    { "rope_freqs",   fill_rope_factors },
    { "rope_factors", fill_rope_factors },
};

static void set_tensor_data(struct ggml_tensor * tensor, void * userdata) {
    const tensor_data_params & params = *(const tensor_data_params *) userdata;

    tensor_filler fill = fill_normal;
    for (const auto & filler : TENSOR_FILLERS) {
        if (strstr(tensor->name, filler.match) != nullptr) {
            fill = filler.fill;
            break;
        }
    }

    std::vector<float> tmp(ggml_nelements(tensor));
    fill(tmp, tensor->name, params);

    if (tensor->type == GGML_TYPE_F32) {
        ggml_backend_tensor_set(tensor, tmp.data(), 0, ggml_nbytes(tensor));
    } else if (tensor->type == GGML_TYPE_F16) {
        std::vector<ggml_fp16_t> tmp16(tmp.size());
        for (size_t i = 0; i < tmp.size(); i++) {
            tmp16[i] = ggml_fp32_to_fp16(tmp[i]);
        }
        ggml_backend_tensor_set(tensor, tmp16.data(), 0, ggml_nbytes(tensor));
    } else {
        GGML_ABORT("fatal error");
    }
}

static void usage(char ** argv) {
    LOG("Usage: %s [options]\n\n", argv[0]);
    LOG("Options:\n");
    LOG("  -a, --arch <arch|regex>  Run only matching LLM architectures (default: all supported)\n");
    LOG("  -s, --seed <seed>        Set the random seed for tensor initialization and token generation\n");
    LOG("  -d, --stdev <stdev>      Set the standard deviation of the tensor initialization distribution (default: 0.1f)\n");
    LOG("  -o, --out <dir>          Save generated test models to <dir> instead of running backend tests\n");
    LOG("  -v <N>                   Set log verbosity level\n");
    LOG("  -b, --backend <backend>  Run only on the given backend device\n");
    LOG("  --qwen4-capture          Check Qwen4 layer features with fixed weights (CPU only)\n");
#ifdef LLAMA_TEST_VK_QWEN4_ORDER
    LOG("  --vk-qwen4-order <module>  Check Vulkan ordering on one-token Qwen4 decode graphs (no GPU)\n");
    LOG("  --vk-qwen4-order-identity <module>  Compare Vulkan order and allocator calls to the reference on decode/prefill; GGML_VK_ORDER_BENCH=1 times both\n");
    LOG("  --vk-qwen4-indexer <module>  Check Vulkan indexer and selection-mask eligibility at depth (no GPU)\n");
    LOG("  --vk-qwen4-hc-gemm <module>  Check HC GEMMs and count allocated NORM_F16 plans by producer (no GPU)\n");
    LOG("  --vk-qwen4-output-deps <module>  Check that prompt graphs with and without outputs order and keep alike (no GPU)\n");
    LOG("  --vk-qwen4-width-order <module>  Check that short and full prompt ubatches get the same Vulkan op order (no GPU)\n");
#endif
    LOG("  --kv-shift               Check K-shift against a decode at the shifted positions (CPU only)\n");
    LOG("  -h, --help               Show this help message\n");
    LOG("  --mtp-shared[-cpu]       Run only the shared native-MTP buffer test (must be the sole argument)\n");
    LOG("  --hadamard-contracts     Run only the Hadamard GGUF contract test (must be the sole argument)\n");
    LOG("  --glm5-kpool-sequences   Run only the GLM5 k-pool sequence edit and shared-token test\n");
    LOG("  --glm5-invalid-metadata  Run only the GLM5 invalid-metadata rejection test\n");
    LOG("  --qsa-unified-multiseq   Run only the QSA unified multi-sequence fallback test\n");
    LOG("  --qsa-one-seq-rows       Run only the QSA one-sequence row-list test\n");
    LOG("  --qsa-dense-eval-cb      Run only the test that an eval callback keeps the QSA indexer on dense steps\n");
#ifdef LLAMA_TEST_INTERNALS
    LOG("  --idx-row-pad            Check indexer row pitch and session compatibility (CPU only)\n");
#endif
    LOG("  --rs-seq-cap             Run only the n_rs_seq ubatch cap test (CPU only)\n");
    LOG("  --qwen4-packed           Compare Qwen4 packed and equal splits after speculative rollback\n");
    LOG("  --qsa-output-rows        Run only the QSA last-layer output rows test (CPU only)\n");
    LOG("  --layer-inp-pos-min      Run only the layer-input pos_min copy test\n");
    LOG("  --layer-inp-mix          Run only the qwen4exp layer-input stream-mix test\n");
    LOG("  --tree-verify-support    Run only the test of which contexts take tree batches\n");
    LOG("  --qsa-lists-plan         Run only the test of the compute buffer plans of the QSA row lists\n");
    LOG("  --shexp-gate-up-repack   Run only the qwen4exp shared expert gate/up test on CPU-repacked weights and -sm tensor\n");
    LOG("  --cohere-cross-attention-reuse  Compare decoder logits with and without graph reuse\n");
    LOG("  --moe-no-output-ubatches Run only the MoE no-output ubatch realloc test (must be the sole argument)\n");
    LOG("  --hexagon-moe-overlap <device> <model>  Compare cold and warm single-token decode on a tiled Qwen4 MoE GGUF\n");
    LOG("  --conv-slot-order        Run only the one-slot-order-per-graph rollback test (must be the sole argument)\n\n");
    LOG("  --qwen4-rs-inplace [file]  Check qwen4exp recurrent gathers; optionally dump logits and state for A/B\n");
    LOG("Examples:\n");
    LOG("  %s\n", argv[0]);
    LOG("  %s -a qwen35moe\n", argv[0]);
    LOG("  %s -a deepseek4 -o tests/test-models/\n", argv[0]);
    LOG("  %s -a cohere2moe -v 5\n", argv[0]);
}

static std::vector<llama_token> get_tokens(const uint32_t n_tokens, const uint32_t n_vocab, const size_t seed){
    std::mt19937 gen(seed);
    std::uniform_int_distribution<> dis(0, n_vocab - 1);
    std::vector<llama_token> ret;
    ret.reserve(n_tokens);
    for (uint32_t i = 0; i < n_tokens; i++) {
        ret.push_back(dis(gen));
    }
    return ret;
}

// MoE archs that are also tested with the experts in host memory
static bool host_experts_test(const llm_arch arch) {
    switch (arch) {
        case LLM_ARCH_DEEPSEEK2:
            return true;
        default:
            return false;
    }
}

// writes arch-resolved GGUF keys into the fixture context, the test-side equivalent of llama_model_saver
struct kv_writer {
    struct gguf_context * gguf_ctx;
    const llm_arch        arch;

    kv_writer(enum llm_arch arch, struct gguf_context * gguf_ctx) : gguf_ctx(gguf_ctx), arch(arch) {}

    void add_kv(enum llm_kv key, uint32_t     value) { gguf_set_val_u32 (gguf_ctx, llama_arch_kv_name(arch, key).c_str(), value); }
    void add_kv(enum llm_kv key, int32_t      value) { gguf_set_val_i32 (gguf_ctx, llama_arch_kv_name(arch, key).c_str(), value); }
    void add_kv(enum llm_kv key, uint64_t     value) { gguf_set_val_u64 (gguf_ctx, llama_arch_kv_name(arch, key).c_str(), value); }
    void add_kv(enum llm_kv key, float        value) { gguf_set_val_f32 (gguf_ctx, llama_arch_kv_name(arch, key).c_str(), value); }
    void add_kv(enum llm_kv key, bool         value) { gguf_set_val_bool(gguf_ctx, llama_arch_kv_name(arch, key).c_str(), value); }
    void add_kv(enum llm_kv key, const char * value) { gguf_set_val_str (gguf_ctx, llama_arch_kv_name(arch, key).c_str(), value); }

    template <typename T>
    void add_kv(enum llm_kv key, const std::vector<T> & value) {
        if (value.empty()) {
            return;
        }
        if (std::is_same<T, uint32_t>::value) {
            gguf_set_arr_data(gguf_ctx, llama_arch_kv_name(arch, key).c_str(), GGUF_TYPE_UINT32, value.data(), value.size());
        } else if (std::is_same<T, int32_t>::value) {
            gguf_set_arr_data(gguf_ctx, llama_arch_kv_name(arch, key).c_str(), GGUF_TYPE_INT32, value.data(), value.size());
        } else if (std::is_same<T, uint64_t>::value) {
            gguf_set_arr_data(gguf_ctx, llama_arch_kv_name(arch, key).c_str(), GGUF_TYPE_UINT64, value.data(), value.size());
        } else if (std::is_same<T, float>::value) {
            gguf_set_arr_data(gguf_ctx, llama_arch_kv_name(arch, key).c_str(), GGUF_TYPE_FLOAT32, value.data(), value.size());
        } else {
            GGML_ABORT("fatal error");
        }
    }

    void add_kv(enum llm_kv key, const std::vector<std::string> & value) {
        std::vector<const char *> tmp(value.size());
        for (size_t i = 0; i < value.size(); ++i) {
            tmp[i] = value[i].c_str();
        }
        gguf_set_arr_str(gguf_ctx, llama_arch_kv_name(arch, key).c_str(), tmp.data(), tmp.size());
    }
};

static gguf_context_ptr get_gguf_ctx(const llm_arch arch, const bool moe, const uint32_t n_layer_min = 0) {
    gguf_context_ptr ret(gguf_init_empty());
    kv_writer ms(arch, ret.get());
    const uint32_t n_ctx = 256;

    uint32_t n_vocab = 128;
    uint32_t n_embd  = 256;
    uint32_t n_head  = 2;
    uint32_t n_ff    = 384;
    uint32_t n_layer = 2;
    if (arch == LLM_ARCH_LLAMA4) {
        n_layer = 4; // hparams.n_no_rope_layer_step is hard-coded to 4
    } else if (arch == LLM_ARCH_MAION_CODER) {
        n_head = 4;
        n_layer = 4; // dense and MoE layers, each with local and full attention
    } else if (arch == LLM_ARCH_GEMMA4) {
        // TODO: expand coverage to both GQA and MQA (see https://github.com/ggml-org/llama.cpp/pull/31401#pullrequestreview-5710165130)
        n_head = 4;
        n_layer = 10; // last 5 layers reuse KV, both SWA and full attention
    } else if (arch == LLM_ARCH_GEMMA3N) {
        n_embd = 64;
        n_head = 1;
        n_ff   = 96;
        n_layer = 22; // hparams.n_layer_kv_from_start = 20 is hardcoded
    } else if (arch == LLM_ARCH_LFM3) {
        n_layer = 3;
    } else if (arch == LLM_ARCH_DEEPSEEK4) {
        // head size 64 so that GPU flash attention kernels support the model
        n_embd  = 512;
        n_head  = 8;
        n_ff    = 1024;
        n_layer = 4;
    } else if (arch == LLM_ARCH_DEEPSEEK41) {
        // window-only, Engram, ratio-2 and ratio-1 sources, top-k reuse and a candidate-masked index layer
        n_embd  = 512;
        n_head  = 8;
        n_ff    = 1024;
        n_layer = 6;
    } else if (arch == LLM_ARCH_STEP35 || arch == LLM_ARCH_LAGUNA) {
        n_embd = 160; // exercise per-head tensor split granularity with head size 80
    } else if (arch == LLM_ARCH_QWEN3 || arch == LLM_ARCH_MUSE_GLIMMER || arch == LLM_ARCH_AFMOE || arch == LLM_ARCH_RICURSIVE) {
        n_head = 4;
    } else if (arch == LLM_ARCH_LIMITE) {
        n_head  = 4;
        n_layer = 4; // dense connections on the last two layers
    } else if (arch == LLM_ARCH_GLM5_NEXT) {
        n_embd = 128;
        n_head = 8;
        n_ff   = 192;
    } else if (arch == LLM_ARCH_DEEPSEEK2
            || arch == LLM_ARCH_DEEPSEEK32
            || arch == LLM_ARCH_GLM_DSA
            || arch == LLM_ARCH_DOTS3NOTE
            || arch == LLM_ARCH_KIMI_LINEAR
            || arch == LLM_ARCH_BAILINGMOE3
            || arch == LLM_ARCH_KIMI_K3
            || arch == LLM_ARCH_KIMI_K31
            || arch == LLM_ARCH_MISTRAL4
            || arch == LLM_ARCH_MISTRAL_LARGE4
            || arch == LLM_ARCH_HY_V4
            || arch == LLM_ARCH_XING4_0) {
        n_embd = 128;
        n_head = 1;
        n_ff   = 192;
        if (arch == LLM_ARCH_MISTRAL_LARGE4) {
            n_layer = 4; // cover NoPE, shared indexer and KV sharing layers
        }
    } else if (arch == LLM_ARCH_GLM5_NEXT) {
        // several heads so that -sm tensor can split them and the MLA flash attention has GQA > 1
        n_embd = 128;
        n_head = 16;
        n_ff   = 192;
    } else if (arch == LLM_ARCH_NEMOTRON_H || arch == LLM_ARCH_NEMOTRON_H_MOE) {
        n_layer = 3;
    } else if (arch == LLM_ARCH_METIS16) {
        n_layer = 4; // 2 passes over 2 physical layers, one attention and one Mamba-2
    } else if (arch == LLM_ARCH_CHAMELEON) {
        n_vocab = 10240;
    } else if (arch == LLM_ARCH_QWEN3TTS) {
        //n_vocab = 4096; // must be >= the hard-coded codec head size (3072)
        n_vocab = 3072; // TODO: should be 4096, but user code cannot get `n_vocab_out` yet [TAG_LLAMA_N_VOCAB_OUT]
    } else if (arch == LLM_ARCH_HRM_TEXT) {
        n_layer = 6; // 1 layer per stack x 2 h-cycles x (2 l-cycles + 1) cache slots
    } else if (arch == LLM_ARCH_INKLING2 || arch == LLM_ARCH_INKLING2_LOOP) {
        n_embd  = 128;
        n_head  = 4;
        n_ff    = 24;
        n_layer = 3;
    }

    uint32_t n_head_kv = n_head;
    if (arch == LLM_ARCH_QWEN3) {
        n_head_kv = 1; // MQA coverage
    } else if (arch == LLM_ARCH_MUSE_GLIMMER || arch == LLM_ARCH_MUSE_SPARK || arch == LLM_ARCH_AFMOE || arch == LLM_ARCH_MAION_CODER ||
            arch == LLM_ARCH_KOLIBRI1 || arch == LLM_ARCH_LIMITE || arch == LLM_ARCH_GEMMA4 || arch == LLM_ARCH_RICURSIVE) {
        n_head_kv = 2; // GQA coverage
    }
    if (arch == LLM_ARCH_BEAM) {
        n_head    = 4;
        n_head_kv = 2;
        n_layer   = 4;
    }
    n_layer = std::max(n_layer, n_layer_min);
    const uint32_t n_embd_head = n_embd / n_head;

    ms.add_kv(LLM_KV_GENERAL_ARCHITECTURE,      llama_arch_name(arch));
    ms.add_kv(LLM_KV_VOCAB_SIZE,                n_vocab);
    ms.add_kv(LLM_KV_CONTEXT_LENGTH,            n_ctx);
    ms.add_kv(LLM_KV_EMBEDDING_LENGTH,          n_embd);
    ms.add_kv(LLM_KV_FEATURES_LENGTH,           n_embd);
    ms.add_kv(LLM_KV_BLOCK_COUNT,               n_layer);
    ms.add_kv(LLM_KV_LEADING_DENSE_BLOCK_COUNT, uint32_t(1));

    if (arch == LLM_ARCH_K2_HORIZON) {
        ms.add_kv(LLM_KV_ROPE_SCALING_YARN_BETA_FAST, 128.0f);
        ms.add_kv(LLM_KV_ROPE_SCALING_YARN_BETA_SLOW,   4.0f);
    }

    if (arch == LLM_ARCH_NEMOTRON_H || arch == LLM_ARCH_NEMOTRON_H_MOE) {
        std::vector<uint32_t> n_ff_per_layer;
        n_ff_per_layer.reserve(n_layer);
        for (uint32_t il = 0; il < n_layer; il++) {
            n_ff_per_layer.push_back(il <= 1 ? 0 : n_ff);
        }
        ms.add_kv(LLM_KV_FEED_FORWARD_LENGTH, n_ff_per_layer);
    } else {
        ms.add_kv(LLM_KV_FEED_FORWARD_LENGTH, n_ff);
    }

    ms.add_kv(LLM_KV_USE_PARALLEL_RESIDUAL,   false);
    ms.add_kv(LLM_KV_LOGIT_SCALE,             1.0f);
    ms.add_kv(LLM_KV_TIME_MIX_EXTRA_DIM,      uint32_t(64));
    ms.add_kv(LLM_KV_TIME_DECAY_EXTRA_DIM,    uint32_t(128));
    ms.add_kv(LLM_KV_FULL_ATTENTION_INTERVAL, uint32_t(2));

    if (arch == LLM_ARCH_PLAMO2 || arch == LLM_ARCH_JAMBA || arch == LLM_ARCH_NEMOTRON_H || arch == LLM_ARCH_NEMOTRON_H_MOE ||
            arch == LLM_ARCH_GRANITE_HYBRID || arch == LLM_ARCH_LFM2 || arch == LLM_ARCH_LFM2MOE || arch == LLM_ARCH_LFM3 ||
            arch == LLM_ARCH_KIMI_LINEAR || arch == LLM_ARCH_BAILINGMOE3 || arch == LLM_ARCH_KIMI_K3 || arch == LLM_ARCH_KIMI_K31 ||
            arch == LLM_ARCH_GLM5_NEXT
            ) {
        GGML_ASSERT(n_layer >= 2);
        std::vector<uint32_t> n_head_per_layer;
        n_head_per_layer.reserve(n_layer);
        for (uint32_t il = 0; il < n_layer; il++) {
            // GLM5 stores one compressed MLA latent on DSA layers; its query
            // heads are still described by the uniform attention head count.
            n_head_per_layer.push_back(il == 1 ? 0 : (arch == LLM_ARCH_GLM5_NEXT ? 1 : n_head));
        }
        // GLM5 next KDA heads come from the uniform head count, only head_count_kv is per layer.
        if (arch == LLM_ARCH_GLM5_NEXT) {
            ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT, n_head);
            // the MLA cache holds one latent head
            for (uint32_t & n : n_head_per_layer) {
                n = std::min(n, uint32_t(1));
            }
        } else {
            ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT, n_head_per_layer);
        }
        ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT_KV, n_head_per_layer);
    } else if (arch == LLM_ARCH_METIS16) {
        // the layer types repeat in every pass
        std::vector<uint32_t> n_head_kv_per_layer;
        n_head_kv_per_layer.reserve(n_layer);
        for (uint32_t il = 0; il < n_layer; il++) {
            n_head_kv_per_layer.push_back(il % 2 == 0 ? n_head_kv : 0);
        }
        ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT, n_head);
        ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT_KV, n_head_kv_per_layer);
    } else {
        ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT, n_head);
        ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT_KV, (arch == LLM_ARCH_DEEPSEEK4 || arch == LLM_ARCH_DEEPSEEK41) ? uint32_t(1) : n_head_kv);
    }

    ms.add_kv(LLM_KV_ATTENTION_MAX_ALIBI_BIAS, 8.0f);
    if (arch == LLM_ARCH_DEEPSEEK4 || arch == LLM_ARCH_DEEPSEEK41) {
        ms.add_kv(LLM_KV_ATTENTION_KEY_LENGTH,   n_embd_head);
        ms.add_kv(LLM_KV_ATTENTION_VALUE_LENGTH, n_embd_head);
        ms.add_kv(LLM_KV_ROPE_DIMENSION_COUNT,   n_embd_head/2);
    } else if (arch == LLM_ARCH_DEEPSEEK2
            || arch == LLM_ARCH_DEEPSEEK32
            || arch == LLM_ARCH_GLM_DSA
            || arch == LLM_ARCH_DOTS3NOTE
            || arch == LLM_ARCH_KIMI_LINEAR
            || arch == LLM_ARCH_BAILINGMOE3
            || arch == LLM_ARCH_KIMI_K3
            || arch == LLM_ARCH_KIMI_K31
            || arch == LLM_ARCH_GLM5_NEXT
            || arch == LLM_ARCH_HY_V4
            || arch == LLM_ARCH_MISTRAL4
            || arch == LLM_ARCH_MISTRAL_LARGE4
            || arch == LLM_ARCH_XING4_0) {
        // GLM5 next MLA is nope only, the cache row is the compressed latent alone.
        ms.add_kv(LLM_KV_ATTENTION_KEY_LENGTH,       arch == LLM_ARCH_GLM5_NEXT ? uint32_t(512) : uint32_t(576));
        ms.add_kv(LLM_KV_ATTENTION_VALUE_LENGTH,     uint32_t(512));
        ms.add_kv(LLM_KV_ROPE_DIMENSION_COUNT,       arch == LLM_ARCH_GLM5_NEXT ? uint32_t(0) : uint32_t(64));
        ms.add_kv(LLM_KV_ATTENTION_KEY_LENGTH_MLA,   uint32_t(192));
        ms.add_kv(LLM_KV_ATTENTION_VALUE_LENGTH_MLA, uint32_t(128));
        if (arch == LLM_ARCH_DOTS3NOTE) {
            // SWA layers reuse the same MLA geometry as the full layers in this fixture
            ms.add_kv(LLM_KV_ATTENTION_KV_LORA_RANK_SWA,     uint32_t(512));
            ms.add_kv(LLM_KV_ATTENTION_KEY_LENGTH_SWA,       uint32_t(576));
            ms.add_kv(LLM_KV_ATTENTION_VALUE_LENGTH_SWA,     uint32_t(512));
            ms.add_kv(LLM_KV_ATTENTION_KEY_LENGTH_MLA_SWA,   uint32_t(192));
            ms.add_kv(LLM_KV_ATTENTION_VALUE_LENGTH_MLA_SWA, uint32_t(128));
            ms.add_kv(LLM_KV_ROPE_FREQ_BASE_SWA,             10000.0f);
            // indexer on the full-attention layers (inverse of the swa pattern)
            std::vector<uint32_t> indexer_types;
            indexer_types.reserve(n_layer);
            for (uint32_t il = 0; il < n_layer; il++) {
                indexer_types.push_back(il % 2 ? 0 : 1);
            }
            ms.add_kv(LLM_KV_ATTENTION_INDEXER_TYPES, indexer_types);
        }
    } else if (arch == LLM_ARCH_MINIMAX_M3) {
        // partial rotary: n_rot must not exceed the indexer key length (64)
        ms.add_kv(LLM_KV_ROPE_DIMENSION_COUNT,       uint32_t(64));
    }
    if (arch == LLM_ARCH_SENSENOVA_U1) {
        ms.add_kv(LLM_KV_ROPE_FREQ_BASE_SPATIAL, 10000.0f);
    }

    if (arch == LLM_ARCH_XING4_0) {
        // Manifold-Constrained Hyper-Connections (MHC) multi-residual-stream blocks
        ms.add_kv(LLM_KV_HYPER_CONNECTION_COUNT,               uint32_t(4));
        ms.add_kv(LLM_KV_HYPER_CONNECTION_SINKHORN_ITERATIONS, uint32_t(20));
        ms.add_kv(LLM_KV_HYPER_CONNECTION_EPSILON,             1e-6f);
    }
    ms.add_kv(LLM_KV_ATTENTION_CLAMP_KQV,              1.0f);
    ms.add_kv(LLM_KV_ATTENTION_LAYERNORM_EPS,          1e-5f);
    ms.add_kv(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS,      1e-5f);
    ms.add_kv(LLM_KV_ATTENTION_GROUPNORM_EPS,          1e-5f);
    ms.add_kv(LLM_KV_ATTENTION_GROUPNORM_GROUPS,       uint32_t(8));
    ms.add_kv(LLM_KV_ATTENTION_Q_LORA_RANK,            (arch == LLM_ARCH_DEEPSEEK4 || arch == LLM_ARCH_DEEPSEEK41) ? uint32_t(64) : uint32_t(512));
    ms.add_kv(LLM_KV_ATTENTION_KV_LORA_RANK,           uint32_t(512));
    ms.add_kv(LLM_KV_ATTENTION_RELATIVE_BUCKETS_COUNT, uint32_t(8));
    ms.add_kv(LLM_KV_ATTENTION_SLIDING_WINDOW,         n_ctx/8);

    if (arch == LLM_ARCH_MAION_CODER) {
        ms.add_kv(LLM_KV_ATTENTION_SLIDING_WINDOW_PATTERN, std::vector<uint32_t>{1, 1, 0, 0});
    } else if (arch == LLM_ARCH_GEMMA4) {
        ms.add_kv(LLM_KV_EMBEDDING_LENGTH_PER_LAYER,      n_embd/2);
        ms.add_kv(LLM_KV_ATTENTION_SHARED_KV_LAYERS,      uint32_t(5));
        ms.add_kv(LLM_KV_ATTENTION_KEY_LENGTH_SWA,        n_embd_head);
        ms.add_kv(LLM_KV_ATTENTION_VALUE_LENGTH_SWA,      n_embd_head);
        ms.add_kv(LLM_KV_ROPE_FREQ_BASE_SWA,              10000.0f);
        // SWA pattern: every 5th layer is full attention (matches E2B layer_types)
        std::vector<uint32_t> pattern;
        pattern.reserve(n_layer);
        for (uint32_t il = 0; il < n_layer; il++) {
            pattern.push_back((il + 1) % 5 != 0);
        }
        ms.add_kv(LLM_KV_ATTENTION_SLIDING_WINDOW_PATTERN, pattern);
    } else if (arch == LLM_ARCH_COHERE2MOE || arch == LLM_ARCH_MIMO2 || arch == LLM_ARCH_STEP35 || arch == LLM_ARCH_SPARK2_5 ||
            arch == LLM_ARCH_MUSE_GLIMMER || arch == LLM_ARCH_MUSE_SPARK || arch == LLM_ARCH_GRANITE_SWA || arch == LLM_ARCH_DOTS3NOTE ||
            arch == LLM_ARCH_KOLIBRI1 || arch == LLM_ARCH_MAPLE || arch == LLM_ARCH_FLINT || arch == LLM_ARCH_BEAM || arch == LLM_ARCH_RICURSIVE) {
        std::vector<uint32_t> pattern;
        pattern.reserve(n_layer);
        for (uint32_t il = 0; il < n_layer; il++) {
            pattern.push_back(il % 2);
        }
        ms.add_kv(LLM_KV_ATTENTION_SLIDING_WINDOW_PATTERN, pattern);
        if (arch == LLM_ARCH_FLINT) {
            ms.add_kv(LLM_KV_ATTENTION_ROPE_PATTERN, pattern);
        }
    } else if (arch == LLM_ARCH_LFM3) {
        ms.add_kv(LLM_KV_ATTENTION_SLIDING_WINDOW_PATTERN, std::vector<uint32_t>({0, 0, 1}));
        ms.add_kv(LLM_KV_ROPE_FREQ_BASE_SWA,               10000.0f);
    } else {
        ms.add_kv(LLM_KV_ATTENTION_SLIDING_WINDOW_PATTERN, uint32_t(2));
    }

    if (arch == LLM_ARCH_MUSE_SPARK) {
        ms.add_kv(LLM_KV_POST_NORM_EPS,           1e-5f);
        ms.add_kv(LLM_KV_ROPE_FREQ_BASE_SWA,      10000.0f);
        ms.add_kv(LLM_KV_FINAL_LOGIT_SOFTCAPPING, 30.0f);
        ms.add_kv(LLM_KV_MOE_LATENT_SIZE,         n_embd/2);
        ms.add_kv(LLM_KV_EXPERT_WEIGHTS_SCALE,    1.0f);
        ms.add_kv(LLM_KV_EXPERT_WEIGHTS_NORM,     true);
    }

    if (arch == LLM_ARCH_KOLIBRI1 || arch == LLM_ARCH_LIMITE) {
        ms.add_kv(LLM_KV_EXPERT_WEIGHTS_NORM, false);
    }

    // MSA requires one indexer head per GQA (KV) head, unlike the DSA archs where the
    // indexer head count is independent of the main attention head count.
    if (arch == LLM_ARCH_QWEN4EXP || arch == LLM_ARCH_GLM5_NEXT) {
        ms.add_kv(LLM_KV_HYPER_CONNECTION_COUNT,    uint32_t(4));
        ms.add_kv(LLM_KV_HYPER_CONNECTION_SINKHORN_ITERATIONS, uint32_t(2));
        ms.add_kv(LLM_KV_HYPER_CONNECTION_EPSILON,  1.0e-6f);
        ms.add_kv(LLM_KV_HYPER_CONNECTION_LOW_RANK, uint32_t(8));
        // without this the QSA layers fall back to dense and go uncovered
        ms.add_kv(LLM_KV_ATTENTION_COMPRESS_RATIOS, std::vector<uint32_t>(n_layer, 4));

        // has_cell_ext() needs ple_n_heads here: the indexer cache serializes no ext without it
        const uint32_t ple_ngram_size      = 3;
        const uint32_t ple_heads_per_ngram = 2;
        const uint32_t ple_n_heads         = (ple_ngram_size - 1)*ple_heads_per_ngram;
        GGML_ASSERT(n_embd % ple_n_heads == 0);
        const uint32_t ple_head_dim = n_embd/ple_n_heads;

        std::vector<uint64_t> ple_head_offsets(ple_n_heads);
        std::vector<uint64_t> ple_head_vocab_sizes(ple_n_heads, n_vocab);
        for (uint32_t h = 0; h < ple_n_heads; h++) {
            ple_head_offsets[h] = uint64_t(h)*n_vocab;
        }

        // the PLE history lives in the recurrent cache, so it must sit on a linear attention layer
        ms.add_kv(LLM_KV_PLE_LAYERS,                  std::vector<uint32_t>({ 0 }));
        ms.add_kv(LLM_KV_PLE_NGRAM_SIZE,              ple_ngram_size);
        ms.add_kv(LLM_KV_PLE_HEADS_PER_NGRAM,         ple_heads_per_ngram);
        ms.add_kv(LLM_KV_PLE_CONV_KERNEL,             uint32_t(4));
        ms.add_kv(LLM_KV_PLE_EOS_TOKEN_ID,            uint32_t(0));
        ms.add_kv(LLM_KV_EMBEDDING_LENGTH_PER_LAYER,  ple_head_dim);
        ms.add_kv(LLM_KV_PLE_LAYER_MULTIPLIERS,       std::vector<uint64_t>({ 1, 3, 5 }));
        ms.add_kv(LLM_KV_PLE_HEAD_OFFSETS,            ple_head_offsets);
        ms.add_kv(LLM_KV_PLE_HEAD_VOCAB_SIZES,        ple_head_vocab_sizes);
    }

    // minimax-m3 and deepseek4 keep one indexer head per GQA head; the rest use a fixed 64 to match the fused
    ms.add_kv(LLM_KV_ATTENTION_INDEXER_HEAD_COUNT,
              (arch == LLM_ARCH_MINIMAX_M3 || arch == LLM_ARCH_DEEPSEEK4) ? n_head : uint32_t(64));
    // qwen4exp ropes indexer keys with the main rotary width, so its head can't be < n_rot
    ms.add_kv(LLM_KV_ATTENTION_INDEXER_KEY_LENGTH,
              arch == LLM_ARCH_QWEN4EXP ? n_embd_head : uint32_t(128));

    // note: using a realistic top-k here makes the results unstable and hard to match between CPU and GPU
    //       a large value makes things deterministic since all data is selected by the indexer
    //ms.add_kv(LLM_KV_ATTENTION_INDEXER_TOP_K,        uint32_t(8));
    ms.add_kv(LLM_KV_ATTENTION_INDEXER_TOP_K,        uint32_t(131072));

    ms.add_kv(LLM_KV_ATTENTION_INDEXER_BLOCK_SIZE,   uint32_t(4));
    ms.add_kv(LLM_KV_ATTENTION_INDEXER_KPOOL,        uint32_t(4));
    ms.add_kv(LLM_KV_ATTENTION_INDEXER_KPOOL_SELECT_TAIL, true);
    ms.add_kv(LLM_KV_ATTENTION_INDEXER_LOCAL_BLOCKS, uint32_t(1));
    // mrope sections count rope pairs; Ling 3.0 VL files carry [t, h, w] sections
    // summing to n_rot / 2 (n_rot is 64 in this fixture)
    if (arch == LLM_ARCH_BAILINGMOE3) {
        ms.add_kv(LLM_KV_ROPE_DIMENSION_SECTIONS, std::vector<uint32_t>({8, 12, 12, 0}));
    } else {
        ms.add_kv(LLM_KV_ROPE_DIMENSION_SECTIONS, std::vector<uint32_t>({n_embd_head/4, n_embd_head/4, n_embd_head/4, n_embd_head/4}));
    }

    if (arch == LLM_ARCH_HY_V4) {
        ms.add_kv(LLM_KV_HYPER_CONNECTION_COUNT,     uint32_t(4));
        ms.add_kv(LLM_KV_HYPER_CONNECTION_EPSILON,   1.0e-6f);
        ms.add_kv(LLM_KV_HYPER_CONNECTION_MAGNITUDE, 2.0f);
        ms.add_kv(LLM_KV_SWIGLU_CLAMP_EXP,           10.0f);
        ms.add_kv(LLM_KV_EXPERT_WEIGHTS_SCALE,       1.0f);
        ms.add_kv(LLM_KV_EXPERT_WEIGHTS_NORM,        true);
        // layer 0 must own an indexer, the odd layers share it
        std::vector<uint32_t> indexer_types;
        indexer_types.reserve(n_layer);
        for (uint32_t il = 0; il < n_layer; il++) {
            indexer_types.push_back(il % 2 ? 0 : 1);
        }
        ms.add_kv(LLM_KV_ATTENTION_INDEXER_TYPES, indexer_types);
    }

    if (arch == LLM_ARCH_MISTRAL_LARGE4) {
        // layer 3 reads the KV cache of layer 2, both are NoPE
        ms.add_kv(LLM_KV_ATTENTION_ROPE_PATTERN,     std::vector<uint32_t>({1, 1, 0, 0}));
        ms.add_kv(LLM_KV_ATTENTION_INDEXER_TYPES,    std::vector<uint32_t>({1, 0, 1, 1}));
        ms.add_kv(LLM_KV_ATTENTION_KV_SOURCE_MAP,    std::vector<uint32_t>({0, 1, 2, 2}));
        ms.add_kv(LLM_KV_FINAL_LOGIT_SOFTCAPPING,    30.0f);
    }

    if (arch == LLM_ARCH_DEEPSEEK4) {
        ms.add_kv(LLM_KV_ATTENTION_OUTPUT_GROUP_COUNT,          uint32_t(8));
        ms.add_kv(LLM_KV_ATTENTION_OUTPUT_LORA_RANK,            uint32_t(32));
        ms.add_kv(LLM_KV_ATTENTION_COMPRESS_RATIOS,             std::vector<uint32_t>({0, 0, 4, 128}));
        ms.add_kv(LLM_KV_ATTENTION_COMPRESS_ROPE_FREQ_BASE,     160000.0f);
        ms.add_kv(LLM_KV_HYPER_CONNECTION_COUNT,                uint32_t(4));
        ms.add_kv(LLM_KV_HYPER_CONNECTION_SINKHORN_ITERATIONS,  uint32_t(2));
        ms.add_kv(LLM_KV_HYPER_CONNECTION_EPSILON,              1.0e-6f);
        ms.add_kv(LLM_KV_HASH_LAYER_COUNT,                      uint32_t(0));
        ms.add_kv(LLM_KV_SWIGLU_CLAMP_EXP,                      10.0f);
        ms.add_kv(LLM_KV_EXPERT_WEIGHTS_SCALE,                  1.0f);
        ms.add_kv(LLM_KV_EXPERT_WEIGHTS_NORM,                   true);
    }

    if (arch == LLM_ARCH_DEEPSEEK41) {
        ms.add_kv(LLM_KV_ATTENTION_OUTPUT_GROUP_COUNT,          uint32_t(8));
        ms.add_kv(LLM_KV_ATTENTION_OUTPUT_LORA_RANK,            uint32_t(32));
        ms.add_kv(LLM_KV_ATTENTION_COMPRESS_RATIOS,             std::vector<uint32_t>({0, 0, 2, 2, 1, 1}));
        ms.add_kv(LLM_KV_ATTENTION_COMPRESS_ROPE_FREQ_BASE,     160000.0f);
        ms.add_kv(LLM_KV_ATTENTION_KV_SOURCE_LAYERS,            std::vector<uint32_t>({2, 4}));
        ms.add_kv(LLM_KV_ATTENTION_INDEXER_SOURCE_LAYERS,       std::vector<uint32_t>({2, 4, 5}));
        ms.add_kv(LLM_KV_ATTENTION_INDEXER_CANDIDATE_SOURCE_LAYER, int32_t(4));
        ms.add_kv(LLM_KV_ATTENTION_INDEXER_CANDIDATE_TOP_K_BLOCKS, uint32_t(4096));
        ms.add_kv(LLM_KV_ATTENTION_INDEXER_CANDIDATE_BLOCK_SIZE,   uint32_t(4));
        ms.add_kv(LLM_KV_HYPER_CONNECTION_COUNT,                uint32_t(4));
        ms.add_kv(LLM_KV_HYPER_CONNECTION_SINKHORN_ITERATIONS,  uint32_t(2));
        ms.add_kv(LLM_KV_HYPER_CONNECTION_EPSILON,              1.0e-6f);
        ms.add_kv(LLM_KV_HASH_LAYER_COUNT,                      uint32_t(0));
        ms.add_kv(LLM_KV_SWIGLU_CLAMP_EXP,                      10.0f);
        ms.add_kv(LLM_KV_EXPERT_WEIGHTS_SCALE,                  1.0f);
        ms.add_kv(LLM_KV_EXPERT_WEIGHTS_NORM,                   true);
        std::vector<int32_t> token_map(n_vocab);
        for (uint32_t i = 0; i < n_vocab; ++i) {
            token_map[i] = (int32_t) (i % 61);
        }
        ms.add_kv(LLM_KV_PLE_LAYERS,                   std::vector<uint32_t>({1, 3}));
        ms.add_kv(LLM_KV_PLE_NGRAM_SIZE,               uint32_t(3));
        ms.add_kv(LLM_KV_PLE_HEADS_PER_NGRAM,          uint32_t(2));
        ms.add_kv(LLM_KV_EMBEDDING_LENGTH_PER_LAYER,   uint32_t(64));
        ms.add_kv(LLM_KV_PLE_LAYER_MULTIPLIERS,        std::vector<uint64_t>({ 76632096046245ull, 4839876093313ull, 35959672319349ull,
                                                                               67716810739261ull, 51510806800915ull, 30921347202721ull }));
        ms.add_kv(LLM_KV_PLE_HEAD_OFFSETS,             std::vector<uint64_t>({0, 101, 204, 311, 420, 533, 660, 791}));
        ms.add_kv(LLM_KV_PLE_HEAD_VOCAB_SIZES,         std::vector<uint64_t>({101, 103, 107, 109, 113, 127, 131, 137}));
        ms.add_kv(LLM_KV_ENGRAM_PAD_TOKEN_ID,          uint32_t(2));
        ms.add_kv(LLM_KV_ENGRAM_TOKEN_MAP,             token_map);
    }

    if (arch == LLM_ARCH_HRM_TEXT) {
        // 6 cache slots alias 2 physical blocks: 1 low-stack layer + 1 high-stack layer
        ms.add_kv(LLM_KV_HRM_LAYERS_PER_STACK, uint32_t(1));
        ms.add_kv(LLM_KV_HRM_H_CYCLES,         uint32_t(2));
        ms.add_kv(LLM_KV_HRM_L_CYCLES,         uint32_t(2));
    }

    if (arch == LLM_ARCH_MAPLE) {
        ms.add_kv(LLM_KV_SWIGLU_CLAMP_EXP, 7.0f);
    }

    if (arch == LLM_ARCH_RICURSIVE) {
        std::vector<float> swiglu_clamp;
        swiglu_clamp.reserve(n_layer);
        for (uint32_t il = 0; il < n_layer; il++) {
            // the random weight scales keep the FFN activations small, a small limit still clamps so the roundtrip checks the per-layer values
            swiglu_clamp.push_back(il % 3 == 1 ? 0.0f : 1e-3f);
        }
        ms.add_kv(LLM_KV_EMBEDDING_SCALE, 16.0f);
        ms.add_kv(LLM_KV_SWIGLU_CLAMP,    swiglu_clamp);
    }

    if (arch == LLM_ARCH_METIS16) {
        ms.add_kv(LLM_KV_METIS_PASS_COUNT,               uint32_t(2));
        ms.add_kv(LLM_KV_HYPER_CONNECTION_COUNT,         uint32_t(4));
        ms.add_kv(LLM_KV_METIS_MEMORY_LENGTH,            uint32_t(64));
        ms.add_kv(LLM_KV_METIS_ROUTE_LENGTH,             uint32_t(32));
        ms.add_kv(LLM_KV_ATTENTION_PASS_LORA_RANK,       uint32_t(8));
        ms.add_kv(LLM_KV_METIS_CONTINUATION_LOGIT_LIMIT, 4.0f);
        ms.add_kv(LLM_KV_SSM_NORM_EPS,                   1e-5f);
        ms.add_kv(LLM_KV_MOE_LATENT_SIZE,                n_embd/2);
    }

    if (arch == LLM_ARCH_LIMITE) {
        ms.add_kv(LLM_KV_ATTENTION_SCALE,             0.1f);
        ms.add_kv(LLM_KV_ATTENTION_XSA_EPS,           1e-4f);
        ms.add_kv(LLM_KV_FINAL_LOGIT_SIGMOID_CAPPING, std::vector<float>({23.0f, 5.0f, 7.5f}));
        ms.add_kv(LLM_KV_MUDD_FEED_FORWARD_LENGTH,    uint32_t(8));
        ms.add_kv(LLM_KV_MUDD_TAP_COUNT,              uint32_t(2));
        ms.add_kv(LLM_KV_MUDD_TAP_INDICES,            std::vector<int32_t>({-1, -1, -1, -1, 0, 2, 1, 3}));
    }

    if (arch == LLM_ARCH_INKLING2 || arch == LLM_ARCH_INKLING2_LOOP) {
        const bool loop = arch == LLM_ARCH_INKLING2_LOOP;
        ms.add_kv(LLM_KV_ATTENTION_RELATIVE_LENGTH,   uint32_t(4));
        ms.add_kv(LLM_KV_ATTENTION_RELATIVE_EXTENT,   uint32_t(16));
        ms.add_kv(LLM_KV_ATTENTION_QK_CLIP,           0.25f);
        ms.add_kv(LLM_KV_ATTENTION_RELATIVE_CLIP,     0.1f);
        ms.add_kv(LLM_KV_ATTENTION_LOG_SCALE_FLOOR,   uint32_t(4));
        ms.add_kv(LLM_KV_ATTENTION_LOG_SCALE_ALPHA,   0.1f);
        ms.add_kv(LLM_KV_ATTN_RES_BLOCK_SIZE,         uint32_t(2));
        if (loop) {
            // prelude 0, core 1, coda 2; the loader adds slot 3 for the second pass over the core
            ms.add_kv(LLM_KV_LOOP_START,     uint32_t(1));
            ms.add_kv(LLM_KV_LOOP_END,       uint32_t(2));
            ms.add_kv(LLM_KV_LOOP_COUNT,     uint32_t(2));
            ms.add_kv(LLM_KV_LOOP_GATE_RANK, uint32_t(8));
            ms.add_kv(LLM_KV_LOOP_VARYING,   false);
        }
        ms.add_kv(LLM_KV_SHORTCONV_L_CACHE,           uint32_t(4));
        ms.add_kv(LLM_KV_VOCAB_SIZE,                  n_vocab + 2);
        ms.add_kv(LLM_KV_VOCAB_SIZE_UNPADDED,         n_vocab);
        ms.add_kv(LLM_KV_ACTIVATION_SITU_BETA,        0.2f);
        ms.add_kv(LLM_KV_ACTIVATION_SITU_LINEAR_BETA, 0.3f);
        ms.add_kv(LLM_KV_EXPERT_WEIGHTS_SCALE,        8.0f);
        ms.add_kv(LLM_KV_FINAL_LOGIT_SOFTCAPPING,     30.0f);
        ms.add_kv(LLM_KV_EXPERT_COUNT,                uint32_t(4));
        ms.add_kv(LLM_KV_EXPERT_USED_COUNT,           uint32_t(2));
        std::vector<bool> pattern(n_layer);
        for (uint32_t i = 0; i < n_layer; ++i) {
            pattern[i] = i % 2 == 0;
        }
        std::vector<uint8_t> values(pattern.begin(), pattern.end());
        gguf_set_arr_data(ret.get(), llama_arch_kv_name(arch, LLM_KV_ATTENTION_SLIDING_WINDOW_PATTERN).c_str(), GGUF_TYPE_BOOL, values.data(), values.size());
    }

    // dummy tokenizer: token ids are derived from fixed-size chunks and detokenized as hex ids
    {
        std::vector<std::string> tokenizer_list(n_vocab);
        std::vector<float>       tokenizer_scores(n_vocab, 0.0f);

        ms.add_kv(LLM_KV_TOKENIZER_MODEL,         "test");
        for (uint32_t i = 0; i < n_vocab; i++) {
            tokenizer_list[i] = "tok_" + std::to_string(i);
        }
        ms.add_kv(LLM_KV_TOKENIZER_LIST,   tokenizer_list);
        ms.add_kv(LLM_KV_TOKENIZER_SCORES, tokenizer_scores);
    }

    // ms.add_kv(LLM_KV_DENSE_2_FEAT_OUT,     n_embd);
    // ms.add_kv(LLM_KV_DENSE_3_FEAT_IN,      n_embd);

    if (moe) {
        ms.add_kv(LLM_KV_EXPERT_FEED_FORWARD_LENGTH, n_ff);
        ms.add_kv(LLM_KV_EXPERT_SHARED_FEED_FORWARD_LENGTH, n_ff / 2);  // distinct from n_ff so a saver key-clobber surfaces on reload
        ms.add_kv(LLM_KV_EXPERT_LATENT_LENGTH,       n_ff);
        ms.add_kv(LLM_KV_INTERLEAVE_MOE_LAYER_STEP,  uint32_t(2));
        // with more experts than a ubatch uses, the copy of the used experts in host memory skips some of them
        ms.add_kv(LLM_KV_EXPERT_COUNT,               uint32_t(host_experts_test(arch) ? 64 : arch == LLM_ARCH_CLOVER_MOE ? 4 : 2));
        ms.add_kv(LLM_KV_EXPERT_USED_COUNT,          uint32_t(2));
        ms.add_kv(LLM_KV_EXPERT_SHARED_COUNT,        uint32_t(1));

        uint32_t gating_func = 2;
        switch (arch) {
            case LLM_ARCH_MELLUM:
                gating_func = 1;
                break;
            case LLM_ARCH_DEEPSEEK4:
            case LLM_ARCH_DEEPSEEK41:
                gating_func = 4;
                break;
            default:
                break;
        }

        ms.add_kv(LLM_KV_EXPERT_GATING_FUNC,         gating_func); // sigmoid : softmax : sqrtsoftplus
        ms.add_kv(LLM_KV_EXPERT_GROUP_SCALE,         1.0f);
        ms.add_kv(LLM_KV_EXPERTS_PER_GROUP,          uint32_t(1));
        if (arch == LLM_ARCH_FLINT) {
            ms.add_kv(LLM_KV_EXPERT_WEIGHTS_NORM, true);
        }
        if (arch == LLM_ARCH_K2_HORIZON) {
            ms.add_kv(LLM_KV_ATTENTION_VALUE_EXPERT_COUNT,      uint32_t(2));
            ms.add_kv(LLM_KV_ATTENTION_VALUE_EXPERT_USED_COUNT, uint32_t(2));
        }
    }

    if (arch == LLM_ARCH_BEAM) {
        ms.add_kv(LLM_KV_EXPERT_COUNT,            uint32_t(8));
        ms.add_kv(LLM_KV_EXPERT_GROUP_COUNT,      uint32_t(4));
        ms.add_kv(LLM_KV_EXPERT_GROUP_USED_COUNT, uint32_t(2));
        ms.add_kv(LLM_KV_EXPERT_WEIGHTS_SCALE,    2.5f);
        ms.add_kv(LLM_KV_EXPERT_WEIGHTS_NORM,     true);
    }

    if (arch == LLM_ARCH_MAION_CODER) {
        ms.add_kv(LLM_KV_MOE_LATENT_SIZE, n_embd / 2);
        ms.add_kv(LLM_KV_EXPERT_FEED_FORWARD_LENGTH, std::vector<uint32_t>{n_ff, n_ff / 2, n_ff, n_ff});
    }

    if (arch == LLM_ARCH_ZONOS3) {
        ms.add_kv(LLM_KV_MOE_LATENT_SIZE,            n_embd / 2);
        ms.add_kv(LLM_KV_EXPERT_FEED_FORWARD_LENGTH, n_ff);
    }

    ms.add_kv(LLM_KV_POSNET_EMBEDDING_LENGTH,   n_embd);
    ms.add_kv(LLM_KV_POSNET_BLOCK_COUNT,        n_layer);
    ms.add_kv(LLM_KV_CONVNEXT_EMBEDDING_LENGTH, n_embd);
    ms.add_kv(LLM_KV_CONVNEXT_BLOCK_COUNT,      n_layer);
    ms.add_kv(LLM_KV_XIELU_ALPHA_N,             1.0f);
    ms.add_kv(LLM_KV_XIELU_ALPHA_P,             1.0f);
    ms.add_kv(LLM_KV_XIELU_BETA,                1.0f);
    ms.add_kv(LLM_KV_XIELU_EPS,                 1.0e-7f);
    ms.add_kv(LLM_KV_SSM_INNER_SIZE,            arch == LLM_ARCH_QWEN3NEXT || arch == LLM_ARCH_QWEN35 || arch == LLM_ARCH_QWEN35MOE || arch == LLM_ARCH_QWEN4EXP || arch == LLM_ARCH_CLOVER_MOE || arch == LLM_ARCH_ZONOS3 ? 256 : 2*n_embd);
    ms.add_kv(LLM_KV_SSM_CONV_KERNEL,           uint32_t(4));
    ms.add_kv(LLM_KV_SSM_STATE_SIZE,            uint32_t(128));
    ms.add_kv(LLM_KV_SSM_TIME_STEP_RANK,        n_head);
    ms.add_kv(LLM_KV_SSM_GROUP_COUNT,           arch == LLM_ARCH_PLAMO2 ? 0 : uint32_t(2));
    ms.add_kv(LLM_KV_KDA_HEAD_DIM,              uint32_t(128));
    ms.add_kv(LLM_KV_KDA_SAFE_GATE,             true);
    ms.add_kv(LLM_KV_KDA_GATE_LOWER_BOUND,      -5.0f);
    if (arch == LLM_ARCH_BAILINGMOE3) {
        std::vector<float> clamp_exp;
        std::vector<float> clamp_shexp;
        for (uint32_t il = 0; il < n_layer; il++) {
            clamp_exp  .push_back(il % 2 ? 4.0f : 0.0f);
            clamp_shexp.push_back(il % 2 ? 5.0f : 0.0f);
        }
        ms.add_kv(LLM_KV_SWIGLU_CLAMP_EXP,   clamp_exp);
        ms.add_kv(LLM_KV_SWIGLU_CLAMP_SHEXP, clamp_shexp);
    }
    ms.add_kv(LLM_KV_WKV_HEAD_SIZE,               n_embd/n_head);
    ms.add_kv(LLM_KV_SHORTCONV_L_CACHE,           uint32_t(3));
    ms.add_kv(LLM_KV_RESIDUAL_SCALE,              3.5565588200778455f);
    // the inkling2_loop core boundaries must be multiples of the block size
    ms.add_kv(LLM_KV_ATTN_RES_BLOCK_SIZE,         uint32_t(arch == LLM_ARCH_INKLING2_LOOP ? 1 : 12));
    ms.add_kv(LLM_KV_ACTIVATION_SITU_BETA,        4.0f);
    ms.add_kv(LLM_KV_ACTIVATION_SITU_LINEAR_BETA, 25.0f);
    ms.add_kv(LLM_KV_KDA_GATE_LOWER_BOUND,        -5.0f);

    for (uint32_t il = 0; il < n_layer; il++) {
        ggml_tensor t;
        memset(&t, 0, sizeof(ggml_tensor));
        t.type = GGML_TYPE_F16;
        ggml_format_name(&t, "conv%" PRIu32 "d.weight", il);
        gguf_add_tensor(ms.gguf_ctx, &t);
        ggml_format_name(&t, "posnet.%" PRIu32 ".conv1.weight", il);
        gguf_add_tensor(ms.gguf_ctx, &t);
        ggml_format_name(&t, "posnet.%" PRIu32 ".conv2.weight", il);
        gguf_add_tensor(ms.gguf_ctx, &t);
        ggml_format_name(&t, "convnext.%" PRIu32 ".dw.weight", il);
        gguf_add_tensor(ms.gguf_ctx, &t);
    }
    return ret;
}

static bool silent_model_load_progress(float /*progress*/, void * /*user_data*/) {
    return true;
}

static std::string get_tmp_gguf_path() {
    static size_t id = 0;
    return (std::filesystem::temp_directory_path() / ("test-llama-archs-" + std::to_string(++id) + ".gguf")).string();
}

static llama_model_ptr get_model(
        struct gguf_context * gguf_ctx, FILE * file, const size_t seed, const float stdev,
        const std::vector<ggml_backend_dev_t> & devs,
        const llama_split_mode split_mode = LLAMA_SPLIT_MODE_LAYER,
        const llama_model_tensor_buft_override * tensor_buft_overrides = nullptr) {
    GGML_ASSERT((gguf_ctx == nullptr) != (file == nullptr));
    llama_model_params model_params = llama_model_default_params();
    model_params.progress_callback = silent_model_load_progress;
    std::vector<ggml_backend_dev_t> devs_copy = devs;
    devs_copy.push_back(nullptr);
    model_params.devices = devs_copy.data();
    model_params.split_mode = split_mode;
    model_params.tensor_buft_overrides = tensor_buft_overrides;

    tensor_data_params tensor_params = { seed, stdev };
    llama_model_ptr model(gguf_ctx != nullptr ?
        llama_model_init_from_user(gguf_ctx, set_tensor_data, &tensor_params, model_params) :
        llama_model_load_from_file_ptr(file, model_params));
    if (!model) {
        throw std::runtime_error("failed to create llama model");
    }
    return model;
}

static std::pair<llama_model_ptr, llama_context_ptr> get_model_and_ctx(
        struct gguf_context * gguf_ctx, FILE * file, const size_t seed, const float stdev,
        const std::vector<ggml_backend_dev_t> & devs,
        const llama_split_mode split_mode = LLAMA_SPLIT_MODE_LAYER, bool encode = false,
        const llama_model_tensor_buft_override * tensor_buft_overrides = nullptr, const size_t moe_cache_size = 0,
        uint32_t n_seq_max = 1, bool kv_unified = false,
        ggml_backend_sched_eval_callback cb_eval = nullptr, void * cb_eval_user_data = nullptr) {
    llama_model_ptr model = get_model(gguf_ctx, file, seed, stdev, devs, split_mode, tensor_buft_overrides);

    llama_context_params ctx_params = llama_context_default_params();
    ctx_params.n_ctx = 0;
    ctx_params.n_threads = 4;
    ctx_params.n_threads_batch = 4;
    ctx_params.n_seq_max = n_seq_max;
    ctx_params.kv_unified = kv_unified;
    ctx_params.cb_eval = cb_eval;
    ctx_params.cb_eval_user_data = cb_eval_user_data;
    if (!encode) {
        ctx_params.n_ubatch = 64;
    }
    if (moe_cache_size > 0) {
        // the MoE cache is only used for small ubatches
        ctx_params.moe_cache_size = moe_cache_size;
        ctx_params.n_ubatch = 2;
    }

    llama_context_ptr lctx(llama_init_from_model(model.get(), ctx_params));
    if (!lctx) {
        throw std::runtime_error("failed to create llama context");
    }
    return std::make_pair(std::move(model), std::move(lctx));
}

static std::vector<float> get_logits(
        llama_model * model, llama_context * lctx, const std::vector<llama_token> & tokens, bool encode = false) {
    const uint32_t n_vocab  = llama_vocab_n_tokens(llama_model_get_vocab(model));
    const uint32_t n_ctx    = llama_n_ctx(lctx);
    const uint32_t n_tokens = tokens.size();
    common_batch batch(lctx);
    GGML_ASSERT(n_tokens <= n_ctx);
    for (uint32_t pos = 0; pos < n_tokens; pos++) {
        batch.add(tokens[pos], pos, 0, true);
    }
    if (encode) {
        if (llama_process(lctx, LLAMA_PROCESS_TYPE_ENCODE, batch.get())) {
            throw std::runtime_error("failed to encode batch");
        }
    }
    if (llama_process(lctx, LLAMA_PROCESS_TYPE_DECODE, batch.get())) {
        throw std::runtime_error("failed to decode batch");
    }

    std::vector<float> ret;
    ret.reserve(n_tokens*n_vocab);
    for (uint32_t i = 0; i < n_tokens; i++) {
        const float * logits_ith = llama_get_logits_ith(lctx, i);
        for (uint32_t j = 0; j < n_vocab; j++) {
            ret.push_back(logits_ith[j]);
        }
    }
    return ret;
}

// entries [n/4, n/2) are embd rows, decoded either as token/embd/token chunks or as one mixed batch
// returns the llama_process() error code
static int32_t get_logits_mixed(
        llama_model * model, llama_context * lctx, const std::vector<llama_token> & tokens, const std::vector<float> & embd, bool mixed,
        std::vector<float> & ret) {
    const uint32_t n_vocab  = llama_vocab_n_tokens(llama_model_get_vocab(model));
    const uint32_t n_embd   = llama_model_n_embd_inp(model);
    const uint32_t n_tokens = tokens.size();
    const uint32_t i_embd_0 = n_tokens/4;
    const uint32_t i_embd_1 = n_tokens/2;

    const std::vector<uint32_t> bounds = mixed
        ? std::vector<uint32_t>{0, n_tokens}
        : std::vector<uint32_t>{0, i_embd_0, i_embd_1, n_tokens};

    llama_memory_clear(llama_get_memory(lctx), true);
    llama_batch_ext_ptr batch(llama_batch_ext_init(lctx));

    ret.clear();
    ret.reserve(n_tokens*n_vocab);
    for (size_t c = 0; c + 1 < bounds.size(); c++) {
        llama_batch_ext_clear(batch.get());
        for (uint32_t i = bounds[c]; i < bounds[c + 1]; i++) {
            const bool is_embd = i >= i_embd_0 && i < i_embd_1;
            const int32_t idx = is_embd
                ? llama_batch_ext_add_embd(batch.get(), 0, { embd.data() + (size_t) (i - i_embd_0)*n_embd, 1, n_embd })
                : llama_batch_ext_add_token(batch.get(), 0, tokens[i]);
            GGML_ASSERT(idx >= 0);
            const llama_pos pos[4] = { (llama_pos) i, (llama_pos) i, (llama_pos) i, 0 };
            llama_batch_ext_set_pos(batch.get(), idx, pos);
            llama_batch_ext_set_output_logits(batch.get(), idx, true);
        }
        const int32_t err = llama_process(lctx, LLAMA_PROCESS_TYPE_DECODE, batch.get());
        if (err != 0) {
            return err;
        }
        for (uint32_t i = 0; i < bounds[c + 1] - bounds[c]; i++) {
            const float * logits_ith = llama_get_logits_ith(lctx, i);
            ret.insert(ret.end(), logits_ith, logits_ith + n_vocab);
        }
    }
    return 0;
}

static bool check_causal_attn_toggle(
        llama_model * model, llama_context * lctx, const std::vector<llama_token> & tokens) {
    const uint32_t n_vocab  = llama_vocab_n_tokens(llama_model_get_vocab(model));
    const uint32_t n_past   = tokens.size();
    const uint32_t n_ubatch = llama_n_ubatch(lctx);

    GGML_ASSERT(n_past + n_ubatch/2 + n_ubatch <= llama_n_ctx(lctx));

    llama_set_causal_attn(lctx, false);

    common_batch batch(lctx);

    bool ok = true;
    uint32_t pos = n_past;
    for (const uint32_t n_tokens : { n_ubatch/2, n_ubatch }) {
        batch.clear();
        for (uint32_t i = 0; i < n_tokens; i++) {
            batch.add(tokens[i], pos++, 0, true);
        }

        const int32_t rc = llama_process(lctx, LLAMA_PROCESS_TYPE_DECODE, batch.get());
        if (rc != 0) {
            LOG_ERR("%s: n_tokens=%u: llama_process returned %d\n", __func__, n_tokens, rc);
            ok = false;
            break;
        }

        const float * logits = llama_get_logits_ith(lctx, n_tokens - 1);
        if (logits == nullptr) {
            LOG_ERR("%s: n_tokens=%u: no logits\n", __func__, n_tokens);
            ok = false;
            break;
        }
        for (uint32_t j = 0; j < n_vocab; j++) {
            if (std::isnan(logits[j])) {
                LOG_ERR("%s: n_tokens=%u: nan logit\n", __func__, n_tokens);
                ok = false;
                break;
            }
        }
    }

    return ok;
}

// speculative decoding: each step decodes a token and 0 to n_draft_max drafts, then rejects the drafts
// the logits of the token must match a decode without drafts
static double check_draft_rollback(llama_model * model, const std::vector<llama_token> & tokens, const std::vector<float> & logits_ref) {
    const uint32_t n_vocab     = llama_vocab_n_tokens(llama_model_get_vocab(model));
    const uint32_t n_tokens    = tokens.size();
    const uint32_t n_draft_max = 2;

    llama_context_params ctx_params = llama_context_default_params();
    ctx_params.n_ctx           = 0;
    ctx_params.n_threads       = 4;
    ctx_params.n_threads_batch = 4;
    ctx_params.n_ubatch        = 64;
    ctx_params.n_rs_seq        = n_draft_max;

    llama_context_ptr lctx(llama_init_from_model(model, ctx_params));
    if (!lctx) {
        throw std::runtime_error("failed to create llama context");
    }

    common_batch batch(lctx.get());
    for (uint32_t pos = 0; pos < n_tokens/2; pos++) {
        batch.add(tokens[pos], pos, 0, false);
    }
    if (llama_process(lctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get())) {
        throw std::runtime_error("failed to decode batch");
    }

    std::vector<float> logits;
    std::vector<float> ref;
    for (uint32_t pos = n_tokens/2; pos < n_tokens; pos++) {
        batch.clear();
        batch.add(tokens[pos], pos, 0, true);
        const uint32_t n_draft = pos % (n_draft_max + 1);
        for (uint32_t i = 1; i <= n_draft; i++) {
            batch.add((tokens[pos] + i) % n_vocab, pos + i, 0, true);
        }
        if (llama_process(lctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get())) {
            throw std::runtime_error("failed to decode batch");
        }

        const float * logits_ith = llama_get_logits_ith(lctx.get(), 0);
        logits.insert(logits.end(), logits_ith, logits_ith + n_vocab);
        ref.insert(ref.end(), logits_ref.begin() + (size_t) pos*n_vocab, logits_ref.begin() + (size_t) (pos + 1)*n_vocab);

        if (!llama_memory_seq_rm(llama_get_memory(lctx.get()), 0, pos + 1, -1)) {
            throw std::runtime_error("failed to reject the drafts");
        }
    }

    return nmse(ref, logits);
}

static bool moe_mandatory(const llm_arch arch) {
    switch (arch) {
        case LLM_ARCH_FLINT:
        case LLM_ARCH_LLAMA4:
        case LLM_ARCH_MAION_CODER:
        case LLM_ARCH_COHERE2MOE:
        case LLM_ARCH_GROK:
        case LLM_ARCH_QWEN2MOE:
        case LLM_ARCH_QWEN3MOE:
        case LLM_ARCH_QWEN3NEXT:
        case LLM_ARCH_QWEN3VLMOE:
        case LLM_ARCH_QWEN35MOE:
        case LLM_ARCH_CLOVER_MOE:
        case LLM_ARCH_PHIMOE:
        case LLM_ARCH_DBRX:
        case LLM_ARCH_OLMOE:
        case LLM_ARCH_ARCTIC:
        case LLM_ARCH_DEEPSEEK:
        case LLM_ARCH_DEEPSEEK2:
        case LLM_ARCH_DEEPSEEK32:
        case LLM_ARCH_DOTS3NOTE:
        case LLM_ARCH_DEEPSEEK4:
        case LLM_ARCH_DEEPSEEK41:
        case LLM_ARCH_XING4_0:
        case LLM_ARCH_GLM4_MOE:
        case LLM_ARCH_GLM_DSA:
        case LLM_ARCH_EXAONE_MOE:
        case LLM_ARCH_BAILINGMOE:
        case LLM_ARCH_BAILINGMOE2:
        case LLM_ARCH_BAILINGMOE3:
        case LLM_ARCH_DOTS1:
        case LLM_ARCH_AFMOE:
        case LLM_ARCH_BEAM:
        case LLM_ARCH_ERNIE4_5:
        case LLM_ARCH_ERNIE4_5_MOE:
        case LLM_ARCH_HUNYUAN_MOE:
        case LLM_ARCH_HY_V3:
        case LLM_ARCH_HY_V4:
        case LLM_ARCH_OPENAI_MOE:
        case LLM_ARCH_LFM2MOE:
        case LLM_ARCH_SMALLTHINKER:
        case LLM_ARCH_LLADA_MOE:
        case LLM_ARCH_GROVEMOE:
        case LLM_ARCH_MINIMAX_01:
        case LLM_ARCH_MINIMAX_M2:
        case LLM_ARCH_MINIMAX_M3:
        case LLM_ARCH_RND1:
        case LLM_ARCH_PADDLEOCR:
        case LLM_ARCH_MIMO2:
        case LLM_ARCH_KIMI_LINEAR:
        case LLM_ARCH_KIMI_K3:
        case LLM_ARCH_KIMI_K31:
        case LLM_ARCH_GLM5_NEXT:
        case LLM_ARCH_STEP35:
        case LLM_ARCH_MISTRAL4:
        case LLM_ARCH_MISTRAL_LARGE4:
        case LLM_ARCH_MELLUM:
        case LLM_ARCH_LAGUNA:
        case LLM_ARCH_MAPLE:
        case LLM_ARCH_MUSE_SPARK:
        case LLM_ARCH_KOLIBRI1:
        case LLM_ARCH_METIS16:
        case LLM_ARCH_ZONOS3:
        case LLM_ARCH_INKLING2:
        case LLM_ARCH_INKLING2_LOOP:
            return true;
        default:
            return false;
    }
}

static bool moe_implemented(const llm_arch arch) {
    if (moe_mandatory(arch)) {
        return true;
    }
    switch (arch) {
        case LLM_ARCH_LLAMA:
        case LLM_ARCH_REFACT:
        case LLM_ARCH_MINICPM:
        case LLM_ARCH_GRANITE:
        case LLM_ARCH_GRANITE_MOE:
        case LLM_ARCH_MISTRAL3:
        case LLM_ARCH_LLAMA_EMBED:
        case LLM_ARCH_K2_HORIZON:
        case LLM_ARCH_QWEN4EXP:
            return true;
        default:
            return false;
    }
}

static bool arch_supported(const llm_arch arch) {
    if (arch == LLM_ARCH_CLIP || arch == LLM_ARCH_GPTJ || arch == LLM_ARCH_UNKNOWN) {
        return false; // These models don't have usable implementations.
    }
    if (arch == LLM_ARCH_CHAMELEON) {
        return false; // Only half-implemented and to be removed in the future.
    }
    if (arch == LLM_ARCH_WAVTOKENIZER_DEC) {
        return false; // FIXME CUDA backend crashes.
    }
    if (arch == LLM_ARCH_GRANITE_SWITCH) {
        return false; // FIXME adapter fixture
    }
    if (arch == LLM_ARCH_LLAMA_EMBED || arch == LLM_ARCH_GEMMA_EMBEDDING || arch == LLM_ARCH_GEMMA_EMBEDDING2 || arch == LLM_ARCH_T5ENCODER) {
        return false; // FIXME Embedding (?) models produce inconsistent results.
    }
    if (arch == LLM_ARCH_RWKV6 || arch == LLM_ARCH_RWKV6QWEN2 || arch == LLM_ARCH_RWKV7 || arch == LLM_ARCH_ARWKV7) {
        return false; // FIXME RWKV models hang indefinitely.
    }
    if (arch == LLM_ARCH_BERT || arch == LLM_ARCH_MODERN_BERT || arch == LLM_ARCH_NOMIC_BERT || arch == LLM_ARCH_NOMIC_BERT_MOE ||
            arch == LLM_ARCH_NEO_BERT || arch == LLM_ARCH_JINA_BERT_V2 || arch == LLM_ARCH_JINA_BERT_V3 || arch == LLM_ARCH_EUROBERT ||
            arch == LLM_ARCH_LAYA) {
        return false; // TODO vocab
    }
    if (arch == LLM_ARCH_PLM) {
        return false; // TODO tensor shapes
    }
    if (arch == LLM_ARCH_CLEF || arch == LLM_ARCH_VLLM_DECISION2) {
        return false; // TODO decision head tensors
    }
    if (arch == LLM_ARCH_DEEPSEEK2OCR) {
        return false;
    }
    // FIXME: these hit scheduler/view-backed-output issues with WebGPU on CI.
#ifdef GGML_USE_WEBGPU
    if (arch == LLM_ARCH_DEEPSEEK32 || arch == LLM_ARCH_DEEPSEEK4 || arch == LLM_ARCH_GLM_DSA || arch == LLM_ARCH_DOTS3NOTE || arch == LLM_ARCH_QWEN4EXP ||
            arch == LLM_ARCH_HY_V4) {
        return false;
    }
#endif // GGML_USE_WEBGPU

    // FIXME: jamba produces incorrect output (~0.55 NMSE vs CPU) on the HIP
    // backend on RDNA3.5 (gfx1151); the SSM kernels need investigation.
#ifdef GGML_USE_HIP
    if (arch == LLM_ARCH_JAMBA) {
        return false;
    }
#endif // GGML_USE_HIP

    return true;
}

// Rewrite a saved qwen35 model with the merged input weights that convert_hf_to_gguf.py writes for
// Qwen3.5 (attn_qkv_gate = [attn_qkv | attn_gate], ssm_beta_alpha = [ssm_beta | ssm_alpha]).
// The generated models never hold them (they are skipped for virtual models), so without this
// file the merged layout, and its strided views of the projections, go untested.
// The converter merges only unquantized checkpoints (a pre-quantized one keeps both halves, with
// their scales), and those carry no per-tensor scales at all, so this file drops every scale the
// generated model holds, not only those of the merged halves: it is the layout a conversion writes.
static void save_qwen35_merged_inputs(const std::string & src_path, const std::string & dst_path) {
    ggml_context * src_data = nullptr;
    gguf_context_ptr src(gguf_init_from_file(src_path.c_str(), { /*no_alloc =*/ false, /*ctx =*/ &src_data }));
    GGML_ASSERT(src && src_data);
    ggml_context_ptr src_data_ptr(src_data);

    const int64_t n_tensors = gguf_get_n_tensors(src.get());
    ggml_init_params params = { (size_t) n_tensors * ggml_tensor_overhead(), nullptr, /*no_alloc =*/ true };
    ggml_context_ptr merged_meta(ggml_init(params));
    std::vector<std::vector<uint8_t>> merged_data;
    merged_data.reserve(n_tensors);

    gguf_context_ptr dst(gguf_init_empty());
    gguf_set_kv(dst.get(), src.get());

    // [first | second] concatenated along the output rows, under the merged name
    const auto merge = [&](ggml_tensor * first, ggml_tensor * second, const std::string & name) {
        GGML_ASSERT(first->type == second->type && first->ne[0] == second->ne[0]);
        GGML_ASSERT(ggml_is_contiguous(first) && ggml_is_contiguous(second));
        ggml_tensor * t = ggml_new_tensor_2d(merged_meta.get(), first->type, first->ne[0], first->ne[1] + second->ne[1]);
        ggml_set_name(t, name.c_str());
        auto & data = merged_data.emplace_back(ggml_nbytes(first) + ggml_nbytes(second));
        memcpy(data.data(), first->data, ggml_nbytes(first));
        memcpy(data.data() + ggml_nbytes(first), second->data, ggml_nbytes(second));
        t->data = data.data();
        gguf_add_tensor(dst.get(), t);
    };

    // the per-tensor scales of a pre-quantized checkpoint: weight, input and KV cache
    const auto is_scale = [](const std::string & name) {
        const std::string suffix = name.substr(name.rfind('.') + 1);
        return suffix == "scale" || suffix == "input_scale" || suffix == "k_scale" || suffix == "v_scale";
    };

    int n_merged = 0;
    for (int64_t i = 0; i < n_tensors; ++i) {
        const std::string name = gguf_get_tensor_name(src.get(), i);
        ggml_tensor * t = ggml_get_tensor(src_data, name.c_str());
        GGML_ASSERT(t);
        if (is_scale(name)) {
            continue;
        }

        // blk.<il>.<part>.<suffix>
        const size_t il_end   = name.rfind("blk.", 0) == 0 ? name.find('.', 4) : std::string::npos;
        const size_t part_end = il_end == std::string::npos ? std::string::npos : name.find('.', il_end + 1);
        if (part_end != std::string::npos) {
            const std::string blk    = name.substr(0, il_end + 1);
            const std::string part   = name.substr(il_end + 1, part_end - il_end - 1);
            const std::string suffix = name.substr(part_end + 1);
            const auto get = [&](const char * p) { return ggml_get_tensor(src_data, (blk + p + ".weight").c_str()); };
            const bool qkv_pair  = get("attn_qkv") && get("attn_gate");
            const bool beta_pair = get("ssm_beta") && get("ssm_alpha");
            const bool in_qkv    = qkv_pair  && (part == "attn_qkv" || part == "attn_gate");
            const bool in_beta   = beta_pair && (part == "ssm_beta" || part == "ssm_alpha");
            if (in_qkv || in_beta) {
                // the merged weight replaces both halves
                if (suffix == "weight" && part == "attn_qkv") {
                    merge(t, get("attn_gate"), blk + "attn_qkv_gate.weight");
                    ++n_merged;
                } else if (suffix == "weight" && part == "ssm_beta") {
                    merge(t, get("ssm_alpha"), blk + "ssm_beta_alpha.weight");
                    ++n_merged;
                }
                continue;
            }
        }
        gguf_add_tensor(dst.get(), t);
    }
    GGML_ASSERT(n_merged > 0);
    GGML_ASSERT(gguf_write_to_file(dst.get(), dst_path.c_str(), false));
}

static int save_models(const std::string & arch_filter, const size_t seed, const float stdev, const int verbosity, const std::string & dir) {
    struct user_data_t {
        struct {
            ggml_log_callback callback;
            void * user_data;
        } log_old;

        int verbosity;

        user_data_t(int verbosity) : verbosity(verbosity) {
            llama_log_get(&log_old.callback, &log_old.user_data);
        }
    };
    user_data_t ud(verbosity);

    llama_log_set([](ggml_log_level level, const char * text, void * user_data) {
        const user_data_t * ud = (const user_data_t *) user_data;
        int verbosity = common_log_get_verbosity(level);
        if (verbosity <= ud->verbosity) {
            ud->log_old.callback(level, text, ud->log_old.user_data);
        }
    }, &ud);

    for (const llm_arch & arch : llama_arch_all()) {
        if (arch == LLM_ARCH_UNKNOWN) {
            continue;
        }
        if (!arch_matches(arch_filter, arch)) {
            continue;
        }
        if (arch == LLM_ARCH_EAGLE3 || arch == LLM_ARCH_DFLASH || arch == LLM_ARCH_GEMMA4_ASSISTANT) {
            continue;
        }
        for (bool moe : {false, true}) {
            if (moe && !moe_implemented(arch)) {
                continue;
            }
            if (!moe && moe_mandatory(arch)) {
                continue;
            }
            if (!llama_arch_supports_save(arch) || !arch_supported(arch)) {
                LOG_INF("%s: %s model (%s) is unsupported, skipping\n", __func__, llama_arch_name(arch), moe ? "MoE" : "dense");
                continue;
            }
            gguf_context_ptr gguf_ctx = get_gguf_ctx(arch, moe);
            llama_model_ptr model = get_model(gguf_ctx.get(), nullptr, seed, stdev, {});
            const std::string path = dir + "/" + llama_arch_name(arch) + (moe ? "-moe.gguf" : "-dense.gguf");
            LOG_INF("%s: '%s %s' -> %s ...", __func__, llama_arch_name(arch), moe ? "MoE" : "dense", path.c_str());
            llama_model_save_to_file(model.get(), path.c_str());
            const std::uintmax_t size = std::filesystem::file_size(path);
            LOG_CNT(" (%.2f MB)\n", (double) size / (1024.0 * 1024.0));
            if (arch == LLM_ARCH_QWEN35 && !moe) {
                const std::string merged_path = dir + "/" + llama_arch_name(arch) + "-dense-merged.gguf";
                LOG_INF("%s: '%s dense, merged inputs' -> %s\n", __func__, llama_arch_name(arch), merged_path.c_str());
                save_qwen35_merged_inputs(path, merged_path);
            }
        }
    }
    llama_log_set(ud.log_old.callback, ud.log_old.user_data);
    return 0;
}

// the CPU and the GPU of an Apple SoC carry the same description, the name tells them apart (CPU, MTL0)
static std::string get_device_label(ggml_backend_dev_t dev) {
    const char * desc = ggml_backend_dev_description(dev);
    const char * name = ggml_backend_dev_name(dev);

    if (strcmp(desc, name) == 0) {
        return desc;
    }

    return std::string(desc) + " (" + name + ")";
}

// A unified cache has one cell-to-block map for every sequence. Image patches can share a
// temporal position, so until QSA has sequence-local ranks this configuration must stay dense.
static int test_qsa_unified_multiseq(size_t seed, float stdev) {
    // visible (finite) cells of the selection masks, and the layers that have one (once per ubatch)
    struct observed_nodes {
        bool                  top_k    = false;
        size_t                n_sparse = 0;
        std::set<std::string> layers;
    } observed;

    auto observe = [](ggml_tensor * tensor, bool ask, void * data) {
        auto & nodes = *static_cast<observed_nodes *>(data);
        auto count_finite = [](const std::vector<float> & mask) {
            return (size_t) std::count_if(mask.begin(), mask.end(), [](float v) { return std::isfinite(v); });
        };
        if (ask) {
            nodes.top_k |= std::strncmp(tensor->name, "indexer_top_k-", 14) == 0;
            if (std::strncmp(tensor->name, "kq_mask_qsa-", 12) != 0) {
                return false;
            }
            return true;
        }
        // upstream builds the selection from set_rows(-inf, 0) alone, without adding the kq_mask,
        // so the causal cell count is derived from the batches below instead of read from the graph
        nodes.layers.insert(tensor->name);
        nodes.n_sparse += count_finite(get_tensor_f32(tensor));
        return true;
    };

    // top_k below the per-sequence context so the indexer drops cells
    auto gguf_sparse = get_gguf_ctx(LLM_ARCH_QWEN4EXP, true);
    auto gguf_dense  = get_gguf_ctx(LLM_ARCH_QWEN4EXP, true);
    gguf_set_val_u32(gguf_sparse.get(), "qwen4exp.attention.indexer.top_k", 8);

    const uint32_t dense_ratios[] = { 0, 0 };
    gguf_set_arr_data(gguf_dense.get(), "qwen4exp.attention.compress_ratios",
            GGUF_TYPE_UINT32, dense_ratios, 2);

    auto unified = get_model_and_ctx(gguf_sparse.get(), nullptr, seed, stdev, {}, LLAMA_SPLIT_MODE_LAYER,
            false, nullptr, 0, 2, true, observe, &observed);
    auto streams = get_model_and_ctx(gguf_sparse.get(), nullptr, seed, stdev, {}, LLAMA_SPLIT_MODE_LAYER,
            false, nullptr, 0, 2, false);
    auto dense = get_model_and_ctx(gguf_dense.get(), nullptr, seed, stdev, {}, LLAMA_SPLIT_MODE_LAYER,
            false, nullptr, 0, 2, false);

    const uint32_t n_embd  = llama_model_n_embd(unified.first.get());
    const uint32_t n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(unified.first.get()));

    std::mt19937 rng(seed);
    std::normal_distribution<float> distribution(0.0f, 0.1f);

    struct image_batch {
        std::vector<float>          embd;
        std::vector<llama_pos>      pos;
        std::vector<int32_t>        n_seq_id;
        std::vector<llama_seq_id>   seq_id;
        std::vector<llama_seq_id *> seq_id_ptr;
        std::vector<int8_t>         logits;
        llama_batch                 batch = {};
    };

    // {seq, n_patches, first pos}; the patches of the sequences are interleaved token by token
    auto make_batch = [&](const std::vector<std::array<int, 3>> & seqs) {
        std::vector<std::array<int, 3>> order; // seq, patch, first pos
        for (int p = 0; ; ++p) {
            const size_t n_prev = order.size();
            for (const auto & sq : seqs) {
                if (p < sq[1]) {
                    order.push_back({ sq[0], p, sq[2] });
                }
            }
            if (order.size() == n_prev) {
                break;
            }
        }

        auto ib = std::make_unique<image_batch>();
        const int n = (int) order.size();
        ib->embd.resize((size_t) n*n_embd);
        for (float & value : ib->embd) {
            value = distribution(rng);
        }
        ib->pos.assign(4*n, 0);
        ib->n_seq_id.assign(n, 1);
        ib->seq_id.resize(n);
        ib->seq_id_ptr.resize(n);
        ib->logits.assign(n, 1);
        for (int i = 0; i < n; ++i) {
            ib->pos[i]       = order[i][2] + order[i][1]/8;
            ib->pos[i + n]   = order[i][1]/8;
            ib->pos[i + 2*n] = order[i][1]%8;
            ib->seq_id[i]     = order[i][0];
            ib->seq_id_ptr[i] = &ib->seq_id[i];
        }
        ib->batch.n_tokens = n;
        ib->batch.embd     = ib->embd.data();
        ib->batch.pos      = ib->pos.data();
        ib->batch.n_seq_id = ib->n_seq_id.data();
        ib->batch.seq_id   = ib->seq_id_ptr.data();
        ib->batch.logits   = ib->logits.data();
        return ib;
    };

    auto decode = [n_vocab](llama_context * ctx, llama_batch batch) {
        GGML_ASSERT(llama_decode(ctx, batch) == 0);
        llama_synchronize(ctx);

        std::vector<float> result;
        result.reserve((size_t) batch.n_tokens*n_vocab);
        for (int32_t i = 0; i < batch.n_tokens; ++i) {
            const float * row = llama_get_logits_ith(ctx, i);
            GGML_ASSERT(row != nullptr);
            result.insert(result.end(), row, row + n_vocab);
        }
        return result;
    };

    // seq 1 is prefilled so the sequences own interleaved, unequal cell ranges in the unified cache
    std::vector<std::unique_ptr<image_batch>> steps;
    steps.push_back(make_batch({ { 1, 24, 0 } }));
    steps.push_back(make_batch({ { 0, 64, 0 }, { 1, 40, 3 } }));
    steps.push_back(make_batch({ { 1, 16, 8 }, { 0, 32, 8 } }));

    // (seq, pos) of the cells already in the cache, the batch tokens are appended per step
    std::vector<std::pair<llama_seq_id, llama_pos>> cells;

    for (const auto & step : steps) {
        observed.n_sparse = 0;
        observed.layers.clear();
        const auto actual   = decode(unified.second.get(), step->batch);
        const auto expected = decode(streams.second.get(), step->batch);
        const auto baseline = decode(dense.second.get(),   step->batch);

        // cells the causal mask allows: same sequence, position not after the token
        for (int32_t i = 0; i < step->batch.n_tokens; ++i) {
            cells.emplace_back(step->batch.seq_id[i][0], step->batch.pos[i]);
        }
        size_t n_causal = 0;
        for (int32_t i = 0; i < step->batch.n_tokens; ++i) {
            for (const auto & [seq, pos] : cells) {
                n_causal += seq == step->batch.seq_id[i][0] && pos <= step->batch.pos[i];
            }
        }
        const size_t n_dense = n_causal*observed.layers.size();

        // unified matches per-stream to ~1e-14
        GGML_ASSERT(nmse(actual, expected) < 1e-11);
        // the selection drops cells the causal mask allows and that reaches the logits;
        // how much it moves them depends on the weight draw, which differs per C++ stdlib
        GGML_ASSERT(!observed.layers.empty());
        GGML_ASSERT(observed.n_sparse > 0 && observed.n_sparse < n_dense);
        GGML_ASSERT(nmse(expected, baseline) > 0.0);
    }

    GGML_ASSERT(observed.top_k);

    printf("QSA unified multi-sequence test passed\n");
    return 0;
}

static void set_env_var(const char * name, const char * value) {
#ifdef _WIN32
    _putenv_s(name, value ? value : "");
#else
    if (value) {
        setenv(name, value, 1);
    } else {
        unsetenv(name);
    }
#endif
}

// sets a variable for the lifetime of the object and restores the previous value, or unsets it, afterwards
struct scoped_env_var {
    std::string name;
    bool        had_value = false;
    std::string previous;

    scoped_env_var(const char * var, const char * value) : name(var) {
        const char * current = std::getenv(var);
        had_value = current != nullptr;
        if (had_value) {
            previous = current;
        }
        set_env_var(var, value);
    }

    ~scoped_env_var() {
        set_env_var(name.c_str(), had_value ? previous.c_str() : nullptr);
    }
};

// A one-sequence cache in a non-unified context takes the QSA row lists by default: they must give the logits of the
// mask path (LLAMA_KV_ROWS_DISABLE), for a prompt and for single-token decode steps. A qwen4exp model without QSA
// layers keeps the dense mask. CPU only, so the result does not depend on which backends support the row lists.
static int test_qsa_one_seq_rows(size_t seed, float stdev) {
    struct observed_fattn {
        bool fattn = false; // a FLASH_ATTN_EXT node ran
        bool rows  = false; // one of them read K/V through a row list (src[5])
    };

    auto observe = [](ggml_tensor * tensor, bool ask, void * data) {
        auto & obs = *static_cast<observed_fattn *>(data);
        if (ask && tensor->op == GGML_OP_FLASH_ATTN_EXT) {
            obs.fattn = true;
            obs.rows |= tensor->src[5] != nullptr;
        }
        return false;
    };

    ggml_backend_dev_t cpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    GGML_ASSERT(cpu != nullptr);

    // top_k below the context so the indexer drops cells
    auto gguf_sparse = get_gguf_ctx(LLM_ARCH_QWEN4EXP, true);
    auto gguf_dense  = get_gguf_ctx(LLM_ARCH_QWEN4EXP, true);
    gguf_set_val_u32(gguf_sparse.get(), "qwen4exp.attention.indexer.top_k", 8);

    const uint32_t dense_ratios[] = { 0, 0 };
    gguf_set_arr_data(gguf_dense.get(), "qwen4exp.attention.compress_ratios", GGUF_TYPE_UINT32, dense_ratios, 2);

    observed_fattn obs_rows, obs_mask, obs_dense;

    auto rows = get_model_and_ctx(gguf_sparse.get(), nullptr, seed, stdev, { cpu }, LLAMA_SPLIT_MODE_LAYER,
            false, nullptr, 0, 1, false, observe, &obs_rows);
    set_env_var("LLAMA_KV_ROWS_DISABLE", "1");
    auto mask = get_model_and_ctx(gguf_sparse.get(), nullptr, seed, stdev, { cpu }, LLAMA_SPLIT_MODE_LAYER,
            false, nullptr, 0, 1, false, observe, &obs_mask);
    set_env_var("LLAMA_KV_ROWS_DISABLE", nullptr);
    auto dense = get_model_and_ctx(gguf_dense.get(), nullptr, seed, stdev, { cpu }, LLAMA_SPLIT_MODE_LAYER,
            false, nullptr, 0, 1, false, observe, &obs_dense);

    const uint32_t n_vocab  = llama_vocab_n_tokens(llama_model_get_vocab(rows.first.get()));
    const uint32_t n_prompt = 100; // two ubatches of 64: grouped lists, then a padded last group
    const uint32_t n_steps  = 4;   // single tokens: one list per token
    GGML_ASSERT(n_prompt + n_steps <= llama_n_ctx(rows.second.get()));

    const std::vector<llama_token> tokens = get_tokens(n_prompt + n_steps, n_vocab, seed);
    const std::vector<llama_token> prompt(tokens.begin(), tokens.begin() + n_prompt);

    auto step = [n_vocab](llama_context * ctx, llama_token token, llama_pos pos) {
        common_batch batch(ctx);
        batch.add(token, pos, 0, true);
        if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get())) {
            throw std::runtime_error("failed to decode a single token");
        }
        const float * logits = llama_get_logits_ith(ctx, 0);
        return std::vector<float>(logits, logits + n_vocab);
    };

    // the row lists sum the selected cells in cell order, like the mask path: same tolerance as the multi-sequence test
    GGML_ASSERT(nmse(get_logits(rows.first.get(), rows.second.get(), prompt),
                     get_logits(mask.first.get(), mask.second.get(), prompt)) < 1e-11);
    get_logits(dense.first.get(), dense.second.get(), prompt);

    for (uint32_t i = 0; i < n_steps; ++i) {
        const llama_token t = tokens[n_prompt + i];
        GGML_ASSERT(nmse(step(rows.second.get(), t, n_prompt + i), step(mask.second.get(), t, n_prompt + i)) < 1e-11);
        step(dense.second.get(), t, n_prompt + i);
    }

    GGML_ASSERT(obs_rows.fattn && obs_rows.rows);
    GGML_ASSERT(obs_mask.fattn && !obs_mask.rows);
    GGML_ASSERT(obs_dense.fattn && !obs_dense.rows);

    printf("QSA one-sequence row-list test passed\n");
    return 0;
}

// qwen4exp's dense QSA steps (graph cache entries, short sequences) skip the indexer query; a context with an eval
// callback (imatrix, llama-eval-callback) keeps it, so its single-token steps still compute and show indexer_q
static int test_qsa_dense_eval_cb(size_t seed, float stdev) {
    struct observed_indexer {
        bool q = false; // an indexer_q node was asked for
    };

    auto observe = [](ggml_tensor * tensor, bool ask, void * data) {
        auto & obs = *static_cast<observed_indexer *>(data);
        if (ask && std::strncmp(tensor->name, "indexer_q-", 10) == 0) {
            obs.q = true;
        }
        return false;
    };

    ggml_backend_dev_t cpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    GGML_ASSERT(cpu != nullptr);

    auto gguf_sparse = get_gguf_ctx(LLM_ARCH_QWEN4EXP, true);
    gguf_set_val_u32(gguf_sparse.get(), "qwen4exp.attention.indexer.top_k", 8);

    // the graph cache (on by default with Metal layers), whose schedulers alone take dense steps
    const char * prev = getenv("LLAMA_GRAPH_CACHE_TOKENS");
    const std::string prev_value = prev ? prev : "";
    set_env_var("LLAMA_GRAPH_CACHE_TOKENS", "64");
    observed_indexer obs;
    auto mc = get_model_and_ctx(gguf_sparse.get(), nullptr, seed, stdev, { cpu }, LLAMA_SPLIT_MODE_LAYER,
            false, nullptr, 0, 1, false, observe, &obs);
    set_env_var("LLAMA_GRAPH_CACHE_TOKENS", prev ? prev_value.c_str() : nullptr);

    const uint32_t n_vocab  = llama_vocab_n_tokens(llama_model_get_vocab(mc.first.get()));
    const uint32_t n_prompt = 3; // one pool at most: below the indexer's picks, so a step without the callback is dense
    const uint32_t n_steps  = 2;
    const std::vector<llama_token> tokens = get_tokens(n_prompt + n_steps, n_vocab, seed);
    get_logits(mc.first.get(), mc.second.get(), std::vector<llama_token>(tokens.begin(), tokens.begin() + n_prompt));

    for (uint32_t i = 0; i < n_steps; ++i) {
        obs.q = false;
        common_batch batch(mc.second.get());
        batch.add(tokens[n_prompt + i], n_prompt + i, 0, true);
        if (llama_process(mc.second.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get())) {
            throw std::runtime_error("failed to decode a single token");
        }
        if (!obs.q) {
            fprintf(stderr, "%s: single-token step %u skipped the indexer query under an eval callback\n", __func__, i);
            return 1;
        }
    }

    printf("QSA dense step eval callback test passed\n");
    return 0;
}

struct qsa_indexer_nodes {
    bool query = false;
    bool score = false;
    bool top_k = false;
    bool grouped = false;
    ggml_op selection = GGML_OP_NONE;
};

static bool observe_qsa_indexer(ggml_tensor * tensor, bool ask, void * data) {
    if (ask) {
        auto & nodes = *static_cast<qsa_indexer_nodes *>(data);
        nodes.query |= std::strncmp(tensor->name, "indexer_q-", 10) == 0;
        nodes.score |= tensor->op == GGML_OP_LIGHTNING_INDEXER;
        nodes.top_k |= tensor->op == GGML_OP_TOP_K;
        if (std::strncmp(tensor->name, "indexer_sel-", 12) == 0) {
            nodes.selection = tensor->op;
        }
        if (tensor->op == GGML_OP_TOP_K_ROWS && tensor->type == GGML_TYPE_I32) {
            nodes.grouped |= tensor->ne[1] < tensor->src[0]->ne[1];
        }
    }
    return false;
}


struct qsa_output_rows {
    std::string name;
    int64_t     rows = -1;
};

static bool observe_qsa_output_rows(ggml_tensor * tensor, bool ask, void * data) {
    auto & seen = *static_cast<qsa_output_rows *>(data);
    if (ask && seen.name == tensor->name) {
        seen.rows = tensor->ne[1];
    }
    return false;
}

static std::vector<uint8_t> qsa_seq_state(llama_context * ctx) {
    std::vector<uint8_t> state(llama_state_seq_get_size(ctx, 0));
    GGML_ASSERT(llama_state_seq_get_data(ctx, state.data(), state.size(), 0) == state.size());
    return state;
}

struct qsa_rows_step {
    uint32_t begin, end;
    std::vector<uint32_t> outputs;
};

static void decode_qsa_rows_step(llama_context * ctx, common_batch & batch, const std::vector<llama_token> & tokens,
        const qsa_rows_step & st) {
    batch.clear();
    for (uint32_t i = st.begin; i < st.end; ++i) {
        batch.add(tokens[i], i, 0, std::find(st.outputs.begin(), st.outputs.end(), i) != st.outputs.end());
    }
    GGML_ASSERT(llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0);
}

// pruning changes the row count, which can change a GEMM's reduction order (ARM: 3.7e-8 of the row's peak) and the
// flash attention kernel; a pruned logit may differ from its full-graph logit by this much of the reference row's peak
static constexpr float qsa_rows_max_rel_diff = 1e-6f;

static float finite_abs_peak(const float * x, uint32_t n) {
    float peak = 0.0f;
    for (uint32_t i = 0; i < n; ++i) {
        GGML_ASSERT(std::isfinite(x[i]));
        peak = std::max(peak, std::fabs(x[i]));
    }
    return peak;
}

// false if a difference exceeds the bound or is NaN
static bool all_within(const float * a, const float * b, uint32_t n, float bound) {
    for (uint32_t i = 0; i < n; ++i) {
        if (!(std::fabs(a[i] - b[i]) <= bound)) {
            return false;
        }
    }
    return true;
}

// a step whose rows are all outputs runs both graphs at the same width, so their logits must be byte-equal
static void assert_qsa_rows_logits(llama_context * pruned, llama_context * full, const qsa_rows_step & st, uint32_t n_vocab) {
    for (const uint32_t i : st.outputs) {
        const float * actual   = llama_get_logits_ith(pruned, i - st.begin);
        const float * expected = llama_get_logits_ith(full,   i - st.begin);
        GGML_ASSERT(actual && expected);
        const float peak = finite_abs_peak(expected, n_vocab);
        if (st.outputs.size() == st.end - st.begin) {
            GGML_ASSERT(std::memcmp(actual, expected, n_vocab*sizeof(float)) == 0);
        } else {
            GGML_ASSERT(all_within(actual, expected, n_vocab, qsa_rows_max_rel_diff*peak));
        }
    }
}

struct qsa_rows_pair {
    llama_context * pruned;
    llama_context * full;
    qsa_output_rows * pruned_rows;
    qsa_output_rows * full_rows;
};

static void run_qsa_rows_steps(const qsa_rows_pair & ctx, const std::vector<llama_token> & tokens,
        const std::vector<qsa_rows_step> & steps, uint32_t n_vocab) {
    common_batch pruned_batch(ctx.pruned), full_batch(ctx.full);
    for (const qsa_rows_step & st : steps) {
        ctx.pruned_rows->rows = ctx.full_rows->rows = -1;
        decode_qsa_rows_step(ctx.pruned, pruned_batch, tokens, st);
        decode_qsa_rows_step(ctx.full,   full_batch,   tokens, st);

        const int64_t n_tokens  = st.end - st.begin;
        const int64_t n_outputs = st.outputs.size();
        // the full graph attends for every token; the pruned one for the outputs, or for one row when there are none
        GGML_ASSERT(ctx.full_rows->rows == n_tokens);
        GGML_ASSERT(ctx.pruned_rows->rows == std::max<int64_t>(n_outputs, 1));
        GGML_ASSERT(qsa_seq_state(ctx.pruned) == qsa_seq_state(ctx.full));
        assert_qsa_rows_logits(ctx.pruned, ctx.full, st, n_vocab);
    }
}

// within the budget with two outputs, scored without outputs, scored with three, then one token that is all output
static std::vector<qsa_rows_step> qsa_rows_steps(uint32_t n_ubatch) {
    const uint32_t b = 16 + n_ubatch;
    const uint32_t e = 16 + 2*n_ubatch;
    return {
        {  0, 16,    { 3, 15 } },
        { 16, b,     {} },
        {  b, e,     { b + 5, b + n_ubatch/2 + 6, e - 1 } },
        {  e, e + 1, { e } },
    };
}

static void test_qsa_rows_selection(llama_model * model, uint32_t n_ubatch, ggml_op selection,
        const std::vector<llama_token> & tokens, const std::string & last_attn, uint32_t n_vocab) {
    set_env_var("LLAMA_KV_ROWS_DISABLE", selection == GGML_OP_TOP_K_ROWS ? nullptr : "1");
    set_env_var("LLAMA_TOP_K_MASK_DISABLE", selection == GGML_OP_CONT ? "1" : nullptr);

    llama_context_params params = llama_context_default_params();
    params.n_ctx = 4*n_ubatch;
    params.n_batch = params.n_ubatch = n_ubatch;
    params.n_threads = params.n_threads_batch = 2;
    params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    params.cb_eval = observe_qsa_output_rows;
    qsa_output_rows pruned_rows { last_attn }, full_rows { last_attn };
    params.cb_eval_user_data = &pruned_rows;
    llama_context_ptr pruned(llama_init_from_model(model, params));
    set_env_var("LLAMA_QSA_OUTPUT_ROWS_DISABLE", "1");
    params.cb_eval_user_data = &full_rows;
    llama_context_ptr full(llama_init_from_model(model, params));
    set_env_var("LLAMA_QSA_OUTPUT_ROWS_DISABLE", nullptr);
    set_env_var("LLAMA_KV_ROWS_DISABLE", nullptr);
    set_env_var("LLAMA_TOP_K_MASK_DISABLE", nullptr);
    GGML_ASSERT(pruned && full);

    run_qsa_rows_steps({ pruned.get(), full.get(), &pruned_rows, &full_rows }, tokens, qsa_rows_steps(n_ubatch), n_vocab);
}

// The last QSA layer attends for the output rows only: a ubatch without outputs leaves the same state, and the output
// rows keep their logits. LLAMA_QSA_OUTPUT_ROWS_DISABLE builds the full graph for reference.
static int test_qsa_output_rows(size_t seed, float stdev) {
    auto gguf = get_gguf_ctx(LLM_ARCH_QWEN4EXP, true);
    constexpr uint32_t pool_size    = 2;
    constexpr uint32_t token_budget = 32; // the first ubatch fits the budget (select all), the later ones score
    kv_writer writer(LLM_ARCH_QWEN4EXP, gguf.get());
    writer.add_kv(LLM_KV_ATTENTION_COMPRESS_RATIOS, std::vector<uint32_t>{ pool_size, pool_size });
    writer.add_kv(LLM_KV_ATTENTION_INDEXER_TOP_K, token_budget);

    ggml_backend_dev_t cpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    GGML_ASSERT(cpu != nullptr);
    auto model = get_model(gguf.get(), nullptr, seed, stdev, { cpu });
    const uint32_t n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model.get()));
    const std::string last_attn = "attn_pregate-" + std::to_string(llama_model_n_layer(model.get()) - 1);

    const uint32_t ubatches[] = { 32, 64 };
    const auto tokens = get_tokens(3*ubatches[1], n_vocab, seed);
    for (const uint32_t n_ubatch : ubatches) {
        for (ggml_op selection : { GGML_OP_TOP_K_ROWS, GGML_OP_TOP_K_MASK, GGML_OP_CONT }) {
            test_qsa_rows_selection(model.get(), n_ubatch, selection, tokens, last_attn, n_vocab);
        }
    }
    printf("QSA output rows test passed\n");
    return 0;
}

static void append_log_text(ggml_log_level, const char * text, void * user_data) {
    static_cast<std::string *>(user_data)->append(text);
}

// a ubatch below n_rs_seq + 2 lowers the rollback budget and says so
// Compare unequal verification widths against equal splits, including a partial
// prefill and a different rollback length for each active sequence. The next
// step checks the histories and the deferred base states of returning sequences.
static int test_qwen4_packed(size_t seed, float stdev) {
    auto gguf = get_gguf_ctx(LLM_ARCH_QWEN4EXP, true);
    ggml_backend_dev_t cpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    GGML_ASSERT(cpu != nullptr);
    auto model = get_model(gguf.get(), nullptr, seed, stdev, { cpu });
    const uint32_t vocab_size = llama_vocab_n_tokens(llama_model_get_vocab(model.get()));
    const auto tokens = get_tokens(512, vocab_size, seed);

    auto cp = llama_context_default_params();
    cp.n_ctx = 1024;
    cp.n_batch = cp.n_ubatch = 64;
    cp.n_seq_max = 4;
    cp.n_rs_seq = 7;
    cp.kv_unified = true;
    cp.n_threads = cp.n_threads_batch = 2;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;

    // the reserve graph does not size the recurrent and PLE state gathers for the cells moved between ubatches
    // (build_rs_inp_impl): the plan grows on the first steps
    auto allow_plan_growth = std::make_unique<scoped_env_var>("GGML_SCHED_DEBUG_REALLOC", "0");
    set_env_var("LLAMA_GDN_DEFERRED", "1");
    set_env_var("LLAMA_RS_RAGGED", "1");
    llama_context_ptr packed(llama_init_from_model(model.get(), cp));
    set_env_var("LLAMA_RS_RAGGED", "0");
    llama_context_ptr plain(llama_init_from_model(model.get(), cp));
    allow_plan_growth.reset();
    set_env_var("LLAMA_RS_RAGGED", nullptr);
    set_env_var("LLAMA_GDN_DEFERRED", nullptr);
    GGML_ASSERT(packed && plain);
    GGML_ASSERT(llama_get_memory(packed.get())->get_ragged());
    GGML_ASSERT(!llama_get_memory(plain.get())->get_ragged());

    struct request {
        llama_seq_id seq;
        int count;
        int rollback;
    };

    common_batch batch(packed.get()), reference(plain.get());
    llama_pos pos[4] = {};
    int generation = 0;
    int compared = 0;
    double worst = 0;
    auto step = [&](std::initializer_list<request> requests) {
        batch.clear();
        reference.clear();
        std::vector<int> outputs;
        int index = 0;
        for (const auto & req : requests) {
            const int seq = req.seq;
            for (int j = 0; j < req.count; ++j, ++index) {
                const bool output = req.count <= 8 || j == req.count - 1;
                const auto token = tokens[(pos[seq] + 61*seq + 29*generation) % tokens.size()];
                batch.add(token, pos[seq], seq, output);
                reference.add(token, pos[seq], seq, output);
                ++pos[seq];
                if (output) {
                    outputs.push_back(index);
                }
            }
        }
        GGML_ASSERT(llama_process(packed.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0);
        GGML_ASSERT(llama_process(plain.get(), LLAMA_PROCESS_TYPE_DECODE, reference.get()) == 0);
        for (int i : outputs) {
            const auto * a = llama_get_logits_ith(packed.get(), i);
            const auto * b = llama_get_logits_ith(plain.get(), i);
            GGML_ASSERT(a && b);
            const double nmse = ::nmse(std::vector<float>(a, a + vocab_size), std::vector<float>(b, b + vocab_size));
            GGML_ASSERT(nmse <= 1e-6);
            worst = std::max(worst, nmse);
            ++compared;
        }
        for (const auto & req : requests) {
            if (req.rollback) {
                pos[req.seq] -= req.rollback;
                const llama_pos start = pos[req.seq];
                GGML_ASSERT(llama_memory_seq_rm(llama_get_memory(packed.get()), req.seq, start, -1));
                GGML_ASSERT(llama_memory_seq_rm(llama_get_memory(plain.get()), req.seq, start, -1));
            }
        }
        ++generation;
    };

    step({ {0, 21, 0}, {1, 16, 0}, {2, 12, 0}, {3, 14, 0} });
    step({ {1, 1, 0}, {2, 5, 2}, {3, 7, 5} });
    step({ {0, 3, 1}, {2, 13, 0}, {1, 8, 7} });
    for (int i = 0; i < 4; ++i) {
        // Equal total token count, different internal offsets and lengths.
        step({ {3, 2, 1}, {0, 4, 1}, {1, 7, 5}, {2, 6, 1} });
        step({ {3, 8, 7}, {0, 2, 1}, {1, 6, 3}, {2, 3, 2} });
        step({ {3, 5, 3}, {1, 5, 2} });
    }
    step({ {3, 1, 0}, {2, 1, 0}, {1, 1, 0}, {0, 1, 0} });
    printf("Qwen4 packed rollback compared %d rows with worst NMSE %g\n", compared, worst);
    return 0;
}

static int test_rs_seq_cap(size_t seed, float stdev) {
    constexpr uint32_t n_rs_seq_requested = 7;
    constexpr uint32_t rs_seq_ubatch_margin = 2;
    const uint32_t ubatches[] = { 1, 2, 5, n_rs_seq_requested + rs_seq_ubatch_margin };

    auto gguf = get_gguf_ctx(LLM_ARCH_QWEN4EXP, true);
    ggml_backend_dev_t cpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    GGML_ASSERT(cpu != nullptr);
    auto model = get_model(gguf.get(), nullptr, seed, stdev, { cpu });

    for (const uint32_t n_ubatch : ubatches) {
        llama_context_params params = llama_context_default_params();
        params.n_ctx = 64;
        params.n_batch = params.n_ubatch = n_ubatch;
        params.n_rs_seq = n_rs_seq_requested;
        params.n_threads = params.n_threads_batch = 2;

        ggml_log_callback log_old_callback = nullptr;
        void *            log_old_data     = nullptr;
        llama_log_get(&log_old_callback, &log_old_data);
        std::string log_text;
        llama_log_set(append_log_text, &log_text);
        llama_context_ptr ctx(llama_init_from_model(model.get(), params));
        llama_log_set(log_old_callback, log_old_data);
        GGML_ASSERT(ctx);

        const uint32_t expected = n_ubatch > 1 ? std::min(n_rs_seq_requested, n_ubatch - rs_seq_ubatch_margin) : 0;
        GGML_ASSERT(llama_n_rs_seq(ctx.get()) == expected);
        GGML_ASSERT((strstr(log_text.c_str(), "n_rs_seq lowered") != nullptr) == (expected < n_rs_seq_requested));
    }
    return 0;
}

#ifdef LLAMA_TEST_INTERNALS
static bool idx_has_pitch(llama_context * ctx, uint32_t streams, size_t bytes) {
    const auto * mem = static_cast<llama_memory_hybrid_idx *>(llama_get_memory(ctx));
    const auto * idx = mem->get_mem_idx();
    GGML_ASSERT(idx && mem->get_kpool() == 4 && idx->get_n_stream() == streams);
    const auto layers = idx->get_layer_ids();
    GGML_ASSERT(!layers.empty());
    for (uint32_t il : layers) {
        const auto * k = idx->get_k_storage(il);
        if (k->nb[1] != bytes) {
            printf("stream count %u, indexer layer %u: expected pitch %zu B, got %zu B\n", streams, il, bytes, k->nb[1]);
            return false;
        }
    }
    return true;
}

static int test_idx_row_pad() {
    constexpr llama_pos prefix = 16; // four real pools compete for two slots
    constexpr size_t seed = 1234;
    constexpr float stdev = 0.1f;
    init_normal_pool(seed, stdev);
    auto meta = get_gguf_ctx(LLM_ARCH_QWEN4EXP, false);
    kv_writer(LLM_ARCH_QWEN4EXP, meta.get()).add_kv(LLM_KV_ATTENTION_INDEXER_TOP_K, 8u);
    auto model = get_model(meta.get(), nullptr, seed, stdev, {});
    const uint32_t vocab = llama_vocab_n_tokens(llama_model_get_vocab(model.get()));
    qsa_indexer_nodes nodes;

    auto context = [&](llama_model * m, uint32_t streams, bool pad) {
        auto cp = llama_context_default_params();
        cp.n_ctx = 256*streams;
        cp.n_seq_max = streams;
        cp.kv_unified = false;
        cp.n_batch = cp.n_ubatch = 32;
        cp.n_threads = cp.n_threads_batch = 1;
        cp.type_k = GGML_TYPE_F16;
        cp.cb_eval = observe_qsa_indexer;
        cp.cb_eval_user_data = &nodes;
        set_env_var("LLAMA_IDX_ROW_PAD", pad ? nullptr : "0");
        llama_context_ptr ctx(llama_init_from_model(m, cp));
        GGML_ASSERT(ctx);
        return ctx;
    };
    auto decode = [&](llama_context * ctx, llama_pos begin, llama_pos end, uint32_t streams, llama_seq_id first_seq = 0) {
        common_batch batch(ctx);
        for (uint32_t s = 0; s < streams; ++s) {
            for (llama_pos p = begin; p < end; ++p) {
                batch.add(1 + 32*s + p, p, first_seq + s, true);
            }
        }
        nodes = {};
        GGML_ASSERT(llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0);
        GGML_ASSERT(nodes.score && nodes.top_k);
    };
    auto save = [](llama_context * ctx) {
        std::vector<uint8_t> bytes(llama_state_get_size(ctx));
        GGML_ASSERT(!bytes.empty() && llama_state_get_data(ctx, bytes.data(), bytes.size()) == bytes.size());
        return bytes;
    };
    auto same_logits = [&](llama_context * a, llama_context * b, uint32_t rows) {
        for (uint32_t i = 0; i < rows; ++i) {
            const float * x = llama_get_logits_ith(a, i);
            const float * y = llama_get_logits_ith(b, i);
            GGML_ASSERT(x && y && finite_abs_peak(y, vocab) > 0);
            if (std::memcmp(x, y, vocab*sizeof(float)) != 0) {
                return false;
            }
        }
        return true;
    };
    bool ok = true;
    auto check = [&](const char * name, bool pass) {
        printf("%s: %s\n", name, pass ? "PASS" : "FAIL");
        ok &= pass;
    };

    for (const uint32_t streams : { 1u, 2u }) {
        auto off = context(model.get(), streams, false);
        auto on  = context(model.get(), streams, true);
        const bool pitch_off = idx_has_pitch(off.get(), streams, 512);
        const bool pitch_on  = idx_has_pitch(on.get(),  streams, 576);
        decode(off.get(), 0, prefix, streams);
        decode(on.get(),  0, prefix, streams);
        const auto bytes_off = save(off.get());
        const auto bytes_on  = save(on.get());
        printf("%u stream(s), full state: pad off %zu B, pad on %zu B\n", streams, bytes_off.size(), bytes_on.size());
        decode(off.get(), prefix, prefix + 1, streams);
        decode(on.get(),  prefix, prefix + 1, streams);
        const bool layouts_match = bytes_off == bytes_on && same_logits(off.get(), on.get(), streams);

        auto restore = [&](const std::vector<uint8_t> & bytes, bool pad) {
            auto ctx = context(model.get(), streams, pad);
            GGML_ASSERT(llama_state_set_data(ctx.get(), bytes.data(), bytes.size()) == bytes.size());
            decode(ctx.get(), prefix, prefix + 1, streams);
            return ctx;
        };
        auto restored = restore(bytes_on, true);
        const bool restored_pitch = idx_has_pitch(restored.get(), streams, 576);
        const bool roundtrip = pitch_on && restored_pitch && same_logits(restored.get(), on.get(), streams);
        if (streams == 1) {
            check("(a) padded round trip", roundtrip);
            auto off_to_on = restore(bytes_off, true);
            auto on_to_off = restore(bytes_on, false);
            check("(b) both cross-format directions", pitch_off && pitch_on && layouts_match &&
                    idx_has_pitch(off_to_on.get(), streams, 576) && idx_has_pitch(on_to_off.get(), streams, 512) &&
                    same_logits(off_to_on.get(), off.get(), streams) && same_logits(on_to_off.get(), on.get(), streams));
        } else {
            check("(d) padded two-stream round trip", roundtrip && layouts_match);
            auto mem = llama_get_memory(restored.get());
            GGML_ASSERT(llama_memory_seq_rm(mem, 1, -1, -1));
            llama_memory_seq_cp(mem, 0, 1, -1, -1);
            GGML_ASSERT(llama_memory_seq_token_count(mem, 1) == prefix + 1);
            GGML_ASSERT(llama_memory_seq_rm(mem, 1, 2, 4));
            GGML_ASSERT(llama_memory_seq_token_count(mem, 1) == prefix - 1);
            GGML_ASSERT(llama_memory_seq_token_count(mem, 0) == prefix + 1);
            // The oracle never restored or copied: apply the same interior removal to its original sequence.
            GGML_ASSERT(llama_memory_seq_rm(llama_get_memory(off.get()), 0, 2, 4));
            decode(off.get(),      prefix + 1, prefix + 2, 1, 0);
            decode(restored.get(), prefix + 1, prefix + 2, 1, 1);
            check("(c) copied and shortened restored sequence", pitch_off && restored_pitch && same_logits(restored.get(), off.get(), 1));
        }
    }
    auto glm_meta = get_gguf_ctx(LLM_ARCH_GLM5_NEXT, true);
    auto glm = get_model(glm_meta.get(), nullptr, seed, stdev, {});
    auto glm_ctx = context(glm.get(), 1, true);
    check("(e) smallest pad and GLM5 exclusion", llama_idx_row_pad(512, 4, 2) == 32 &&
            llama_idx_row_pad(576, 4, 2) == 0 && llama_idx_row_pad(512, 1, 2) == 0 &&
            llama_idx_row_pad(512, 2, 2) == 64 && idx_has_pitch(glm_ctx.get(), 1, 768));
    return ok ? 0 : 1;
}
#endif

static int test_backends(const std::string & arch_filter, const size_t seed, const float stdev, const int verbosity, const char * target_backend) {
    struct user_data_t {
        struct {
            ggml_log_callback callback;
            void * user_data;
        } log_old;

        int verbosity;

        user_data_t(int verbosity) : verbosity(verbosity) {
            llama_log_get(&log_old.callback, &log_old.user_data);
        }
    };
    user_data_t ud(verbosity);

    llama_log_set([](ggml_log_level level, const char * text, void * user_data) {
        const user_data_t * ud = (const user_data_t *) user_data;
        int verbosity = common_log_get_verbosity(level);
        if (verbosity <= ud->verbosity) {
            ud->log_old.callback(level, text, ud->log_old.user_data);
        }
    }, &ud);

    const std::vector<llama_token> tokens = get_tokens(128, 128, seed);

    struct device_config {
        std::vector<ggml_backend_dev_t> devs;
        std::string                     label;
        llama_split_mode                split_mode;
        bool                            host_experts; // keep the experts in host memory, see host_experts_test
        size_t                          moe_cache_size;

        device_config(std::vector<ggml_backend_dev_t> devs, std::string name, llama_split_mode split_mode, bool host_experts = false, size_t moe_cache_size = 0)
            : devs(std::move(devs)), label(std::move(name)), split_mode(split_mode), host_experts(host_experts), moe_cache_size(moe_cache_size) {}
    };

    const llama_model_tensor_buft_override host_experts_overrides[] = {
        { LLM_FFN_EXPS_REGEX, ggml_backend_cpu_buffer_type() },
        { nullptr, nullptr },
    };

    std::vector<device_config> dev_configs;
    size_t max_device_label_length = 4;
    {
        std::vector<ggml_backend_dev_t> devices_meta;
        {
            const size_t device_count = ggml_backend_dev_count();
            for (size_t i = 0; i < device_count; i++) {
                ggml_backend_dev_t dev = ggml_backend_dev_get(i);
                if (target_backend != nullptr && strcmp(target_backend, ggml_backend_dev_name(dev)) != 0) {
                    continue;
                }
                dev_configs.emplace_back(std::vector<ggml_backend_dev_t>{dev}, get_device_label(dev), LLAMA_SPLIT_MODE_LAYER);
                max_device_label_length = std::max(max_device_label_length, dev_configs.back().label.length());

                // cpu-based devices cannot be used in tensor split mode
                if (ggml_backend_dev_buffer_type(dev) != ggml_backend_cpu_buffer_type()) {
                    devices_meta.push_back(dev);
                }
            }
        }

        if (target_backend == nullptr) {
            dev_configs.emplace_back(devices_meta, "Meta", LLAMA_SPLIT_MODE_TENSOR);
        }

        // the ops that use the experts are offloaded to the first device and the scheduler copies the used experts
        if (!devices_meta.empty()) {
            dev_configs.emplace_back(devices_meta, "Host experts", LLAMA_SPLIT_MODE_LAYER, true);
            max_device_label_length = std::max(max_device_label_length, dev_configs.back().label.length());
        }

        // the ops that use the host experts run on a GPU and read the experts from a cache
        // the cache has only a few slots (4 for 288 KiB experts), so the experts are evicted and uploaded again
        if (!devices_meta.empty()) {
            const enum ggml_backend_dev_type type = ggml_backend_dev_type(devices_meta[0]);
            if (type == GGML_BACKEND_DEVICE_TYPE_GPU || type == GGML_BACKEND_DEVICE_TYPE_IGPU) {
                dev_configs.emplace_back(std::vector<ggml_backend_dev_t>{devices_meta[0]}, "MoE cache", LLAMA_SPLIT_MODE_LAYER, true, 1536*1024);
                max_device_label_length = std::max(max_device_label_length, dev_configs.back().label.length());
                // each GPU caches the layers assigned to it
                if (devices_meta.size() > 1) {
                    dev_configs.emplace_back(devices_meta, "MoE cache, layer split", LLAMA_SPLIT_MODE_LAYER, true, 1536*1024);
                    max_device_label_length = std::max(max_device_label_length, dev_configs.back().label.length());
                }
            }
        }
    }

    size_t max_arch_name_length = 0;
    for (const llm_arch & arch : llama_arch_all()) {
        max_arch_name_length = std::max(max_arch_name_length, strlen(llama_arch_name(arch)));
    }

    const std::string template_header  = std::string("|%" + std::to_string(max_arch_name_length) + "s|%") + std::to_string(max_device_label_length) + "s|%6s|%15s|%9s|%15s|\n";
    const std::string template_row_cfg = std::string("|%" + std::to_string(max_arch_name_length) + "s|%") + std::to_string(max_device_label_length) + "s|%6s|";
    const std::string template_row_res = "%15s %10s|%20s|%15s %10s|\n";

    bool all_ok = true;
    size_t n_tests = 0;
    size_t n_failed = 0;
    common_log_flush(common_log_main());
    LOG(template_header.c_str(), "Model arch.", "Device", "Config", "NMSE vs. CPU", "Roundtrip", "Mixed batch");
    LOG("|");
    for (size_t i = 0; i < max_arch_name_length; i++) {
        LOG("-");
    }
    LOG("|");
    for (size_t i = 0; i < max_device_label_length; i++) {
        LOG("-");
    }
    LOG("|------|---------------|---------|---------------|\n");
    for (const llm_arch & arch : llama_arch_all()) {
        if (arch == LLM_ARCH_UNKNOWN) {
            continue;
        }
        if (!arch_matches(arch_filter, arch)) {
            continue;
        }
        if (arch == LLM_ARCH_EAGLE3 || arch == LLM_ARCH_DFLASH || arch == LLM_ARCH_GEMMA4_ASSISTANT) {
            continue;
        }

        const bool encode = arch == LLM_ARCH_T5 || arch == LLM_ARCH_COHERE_ASR_V2 || arch == LLM_ARCH_DREAM || arch == LLM_ARCH_LLADA || arch == LLM_ARCH_LLADA_MOE || arch == LLM_ARCH_RND1;
        for (bool moe : {false, true}) {
            if (moe && !moe_implemented(arch)) {
                continue;
            }
            if (!moe && moe_mandatory(arch)) {
                continue;
            }
            const std::string config_name = moe ? "MoE" : "Dense";
            gguf_context_ptr gguf_ctx = get_gguf_ctx(arch, moe);
            if (arch == LLM_ARCH_BAILINGMOE3) {
                GGML_ASSERT(gguf_remove_key(gguf_ctx.get(), "bailingmoe3.kda.safe_gate") >= 0);
            }
            std::pair<llama_model_ptr, llama_context_ptr> model_and_ctx_cpu;
            std::vector<float> logits_cpu;
            for (device_config & dc : dev_configs) {
                if (dc.host_experts && (!moe || !host_experts_test(arch))) {
                    continue;
                }
                const llama_model_tensor_buft_override * overrides = dc.host_experts ? host_experts_overrides : nullptr;

                // print test config first; should anything fail during model loading or inference, at least we know which test case caused it
                LOG(template_row_cfg.c_str(), llama_arch_name(arch), dc.label.c_str(), config_name.c_str());
                fflush(stdout);

                std::pair<llama_model_ptr, llama_context_ptr> model_and_ctx_dev;
                std::vector<float> logits_dev;
                std::string status_nmse      = "\033[1;33mSKIP\033[0m";
                std::string status_roundtrip = "\033[1;33mSKIP\033[0m";
                std::string status_mixed     = "\033[1;33mSKIP\033[0m";
                char nmse_str[12] = {0};
                char mixed_str[12] = {0};

                // GLM5 query and indexer head counts are not divisible by three.
                const bool unsupported_glm5_split =
                    arch == LLM_ARCH_GLM5_NEXT && dc.split_mode == LLAMA_SPLIT_MODE_TENSOR && dc.devs.size() == 3;
                bool skip = !arch_supported(arch) || (dc.split_mode == LLAMA_SPLIT_MODE_TENSOR && dc.devs.empty()) || unsupported_glm5_split;
                bool test_executed = false;
                bool test_ok = true;
                if (!skip) {
                    if (logits_cpu.empty()) {
                        model_and_ctx_cpu = get_model_and_ctx(gguf_ctx.get(), nullptr, seed, stdev, {}, LLAMA_SPLIT_MODE_LAYER, encode);
                        logits_cpu = get_logits(model_and_ctx_cpu.first.get(), model_and_ctx_cpu.second.get(), tokens, encode);
                        if (arch == LLM_ARCH_DEEPSEEK4) {
                            GGML_ASSERT(llama_memory_seq_rm(
                                    llama_get_memory(model_and_ctx_cpu.second.get()), 0, -1, -1));
                        }
                    }
                    if (dc.split_mode != LLAMA_SPLIT_MODE_TENSOR || llama_arch_supports_sm_tensor(arch)) {
                        test_executed = true;
                        model_and_ctx_dev = get_model_and_ctx(gguf_ctx.get(), nullptr, seed, stdev, dc.devs, dc.split_mode, encode, overrides, dc.moe_cache_size);
                        logits_dev = get_logits(model_and_ctx_dev.first.get(), model_and_ctx_dev.second.get(), tokens, encode);
                        if (arch == LLM_ARCH_DEEPSEEK4) {
                            GGML_ASSERT(llama_memory_seq_rm(
                                    llama_get_memory(model_and_ctx_dev.second.get()), 0, -1, -1));
                        }
                        const double nmse_val = nmse(logits_cpu, logits_dev);
                        snprintf(nmse_str, sizeof(nmse_str), "(%.2e)", nmse_val);
                        status_nmse = "\033[1;32mOK\033[0m";
                        if (nmse_val > 1e-4) {
                            test_ok = false;
                            status_nmse = "\033[1;31mFAIL\033[0m";
                        }

                        // chunked decode matches a single batch only with causal attention over a memory
                        llama_context * lctx_dev = model_and_ctx_dev.second.get();
                        if (!encode && llama_get_memory(lctx_dev) != nullptr) {
                            std::vector<float> embd_mixed((size_t) llama_model_n_embd_inp(model_and_ctx_dev.first.get())*tokens.size()/4);
                            std::mt19937 gen(seed);
                            std::normal_distribution<float> dis(0.0f, stdev);
                            for (float & v : embd_mixed) {
                                v = dis(gen);
                            }
                            std::vector<float> logits_mixed;
                            std::vector<float> logits_chunks;
                            if (llama_arch_supports_mixed_batch(arch)) {
                                if (get_logits_mixed(model_and_ctx_dev.first.get(), lctx_dev, tokens, embd_mixed, false, logits_chunks) != 0 ||
                                    get_logits_mixed(model_and_ctx_dev.first.get(), lctx_dev, tokens, embd_mixed, true,  logits_mixed)  != 0) {
                                    throw std::runtime_error("failed to decode mixed batch");
                                }
                                const double nmse_mixed = nmse(logits_chunks, logits_mixed);
                                snprintf(mixed_str, sizeof(mixed_str), "(%.2e)", nmse_mixed);
                                status_mixed = "\033[1;32mOK\033[0m";
                                if (nmse_mixed > 1e-4) {
                                    test_ok = false;
                                    status_mixed = "\033[1;31mFAIL\033[0m";
                                }
                            } else {
                                // must be rejected as an invalid batch, mute the expected error log
                                ud.verbosity = LOG_LEVEL_OUTPUT;
                                const int32_t err = get_logits_mixed(model_and_ctx_cpu.first.get(), model_and_ctx_cpu.second.get(), tokens, embd_mixed, true, logits_mixed);
                                ud.verbosity = verbosity;
                                if (err != -1) {
                                    test_ok = false;
                                    status_mixed = "\033[1;31mFAIL\033[0m";
                                }
                            }
                        }

                        // runs after the mixed batch check, as it leaves the context with non-causal attention
                        if (!encode && !check_causal_attn_toggle(model_and_ctx_dev.first.get(), model_and_ctx_dev.second.get(), tokens)) {
                            if (test_ok) {
                                status_nmse = "\033[1;31mFAIL\033[0m (toggle)";
                            }
                            test_ok = false;
                        }

                        // the k-pool layout is updated in place when drafts are rejected
                        // TODO: the meta backend aborts with n_rs_seq > 0 (view of permuted tensor not implemented)
                        if ((arch == LLM_ARCH_QWEN4EXP || arch == LLM_ARCH_GLM5_NEXT) && dc.split_mode != LLAMA_SPLIT_MODE_TENSOR) {
                            const double nmse_rollback = check_draft_rollback(model_and_ctx_dev.first.get(), tokens, logits_dev);
                            if (!(nmse_rollback <= 1e-4)) {
                                if (test_ok) {
                                    status_nmse = "\033[1;31mFAIL\033[0m (rollback)";
                                }
                                test_ok = false;
                            }
                        }
                    }

                    if (llama_arch_supports_save(arch) && dc.split_mode != LLAMA_SPLIT_MODE_TENSOR) {
                        test_executed = true;
                        GGML_ASSERT(model_and_ctx_dev.first && model_and_ctx_dev.second);
                        // FIXME: when adding a tensor to a gguf_context a copy is made, this changes the pointer which the meta backend
                        //     in turn uses to map the tensors to their simple equivalents - this is fundamentally incompatible
                        const std::string path = get_tmp_gguf_path();
                        llama_model_save_to_file(model_and_ctx_dev.first.get(), path.c_str());
                        FILE * file = fopen(path.c_str(), "rb");
                        GGML_ASSERT(file != nullptr);

                        {
                            auto model_and_ctx_roundtrip = get_model_and_ctx(nullptr, file, seed, stdev, dc.devs, dc.split_mode, encode, overrides, dc.moe_cache_size);
                            const std::vector<float> logits_roundtrip = get_logits(
                                model_and_ctx_roundtrip.first.get(), model_and_ctx_roundtrip.second.get(), tokens, encode);
                            status_roundtrip = "\033[1;32mOK\033[0m";
                            GGML_ASSERT(logits_roundtrip.size() == logits_dev.size());
                            for (size_t i = 0; i < logits_roundtrip.size(); i++) {
                                if (logits_roundtrip[i] != logits_dev[i]) {
                                    test_ok = false;
                                    status_roundtrip = "\033[1;31mFAIL\033[0m";
                                    break;
                                }
                            }
                        }

                        fclose(file);
                        std::filesystem::remove(path);
                    }
                }

                if (test_executed) {
                    n_tests++;
                    if (!test_ok) {
                        n_failed++;
                        all_ok = false;
                    }
                }

                // log the results for this test case
                LOG(template_row_res.c_str(), status_nmse.c_str(), nmse_str, status_roundtrip.c_str(), status_mixed.c_str(), mixed_str);
            }
        }
    }

    if (n_tests == 0) {
        LOG("Summary: no tests executed\n");
    } else if (n_failed == 0) {
        LOG("Summary: all %zu test(s) passed\n", n_tests);
    } else {
        LOG("Summary: %zu test(s) executed, %zu failed\n", n_tests, n_failed);
    }

    llama_log_set(ud.log_old.callback, ud.log_old.user_data);
    return all_ok ? 0 : 1;
}

struct kv_shift_move {
    llama_pos p0;
    llama_pos p1;
    llama_pos delta;
};

static void decode_range(llama_context * lctx, const llama_token * tokens, uint32_t n_tokens, llama_pos pos0, llama_seq_id seq_id, bool output) {
    common_batch batch(lctx);
    for (uint32_t i = 0; i < n_tokens; i++) {
        batch.add(tokens[i], pos0 + i, seq_id, output || i == n_tokens - 1);
    }
    if (llama_process(lctx, LLAMA_PROCESS_TYPE_DECODE, batch.get())) {
        throw std::runtime_error("failed to decode batch");
    }
}

// the raw attention scores of each layer are linear in K, unlike the logits they do not depend on how sharp the attention is
struct kq_capture {
    bool active = false;
    std::vector<std::pair<std::string, std::vector<float>>> data;
};

// the scores are compared cell by cell, so the cells of the probe must match: prefix and probe fit in the SWA window,
// otherwise the probe can reuse a masked SWA cell in one run and not in the other
static bool kq_capture_cb(struct ggml_tensor * t, bool ask, void * user_data) {
    kq_capture * cap = (kq_capture *) user_data;
    const char * name = ggml_get_name(t);
    const bool want = cap->active && t->type == GGML_TYPE_F32 && ggml_is_contiguous(t) &&
        (strncmp(name, "kq-", 3) == 0 || strncmp(name, "indexer_kq-", 11) == 0 || strncmp(name, "indexer_score-", 14) == 0);
    if (ask) {
        return want;
    }
    if (want) {
        std::vector<float> buf(ggml_nelements(t));
        ggml_backend_tensor_get(t, buf.data(), 0, ggml_nbytes(t));
        auto it = std::find_if(cap->data.begin(), cap->data.end(), [&](const auto & e) { return e.first == name; });
        if (it == cap->data.end()) {
            cap->data.emplace_back(name, std::move(buf));
        } else {
            it->second = std::move(buf);
        }
    }
    return true;
}

struct kq_diff {
    double      worst = 0.0;
    std::string first_bad; // first tensor above the threshold, later layers can inherit its error through Q
    std::string bad;       // all tensors above the threshold, with their nmse
};

static kq_diff compare_kq(const std::vector<std::pair<std::string, std::vector<float>>> & ref,
                          const std::vector<std::pair<std::string, std::vector<float>>> & cur, double thold) {
    if (ref.size() != cur.size()) {
        throw std::runtime_error("kq tensor count mismatch");
    }
    kq_diff res;
    for (size_t i = 0; i < ref.size(); i++) {
        if (ref[i].first != cur[i].first || ref[i].second.size() != cur[i].second.size()) {
            throw std::runtime_error("kq tensor mismatch: " + ref[i].first);
        }
        double mse_a_b = 0.0;
        double mse_a_0 = 0.0;
        for (size_t j = 0; j < ref[i].second.size(); j++) {
            const double a = ref[i].second[j];
            const double b = cur[i].second[j];
            // masked rows may hold -inf in both
            if (!std::isfinite(a) && a == b) {
                continue;
            }
            mse_a_b += (a - b)*(a - b);
            mse_a_0 += a*a;
        }
        const double val = mse_a_b == 0.0 ? 0.0 : mse_a_0 == 0.0 ? INFINITY : mse_a_b/mse_a_0;
        res.worst = std::max(res.worst, std::isnan(val) ? INFINITY : val);
        if (!(val <= thold)) {
            if (res.first_bad.empty()) {
                res.first_bad = ref[i].first;
            }
            char buf[64];
            snprintf(buf, sizeof(buf), " %s=%.1e", ref[i].first.c_str(), val);
            res.bad += buf;
        }
    }
    return res;
}

// decodes the prefix at pos_prefix, applies each step of moves with its own K-shift and returns the logits of the probe at pos_probe
static std::vector<float> get_logits_kv_shift(
        llama_model * model, llama_context * lctx, kq_capture & cap, const std::vector<llama_token> & prefix, const std::vector<llama_token> & probe,
        llama_pos pos_prefix, const std::vector<std::vector<kv_shift_move>> & steps, llama_pos pos_probe) {
    const uint32_t n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
    llama_memory_t mem = llama_get_memory(lctx);

    cap.data.clear();
    llama_memory_clear(mem, true);
    decode_range(lctx, prefix.data(), prefix.size(), pos_prefix, 0, false);

    for (size_t i = 0; i < steps.size(); i++) {
        for (const kv_shift_move & mv : steps[i]) {
            llama_memory_seq_add(mem, 0, mv.p0, mv.p1, mv.delta);
        }
        // there is no public API to apply a pending shift, a decode of a throwaway token in seq 1 does it
        if (i + 1 < steps.size()) {
            decode_range(lctx, probe.data(), 1, 0, 1, false);
            llama_memory_seq_rm(mem, 1, -1, -1);
        }
    }

    cap.active = true;
    decode_range(lctx, probe.data(), probe.size(), pos_probe, 0, true);
    cap.active = false;

    std::vector<float> ret;
    ret.reserve(probe.size()*n_vocab);
    for (uint32_t i = 0; i < probe.size(); i++) {
        const float * logits_ith = llama_get_logits_ith(lctx, i);
        ret.insert(ret.end(), logits_ith, logits_ith + n_vocab);
    }
    return ret;
}

// a K-shift is correct if decoding at [d, d+n) and shifting by -d gives the same probe logits as decoding at [0, n)
static int test_kv_shift(const std::string & arch_filter, const size_t seed, const float stdev, const int verbosity) {
    struct user_data_t {
        struct {
            ggml_log_callback callback;
            void * user_data;
        } log_old;

        int verbosity;

        user_data_t(int verbosity) : verbosity(verbosity) {
            llama_log_get(&log_old.callback, &log_old.user_data);
        }
    };
    user_data_t ud(verbosity);

    llama_log_set([](ggml_log_level level, const char * text, void * user_data) {
        const user_data_t * ud = (const user_data_t *) user_data;
        int verbosity = common_log_get_verbosity(level);
        if (verbosity <= ud->verbosity) {
            ud->log_old.callback(level, text, ud->log_old.user_data);
        }
    }, &ud);

    // n_prefix + n_probe stays below the fixture SWA window (n_ctx/8 = 32)
    const uint32_t  n_prefix = 20;
    const uint32_t  n_probe  = 8;
    const llama_pos d        = 64;
    const llama_pos gap      = 4;

    const std::vector<llama_token> tokens = get_tokens(n_prefix + n_probe, 128, seed);
    const std::vector<llama_token> prefix(tokens.begin(), tokens.begin() + n_prefix);
    const std::vector<llama_token> probe (tokens.begin() + n_prefix, tokens.end());

    const std::vector<std::vector<kv_shift_move>> steps_shift  = { { { d, d + (llama_pos) n_prefix, -d } } };
    const std::vector<std::vector<kv_shift_move>> steps_shift2 = { { { d, d + (llama_pos) n_prefix, -d/2 } }, { { d/2, d/2 + (llama_pos) n_prefix, -d/2 } } };
    // control: the second half of the prefix ends up gap positions too far, which tells if the probe is sensitive to K positions at all
    const std::vector<std::vector<kv_shift_move>> steps_ctrl   = { {
        { d,                           d + (llama_pos) n_prefix/2, -d       },
        { d + (llama_pos) n_prefix/2,  d + (llama_pos) n_prefix,   -d + gap },
    } };

    size_t max_arch_name_length = 0;
    for (const llm_arch & arch : llama_arch_all()) {
        max_arch_name_length = std::max(max_arch_name_length, strlen(llama_arch_name(arch)));
    }
    const std::string template_row = "|%" + std::to_string(max_arch_name_length) + "s|%6s|%10s|%10s|%10s|%10s|%s\n";

    size_t n_tests  = 0;
    size_t n_failed = 0;
    common_log_flush(common_log_main());
    LOG(template_row.c_str(), "Model arch.", "Config", "Shift kq", "Shift2 kq", "Logits", "Control kq", "Status");

    for (const llm_arch & arch : llama_arch_all()) {
        if (arch == LLM_ARCH_UNKNOWN || !arch_matches(arch_filter, arch) || !arch_supported(arch)) {
            continue;
        }
        if (arch == LLM_ARCH_EAGLE3 || arch == LLM_ARCH_DFLASH || arch == LLM_ARCH_GEMMA4_ASSISTANT) {
            continue;
        }
        const bool encode = arch == LLM_ARCH_T5 || arch == LLM_ARCH_COHERE_ASR_V2 || arch == LLM_ARCH_DREAM || arch == LLM_ARCH_LLADA || arch == LLM_ARCH_LLADA_MOE || arch == LLM_ARCH_RND1;
        if (encode) {
            continue;
        }
        for (bool moe : {false, true}) {
            if (moe && !moe_implemented(arch)) {
                continue;
            }
            if (!moe && moe_mandatory(arch)) {
                continue;
            }
            const char * config_name = moe ? "MoE" : "Dense";

            // the attention scale depends on the absolute position, so the hidden states of the prefix do too
            const double thold = arch == LLM_ARCH_MISTRAL_LARGE4 ? 1e-4 : 1e-6;

            // at least 4 layers, so that "every 4th layer" patterns (NoPE, full attention) are covered
            // exaone4 is SWA only with 64 layers, smallthinker always ropes with 4
            const uint32_t n_layer_min = arch == LLM_ARCH_EXAONE4 ? 64 : arch == LLM_ARCH_SMALLTHINKER ? 8 : 4;
            gguf_context_ptr gguf_ctx = get_gguf_ctx(arch, moe, n_layer_min);
            // different bases, so that a shift using the wrong one is caught
            gguf_set_val_f32(gguf_ctx.get(), llama_arch_kv_name(arch, LLM_KV_ROPE_FREQ_BASE).c_str(),     20000.0f);
            gguf_set_val_f32(gguf_ctx.get(), llama_arch_kv_name(arch, LLM_KV_ROPE_FREQ_BASE_SWA).c_str(), 10000.0f);
            if (arch == LLM_ARCH_BAILINGMOE3) {
                GGML_ASSERT(gguf_remove_key(gguf_ctx.get(), "bailingmoe3.kda.safe_gate") >= 0);
            }

            llama_model_ptr model;
            try {
                model = get_model(gguf_ctx.get(), nullptr, seed, stdev, {});
            } catch (const std::exception & err) {
                LOG(template_row.c_str(), llama_arch_name(arch), config_name, "", "", "", "", "\033[1;31mERROR\033[0m (model load)");
                n_tests++;
                n_failed++;
                continue;
            }
            // absolute position embeddings are not translation invariant, the comparison does not hold
            if (llama_model_rope_type(model.get()) == LLAMA_ROPE_TYPE_NONE) {
                LOG(template_row.c_str(), llama_arch_name(arch), config_name, "", "", "", "", "\033[1;33mSKIP\033[0m (no rope)");
                continue;
            }

            LOG("|%*s|%6s|", (int) max_arch_name_length, llama_arch_name(arch), config_name);
            fflush(stdout);

            llama_context_params ctx_params = llama_context_default_params();
            ctx_params.n_ctx           = 0;
            ctx_params.n_threads       = 4;
            ctx_params.n_threads_batch = 4;
            ctx_params.n_seq_max       = 2;
            ctx_params.kv_unified      = true;
            ctx_params.type_k          = GGML_TYPE_F32;
            ctx_params.type_v          = GGML_TYPE_F32;
            ctx_params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
            // differs from the SWA default, so that a shift using the wrong scale is caught
            ctx_params.rope_scaling_type = LLAMA_ROPE_SCALING_TYPE_LINEAR;
            ctx_params.rope_freq_scale   = 0.5f;
            kq_capture cap;
            ctx_params.cb_eval           = kq_capture_cb;
            ctx_params.cb_eval_user_data = &cap;

            ud.verbosity = LOG_LEVEL_OUTPUT;
            llama_context_ptr lctx(llama_init_from_model(model.get(), ctx_params));
            ud.verbosity = verbosity;
            if (!lctx) {
                LOG("%10s|%10s|%10s|%10s|\033[1;33mSKIP\033[0m (context)\n", "", "", "", "");
                continue;
            }
            llama_memory_t mem = llama_get_memory(lctx.get());
            if (mem == nullptr || !llama_memory_can_shift(mem)) {
                LOG("%10s|%10s|%10s|%10s|\033[1;33mSKIP\033[0m (no shift)\n", "", "", "", "");
                continue;
            }

            std::string status;
            char shift_str[16]  = "";
            char shift2_str[16] = "";
            char logits_str[16] = "";
            char ctrl_str[16]   = "";
            n_tests++;
            try {
                const std::vector<float> logits_ref = get_logits_kv_shift(model.get(), lctx.get(), cap, prefix, probe, 0, {}, n_prefix);
                const auto kq_ref = cap.data;
                if (verbosity >= LOG_LEVEL_INFO) {
                    for (const auto & e : kq_ref) {
                        LOG("[%s: %zu] ", e.first.c_str(), e.second.size());
                    }
                }
                const std::vector<float> logits_shift = get_logits_kv_shift(model.get(), lctx.get(), cap, prefix, probe, d, steps_shift, n_prefix);
                const kq_diff diff_shift = compare_kq(kq_ref, cap.data, thold);
                get_logits_kv_shift(model.get(), lctx.get(), cap, prefix, probe, d, steps_shift2, n_prefix);
                const kq_diff diff_shift2 = compare_kq(kq_ref, cap.data, thold);
                const std::vector<float> logits_ctrl = get_logits_kv_shift(model.get(), lctx.get(), cap, prefix, probe, d, steps_ctrl, n_prefix + gap);
                const kq_diff diff_ctrl = compare_kq(kq_ref, cap.data, thold);

                const double nmse_logits = nmse(logits_ref, logits_shift);
                snprintf(shift_str,  sizeof(shift_str),  "%.2e", diff_shift.worst);
                snprintf(shift2_str, sizeof(shift2_str), "%.2e", diff_shift2.worst);
                snprintf(logits_str, sizeof(logits_str), "%.2e", nmse_logits);
                snprintf(ctrl_str,   sizeof(ctrl_str),   "%.2e", diff_ctrl.worst);

                if (kq_ref.empty()) {
                    status = "\033[1;33mSKIP\033[0m (no kq captured)";
                } else if (!diff_shift.first_bad.empty() || !diff_shift2.first_bad.empty()) {
                    n_failed++;
                    status = "\033[1;31mFAIL\033[0m" + (diff_shift.bad.empty() ? " x2:" + diff_shift2.bad : diff_shift.bad);
                } else if (!(diff_ctrl.worst > 10*thold)) {
                    status = "\033[1;33mOK\033[0m (low sensitivity)";
                } else {
                    status = "\033[1;32mOK\033[0m";
                }
            } catch (const std::exception & err) {
                n_failed++;
                status = std::string("\033[1;31mERROR\033[0m (") + err.what() + ")";
            }
            LOG("%10s|%10s|%10s|%10s|%s\n", shift_str, shift2_str, logits_str, ctrl_str, status.c_str());
        }
    }

    if (n_tests == 0) {
        LOG("Summary: no tests executed\n");
    } else if (n_failed == 0) {
        LOG("Summary: all %zu test(s) passed\n", n_tests);
    } else {
        LOG("Summary: %zu test(s) executed, %zu failed\n", n_tests, n_failed);
    }

    llama_log_set(ud.log_old.callback, ud.log_old.user_data);
    return n_failed == 0 ? 0 : 1;
}

// Tests under LLAMA_TEST_INTERNALS reach llama internals without LLAMA_API (llama_model_saver,
// llama_model::get_tensor, llama_context::get_sched/sched_reserve/set_embeddings_nextn), which a
// Windows shared llama.dll does not export. CMake defines it on every other platform, and on Windows
// in a static build, the same split as the internal-API tests in tests/CMakeLists.txt.
#ifdef LLAMA_TEST_INTERNALS
struct mtp_backend_probe {
    ggml_backend_i iface;
    bool pending = false;
    bool fail = false;
    std::set<ggml_backend_buffer_t> buffers;
};

static std::map<ggml_backend_t, mtp_backend_probe> mtp_probes;

static ggml_status mtp_graph_compute(ggml_backend_t backend, ggml_cgraph * graph) {
    auto & probe = mtp_probes.at(backend);
    for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) {
        auto * tensor = ggml_graph_node(graph, i);
        if (tensor->buffer && ggml_backend_buffer_get_usage(tensor->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE) {
            probe.buffers.insert(tensor->buffer);
        }
    }
    auto status = probe.iface.graph_compute(backend, graph);
    probe.pending = true;
    if (probe.fail) {
        probe.fail = false;
        return GGML_STATUS_FAILED; // Fail after submitting work to exercise error-path synchronization.
    }
    return status;
}

static void mtp_synchronize(ggml_backend_t backend) {
    auto & probe = mtp_probes.at(backend);
    if (probe.iface.synchronize) {
        probe.iface.synchronize(backend);
    }
    probe.pending = false;
}

static int test_mtp_shared(bool cpu) {
    // A CPU helper with ACCEL classification exercises the same device gate as BLAS/Accelerate.
    static ggml_backend_device helper = *ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    helper.iface.get_type = [](ggml_backend_dev_t) { return GGML_BACKEND_DEVICE_TYPE_ACCEL; };
    helper.iface.init_backend = [](ggml_backend_dev_t dev, const char * params) {
        auto cpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
        auto backend = cpu->iface.init_backend(cpu, params);
        backend->device = dev;
        return backend;
    };
    helper.iface.supports_op = [](ggml_backend_dev_t, const ggml_tensor *) { return false; };
    ggml_backend_device_register(&helper);
    auto metadata = get_gguf_ctx(LLM_ARCH_QWEN35, false);
    gguf_set_val_u32(metadata.get(), "qwen35.block_count", 3);
    gguf_set_val_u32(metadata.get(), "qwen35.nextn_predict_layers", 1);
    auto mp = llama_model_default_params();
    static ggml_backend_device compute = *ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    compute.iface.get_type = [](ggml_backend_dev_t) { return GGML_BACKEND_DEVICE_TYPE_GPU; };
    compute.iface.init_backend = helper.iface.init_backend;
    ggml_backend_dev_t devices[] = {&compute, nullptr};
    if (cpu) {
        mp.devices = devices; // Exercise sharing and source destruction under CPU sanitizers too.
    }
    mp.n_gpu_layers = 999;
    mp.load_mtp = true;
    tensor_data_params tensor_params = { 1234, 0.1f };
    init_normal_pool(tensor_params.seed, tensor_params.stdev); // fill_normal draws from the shared pool
    llama_model_ptr model(llama_model_init_from_user(metadata.get(), set_tensor_data, &tensor_params, mp));
    GGML_ASSERT(model);
    std::vector<float> reference;
    for (bool share : {false, true}) {
        auto cp = llama_context_default_params();
        GGML_ASSERT(!cp.ctx_other_share_compute);
        cp.n_ctx = 512;
        cp.n_batch = cp.n_ubatch = 32;
        cp.n_outputs_max = cp.n_outputs_max_per_seq = 32;
        cp.n_seq_max = 1;
        cp.n_threads = cp.n_threads_batch = 2;
        cp.no_perf = false;
        cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        llama_context_ptr target(llama_init_from_model(model.get(), cp));
        GGML_ASSERT(target);
        cp.ctx_type = LLAMA_CONTEXT_TYPE_MTP;
        cp.ctx_other = target.get();
        cp.ctx_other_share_compute = share;
        llama_context_ptr draft(llama_init_from_model(model.get(), cp));
        GGML_ASSERT(draft);
        common_params_speculative params;
        params.types = {COMMON_SPECULATIVE_TYPE_DRAFT_MTP};
        params.draft.ctx_tgt = target.get();
        params.draft.ctx_dft = draft.get();
        params.draft.backend_sampling = false;
        common_speculative_ptr spec(common_speculative_init(params, 1));
        GGML_ASSERT(spec);
        auto install = [](llama_context * ctx) {
            auto sched = ctx->get_sched();
            for (int i = 0; i < ggml_backend_sched_get_n_backends(sched); ++i) {
                auto backend = ggml_backend_sched_get_backend(sched, i);
                mtp_probes[backend].iface = backend->iface;
                backend->iface.graph_compute = mtp_graph_compute;
                backend->iface.synchronize = mtp_synchronize;
            }
        };
        install(target.get());
        install(draft.get());
        auto finished = [](llama_context * ctx) {
            auto sched = ctx->get_sched();
            for (int i = 0; i < ggml_backend_sched_get_n_backends(sched); ++i) {
                GGML_ASSERT(!mtp_probes.at(ggml_backend_sched_get_backend(sched, i)).pending);
            }
        };
        auto buffers = [](llama_context * ctx) {
            std::set<ggml_backend_buffer_t> result;
            auto sched = ctx->get_sched();
            for (int i = 0; i < ggml_backend_sched_get_n_backends(sched); ++i) {
                const auto & probe = mtp_probes.at(ggml_backend_sched_get_backend(sched, i));
                result.insert(probe.buffers.begin(), probe.buffers.end());
            }
            return result;
        };
        common_batch batch(target.get());
        std::vector<float> logits;
        llama_sampler_ptr sampler(llama_sampler_chain_init(llama_sampler_chain_default_params()));
        llama_sampler_chain_add(sampler.get(), llama_sampler_init_greedy());
        common_speculative_begin(spec.get(), 0, {});
        for (int pass = 0; pass < 8; ++pass) {
            if (pass == 3 || pass == 5) {
                GGML_ASSERT(llama_set_sampler(target.get(), 0, pass == 3 ? sampler.get() : nullptr));
                for (auto & entry : mtp_probes) {
                    entry.second.buffers.clear();
                }
            }
            batch.clear();
            for (int i = 0; i < 32; ++i) {
                batch.add((i + pass) % 128, pass * 32 + i, 0, true);
            }
            GGML_ASSERT(llama_process(target.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0);
            const auto * output = llama_get_logits(target.get());
            logits.insert(logits.end(), output, output + 128 * 32);
            if (pass == 6) {
                auto backend = ggml_backend_sched_get_backend(draft->get_sched(), 0);
                mtp_probes.at(backend).fail = true;
            }
            GGML_ASSERT(common_speculative_process(spec.get(), batch) == (pass != 6));
            finished(draft.get());
            if (pass == 2 || pass == 4 || pass == 5) {
                auto tgt = buffers(target.get());
                auto dft = buffers(draft.get());
                bool aliases = false;
                for (auto buffer : tgt) {
                    aliases |= dft.count(buffer) != 0;
                }
                auto backend = ggml_backend_sched_get_backend(target->get_sched(), 0);
                const auto type = ggml_backend_dev_type(ggml_backend_get_device(backend));
                if (type == GGML_BACKEND_DEVICE_TYPE_GPU || type == GGML_BACKEND_DEVICE_TYPE_IGPU) {
                    GGML_ASSERT(aliases == share);
                }
            }
        }
        std::vector<uint8_t> state;
        GGML_ASSERT(common_speculative_get_state(spec.get(), 0, state));
        GGML_ASSERT(state.size() == sizeof(llama_pos) + (size_t) llama_model_n_embd_out(model.get()) * sizeof(float));
        llama_pos state_pos = -1;
        std::memcpy(&state_pos, state.data(), sizeof(state_pos));
        GGML_ASSERT(state_pos == 255);

        const auto saved_state = state;
        common_speculative_set_state(spec.get(), 0, { 0 });
        GGML_ASSERT(common_speculative_get_state(spec.get(), 0, state));
        GGML_ASSERT(state == saved_state);

        auto            invalid_pos_state = saved_state;
        const llama_pos invalid_pos       = -1;
        std::memcpy(invalid_pos_state.data(), &invalid_pos, sizeof(invalid_pos));
        common_speculative_set_state(spec.get(), 0, invalid_pos_state);
        GGML_ASSERT(common_speculative_get_state(spec.get(), 0, state));
        GGML_ASSERT(state == saved_state);

        common_speculative_set_state(spec.get(), 0, {});
        GGML_ASSERT(!common_speculative_get_state(spec.get(), 0, state));
        common_speculative_set_state(spec.get(), 0, saved_state);
        GGML_ASSERT(common_speculative_get_state(spec.get(), 0, state));
        GGML_ASSERT(state == saved_state);

        GGML_ASSERT(llama_perf_context(target.get()).n_reused > 0);
        GGML_ASSERT(llama_perf_context(draft.get()).n_reused > 0);
        if (share) {
            GGML_ASSERT(nmse(reference, logits) < 1e-8);
        } else {
            reference = logits;
        }
        spec.reset();
        target.reset();
        // set_embeddings re-reserves on every toggle, and the MTP graph has no t_embd for
        // build_pooling; toggle the nextn hidden-state output instead to force an independent reserve
        draft->set_embeddings_nextn(true, false);
        draft->sched_reserve(); // The source is gone; the draft must reserve independently.
        draft.reset();
        mtp_probes.clear();
    }
    printf("MTP shared compute: passed\n");
    return 0;
}
#endif // LLAMA_TEST_INTERNALS

static void add_hadamard_metadata(gguf_context * ctx, uint32_t block_size = 256, bool include_attn_q = false, bool tied_output = false) {
    // a tied output head is folded through token_embd, so it is not listed as a weight
    const char * weight_names[] = { "output.weight", "blk.0.attn_q.weight" };
    const char * inverse_names[] = { "token_embd.weight" };
    gguf_set_val_u32(ctx, "prism.hadamard.version", tied_output ? 2 : 1);
    if (tied_output) {
        gguf_set_val_bool(ctx, "prism.hadamard.tied_output", true);
    }
    gguf_set_val_u32(ctx, "prism.hadamard.block_size", block_size);
    gguf_set_val_str(ctx, "prism.hadamard.transform", "normalized-sylvester-walsh-hadamard");
    gguf_set_val_str(ctx, "prism.hadamard.axis", "input-last-dimension");
    gguf_set_val_str(ctx, "prism.hadamard.sign_mode", "identity");
    if (tied_output) {
        const char * tied_weight_names[] = { "blk.0.ffn_up.weight" };
        gguf_set_arr_str(ctx, "prism.hadamard.weight_names", tied_weight_names, 1);
    } else {
        gguf_set_arr_str(ctx, "prism.hadamard.weight_names", weight_names, include_attn_q ? 2 : 1);
    }
    gguf_set_arr_str(ctx, "prism.hadamard.inverse_weight_names", inverse_names, 1);
}

#ifdef LLAMA_TEST_INTERNALS
static std::string save_model_to_string(const gguf_context * ctx) {
    FILE * file = tmpfile();
    GGML_ASSERT(file);
    GGML_ASSERT(gguf_write_to_file_ptr(ctx, file, false));
    GGML_ASSERT(fseek(file, 0, SEEK_END) == 0);
    const long size = ftell(file);
    GGML_ASSERT(size >= 0);
    rewind(file);
    std::string data((size_t) size, '\0');
    GGML_ASSERT(fread(data.data(), 1, data.size(), file) == data.size());
    fclose(file);
    return data;
}

static void test_hadamard_split_futures(bool with_hadamard) {
    const size_t seed = 1234;
    const float  stdev = 0.1f;
    auto metadata = get_gguf_ctx(LLM_ARCH_LLAMA, false);
    auto source = get_model_and_ctx(metadata.get(), nullptr, seed, stdev, {});

    llama_model_saver source_saver(source.first.get());
    source_saver.add_kv_from_model();
    source_saver.add_tensors_from_model();

    const int64_t n_tensors = gguf_get_n_tensors(source_saver.gguf_ctx);
    std::vector<std::string> split_data;
    std::string tensor_list;
    bool found_token_embd = false;
    bool found_output = false;

    for (int split = 0; split < 2; ++split) {
        gguf_context_ptr split_ctx(gguf_init_empty());
        gguf_set_kv(split_ctx.get(), source_saver.gguf_ctx);
        gguf_set_val_u16(split_ctx.get(), "split.no", split);
        gguf_set_val_u16(split_ctx.get(), "split.count", 2);
        gguf_set_val_i32(split_ctx.get(), "split.tensors.count", (int32_t) n_tensors);
        if (with_hadamard) {
            add_hadamard_metadata(split_ctx.get());
            gguf_set_val_u32(split_ctx.get(), "general.file_type", LLAMA_FTYPE_ALL_F32);
        }

        for (int64_t i = 0; i < n_tensors; ++i) {
            const char * name = gguf_get_tensor_name(source_saver.gguf_ctx, i);
            if (split == 0) {
                tensor_list += name;
                tensor_list += '\n';
            }
            const bool is_token_embd = strcmp(name, "token_embd.weight") == 0;
            const bool is_output = strcmp(name, "output.weight") == 0;
            found_token_embd |= is_token_embd;
            found_output |= is_output;
            if ((split == 0) != is_token_embd) {
                continue;
            }
            const ggml_tensor * tensor = source.first->get_tensor(name);
            GGML_ASSERT(tensor);
            gguf_add_tensor(split_ctx.get(), tensor);
        }
        split_data.push_back(save_model_to_string(split_ctx.get()));
    }
    GGML_ASSERT(found_token_embd && found_output);

    const char * paths[] = {
        "hadamard-split-00001-of-00002.gguf",
        "hadamard-split-00002-of-00002.gguf",
    };
    const char * tensor_list_path = "hadamard-split.tensors.txt";
    const char * context = with_hadamard ? "hadamard-split-test" : "plain-split-test";
    std::thread fulfill_thread([&]() {
        std::vector<uint8_t> list_data(tensor_list.begin(), tensor_list.end());
        auto list_buf = std::make_unique<Uint8BufferStreamBuf>(std::move(list_data));
        GGML_ASSERT(llama_model_load_fulfill_split_future(tensor_list_path, context, std::move(list_buf)));
        for (size_t i = 0; i < 2; ++i) {
            std::vector<uint8_t> data(split_data[i].begin(), split_data[i].end());
            auto split_buf = std::make_unique<Uint8BufferStreamBuf>(std::move(data));
            GGML_ASSERT(llama_model_load_fulfill_split_future(paths[i], context, std::move(split_buf)));
        }
    });

    auto params = llama_model_default_params();
    params.load_mode = LLAMA_LOAD_MODE_NONE;
    llama_model * loaded = llama_model_load_from_split_futures(paths, 2, context, tensor_list_path, params);
    fulfill_thread.join();
    GGML_ASSERT(loaded);
    GGML_ASSERT(loaded->hdmd.rot.size() == (with_hadamard ? 1 : 0));
    GGML_ASSERT(loaded->ftype() == (with_hadamard ? LLAMA_FTYPE_ALL_F32 : LLAMA_FTYPE_GUESSED));
    llama_model_free(loaded);
}

static void test_hadamard_tied_output() {
    const size_t seed = 1234;
    const float  stdev = 0.1f;
    auto metadata = get_gguf_ctx(LLM_ARCH_QWEN35, false);
    auto source = get_model_and_ctx(metadata.get(), nullptr, seed, stdev, {});

    llama_model_saver source_saver(source.first.get());
    source_saver.add_kv_from_model();
    source_saver.add_tensors_from_model();

    gguf_context_ptr fixture_ctx(gguf_init_empty());
    gguf_set_kv(fixture_ctx.get(), source_saver.gguf_ctx);
    add_hadamard_metadata(fixture_ctx.get(), 256, false, true);

    bool skipped_output = false;
    for (int64_t i = 0; i < gguf_get_n_tensors(source_saver.gguf_ctx); ++i) {
        const char * name = gguf_get_tensor_name(source_saver.gguf_ctx, i);
        if (strcmp(name, "output.weight") == 0) {
            skipped_output = true;
            continue;
        }
        const ggml_tensor * tensor = source.first->get_tensor(name);
        GGML_ASSERT(tensor);
        gguf_add_tensor(fixture_ctx.get(), tensor);
    }
    GGML_ASSERT(skipped_output);

    FILE * file = tmpfile();
    GGML_ASSERT(file);
    GGML_ASSERT(gguf_write_to_file_ptr(fixture_ctx.get(), file, false));
    rewind(file);

    auto loaded = get_model_and_ctx(nullptr, file, seed, stdev, {});
    const auto tokens = get_tokens(4, llama_vocab_n_tokens(llama_model_get_vocab(loaded.first.get())), seed);
    GGML_ASSERT(!get_logits(loaded.first.get(), loaded.second.get(), tokens).empty());
    fclose(file);
}

static void test_hadamard_repack() {
    const size_t seed = 1234;
    const float  stdev = 0.1f;
    auto metadata = get_gguf_ctx(LLM_ARCH_LLAMA, false);
    auto source = get_model_and_ctx(metadata.get(), nullptr, seed, stdev, {});

    llama_model_saver source_saver(source.first.get());
    source_saver.add_kv_from_model();
    source_saver.add_tensors_from_model();

    gguf_context_ptr fixture_ctx(gguf_init_empty());
    gguf_set_kv(fixture_ctx.get(), source_saver.gguf_ctx);
    add_hadamard_metadata(fixture_ctx.get(), 256, true);
    std::vector<ggml_context_ptr> quantized_contexts;

    for (int64_t i = 0; i < gguf_get_n_tensors(source_saver.gguf_ctx); ++i) {
        const char * name = gguf_get_tensor_name(source_saver.gguf_ctx, i);
        const ggml_tensor * tensor = source.first->get_tensor(name);
        GGML_ASSERT(tensor);
        if (strcmp(name, "output.weight") != 0 && strcmp(name, "blk.0.attn_q.weight") != 0) {
            gguf_add_tensor(fixture_ctx.get(), tensor);
            continue;
        }

        ggml_init_params params = { 16 * 1024 * 1024, nullptr, false };
        ggml_context_ptr ctx(ggml_init(params));
        GGML_ASSERT(ctx);
        ggml_tensor * quantized = ggml_new_tensor_4d(
                ctx.get(), GGML_TYPE_Q8_0, tensor->ne[0], tensor->ne[1], tensor->ne[2], tensor->ne[3]);
        ggml_set_name(quantized, name);

        std::vector<float> data(ggml_nelements(tensor));
        if (tensor->type == GGML_TYPE_F32) {
            ggml_backend_tensor_get(tensor, data.data(), 0, ggml_nbytes(tensor));
        } else {
            GGML_ASSERT(tensor->type == GGML_TYPE_F16);
            std::vector<ggml_fp16_t> data_f16(ggml_nelements(tensor));
            ggml_backend_tensor_get(tensor, data_f16.data(), 0, ggml_nbytes(tensor));
            ggml_fp16_to_fp32_row(data_f16.data(), data.data(), data.size());
        }
        ggml_quantize_chunk(GGML_TYPE_Q8_0, data.data(), quantized->data, 0, ggml_nrows(tensor), tensor->ne[0], nullptr);
        gguf_add_tensor(fixture_ctx.get(), quantized);
        quantized_contexts.emplace_back(std::move(ctx));
    }

    FILE * file = tmpfile();
    GGML_ASSERT(file);
    GGML_ASSERT(gguf_write_to_file_ptr(fixture_ctx.get(), file, false));
    rewind(file);

    auto loaded = get_model_and_ctx(nullptr, file, seed, stdev, {});
    const auto cpu_buft = ggml_backend_dev_buffer_type(ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU));
    bool tested_extra_buft = false;
    for (const char * name : { "output.weight", "blk.0.attn_q.weight" }) {
        const ggml_tensor * weight = loaded.first->get_tensor(name);
        GGML_ASSERT(weight);
        const auto it = loaded.first->hdmd.rot.find(weight);
        GGML_ASSERT(it != loaded.first->hdmd.rot.end());
        if (ggml_backend_buffer_get_type(weight->buffer) != cpu_buft) {
            GGML_ASSERT(ggml_backend_buffer_get_type(it->second.rot->buffer) == cpu_buft);
            tested_extra_buft = true;
        }
    }
    GGML_ASSERT(tested_extra_buft);
    const auto tokens = get_tokens(4, llama_vocab_n_tokens(llama_model_get_vocab(loaded.first.get())), seed);
    GGML_ASSERT(!get_logits(loaded.first.get(), loaded.second.get(), tokens).empty());
    fclose(file);
}
#endif // LLAMA_TEST_INTERNALS

static void test_hadamard_invalid_block() {
    auto metadata = get_gguf_ctx(LLM_ARCH_QWEN35, false);
    add_hadamard_metadata(metadata.get(), 16384);
    auto params = llama_model_default_params();
    tensor_data_params tensor_params = { 1234, 0.1f };
    llama_model_ptr model(llama_model_init_from_user(metadata.get(), set_tensor_data, &tensor_params, params));
    GGML_ASSERT(!model);
}

static void test_hadamard_mtp_arch(llm_arch arch, bool moe) {
    auto metadata = get_gguf_ctx(arch, moe);
    const std::string prefix = llama_arch_name(arch);
    gguf_set_val_u32(metadata.get(), (prefix + ".block_count").c_str(), 3);
    gguf_set_val_u32(metadata.get(), (prefix + ".nextn_predict_layers").c_str(), 1);
    add_hadamard_metadata(metadata.get());

    auto mp = llama_model_default_params();
    mp.load_mtp = true;
    tensor_data_params tensor_params = { 1234, 0.1f };
    llama_model_ptr model(llama_model_init_from_user(metadata.get(), set_tensor_data, &tensor_params, mp));
    GGML_ASSERT(model);

    auto cp = llama_context_default_params();
    cp.n_ctx = 128;
    cp.n_batch = cp.n_ubatch = 8;
    cp.n_outputs_max = cp.n_outputs_max_per_seq = 8;
    cp.n_seq_max = 1;
    cp.n_threads = cp.n_threads_batch = 2;
    llama_context_ptr target(llama_init_from_model(model.get(), cp));
    GGML_ASSERT(target);

    cp.ctx_type = LLAMA_CONTEXT_TYPE_MTP;
    cp.ctx_other = target.get();
    llama_context_ptr draft(llama_init_from_model(model.get(), cp));
    GGML_ASSERT(draft);

    common_params_speculative params;
    params.types = { COMMON_SPECULATIVE_TYPE_DRAFT_MTP };
    params.draft.ctx_tgt = target.get();
    params.draft.ctx_dft = draft.get();
    params.draft.backend_sampling = false;
    common_speculative_ptr spec(common_speculative_init(params, 1));
    GGML_ASSERT(spec);

    common_batch batch(target.get());
    for (int i = 0; i < 8; ++i) {
        batch.add(i, i, 0, true);
    }
    common_speculative_begin(spec.get(), 0, {});
    GGML_ASSERT(llama_process(target.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0);
    GGML_ASSERT(common_speculative_process(spec.get(), batch));
}

#ifdef LLAMA_TEST_INTERNALS
// normalized Sylvester Walsh-Hadamard entry, the transform prism.hadamard folds with
static float hadamard_entry(int64_t row, int64_t col, int64_t n) {
    const float scale = 1.0f / std::sqrt(float(n));
    return std::bitset<64>(uint64_t(row & col)).count() % 2 ? -scale : scale;
}

// H is symmetric and H * H = I: one H folds a head row, and one H stores a latent embedding row
static void fold_row(float * row, int64_t n) {
    std::vector<float> folded(n, 0.0f);
    for (int64_t i = 0; i < n; ++i) {
        for (int64_t j = 0; j < n; ++j) {
            folded[i] += hadamard_entry(i, j, n) * row[j];
        }
    }
    std::copy(folded.begin(), folded.end(), row);
}

static void fold_rows(std::vector<float> & rows, int64_t n) {
    for (size_t r = 0; r < rows.size(); r += n) {
        fold_row(rows.data() + r, n);
    }
}

// a copy of the target with prism.hadamard metadata and its token_embd, output and extra_folded rows folded, which leaves
// its logits unchanged; the extra weights must read n_embd-wide inputs
static FILE * save_folded_target(const llama_model * model, const std::vector<std::string> & extra_folded = {}) {
    llama_model_saver source_saver(model);
    source_saver.add_kv_from_model();
    source_saver.add_tensors_from_model();

    gguf_context_ptr fixture_ctx(gguf_init_empty());
    gguf_set_kv(fixture_ctx.get(), source_saver.gguf_ctx);
    add_hadamard_metadata(fixture_ctx.get(), model->hparams.n_embd);
    std::vector<const char *> weight_names = { "output.weight" };
    for (const std::string & name : extra_folded) {
        weight_names.push_back(name.c_str());
    }
    gguf_set_arr_str(fixture_ctx.get(), "prism.hadamard.weight_names", weight_names.data(), weight_names.size());

    ggml_init_params params = { 16 * 1024 * 1024, nullptr, false };
    ggml_context_ptr folded_ctx(ggml_init(params));
    GGML_ASSERT(folded_ctx);
    for (int64_t i = 0; i < gguf_get_n_tensors(source_saver.gguf_ctx); ++i) {
        const char * name = gguf_get_tensor_name(source_saver.gguf_ctx, i);
        const ggml_tensor * tensor = model->get_tensor(name);
        GGML_ASSERT(tensor);
        const bool folded_weight = strcmp(name, "token_embd.weight") == 0 || strcmp(name, "output.weight") == 0 ||
            std::find(extra_folded.begin(), extra_folded.end(), name) != extra_folded.end();
        if (!folded_weight) {
            gguf_add_tensor(fixture_ctx.get(), tensor);
            continue;
        }
        std::vector<float> rows = get_tensor_f32(tensor);
        fold_rows(rows, tensor->ne[0]);
        ggml_tensor * folded = ggml_new_tensor_2d(folded_ctx.get(), GGML_TYPE_F32, tensor->ne[0], tensor->ne[1]);
        ggml_set_name(folded, name);
        memcpy(folded->data, rows.data(), ggml_nbytes(folded));
        gguf_add_tensor(fixture_ctx.get(), folded);
    }

    FILE * file = tmpfile();
    GGML_ASSERT(file);
    GGML_ASSERT(gguf_write_to_file_ptr(fixture_ctx.get(), file, false));
    rewind(file);
    return file;
}
#endif // LLAMA_TEST_INTERNALS

static gguf_context_ptr get_borrowing_dflash_metadata() {
    auto metadata = get_gguf_ctx(LLM_ARCH_DFLASH, false);
    // DFlash reads the window pattern as a per-layer array; keep the drafter full-attention
    gguf_remove_key(metadata.get(), "dflash.attention.sliding_window");
    // the fixture sets kv_lora_rank for every arch; on DFlash it selects the Mistral Large 4 DSpark (MLA) path
    gguf_remove_key(metadata.get(), "dflash.attention.kv_lora_rank");
    const int32_t target_layers[] = { 1 };
    gguf_set_arr_data(metadata.get(), "dflash.target_layers", GGUF_TYPE_INT32, target_layers, 1);
    return metadata;
}

// a DFlash drafter as loaded from a file without token_embd and output, so it reads the target's through ctx_other
static llama_model_ptr get_borrowing_dflash(size_t seed, ggml_backend_dev_t dev = nullptr) {
    auto metadata = get_borrowing_dflash_metadata();
    tensor_data_params tensor_params = { seed, 0.1f };
    auto mp = llama_model_default_params();
    ggml_backend_dev_t devices[] = { dev, nullptr };
    if (dev) {
        mp.devices = devices;
    }
    llama_model_ptr draft(llama_model_init_from_user(metadata.get(), set_tensor_data, &tensor_params, mp));
    GGML_ASSERT(draft);
    // user-initialized models create optional tensors too
    draft->tok_embd = nullptr;
    draft->output = nullptr;
    return draft;
}

#ifdef LLAMA_TEST_INTERNALS
static std::vector<float> get_borrowed_draft_logits(llama_model * draft, llama_context * target, const std::vector<llama_token> & tokens) {
    auto cp = llama_context_default_params();
    cp.n_ctx = 128;
    cp.n_batch = cp.n_ubatch = 8;
    cp.n_seq_max = 1;
    cp.n_threads = cp.n_threads_batch = 2;
    cp.ctx_other = target;
    llama_context_ptr ctx(llama_init_from_model(draft, cp));
    GGML_ASSERT(ctx);
    llama_set_causal_attn(ctx.get(), false);
    return get_logits(draft, ctx.get(), tokens);
}

// a drafter that borrows a Hadamard-folded target's embeddings and head drafts the same logits as with the plain target
static void test_hadamard_dflash_borrowed_io() {
    const size_t seed = 1234;
    auto metadata = get_gguf_ctx(LLM_ARCH_QWEN35, false);
    auto plain = get_model_and_ctx(metadata.get(), nullptr, seed, 0.1f, {});
    FILE * target_file = save_folded_target(plain.first.get());
    auto folded = get_model_and_ctx(nullptr, target_file, seed, 0.1f, {});
    GGML_ASSERT(!folded.first->hdmd.rot.empty() && !folded.first->hdmd.inv.empty());

    const auto tokens = get_tokens(4, llama_vocab_n_tokens(llama_model_get_vocab(plain.first.get())), seed);
    GGML_ASSERT(nmse(get_logits(plain.first.get(), plain.second.get(), tokens),
                     get_logits(folded.first.get(), folded.second.get(), tokens)) < 1e-6);

    llama_model_ptr draft = get_borrowing_dflash(seed);
    const auto from_plain  = get_borrowed_draft_logits(draft.get(), plain.second.get(), tokens);
    const auto from_folded = get_borrowed_draft_logits(draft.get(), folded.second.get(), tokens);
    GGML_ASSERT(nmse(from_plain, from_folded) < 1e-6);
    fclose(target_file);
}

static bool count_hadamard_transforms(ggml_tensor * t, bool ask, void * user_data) {
    if (ask && t->op == GGML_OP_MUL_MAT && ((const int32_t *) t->op_params)[1] == GGML_HINT_SRC0_IS_HADAMARD) {
        ++*(int *) user_data;
    }
    return false;
}

// folded weights that read the same activation share one activation transform: ffn_gate and ffn_up of every layer,
// plus the output head and the token_embd lookup
static void test_hadamard_shared_input() {
    const size_t seed = 1234;
    auto metadata = get_gguf_ctx(LLM_ARCH_QWEN35, false);
    auto plain = get_model_and_ctx(metadata.get(), nullptr, seed, 0.1f, {});
    const int n_layer = plain.first->hparams.n_layer();

    std::vector<std::string> extra_folded;
    for (int il = 0; il < n_layer; ++il) {
        extra_folded.push_back("blk." + std::to_string(il) + ".ffn_gate.weight");
        extra_folded.push_back("blk." + std::to_string(il) + ".ffn_up.weight");
    }
    FILE * target_file = save_folded_target(plain.first.get(), extra_folded);

    int n_transforms = 0;
    auto folded = get_model_and_ctx(nullptr, target_file, seed, 0.1f, {}, LLAMA_SPLIT_MODE_LAYER, false, nullptr, 0, 1, false,
                                    count_hadamard_transforms, &n_transforms);
    GGML_ASSERT(folded.first->hdmd.rot.size() == extra_folded.size() + 1);

    const auto tokens = get_tokens(4, llama_vocab_n_tokens(llama_model_get_vocab(plain.first.get())), seed);
    GGML_ASSERT(nmse(get_logits(plain.first.get(), plain.second.get(), tokens),
                     get_logits(folded.first.get(), folded.second.get(), tokens)) < 1e-6);
    // the mixed-batch select branch looks up its own token rows, so it carries a second token_embd transform
    const int n_lookups = llm_arch_supports_mixed_batch(LLM_ARCH_QWEN35) ? 2 : 1;
    GGML_ASSERT(n_transforms == n_layer + 1 + n_lookups);
    fclose(target_file);
}
#endif // LLAMA_TEST_INTERNALS

static int test_hadamard_contracts() {
    init_normal_pool(1234, 0.1f); // fill_normal draws from the shared pool, same seed/stdev as every hadamard fixture
    test_hadamard_invalid_block();
#ifdef LLAMA_TEST_INTERNALS
    test_hadamard_tied_output();
    test_hadamard_split_futures(false);
    test_hadamard_split_futures(true);
#endif
    test_hadamard_mtp_arch(LLM_ARCH_QWEN35, false);
    test_hadamard_mtp_arch(LLM_ARCH_QWEN35MOE, true);
    test_hadamard_mtp_arch(LLM_ARCH_QWEN3NEXT, true);
#ifdef LLAMA_TEST_INTERNALS
    test_hadamard_repack();
    test_hadamard_dflash_borrowed_io();
    test_hadamard_shared_input();
#endif
    printf("Hadamard contracts: passed\n");
    return 0;
}

static int test_glm5_kpool_sequences() {
    init_normal_pool(1234, 0.1f); // fill_normal draws from the shared pool (upstream 8542e94350f)
    // Last row of the layer-0 selection mask (finite = the cell is visible) and indexer score.
    struct observed_rows {
        std::vector<float> sel;
        std::vector<float> score;
    } obs;

    auto observe = [](ggml_tensor * tensor, bool ask, void * data) {
        const bool is_sel   = std::strcmp(tensor->name, "kq_mask_dsa-0") == 0;
        const bool is_score = std::strcmp(tensor->name, "indexer_score-0") == 0;
        if (!is_sel && !is_score) {
            return false;
        }
        if (!ask) {
            GGML_ASSERT(ggml_is_contiguous(tensor));
            GGML_ASSERT(tensor->type == GGML_TYPE_F32 || tensor->type == GGML_TYPE_F16);
            auto & row = is_sel ? static_cast<observed_rows *>(data)->sel : static_cast<observed_rows *>(data)->score;
            const int64_t n_row = tensor->ne[0];
            const size_t  offs  = (size_t) (ggml_nrows(tensor) - 1)*tensor->nb[1];
            row.resize(n_row);
            if (tensor->type == GGML_TYPE_F32) {
                ggml_backend_tensor_get(tensor, row.data(), offs, n_row*sizeof(float));
            } else {
                std::vector<ggml_fp16_t> tmp(n_row);
                ggml_backend_tensor_get(tensor, tmp.data(), offs, n_row*sizeof(ggml_fp16_t));
                for (int64_t i = 0; i < n_row; ++i) {
                    row[i] = ggml_fp16_to_fp32(tmp[i]);
                }
            }
        }
        return true;
    };
    auto metadata = get_gguf_ctx(LLM_ARCH_GLM5_NEXT, true);
    gguf_set_val_u32(metadata.get(), "glm5-next.attention.indexer.top_k", 12);
    auto loaded = get_model_and_ctx(metadata.get(), nullptr, 1234, 0.1f, {}, LLAMA_SPLIT_MODE_LAYER,
            false, nullptr, 0, 2, true, observe, &obs);
    llama_model * model = loaded.first.get();
    const uint32_t n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));

    // Same context setup as get_model_and_ctx.
    auto new_ctx = [&](uint32_t n_seq_max = 2) {
        llama_context_params cp = llama_context_default_params();
        cp.n_ctx = 0;
        cp.n_threads = cp.n_threads_batch = 4;
        cp.n_seq_max = n_seq_max;
        cp.kv_unified = true;
        cp.n_ubatch = 64;
        cp.cb_eval = observe;
        cp.cb_eval_user_data = &obs;
        llama_context_ptr ctx(llama_init_from_model(model, cp));
        GGML_ASSERT(ctx);
        return ctx;
    };

    struct test_token {
        llama_token token;
        llama_pos pos;
        std::vector<llama_seq_id> seq_ids;
    };
    // Last-token logits, or empty when the decode returns rc_expected != 0.
    auto decode = [n_vocab](llama_context * ctx, const std::vector<test_token> & entries, int rc_expected = 0) {
        common_batch batch(ctx);
        for (size_t i = 0; i < entries.size(); ++i) {
            batch.add(entries[i].token, entries[i].pos, entries[i].seq_ids, i + 1 == entries.size());
        }
        const int rc = llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get());
        GGML_ASSERT(rc == rc_expected);
        if (rc != 0) {
            return std::vector<float>();
        }
        const float * logits = llama_get_logits_ith(ctx, -1);
        return std::vector<float>(logits, logits + n_vocab);
    };
    auto run = [&](llama_context * ctx, llama_pos p0, llama_pos p1, const std::vector<llama_seq_id> & seq_ids, llama_token tok0,
            int rc_expected = 0) {
        std::vector<test_token> entries;
        for (llama_pos p = p0; p < p1; ++p) {
            entries.push_back({ tok0 + (llama_token) (p - p0), p, seq_ids });
        }
        return decode(ctx, entries, rc_expected);
    };
    auto n_visible = [&]() {
        GGML_ASSERT(!obs.sel.empty());
        return (size_t) std::count_if(obs.sel.begin(), obs.sel.end(), [](float v) { return std::isfinite(v); });
    };
    // Scores of the visible pools, in pool order.
    auto visible_scores = [&]() {
        std::vector<float> res;
        for (float v : obs.score) {
            if (std::isfinite(v)) {
                res.push_back(v);
            }
        }
        GGML_ASSERT(!res.empty());
        return res;
    };
    auto check = [](bool ok, const char * what) {
        if (!ok) {
            printf("FAIL: GLM5 k-pool %s\n", what);
        }
        return ok;
    };
    auto check_close = [&](const std::vector<float> & a, const std::vector<float> & b, const char * what) {
        const double error = nmse(a, b);
        if (!(error < 1e-6)) {
            float max_diff = 0.0f;
            for (size_t i = 0; i < a.size(); ++i) {
                max_diff = std::max(max_diff, std::abs(a[i] - b[i]));
            }
            printf("GLM5 k-pool %s: nmse %.9e, max diff %.9e\n", what, error, (double) max_diff);
        }
        return check(error < 1e-6, what);
    };
    bool ok = true;

    // Without edits every live cell of a sequence is visible.
    {
        llama_context * ctx = loaded.second.get();
        run(ctx, 0, 4, {1}, 9);
        obs.sel.clear();
        run(ctx, 4, 5, {1}, 9);
        ok &= check(n_visible() == 5, "no edit: every live cell must be visible");
    }

    // Edit: live positions 0, 1, 3, 4, then decode position 5.
    {
        llama_context * ctx = loaded.second.get();
        run(ctx, 0, 4, {0}, 2);
        llama_memory_seq_add(llama_get_memory(ctx), 0, 2, 4, 1);
        obs.sel.clear();
        run(ctx, 5, 6, {0}, 6);
        GGML_ASSERT(llama_memory_seq_token_count(llama_get_memory(ctx), 0) == 5);
        ok &= check(n_visible() == 5, "edit: positions 0, 1, 3, 4, 5 must all be visible");
    }

    // Shared token: follows seq_id[0] like the dense KQ mask, so it decodes like seq 0 alone
    // (b11514 rebase: the fork's merged union layout is not carried, see DECISIONS-b11514.md).
    {
        llama_context * ctx = loaded.second.get();
        llama_memory_clear(llama_get_memory(ctx), true);
        run(ctx, 0, 4, {0, 1}, 10);
        run(ctx, 4, 8, {0},    20);
        run(ctx, 4, 8, {1},    30);
        obs.sel.clear();
        const auto shared = run(ctx, 8, 9, {0, 1}, 40);
        ok &= check(n_visible() == 9, "shared: shared prefix, one branch and current token must be visible");

        // seq 0 branch is cells 4-7, seq 1 is 8-11
        const llama_seq_id owner = obs.sel.size() > 4 && std::isfinite(obs.sel[4]) ? 0 : 1;
        const auto branch = obs.sel.begin() + 4 + 4*owner;
        const auto other  = obs.sel.begin() + 8 - 4*owner;
        ok &= check(obs.sel.size() > 12 && std::all_of(branch, branch + 4, [](float v) { return std::isfinite(v); }) &&
                std::none_of(other, other + 4, [](float v) { return std::isfinite(v); }), "shared: the other branch must not be visible");
        const auto next = run(ctx, 9, 10, {owner}, 41);

        auto ref = new_ctx();
        run(ref.get(), 0, 4, {0}, 10);
        run(ref.get(), 4, 8, {0}, owner == 0 ? 20 : 30);
        ok &= check(nmse(run(ref.get(), 8, 9, {0}, 40), shared) < 1e-6, "shared: logits differ from its sequence alone");
        ok &= check(nmse(run(ref.get(), 9, 10, {0}, 41), next) < 1e-6, "shared: next logits differ from its sequence alone");
    }

    // Rep clash: seq 0's first pool (cells 3, 5, 6, 7) ends on seq 1's rep; both keep their own scores.
    {
        const llama_pos n_prefix = 24;
        auto edit = [](llama_context * ctx) {
            llama_memory_seq_rm(llama_get_memory(ctx), 0, 0, 3);
            llama_memory_seq_rm(llama_get_memory(ctx), 0, 4, 5);
        };

        llama_context * ctx = loaded.second.get();
        llama_memory_clear(llama_get_memory(ctx), true);
        run(ctx, 0, n_prefix, {0, 1}, 10);
        edit(ctx);
        const auto logits0 = run(ctx, n_prefix, n_prefix + 1, {0}, 60);
        const auto scores0 = visible_scores();
        const auto logits1 = run(ctx, n_prefix, n_prefix + 1, {1}, 70);
        const auto scores1 = visible_scores();

        // Seq 1 keeps the cells seq 0 gives up (0, 1, 2 and 4), so the new token lands on the same
        // cell as above. Its only pool ends on cell 4: no clash and no private row here.
        auto ref0 = new_ctx();
        run(ref0.get(), 0, n_prefix, {0, 1}, 10);
        edit(ref0.get());
        llama_memory_seq_rm(llama_get_memory(ref0.get()), 1, 3, 4);
        llama_memory_seq_rm(llama_get_memory(ref0.get()), 1, 5, -1);
        ok &= check_close(run(ref0.get(), n_prefix, n_prefix + 1, {0}, 60), logits0, "rep clash: seq 0 logits");
        ok &= check(visible_scores().size() == scores0.size() && nmse(visible_scores(), scores0) < 1e-6, "rep clash: seq 0 scores");

        auto ref1 = new_ctx();
        run(ref1.get(), 0, n_prefix, {0}, 10);
        ok &= check_close(run(ref1.get(), n_prefix, n_prefix + 1, {0}, 70), logits1, "rep clash: seq 1 logits");
        ok &= check(visible_scores().size() == scores1.size() && nmse(visible_scores(), scores1) < 1e-6, "rep clash: seq 1 scores");
    }

    // Aborted rebuild: removing seq 0 moves seq 1's pool back to cell 7, which still holds
    // seq 0's pooled key. An aborted decode must not mark that row as rebuilt.
    {
        const llama_pos n_prefix = 24;
        auto setup = [&](llama_context * ctx) {
            llama_memory_clear(llama_get_memory(ctx), true);
            run(ctx, 0, n_prefix, {0, 1}, 10);
            llama_memory_seq_rm(llama_get_memory(ctx), 0, 1, 2);
            llama_memory_seq_rm(llama_get_memory(ctx), 0, 4, 7);
            run(ctx, n_prefix, n_prefix + 1, {0}, 60);
            llama_memory_seq_rm(llama_get_memory(ctx), 0, -1, -1);
        };

        bool abort = false;
        auto ctx = new_ctx();
        llama_set_abort_callback(ctx.get(), [](void * data) { return *static_cast<bool *>(data); }, &abort);
        setup(ctx.get());
        abort = true;
        run(ctx.get(), 0, 1, {0}, 80, 2);
        abort = false;
        const auto logits = run(ctx.get(), n_prefix, n_prefix + 1, {1}, 70);
        const auto scores = visible_scores();

        auto ref = new_ctx();
        setup(ref.get());
        ok &= check(nmse(run(ref.get(), n_prefix, n_prefix + 1, {1}, 70), logits) < 1e-6, "aborted rebuild: seq 1 logits");
        ok &= check(visible_scores().size() == scores.size() && nmse(visible_scores(), scores) < 1e-6, "aborted rebuild: seq 1 scores");
    }

    // Padding: five shared sequences make nearly every cell a rep, the pads still need free rows.
    {
        const std::vector<llama_seq_id> all = { 0, 1, 2, 3, 4 };
        auto ctx = new_ctx(5);
        run(ctx.get(), 0, 64, all, 10);
        for (llama_seq_id s = 1; s < 5; ++s) {
            llama_memory_seq_rm(llama_get_memory(ctx.get()), s, 0, s);
        }
        for (llama_pos p = 64; p < 248; p += 64) {
            run(ctx.get(), p, std::min<llama_pos>(p + 64, 248), all, 10);
        }
        for (llama_pos p = 248; p < 256; ++p) {
            const auto logits = run(ctx.get(), p, p + 1, all, 10);
            ok &= check(std::all_of(logits.begin(), logits.end(), [](float v) { return std::isfinite(v); }), "padding: logits");
        }
    }

    // Prefix reuse vs a full rebuild: a context that keeps its k-pool layout across an edit (kpool 4 here) must decode
    // like a fresh context restored from its state, which groups every sequence again and re-pools every row. The
    // recurrent state refuses suffix edits past its rollback depth: check_draft_rollback covers the suffix ones
    {
        struct edit_case {
            const char * name;
            std::function<void(llama_memory_t)> edit;
            std::vector<test_token> next; // one token per sequence, decoded after the edit
        };
        const llama_pos n_prefix = 37;
        const llama_pos n_shared = 16;
        const std::vector<edit_case> cases = {
            { "interior from a pool boundary", [](llama_memory_t mem) { GGML_ASSERT(llama_memory_seq_rm(mem, 0, 24, 26)); },
              { { 90, n_prefix, {0} } } },
            { "interior across a pool boundary", [](llama_memory_t mem) { GGML_ASSERT(llama_memory_seq_rm(mem, 0, 15, 18)); },
              { { 90, n_prefix, {0} } } },
            { "interior up to a pool boundary", [](llama_memory_t mem) { GGML_ASSERT(llama_memory_seq_rm(mem, 0, 26, 28)); },
              { { 90, n_prefix, {0} } } },
            { "shift up", [](llama_memory_t mem) { llama_memory_seq_add(mem, 0, 21, -1, 3); },
              { { 90, n_prefix + 3, {0} } } },
            { "shift down", [](llama_memory_t mem) {
                  GGML_ASSERT(llama_memory_seq_rm(mem, 0, 10, 14));
                  llama_memory_seq_add(mem, 0, 14, -1, -4);
              }, { { 90, n_prefix - 4, {0} } } },
            { "three sequences", [](llama_memory_t mem) {
                  GGML_ASSERT(llama_memory_seq_rm(mem, 1, 22, 27));
                  llama_memory_seq_add(mem, 1, 27, -1, -2);
                  GGML_ASSERT(llama_memory_seq_rm(mem, 2, 29, 31));
              }, { { 90, n_prefix, {0} }, { 91, n_prefix - 2, {1} }, { 92, n_prefix, {2} } } },
        };

        // logits of every token of the batch
        auto decode_all = [n_vocab](llama_context * ctx, const std::vector<test_token> & entries) {
            common_batch batch(ctx);
            for (const auto & e : entries) {
                batch.add(e.token, e.pos, e.seq_ids, true);
            }
            GGML_ASSERT(llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0);
            std::vector<float> res;
            for (size_t i = 0; i < entries.size(); ++i) {
                const float * logits = llama_get_logits_ith(ctx, (int32_t) i);
                res.insert(res.end(), logits, logits + n_vocab);
            }
            return res;
        };

        for (const auto & c : cases) {
            auto ctx = new_ctx(3);
            run(ctx.get(), 0, n_shared, {0, 1, 2}, 10);
            for (llama_seq_id s = 0; s < 3; ++s) {
                run(ctx.get(), n_shared, n_prefix, {s}, 20 + 10*s);
            }
            c.edit(llama_get_memory(ctx.get()));

            std::vector<uint8_t> state(llama_state_get_size(ctx.get()));
            GGML_ASSERT(llama_state_get_data(ctx.get(), state.data(), state.size()) == state.size());
            auto ref = new_ctx(3);
            GGML_ASSERT(llama_state_set_data(ref.get(), state.data(), state.size()) == state.size());

            std::string what = std::string("prefix reuse, ") + c.name;
            const auto logits = decode_all(ctx.get(), c.next);
            const auto scores = visible_scores();
            ok &= check_close(decode_all(ref.get(), c.next), logits, (what + ": logits").c_str());
            ok &= check(visible_scores().size() == scores.size() && nmse(visible_scores(), scores) < 1e-6, (what + ": scores").c_str());

            // and the append after it
            std::vector<test_token> next2 = c.next;
            for (auto & e : next2) {
                e.token += 5;
                e.pos   += 1;
            }
            const auto logits2 = decode_all(ctx.get(), next2);
            ok &= check_close(decode_all(ref.get(), next2), logits2, (what + ": next logits").c_str());
        }
    }

    if (!ok) {
        return 1;
    }
    printf("GLM5 k-pool sequence edit and shared-token tests passed\n");
    return 0;
}

static int test_glm5_invalid_metadata() {
    init_normal_pool(1234, 0.1f); // fill_normal draws from the shared pool (upstream 8542e94350f)
    struct invalid_case {
        const char * key;
        uint32_t value;
    };
    const invalid_case cases[] = {
        {"glm5-next.nextn_predict_layers", 2},
        {"glm5-next.attention.indexer.kpool", 0},
        {"glm5-next.attention.indexer.top_k", 0},
        {"glm5-next.attention.indexer.top_k", 5},
        {"glm5-next.hyper_connection.count", 3},
    };

    for (const auto & test : cases) {
        auto metadata = get_gguf_ctx(LLM_ARCH_GLM5_NEXT, true);
        gguf_set_val_u32(metadata.get(), test.key, test.value);
        auto params = llama_model_default_params();
        tensor_data_params tensor_params = { 1234, 0.1f };
        llama_model_ptr model(llama_model_init_from_user(metadata.get(), set_tensor_data, &tensor_params, params));
        if (model) {
            printf("FAIL: GLM5 accepted %s=%u\n", test.key, test.value);
            return 1;
        }
    }

    printf("GLM5 invalid metadata rejected without aborting\n");
    return 0;
}

static constexpr uint32_t  LAYER_INP_LID       = 1;
static constexpr uint32_t  LAYER_INP_N_TOKENS  = 128; // two ubatches of 64
static constexpr llama_pos LAYER_INP_POS_MIN   = 80;  // skips the first ubatch and part of the second
static constexpr float     LAYER_INP_STALE     = 1.0e30f;
static constexpr float     LAYER_INP_TOLERANCE = 1.0e-4f;

static void fill_layer_inp_stale(llama_context * ctx, size_t n_floats, uint32_t lid = LAYER_INP_LID) {
    std::fill_n(llama_get_embeddings_layer_inp(ctx, lid), n_floats, LAYER_INP_STALE);
}

// decodes the tokens from an empty memory, the last one the only output
static void decode_layer_inp_tokens(llama_context * ctx, const std::vector<llama_token> & tokens) {
    llama_memory_clear(llama_get_memory(ctx), true);
    common_batch batch(ctx);
    for (size_t i = 0; i < tokens.size(); ++i) {
        batch.add(tokens[i], i, 0, i + 1 == tokens.size());
    }
    GGML_ASSERT(llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0);
}

static std::vector<float> decode_layer_inp(llama_context * ctx, const std::vector<llama_token> & tokens, size_t n_floats,
        uint32_t lid = LAYER_INP_LID) {
    decode_layer_inp_tokens(ctx, tokens);

    const float * rows = llama_get_embeddings_layer_inp(ctx, lid);
    return std::vector<float>(rows, rows + n_floats);
}

// rows below first_row keep the stale data, the other rows match the reference
static bool layer_inp_rows_match(const std::vector<float> & rows, const std::vector<float> & ref, size_t n_embd, size_t first_row) {
    for (size_t i = 0; i < rows.size(); ++i) {
        const bool ok = i / n_embd < first_row ? rows[i] == LAYER_INP_STALE :
            std::fabs(rows[i] - ref[i]) <= LAYER_INP_TOLERANCE * std::max(1.0f, std::fabs(ref[i]));
        if (!ok) {
            return false;
        }
    }
    return true;
}

// layer input rows are copied from the first row at or above the sequence's pos_min, -1 copies all rows again
static bool test_layer_inp_pos_min_arch(llm_arch arch) {
    auto metadata = get_gguf_ctx(arch, false);
    auto loaded = get_model_and_ctx(metadata.get(), nullptr, 1234, 0.1f, {});
    llama_model * model = loaded.first.get();
    llama_context * ctx = loaded.second.get();
    llama_set_embeddings_layer_inp(ctx, LAYER_INP_LID, true);

    const size_t n_embd   = llama_model_n_embd(model);
    const size_t n_floats = n_embd * LAYER_INP_N_TOKENS;
    const auto   tokens   = get_tokens(LAYER_INP_N_TOKENS, llama_vocab_n_tokens(llama_model_get_vocab(model)), 1234);
    const std::vector<float> ref = decode_layer_inp(ctx, tokens, n_floats);

    fill_layer_inp_stale(ctx, n_floats);
    llama_set_embeddings_layer_inp_pos_min(ctx, 0, LAYER_INP_POS_MIN);
    const bool skipped = layer_inp_rows_match(decode_layer_inp(ctx, tokens, n_floats), ref, n_embd, LAYER_INP_POS_MIN);

    fill_layer_inp_stale(ctx, n_floats);
    llama_set_embeddings_layer_inp_pos_min(ctx, 0, -1);
    const bool all = layer_inp_rows_match(decode_layer_inp(ctx, tokens, n_floats), ref, n_embd, 0);

    if (!skipped || !all) {
        printf("FAIL: %s layer input rows (pos_min %d: %s, pos_min -1: %s)\n", llama_arch_name(arch), LAYER_INP_POS_MIN,
                skipped ? "ok" : "wrong", all ? "ok" : "wrong");
    }
    return skipped && all;
}

static int test_layer_inp_pos_min() {
    init_normal_pool(1234, 0.1f); // fill_normal draws from the shared pool (upstream 8542e94350f)
    const bool ok = test_layer_inp_pos_min_arch(LLM_ARCH_LLAMA) && test_layer_inp_pos_min_arch(LLM_ARCH_QWEN35);
    if (ok) {
        printf("layer input pos_min tests passed\n");
    }
    return ok ? 0 : 1;
}

// qwen4exp hands a DFlash draft the mix of the residual streams each tapped layer's mixer reads
// (llama_set_embeddings_layer_inp_mix, for drafts with dflash.target_hidden_reduction next_layer_mix) instead of their
// mean: a row of n_embd per batch token, on the host and on the device path. The tap is on the last layer, which crops
// its rows to the outputs, and only the last token is an output, so a tap moved below the crop fails here.
static int test_layer_inp_mix() {
    const size_t seed = 1234;
    init_normal_pool(seed, 0.1f); // fill_normal draws from the shared pool (upstream 8542e94350f)
    auto metadata = get_gguf_ctx(LLM_ARCH_QWEN4EXP, true);

    // a model and context per configuration, set before the first decode as the DFlash setup does; same weights
    auto mean_mc = get_model_and_ctx(metadata.get(), nullptr, seed, 0.1f, {});
    auto mix_mc  = get_model_and_ctx(metadata.get(), nullptr, seed, 0.1f, {});
    auto dev_mc  = get_model_and_ctx(metadata.get(), nullptr, seed, 0.1f, {});
    llama_model * model = mean_mc.first.get();

    const uint32_t lid      = llama_model_n_layer(model) - 1;
    const size_t   n_embd   = llama_model_n_embd(model);
    const size_t   n_floats = n_embd * LAYER_INP_N_TOKENS;
    const auto     tokens   = get_tokens(LAYER_INP_N_TOKENS, llama_vocab_n_tokens(llama_model_get_vocab(model)), seed);

    // the host rows of every batch token, stale until the decode writes them
    const auto host_rows = [&](llama_context * ctx) {
        decode_layer_inp_tokens(ctx, tokens); // allocates the host rows
        fill_layer_inp_stale(ctx, n_floats, lid);
        return decode_layer_inp(ctx, tokens, n_floats, lid);
    };
    const auto written = [](const std::vector<float> & rows) {
        return std::all_of(rows.begin(), rows.end(), [](float v) { return std::isfinite(v) && v != LAYER_INP_STALE; });
    };

    llama_set_embeddings_layer_inp(mean_mc.second.get(), lid, true);
    const std::vector<float> mean = host_rows(mean_mc.second.get());

    llama_set_embeddings_layer_inp(mix_mc.second.get(), lid, true);
    llama_set_embeddings_layer_inp_mix(mix_mc.second.get(), true);
    const std::vector<float> mix = host_rows(mix_mc.second.get());

    bool differs = false;
    for (size_t i = 0; i < n_floats && !differs; ++i) {
        differs = std::fabs(mix[i] - mean[i]) > LAYER_INP_TOLERANCE * std::max(1.0f, std::fabs(mean[i]));
    }

    // the device path writes the same rows to the device buffer, one row of n_embd per tapped layer at its batch index
    llama_context * ctx_dev = dev_mc.second.get();
    llama_set_embeddings_layer_inp(ctx_dev, lid, true);
    llama_set_embeddings_layer_inp_mix(ctx_dev, true);
    llama_set_embeddings_layer_inp_dev(ctx_dev, true);
    const ggml_tensor * dev = ctx_dev->get_layer_inp_dev();
    const bool dev_ok = dev != nullptr && dev->ne[0] == (int64_t) n_embd && dev->ne[1] >= (int64_t) LAYER_INP_N_TOKENS;
    std::vector<float> mix_dev(n_floats, LAYER_INP_STALE);
    if (dev_ok) {
        decode_layer_inp_tokens(ctx_dev, tokens);
        llama_synchronize(ctx_dev);
        ggml_backend_tensor_get(dev, mix_dev.data(), 0, n_floats * sizeof(float));
    }
    const bool same = dev_ok && layer_inp_rows_match(mix_dev, mix, n_embd, 0);

    const bool ok = written(mean) && written(mix) && differs && same;
    if (!ok) {
        printf("FAIL: qwen4exp layer %u input rows (stream mean written: %s, stream mix written: %s, mix differs from the "
               "mean: %s, device rows: %s)\n", lid, written(mean) ? "yes" : "no", written(mix) ? "yes" : "no",
               differs ? "yes" : "no", !dev_ok ? "no buffer of n_embd" : same ? "same" : "differ");
        return 1;
    }
    printf("layer input stream-mix test passed\n");
    return 0;
}

static llama_context_ptr tree_test_ctx(llama_model * model, uint32_t n_rs_seq, uint32_t n_ubatch, uint32_t n_seq_max = 1) {
    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx           = 0;
    cparams.n_threads       = 4;
    cparams.n_threads_batch = 4;
    cparams.n_ubatch        = n_ubatch;
    cparams.n_rs_seq        = n_rs_seq;
    cparams.n_seq_max       = n_seq_max;
    llama_context_ptr ctx(llama_init_from_model(model, cparams));
    if (!ctx) {
        throw std::runtime_error("failed to create llama context");
    }
    return ctx;
}

// a tree batch that the context cannot verify as one tree fails to decode (-1), without an abort and without a change to
// the memory: a valid tree decodes after it. (A tree within the rollback slots also fits in one ubatch: the recurrent
// split needs n_ubatch > n_rs_seq + 1)
static int test_tree_verify_batches() {
    const size_t seed = 1234;
    init_normal_pool(seed, 0.1f);
    ggml_backend_dev_t cpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    GGML_ASSERT(cpu != nullptr);

    auto metadata = get_gguf_ctx(LLM_ARCH_QWEN4EXP, true);
    llama_model_ptr model = get_model(metadata.get(), nullptr, seed, 0.1f, { cpu });
    const auto tokens = get_tokens(8, llama_vocab_n_tokens(llama_model_get_vocab(model.get())), seed);

    // entry: token index, position, sequence, tree parent (-2: none)
    struct entry { int tok; llama_pos pos; llama_seq_id seq; int32_t parent; };
    struct test_case {
        const char *       name;
        uint32_t           n_rs_seq;
        uint32_t           n_ubatch;
        std::vector<entry> entries;
    };
    const test_case cases[] = {
        { "more tokens than rollback slots + 1", 2, 64, { { 4, 4, 0, -1 }, { 5, 5, 0, 0 }, { 6, 5, 0, 0 }, { 7, 6, 0, 1 } } },
        { "an entry without a parent",           2, 64, { { 4, 4, 0, -1 }, { 5, 5, 0, 0 }, { 6, 6, 0, -2 } } },
        { "a parent of another sequence",        2, 64, { { 4, 4, 0, -1 }, { 5, 5, 0, 0 }, { 6, 5, 1, 0 } } },
        { "a child not one past its parent",     2, 64, { { 4, 4, 0, -1 }, { 5, 6, 0, 0 } } },
        { "roots at two positions",              2, 64, { { 4, 4, 0, -1 }, { 5, 5, 0, -1 } } },
    };

    int n_fail = 0;
    for (const test_case & tc : cases) {
        llama_context_ptr ctx = tree_test_ctx(model.get(), tc.n_rs_seq, tc.n_ubatch, 2);
        GGML_ASSERT(llama_tree_verify_supported(ctx.get()));

        common_batch batch(ctx.get());
        for (llama_seq_id s = 0; s < 2; ++s) {
            for (llama_pos p = 0; p < 4; ++p) {
                batch.add(tokens[p], p, s, false);
            }
        }
        const bool prompt_ok = llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0;

        batch.clear();
        for (const entry & e : tc.entries) {
            batch.add(tokens[e.tok], e.pos, e.seq, true);
            batch.tokens.back().tree_parent = e.parent;
        }
        const int32_t ret = llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get());

        // the memory is as before: the valid tree of the support test decodes and is accepted
        batch.clear();
        batch.add(tokens[4], 4, 0, true);
        batch.tokens.back().tree_parent = -1;
        batch.add(tokens[5], 5, 0, true);
        batch.tokens.back().tree_parent = 0;
        const bool next_ok = llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0 &&
            llama_memory_seq_pos_max(llama_get_memory(ctx.get()), 0) == 5;

        const bool ok = prompt_ok && ret == -1 && next_ok;
        printf("%s: tree batch with %s: decode returned %d (expected -1), valid tree after it %s\n", ok ? "ok" : "FAIL",
               tc.name, ret, next_ok ? "ok" : "failed");
        n_fail += ok ? 0 : 1;
    }

    if (n_fail > 0) {
        printf("FAIL: invalid tree batches, %d of %zu cases\n", n_fail, sizeof(cases) / sizeof(cases[0]));
        return 1;
    }
    printf("invalid tree batch test passed\n");
    return 0;
}

// a tree whose accepted path is not the first branch, then a few tokens: the logits and the recurrent state equal those of
// the path decoded as a chain. The tree: root r (pos 4) with children a and b (pos 5), a child c of b and a child d of a
// (pos 6), in the batch order r a b c d. The accepted path r b c leaves a and d, the last of them after the path's end
static int test_tree_verify_path() {
    const size_t seed = 1234;
    init_normal_pool(seed, 0.1f);
    ggml_backend_dev_t cpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    GGML_ASSERT(cpu != nullptr);

    auto metadata = get_gguf_ctx(LLM_ARCH_QWEN4EXP, true);
    llama_model_ptr model = get_model(metadata.get(), nullptr, seed, 0.1f, { cpu });
    const uint32_t n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model.get()));
    const auto tokens = get_tokens(12, n_vocab, seed);

    // tokens: 0-3 prompt, r = 4, a = 5, b = 6, c = 7, d = 8, then 9-11
    const int path[3] = { 4, 6, 7 };

    llama_context_ptr ctx_tree  = tree_test_ctx(model.get(), 4, 64);
    llama_context_ptr ctx_chain = tree_test_ctx(model.get(), 4, 64);

    bool ok = true;
    for (llama_context * ctx : { ctx_tree.get(), ctx_chain.get() }) {
        common_batch batch(ctx);
        for (llama_pos p = 0; p < 4; ++p) {
            batch.add(tokens[p], p, 0, false);
        }
        ok = ok && llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0;

        batch.clear();
        if (ctx == ctx_tree.get()) {
            const struct { int tok; llama_pos pos; int32_t parent; } tree[5] = {
                { 4, 4, -1 }, { 5, 5, 0 }, { 6, 5, 0 }, { 7, 6, 2 }, { 8, 6, 1 },
            };
            for (const auto & e : tree) {
                batch.add(tokens[e.tok], e.pos, 0, true);
                batch.tokens.back().tree_parent = e.parent;
            }
            ok = ok && llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0;

            llama_memory_t mem = llama_get_memory(ctx);
            const bool keep[5] = { true, false, true, true, false };
            ok = ok && llama_memory_tree_accept(mem, 0, keep, 5, 6) && llama_memory_seq_rm(mem, 0, 7, -1);
        } else {
            for (int k = 0; k < 3; ++k) {
                batch.add(tokens[path[k]], 4 + k, 0, true);
            }
            ok = ok && llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0;
        }
    }
    if (!ok) {
        printf("FAIL: tree verify path: the tree or the chain did not decode\n");
        return 1;
    }

    // one token at a time after the path, as decode steps run
    std::vector<float> logits[2];
    for (int i = 0; i < 2; ++i) {
        llama_context * ctx = i == 0 ? ctx_tree.get() : ctx_chain.get();
        common_batch batch(ctx);
        for (int k = 0; k < 3 && ok; ++k) {
            batch.clear();
            batch.add(tokens[9 + k], 7 + k, 0, true);
            ok = llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0;
            const float * l = ok ? llama_get_logits_ith(ctx, 0) : nullptr;
            ok = ok && l != nullptr;
            if (ok) {
                logits[i].insert(logits[i].end(), l, l + n_vocab);
            }
        }
    }
    if (!ok) {
        printf("FAIL: tree verify path: a token after the path did not decode\n");
        return 1;
    }

    // the recurrent states (PARTIAL_ONLY: the KV cells, whose order differs, are left out)
    std::vector<uint8_t> state[2];
    for (int i = 0; i < 2; ++i) {
        llama_context * ctx = i == 0 ? ctx_tree.get() : ctx_chain.get();
        state[i].resize(llama_state_seq_get_size_ext(ctx, 0, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY));
        state[i].resize(llama_state_seq_get_data_ext(ctx, state[i].data(), state[i].size(), 0, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY));
    }

    // the last position of the sequence in each part of the memory
    llama_memory_t mem_tree  = llama_get_memory(ctx_tree.get());
    llama_memory_t mem_chain = llama_get_memory(ctx_chain.get());
    const double err       = nmse(logits[1], logits[0]);
    const bool   same_pos  = llama_memory_seq_pos_max(mem_tree, 0) == llama_memory_seq_pos_max(mem_chain, 0) &&
                             llama_memory_seq_pos_min(mem_tree, 0) == llama_memory_seq_pos_min(mem_chain, 0) &&
                             llama_memory_seq_pos_max(mem_tree, 0) == 9;
    // the state blobs: the same header, then f32 states. The tree kernel may sum in another order than the chain one (it
    // does on ARM CPUs), so the states compare by nmse, read as f32 words (equal words, the header among them, add 0)
    double rs_err = state[0].size() == state[1].size() && !state[0].empty() ? 0.0 : INFINITY;
    if (std::isfinite(rs_err)) {
        const size_t n = state[0].size() / sizeof(float);
        std::vector<float> a(n), b(n);
        memcpy(a.data(), state[1].data(), n*sizeof(float));
        memcpy(b.data(), state[0].data(), n*sizeof(float));
        double sum_d = 0.0, sum_a = 0.0;
        for (size_t i = 0; i < n; ++i) {
            if (memcmp(&a[i], &b[i], sizeof(float)) == 0) {
                continue;
            }
            if (!std::isfinite(a[i]) || !std::isfinite(b[i])) {
                sum_d = INFINITY;
                break;
            }
            sum_d += ((double) a[i] - b[i]) * ((double) a[i] - b[i]);
            sum_a += (double) a[i] * a[i];
        }
        rs_err = sum_d == 0.0 ? 0.0 : sum_d / std::max(sum_a, 1e-30);
    }
    if (!(err < 1e-10) || !same_pos || !(rs_err < 1e-10)) {
        printf("FAIL: tree verify path: logits after the path nmse %g, positions %s, recurrent state nmse %g (%zu vs %zu bytes)\n",
               err, same_pos ? "ok" : "differ", rs_err, state[0].size(), state[1].size());
        return 1;
    }
    printf("tree verify path test passed (logits nmse %.3g, recurrent state nmse %.3g)\n", err, rs_err);
    return 0;
}

// tree verify where llama_tree_verify_supported(): qwen4exp with rollback slots. There a tree decodes and its accepted path
// is kept; on any other context a batch with tree parents fails to decode, without an abort, and the next decode works
static int test_tree_verify_support() {
    const size_t seed = 1234;
    init_normal_pool(seed, 0.1f);
    ggml_backend_dev_t cpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    GGML_ASSERT(cpu != nullptr);

    struct test_case {
        llm_arch arch;
        bool     moe;
        uint32_t n_rs_seq;
        bool     supported;
    };
    const test_case cases[] = {
        { LLM_ARCH_QWEN4EXP, true,  2, true  },
        { LLM_ARCH_QWEN4EXP, true,  0, false }, // no rollback slots
        { LLM_ARCH_QWEN35,   false, 2, false }, // the delta net's conv slides over the batch
        { LLM_ARCH_INKLING2, true,  2, false }, // same for its conv
        { LLM_ARCH_LLAMA,    false, 0, false }, // a KV cache only, but the graph is not checked
    };

    int n_fail = 0;
    for (const test_case & tc : cases) {
        auto metadata = get_gguf_ctx(tc.arch, tc.moe);
        llama_model_ptr model = get_model(metadata.get(), nullptr, seed, 0.1f, { cpu });

        llama_context_params cparams = llama_context_default_params();
        cparams.n_ctx           = 0;
        cparams.n_threads       = 4;
        cparams.n_threads_batch = 4;
        cparams.n_ubatch        = 64;
        cparams.n_rs_seq        = tc.n_rs_seq;
        llama_context_ptr ctx(llama_init_from_model(model.get(), cparams));
        if (!ctx) {
            throw std::runtime_error("failed to create llama context");
        }
        llama_memory_t mem = llama_get_memory(ctx.get());

        const bool supported = llama_tree_verify_supported(ctx.get());
        const auto tokens    = get_tokens(8, llama_vocab_n_tokens(llama_model_get_vocab(model.get())), seed);

        common_batch batch(ctx.get());
        for (llama_pos p = 0; p < 4; ++p) {
            batch.add(tokens[p], p, 0, false);
        }
        const bool prompt_ok = llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0;

        // a root after the prompt and two children of it (positions are depths)
        batch.clear();
        batch.add(tokens[4], 4, 0, true);
        batch.tokens.back().tree_parent = -1;
        batch.add(tokens[5], 5, 0, true);
        batch.tokens.back().tree_parent = 0;
        batch.add(tokens[6], 5, 0, true);
        batch.tokens.back().tree_parent = 0;
        const bool tree_decoded = llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0;

        // keep the root and the second child
        const bool keep[3] = { true, false, true };
        const bool tree_ok = supported ?
            tree_decoded && llama_memory_tree_accept(mem, 0, keep, 3, 5) && llama_memory_seq_rm(mem, 0, 6, -1) :
            !tree_decoded;

        batch.clear();
        batch.add(tokens[7], supported ? 6 : 4, 0, true);
        const bool next_ok = llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0;

        const bool ok = prompt_ok && supported == tc.supported && tree_ok && next_ok;
        char arch_name[64] = {};
        llama_model_meta_val_str(model.get(), "general.architecture", arch_name, sizeof(arch_name));
        printf("%s: %s, n_rs_seq %u: tree verify %s (expected %s), tree batch %s, next decode %s\n", ok ? "ok" : "FAIL",
               arch_name, tc.n_rs_seq, supported ? "supported" : "not supported",
               tc.supported ? "supported" : "not supported", tree_decoded ? "decoded" : "rejected", next_ok ? "ok" : "failed");
        n_fail += ok ? 0 : 1;
    }

    if (n_fail > 0) {
        printf("FAIL: tree verify support, %d of %zu cases\n", n_fail, sizeof(cases) / sizeof(cases[0]));
        return 1;
    }
    printf("tree verify support test passed\n");

    return test_tree_verify_batches() + test_tree_verify_path();
}

static constexpr int LAYER_INP_READ_ROUNDS   = 4;
static constexpr int LAYER_INP_READ_N_TOKENS = 4;
static constexpr int DFLASH_FIXTURE_TAP      = 1; // dflash.target_layers of get_borrowing_dflash_metadata()

static int n_device_event_waits = 0;

// a GPU-typed CPU device with host no-op events (CPU compute is synchronous) that counts device-side event waits
static ggml_backend_dev_t get_event_counting_gpu() {
    static ggml_backend_device dev = [] {
        ggml_backend_device copy = *ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
        copy.iface.get_type = [](ggml_backend_dev_t) { return GGML_BACKEND_DEVICE_TYPE_GPU; };
        copy.iface.init_backend = [](ggml_backend_dev_t dev, const char * params) {
            auto cpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
            auto backend = cpu->iface.init_backend(cpu, params);
            backend->device = dev;
            backend->iface.event_record = [](ggml_backend_t, ggml_backend_event_t) {};
            backend->iface.event_wait   = [](ggml_backend_t, ggml_backend_event_t) { ++n_device_event_waits; };
            return backend;
        };
        copy.iface.event_new         = [](ggml_backend_dev_t dev) { return new ggml_backend_event { dev, nullptr }; };
        copy.iface.event_free        = [](ggml_backend_dev_t, ggml_backend_event_t event) { delete event; };
        copy.iface.event_synchronize = [](ggml_backend_dev_t, ggml_backend_event_t) {};
        return copy;
    }();
    return &dev;
}

// the target decodes a batch, the drafter absorbs its rows from the target's layer input device buffer
static void decode_and_absorb(llama_context * target, llama_context * draft, int round, bool sync_draft) {
    common_batch batch(target);
    common_batch absorb(draft);
    for (int i = 0; i < LAYER_INP_READ_N_TOKENS; ++i) {
        const llama_pos pos = round * LAYER_INP_READ_N_TOKENS + i;
        const llama_pos pos_arr[4] = { pos, pos, pos, 0 };
        batch.add(pos % llama_vocab_n_tokens(llama_model_get_vocab(llama_get_model(target))), pos, 0,
                  i == LAYER_INP_READ_N_TOKENS - 1);
        absorb.add_embd_row(i, pos_arr, 0, false);
    }
    GGML_ASSERT(llama_process(target, LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0);
    GGML_ASSERT(llama_process(draft, LLAMA_PROCESS_TYPE_DECODE, absorb.get()) == 0);
    if (sync_draft) {
        llama_synchronize(draft);
    }
}

// the target's device-side waits for the drafter's read of its layer inputs over all rounds
static int count_layer_inp_read_waits(bool sync_draft) {
    const size_t seed = 1234;
    ggml_backend_dev_t dev = get_event_counting_gpu();
    auto metadata = get_gguf_ctx(LLM_ARCH_QWEN35, false);
    auto target = get_model_and_ctx(metadata.get(), nullptr, seed, 0.1f, { dev });
    llama_set_embeddings_layer_inp(target.second.get(), DFLASH_FIXTURE_TAP, true);
    llama_set_embeddings_layer_inp_dev(target.second.get(), true);

    llama_model_ptr draft_model = get_borrowing_dflash(seed, dev);
    auto cp = llama_context_default_params();
    cp.n_ctx = 128;
    cp.n_batch = cp.n_ubatch = LAYER_INP_READ_N_TOKENS;
    cp.n_seq_max = 1;
    cp.ctx_other = target.second.get();
    llama_context_ptr draft(llama_init_from_model(draft_model.get(), cp));
    GGML_ASSERT(draft && llama_supports_embd_row(draft.get()));

    n_device_event_waits = 0;
    for (int round = 0; round < LAYER_INP_READ_ROUNDS; ++round) {
        decode_and_absorb(target.second.get(), draft.get(), round, sync_draft);
    }
    return n_device_event_waits;
}

// the target waits on the device for the drafter's read of its layer inputs only while that read may be pending
static int test_layer_inp_read_event() {
    init_normal_pool(1234, 0.1f); // fill_normal draws from the shared pool
    const int waits_synced  = count_layer_inp_read_waits(true);
    const int waits_pending = count_layer_inp_read_waits(false);
    if (waits_synced != 0 || waits_pending != LAYER_INP_READ_ROUNDS - 1) {
        printf("FAIL: layer input read waits %d after drafter synchronize (expected 0), %d without (expected %d)\n",
               waits_synced, waits_pending, LAYER_INP_READ_ROUNDS - 1);
        return 1;
    }
    printf("layer input read event: passed\n");
    return 0;
}

// removes the files on every return from the test
struct temp_files {
    std::vector<std::string> paths;
    ~temp_files() {
        for (const std::string & path : paths) {
            std::remove(path.c_str());
        }
    }
};

// the ranges a load with no_alloc records are the ones a load that maps the file wraps, and a tied token embedding
// that the CPU and a device both map is reported as wrapped by both
static int test_fit_mapped_ranges() {
    const size_t seed = 1234;
    init_normal_pool(seed, 0.1f); // fill_normal draws from the shared pool (upstream 8542e94350f)
    // unique per run, so that concurrent runs do not share the files
    const std::string prefix = (std::filesystem::temp_directory_path() /
        ("test-fit-mapped-ranges-" + std::to_string(std::random_device{}()) + "-")).string();
    temp_files files = { { prefix + "tied.gguf" } };
    const std::string & path_tied = files.paths[0];

    size_t tok_embd_bytes = 0;
    {
        auto metadata = get_gguf_ctx(LLM_ARCH_LLAMA, false);
        auto model = get_model_and_ctx(metadata.get(), nullptr, seed, 0.1f, {});
        tok_embd_bytes = ggml_nbytes(model.first->tok_embd);
        // written without output.weight, so that the load ties the output to token_embd
        gguf_context_ptr tied(gguf_init_empty());
        gguf_set_kv(tied.get(), metadata.get());
        for (const auto & [name, tensor] : model.first->tensors_by_name) {
            if (name != "output.weight" && gguf_find_tensor(tied.get(), tensor->name) < 0) {
                gguf_add_tensor(tied.get(), tensor);
            }
        }
        gguf_write_to_file(tied.get(), path_tied.c_str(), false);
    }

    if (!llama_supports_mmap()) {
        printf("fit mapped ranges test skipped: this system cannot map a file\n");
        return 0;
    }

    // without the extra buffer types the CPU holds no repacked copies, so its weights are all mapped
    auto mparams = llama_model_default_params();
    mparams.use_extra_bufts = false;
    mparams.no_alloc        = true;
    mparams.load_mode       = LLAMA_LOAD_MODE_NONE;
    llama_model_ptr probe(llama_model_load_from_file(path_tied.c_str(), mparams));
    mparams.no_alloc  = false;
    mparams.load_mode = LLAMA_LOAD_MODE_MMAP;
    llama_model_ptr mapped(llama_model_load_from_file(path_tied.c_str(), mparams));
    if (!probe || !mapped) {
        printf("FAIL: could not load the tied model\n");
        return 1;
    }
    auto cparams = llama_context_default_params();
    cparams.n_ctx     = 128;
    cparams.n_batch   = cparams.n_ubatch = 8;
    cparams.n_seq_max = 1;
    llama_context_ptr mapped_ctx(llama_init_from_model(mapped.get(), cparams));
    if (!mapped_ctx) {
        printf("FAIL: could not create a context on the mapped model\n");
        return 1;
    }

    // a mapping load's buffers take the device's mapped buffer type, the probe records under its default one;
    // a device that cannot wrap host memory, such as CUDA, copies its weights and maps none
    auto device_of = [](ggml_backend_buffer_type_t buft) {
        ggml_backend_dev_t dev = ggml_backend_buft_get_device(buft);
        return dev ? dev : ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    };
    std::map<ggml_backend_dev_t, size_t> wrapped_by_device;
    for (const auto & [buft, mb] : llama_get_memory_breakdown(mapped_ctx.get())) {
        ggml_backend_dev_t dev = device_of(buft);
        ggml_backend_dev_props props;
        ggml_backend_dev_get_props(dev, &props);
        if (props.caps.buffer_from_host_ptr) {
            wrapped_by_device[dev] += mb.model;
        }
    }

    bool ok = true;
    bool device_maps = false; // a device other than the CPU wraps mapped weights
    ggml_backend_dev_t cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    for (const auto & [dev, wrapped] : wrapped_by_device) {
        ggml_backend_buffer_type_t buft = ggml_backend_dev_buffer_type(dev);
        size_t recorded = 0;
        for (int32_t i = 0; i < llama_model_n_mapped_ranges(probe.get(), buft); i++) {
            size_t size            = 0;
            size_t max_tensor_size = 0;
            llama_model_mapped_range(probe.get(), buft, i, &size, &max_tensor_size);
            recorded += size;
        }
        if (recorded != wrapped) {
            printf("FAIL: %s: the probe recorded %zu mapped bytes, the mapping load wraps %zu\n",
                    ggml_backend_dev_name(dev), recorded, wrapped);
            ok = false;
        }
        device_maps = device_maps || (dev != cpu_dev && recorded > 0);
    }
    ggml_backend_buffer_type_t cpu_buft = ggml_backend_dev_buffer_type(cpu_dev);

    // only a device holding the output beside the CPU's input embedding maps the tied weight twice
    const size_t shared = llama_model_mapped_shared_size(probe.get(), cpu_buft);
    const size_t want   = device_maps ? tok_embd_bytes : 0;
    if (shared != want) {
        printf("FAIL: the CPU's mapped weights a device wraps too: %zu bytes, want %zu\n", shared, want);
        ok = false;
    }
    if (ok) {
        printf("fit mapped ranges test passed: %zu tied bytes wrapped by a device too\n", shared);
    }
    return ok ? 0 : 1;
}

// a target and a DFlash draft that borrows its token_embd, so that the draft cannot create its context alone
struct borrowing_pair {
    size_t   draft_bytes    = 0; // the drafter's own weights
    size_t   borrowed_bytes = 0; // the target's token_embd, which the drafter borrows
    uint32_t draft_n_layer  = 0;
};

static borrowing_pair write_borrowing_pair(size_t seed, const std::string & path_target, const std::string & path_draft) {
    borrowing_pair pair;
    auto metadata = get_gguf_ctx(LLM_ARCH_QWEN35, false);
    // more layers than the drafter, so that the reported layer count tells the two apart
    gguf_set_val_u32(metadata.get(), "qwen35.block_count", 4);
    auto target = get_model_and_ctx(metadata.get(), nullptr, seed, 0.1f, {});
    llama_model_save_to_file(target.first.get(), path_target.c_str());
    pair.borrowed_bytes = ggml_nbytes(target.first->tok_embd);
    // written from its metadata and tensors: the model saver knows neither the DFlash keys nor its tensors
    llama_model_ptr draft = get_borrowing_dflash(seed);
    pair.draft_n_layer = llama_model_n_layer(draft.get());
    gguf_context_ptr draft_ctx(gguf_init_empty());
    gguf_set_kv(draft_ctx.get(), get_borrowing_dflash_metadata().get());
    // upstream fd8f8451a2c (#30880) dropped the arch + gguf_ctx model saver, write the gguf directly
    for (const auto & [name, tensor] : draft->tensors_by_name) {
        // tensors_by_name repeats shared tensors such as rope_freqs per layer, the saver skipped them
        if (name != "token_embd.weight" && name != "output.weight" && gguf_find_tensor(draft_ctx.get(), tensor->name) < 0) {
            gguf_add_tensor(draft_ctx.get(), tensor);
            pair.draft_bytes += ggml_nbytes(tensor);
        }
    }
    gguf_write_to_file(draft_ctx.get(), path_draft.c_str(), false);
    return pair;
}

// a draft measured next to its target reports its weights repacked for the CPU as copies
static int test_fit_draft_repacked_weights() {
    const size_t seed = 1234;
    init_normal_pool(seed, 0.1f); // fill_normal draws from the shared pool (upstream 8542e94350f)
    // unique per run, so that concurrent runs do not share the files
    const std::string prefix = (std::filesystem::temp_directory_path() /
        ("test-fit-draft-repack-" + std::to_string(std::random_device{}()) + "-")).string();
    temp_files files = { { prefix + "target.gguf", prefix + "dflash-f32.gguf", prefix + "dflash-q4_0.gguf",
                           prefix + "llama-f32.gguf", prefix + "llama-q4_0.gguf" } };
    const std::string & path_target     = files.paths[0];
    const std::string & path_draft_f32  = files.paths[1];
    const std::string & path_draft_q4_0 = files.paths[2];
    const std::string & path_llama_f32  = files.paths[3];
    const std::string & path_llama_q4_0 = files.paths[4];
    write_borrowing_pair(seed, path_target, path_draft_f32);
    {
        auto metadata = get_gguf_ctx(LLM_ARCH_LLAMA, false);
        auto model = get_model_and_ctx(metadata.get(), nullptr, seed, 0.1f, {});
        llama_model_save_to_file(model.first.get(), path_llama_f32.c_str());
    }
    // Q4_0 is a type the CPU repacks into its own layout
    llama_model_quantize_params qparams = llama_model_quantize_default_params();
    qparams.ftype = LLAMA_FTYPE_MOSTLY_Q4_0;
    if (llama_model_quantize(path_draft_f32.c_str(), path_draft_q4_0.c_str(), &qparams) != 0 ||
            llama_model_quantize(path_llama_f32.c_str(), path_llama_q4_0.c_str(), &qparams) != 0) {
        printf("FAIL: could not quantize the models to Q4_0\n");
        return 1;
    }

    // without a host buffer type the CPU weights take the extra buffer types, the repacking one included
    auto mparams = llama_model_default_params();
    mparams.n_gpu_layers = 0;
    mparams.no_host      = true;
    auto cparams = llama_context_default_params();
    cparams.n_ctx     = 128;
    cparams.n_batch   = cparams.n_ubatch = 8;
    cparams.n_seq_max = 1;

    std::vector<ggml_backend_dev_t> devs;
    uint32_t n_layer      = 0;
    uint32_t n_layer_skip = 0;
    uint32_t n_ctx_train  = 0;
    uint32_t n_expert     = 0;
    const auto reference = common_get_device_memory_data({ path_llama_q4_0 }, &mparams, &cparams, devs, n_layer,
                                                         n_layer_skip, n_ctx_train, n_expert, GGML_LOG_LEVEL_ERROR);
    if (reference.back().model_copied == 0) {
        printf("draft repacked weights test skipped: this CPU repacks no Q4_0 weights\n");
        return 0;
    }

    bool alone_fails = false;
    try {
        common_get_device_memory_data({ path_draft_q4_0 }, &mparams, &cparams, devs, n_layer, n_layer_skip,
                                      n_ctx_train, n_expert, GGML_LOG_LEVEL_ERROR);
    } catch (const std::exception &) {
        alone_fails = true;
    }
    const common_fit_extra_model draft = { { path_draft_q4_0 }, &mparams, &cparams, false };
    const auto beside = common_get_extra_device_memory_data(&draft, { path_target }, &mparams, &cparams, devs,
                                                            n_layer, n_layer_skip, n_ctx_train, n_expert,
                                                            GGML_LOG_LEVEL_ERROR);

    const size_t copied = beside.back().model_copied;
    if (!alone_fails || copied == 0 || copied > beside.back().model) {
        printf("FAIL: draft repacked weights beside its target: measured %s, %zu bytes repacked of %zu host weight bytes\n",
                alone_fails ? "beside the target" : "alone", copied, beside.back().model);
        return 1;
    }
    printf("draft repacked weights test passed: %zu bytes repacked beside the target\n", copied);
    return 0;
}

// a borrowing draft is measured next to its target with only its own memory, a target of another width is refused
static int test_fit_borrowing_draft() {
    const size_t seed = 1234;
    init_normal_pool(seed, 0.1f); // fill_normal draws from the shared pool (upstream 8542e94350f)
    // unique per run, so that concurrent runs do not share the files
    const std::string prefix = (std::filesystem::temp_directory_path() /
        ("test-fit-borrowing-" + std::to_string(std::random_device{}()) + "-")).string();
    temp_files files = { { prefix + "target.gguf", prefix + "dflash.gguf", prefix + "narrow.gguf" } };
    const std::string & path_target = files.paths[0];
    const std::string & path_draft  = files.paths[1];
    const std::string & path_narrow = files.paths[2];

    const borrowing_pair pair = write_borrowing_pair(seed, path_target, path_draft);
    const size_t   draft_bytes    = pair.draft_bytes;
    const size_t   borrowed_bytes = pair.borrowed_bytes;
    const uint32_t draft_n_layer  = pair.draft_n_layer;
    {
        // a target narrower than the drafter; LLaMA derives its head size from the width
        auto metadata_narrow = get_gguf_ctx(LLM_ARCH_LLAMA, false);
        gguf_set_val_u32(metadata_narrow.get(), "llama.embedding_length", 128);
        auto narrow = get_model_and_ctx(metadata_narrow.get(), nullptr, seed, 0.1f, {});
        llama_model_save_to_file(narrow.first.get(), path_narrow.c_str());
    }

    auto mparams = llama_model_default_params();
    auto cparams = llama_context_default_params();
    cparams.n_ctx     = 128;
    cparams.n_batch   = cparams.n_ubatch = 8;
    cparams.n_seq_max = 1;
    auto mparams_dft = mparams;
    auto cparams_dft = cparams;

    std::vector<ggml_backend_dev_t> devs;
    uint32_t n_layer      = 0;
    uint32_t n_layer_skip = 0;
    uint32_t n_ctx_train  = 0;
    uint32_t n_expert     = 0;

    bool alone_fails = false;
    try {
        common_get_device_memory_data({ path_draft }, &mparams_dft, &cparams_dft, devs, n_layer, n_layer_skip,
                                      n_ctx_train, n_expert, GGML_LOG_LEVEL_ERROR);
    } catch (const std::exception &) {
        alone_fails = true;
    }

    const common_fit_extra_model borrowing = { { path_draft }, &mparams_dft, &cparams_dft, false };
    const auto measured = common_get_extra_device_memory_data(&borrowing, { path_target }, &mparams, &cparams, devs,
                                                              n_layer, n_layer_skip, n_ctx_train, n_expert,
                                                              GGML_LOG_LEVEL_ERROR);
    size_t model   = 0;
    size_t context = 0;
    size_t compute = 0;
    for (const auto & row : measured) {
        model   += row.model;
        context += row.context;
        compute += row.compute;
    }
    const uint32_t measured_n_layer = n_layer;

    // llama_init_from_model logs the reason and returns nullptr
    ggml_log_callback log_callback  = nullptr;
    void *            log_user_data = nullptr;
    llama_log_get(&log_callback, &log_user_data);
    bool width_logged = false;
    llama_log_set([](ggml_log_level level, const char * text, void * user_data) {
        if (level == GGML_LOG_LEVEL_ERROR && strstr(text, "borrowed tensors at width") != nullptr) {
            *(bool *) user_data = true;
        }
    }, &width_logged);
    bool narrow_refused = false;
    try {
        common_get_extra_device_memory_data(&borrowing, { path_narrow }, &mparams, &cparams, devs, n_layer,
                                            n_layer_skip, n_ctx_train, n_expert, GGML_LOG_LEVEL_ERROR);
    } catch (const std::exception &) {
        narrow_refused = true;
    }
    llama_log_set(log_callback, log_user_data);

    // the draft follows the context of the target, above its own training context here
    auto cparams_long     = cparams;
    auto cparams_dft_auto = cparams_dft;
    cparams_long.n_ctx     = 512;
    cparams_dft_auto.n_ctx = 0;
    const common_fit_extra_model following = { { path_draft }, &mparams_dft, &cparams_dft_auto, false };
    const auto followed = common_get_extra_device_memory_data(&following, { path_target }, &mparams, &cparams_long,
                                                              devs, n_layer, n_layer_skip, n_ctx_train, n_expert,
                                                              GGML_LOG_LEVEL_ERROR);
    size_t context_long = 0;
    for (const auto & row : followed) {
        context_long += row.context;
    }

    // an extra model on the weights of the main model counts none of them, and otherwise measures as it does alone
    const common_fit_extra_model sharing = { { path_target }, &mparams_dft, &cparams_dft, true };
    const auto shared = common_get_extra_device_memory_data(&sharing, { path_target }, &mparams, &cparams, devs,
                                                            n_layer, n_layer_skip, n_ctx_train, n_expert,
                                                            GGML_LOG_LEVEL_ERROR);
    const auto alone = common_get_device_memory_data({ path_target }, &mparams_dft, &cparams_dft, devs, n_layer,
                                                     n_layer_skip, n_ctx_train, n_expert, GGML_LOG_LEVEL_ERROR);
    bool same = shared.size() == alone.size();
    for (size_t i = 0; same && i < alone.size(); ++i) {
        same = shared[i].model == 0 && shared[i].context == alone[i].context && shared[i].compute == alone[i].compute;
    }

    bool ok = true;
    if (!alone_fails) {
        LOG_ERR("%s: the borrowing draft was measured without the target\n", __func__);
        ok = false;
    }
    // buffer alignment pads the weights a little, never by a whole borrowed tensor
    if (model < draft_bytes || model >= draft_bytes + borrowed_bytes) {
        LOG_ERR("%s: the borrowing draft measured %zu model bytes, its own weights are %zu\n",
                __func__, model, draft_bytes);
        ok = false;
    }
    if (context == 0 || compute == 0) {
        LOG_ERR("%s: the borrowing draft measured %zu context and %zu compute bytes\n", __func__, context, compute);
        ok = false;
    }
    if (measured_n_layer != draft_n_layer) {
        LOG_ERR("%s: the measurement reported %u layers, the draft has %u\n", __func__, measured_n_layer, draft_n_layer);
        ok = false;
    }
    if (!narrow_refused || !width_logged) {
        LOG_ERR("%s: a draft against a target of another width was not refused for its width\n", __func__);
        ok = false;
    }
    if (context_long <= context) {
        LOG_ERR("%s: the draft measured %zu context bytes at a longer target context, %zu at the shorter\n",
                __func__, context_long, context);
        ok = false;
    }
    if (!same) {
        LOG_ERR("%s: an extra model on the weights of the main model counted them, or measured differently\n", __func__);
        ok = false;
    }
    if (ok) {
        printf("fit borrowing draft tests passed\n");
    }
    return ok ? 0 : 1;
}

static constexpr uint32_t NO_OUTPUT_N_UBATCH      = 256; // n_kv is padded to 256, so every ubatch grows the KQ mask
static constexpr uint32_t NO_OUTPUT_N_UBATCHES    = 3;
static constexpr uint32_t NO_OUTPUT_N_EXPERT_USED = 2;   // the CUDA MoE weighted-reduction fusion needs at least 2
static constexpr size_t   NO_OUTPUT_SEED          = 1234;

static void add_tokens_last_output(llama_batch_ext * batch, const std::vector<llama_token> & tokens) {
    for (size_t i = 0; i < tokens.size(); ++i) {
        const int32_t idx = llama_batch_ext_add_token(batch, 0, tokens[i]);
        GGML_ASSERT(idx >= 0);
        const llama_pos pos = (llama_pos) i;
        llama_batch_ext_set_pos(batch, idx, &pos);
        llama_batch_ext_set_output_logits(batch, idx, i + 1 == tokens.size());
    }
}

// only the last ubatch has an output, so the last MoE layer runs on 0 tokens in the others;
// ctest sets GGML_SCHED_DEBUG_REALLOC=1, which aborts on a re-plan at an unchanged graph size
static int test_moe_no_output_ubatches() {
    init_normal_pool(NO_OUTPUT_SEED, 0.1f); // fill_normal draws from the shared pool (upstream 8542e94350f)
    auto metadata = get_gguf_ctx(LLM_ARCH_QWEN3MOE, true);
    const std::string prefix = llama_arch_name(LLM_ARCH_QWEN3MOE);
    gguf_set_val_u32(metadata.get(), (prefix + ".expert_used_count").c_str(), NO_OUTPUT_N_EXPERT_USED);

    auto mp = llama_model_default_params();
    mp.progress_callback = silent_model_load_progress;
    tensor_data_params tensor_params = { NO_OUTPUT_SEED, 0.1f };
    llama_model_ptr model(llama_model_init_from_user(metadata.get(), set_tensor_data, &tensor_params, mp));
    GGML_ASSERT(model);

    const uint32_t n_tokens = NO_OUTPUT_N_UBATCH * NO_OUTPUT_N_UBATCHES;
    auto cp = llama_context_default_params();
    cp.n_ctx     = n_tokens;
    cp.n_batch   = n_tokens;
    cp.n_ubatch  = NO_OUTPUT_N_UBATCH;
    cp.n_threads = cp.n_threads_batch = 4;
    llama_context_ptr ctx(llama_init_from_model(model.get(), cp));
    GGML_ASSERT(ctx);

    const auto tokens = get_tokens(n_tokens, llama_vocab_n_tokens(llama_model_get_vocab(model.get())), NO_OUTPUT_SEED);
    llama_batch_ext_ptr batch(llama_batch_ext_init(ctx.get()));
    add_tokens_last_output(batch.get(), tokens);
    const int rc = llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get());
    if (rc != 0) {
        printf("FAIL: decode of %u MoE ubatches without outputs returned %d\n", NO_OUTPUT_N_UBATCHES, rc);
        return 1;
    }
    printf("MoE ubatches without outputs passed\n");
    return 0;
}

#ifdef LLAMA_TEST_INTERNALS
static void check_cohere_encode_retry(llama_context * ctx, llama_batch_ext * batch, ggml_backend_dev_t device) {
    auto sched = ctx->get_sched();
    if (!device) {
        device = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    }
    for (int i = 0; i < ggml_backend_sched_get_n_backends(sched); ++i) {
        auto backend = ggml_backend_sched_get_backend(sched, i);
        if (ggml_backend_get_device(backend) != device) {
            continue;
        }
        auto & probe = mtp_probes[backend];
        probe.iface = backend->iface;
        probe.fail = true;
        backend->iface.graph_compute = mtp_graph_compute;
        backend->iface.synchronize = mtp_synchronize;

        GGML_ASSERT(llama_process(ctx, LLAMA_PROCESS_TYPE_ENCODE, batch) == -3);
        GGML_ASSERT(!probe.fail && !probe.pending);
        backend->iface = probe.iface;
        mtp_probes.erase(backend);

        const auto reused = llama_perf_context(ctx).n_reused;
        GGML_ASSERT(llama_process(ctx, LLAMA_PROCESS_TYPE_ENCODE, batch) == 0);
        GGML_ASSERT(llama_perf_context(ctx).n_reused == reused);
        return;
    }
    GGML_ABORT("missing Cohere test backend");
}
#endif

static void check_cross_attention_reuse(llm_arch arch, ggml_backend_dev_t device = nullptr) {
    init_normal_pool(42, 0.1f);
    auto metadata = get_gguf_ctx(arch, false);
    std::vector<ggml_backend_dev_t> devices;
    if (device) {
        devices.push_back(device);
    }
    auto model = get_model(metadata.get(), nullptr, 42, 0.1f, devices);

    const auto n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model.get()));
    const auto decode = [&](bool reuse, bool retry = false) {
        set_env_var("LLAMA_GRAPH_REUSE_DISABLE", reuse ? "0" : "1");
        auto params = llama_context_default_params();
        params.n_threads = params.n_threads_batch = 2;
        params.no_perf = false;
        if (device && !reuse) {
            params.cb_eval = [](ggml_tensor *, bool, void *) { return false; };
        }
        llama_context_ptr ctx(llama_init_from_model(model.get(), params));
        GGML_ASSERT(ctx);

        std::vector<float> logits;
        size_t seed = 42;
        for (const int n : {7, 3, 3}) {
            llama_memory_clear(llama_get_memory(ctx.get()), true);
            const auto audio = get_tokens(n, n_vocab, seed++);
            common_batch batch(ctx.get());
            for (int i = 0; i < n; ++i) {
                batch.add(audio[i], i, 0, true);
            }
#ifdef LLAMA_TEST_INTERNALS
            if (retry) {
                check_cohere_encode_retry(ctx.get(), batch.get(), device);
            } else
#endif
            {
                GGML_ASSERT(llama_process(ctx.get(), LLAMA_PROCESS_TYPE_ENCODE, batch.get()) == 0);
            }
            for (int pos = 0; pos < 4; ++pos) {
                common_batch step(ctx.get());
                step.add(pos + 1, pos, 0, true);
                GGML_ASSERT(llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, step.get()) == 0);
                const auto * row = llama_get_logits_ith(ctx.get(), 0);
                logits.insert(logits.end(), row, row + n_vocab);
            }
        }
        GGML_ASSERT((llama_perf_context(ctx.get()).n_reused > 0) == (reuse && arch == LLM_ARCH_COHERE_ASR_V2));
        return logits;
    };

    const auto reference = decode(false);
    GGML_ASSERT(nmse(reference, decode(true)) < 1e-6);
#ifdef LLAMA_TEST_INTERNALS
    if (arch == LLM_ARCH_COHERE_ASR_V2) {
        GGML_ASSERT(nmse(reference, decode(true, true)) < 1e-6);
    }
#endif
}

static int test_hexagon_moe_overlap(const char * device, const char * model_path) {
    ggml_backend_load_all();
    ggml_backend_dev_t devices[] = {ggml_backend_dev_by_name(device), nullptr};
    GGML_ASSERT(devices[0]);
    auto * reg = ggml_backend_dev_backend_reg(devices[0]);
    GGML_ASSERT(reg && strcmp(ggml_backend_reg_name(reg), "HTP") == 0);
    set_env_var("GGML_HEXAGON_BATCH_EXPERT_UPLOAD", "1");
    set_env_var("GGML_HEXAGON_EXPERT_UPLOAD_THREADS", "4");
    set_env_var("LLAMA_MOE_CACHE_TIMING", "1");
    GGML_ASSERT(ggml_backend_reg_get_proc_address(reg, "ggml_backend_hexagon_upload_experts_v1"));

    const llama_model_tensor_buft_override overrides[] = {
        {LLM_FFN_EXPS_REGEX, ggml_backend_cpu_buffer_type()},
        {nullptr, nullptr},
    };
    auto mp = llama_model_default_params();
    mp.devices = devices;
    mp.tensor_buft_overrides = overrides;
    mp.load_mode = LLAMA_LOAD_MODE_MMAP;
    mp.lazy_mode = LLAMA_LAZY_MODE_ON;
    mp.no_host = true;
    mp.use_extra_bufts = false;
    llama_model_ptr model(llama_model_load_from_file(model_path, mp));
    GGML_ASSERT(model);

    struct observations {
        size_t hits = 0;
        size_t misses = 0;
        size_t overlapped = 0;
        ggml_log_callback previous;
        void * previous_data;
    };
    auto run = [&](bool overlap) {
        set_env_var("GGML_HEXAGON_EXPERT_OVERLAP", overlap ? "1" : "0");
        auto cp = llama_context_default_params();
        cp.n_ctx = 64;
        cp.n_batch = cp.n_ubatch = 1;
        cp.n_threads = cp.n_threads_batch = 4;
        cp.moe_cache_size = 1728ULL * 1024 * 1024;
        cp.moe_cache_cpu_share = 0;
        llama_context_ptr ctx(llama_init_from_model(model.get(), cp));
        GGML_ASSERT(ctx);
        const llama_token token = llama_vocab_bos(llama_model_get_vocab(model.get()));
        GGML_ASSERT(token >= 0);
        const auto cold = get_logits(model.get(), ctx.get(), {token});
        llama_memory_clear(llama_get_memory(ctx.get()), true);
        const auto warm = get_logits(model.get(), ctx.get(), {token});

        observations observed;
        llama_log_get(&observed.previous, &observed.previous_data);
        llama_log_set([](ggml_log_level level, const char * message, void * data) {
            auto & observed = *static_cast<observations *>(data);
            double route_ms = 0, upload_ms = 0;
            size_t parallel = 0;
            std::sscanf(message, "llama_moe_cache: ubatch <= 8: hits = %zu, misses = %zu", &observed.hits, &observed.misses);
            std::sscanf(message, "llama_moe_cache: ubatch <= 8: route wait and read %lf ms, expert upload %lf ms, %zu parallel uploads, %zu overlapped",
                        &route_ms, &upload_ms, &parallel, &observed.overlapped);
            observed.previous(level, message, observed.previous_data);
        }, &observed);
        ctx.reset();
        llama_log_set(observed.previous, observed.previous_data);
        GGML_ASSERT(observed.misses > 1 && observed.hits == observed.misses);
        GGML_ASSERT((observed.overlapped > 0) == overlap);
        GGML_ASSERT(!cold.empty() && std::all_of(cold.begin(), cold.end(), [](float x) { return std::isfinite(x); }));
        GGML_ASSERT(cold == warm);
        return cold;
    };
    const auto serial = run(false);
    GGML_ASSERT(run(true) == serial);
    printf("Hexagon MoE shared-expert overlap: PASS\n");
    return 0;
}

// qwen4exp's QSA row lists (decode-size ubatches on Metal) and dense mask (prompt-size ones) are graphs of two
// topologies, each planned at its worst case (llama_context::sched_kind_shape): with GGML_SCHED_DEBUG_REALLOC=1 a
// ubatch whose graph outgrows the plan of its kind aborts. The shapes are those that outgrew the old plans: more than
// 64 sequences, 64 list tokens of fewer sequences than n_seq_max, a dense n_ubatch of at most 64 tokens, and ragged
// verify blocks. On a device without the row lists (CPU) the same batches check the dense and ragged plans.
static int test_qsa_lists_plan() {
    const size_t seed = 1234;
    init_normal_pool(seed, 0.1f);
    set_env_var("GGML_SCHED_DEBUG_REALLOC", "1");

    auto gguf = get_gguf_ctx(LLM_ARCH_QWEN4EXP, true);
    gguf_set_val_u32(gguf.get(), "qwen4exp.attention.indexer.top_k", 8);

    auto mp = llama_model_default_params();
    mp.progress_callback = silent_model_load_progress;
    tensor_data_params tensor_params = { seed, 0.1f };
    llama_model_ptr model(llama_model_init_from_user(gguf.get(), set_tensor_data, &tensor_params, mp));
    GGML_ASSERT(model);
    const int32_t n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model.get()));

    // {seq, n_tokens} per sequence of a batch
    using step_t = std::vector<std::pair<int, int>>;
    auto seqs = [](int n_seqs, int n_tokens, int first = 0) {
        step_t r;
        for (int s = first; s < first + n_seqs; ++s) {
            r.emplace_back(s, n_tokens);
        }
        return r;
    };

    struct config {
        const char *        name;
        uint32_t            n_seq_max;
        uint32_t            n_ubatch;
        uint32_t            n_rs_seq;
        std::vector<step_t> steps;
    };
    const config configs[] = {
        // 64 list tokens of 64 of the 128 sequences, the lists then of 8 sequences of 8 tokens
        { "n_seq_max 128",     128, 512, 0, { seqs(128, 4), seqs(64, 1), seqs(128, 1), seqs(64, 1, 64), seqs(8, 8) } },
        // 64 list tokens of 8 of the 12 sequences: more than the 60 of 12 sequences of 5
        { "n_seq_max 12",       12, 512, 0, { seqs(12, 10), seqs(12, 1), seqs(12, 5), seqs(8, 8), seqs(12, 1) } },
        // n_ubatch 64: the dense prompt of one sequence is no larger than the lists of 8 sequences of 8
        { "n_ubatch 64, 9 seqs", 9,  64, 0, { seqs(1, 64), seqs(9, 7), seqs(1, 64, 1), seqs(9, 1), seqs(8, 8) } },
        { "n_ubatch 64, 8 seqs", 8,  64, 0, { seqs(1, 64), seqs(8, 8), seqs(1, 60, 1), seqs(8, 1) } },
        // rollback slots: ragged verify blocks (3 and 1 tokens), ragged prompts, then the equal split
        { "ragged",              4, 512, 7, { { { 0, 37 }, { 1, 101 }, { 2, 5 }, { 3, 64 } }, { { 0, 3 }, { 1, 8 }, { 2, 1 }, { 3, 5 } },
                                              { { 0, 3 }, { 1, 1 } }, seqs(4, 1), seqs(4, 8) } },
    };

    int n_fail = 0;
    for (const auto & cfg : configs) {
        auto cp = llama_context_default_params();
        cp.n_ctx      = 8192;
        cp.n_batch    = 1024;
        cp.n_ubatch   = cfg.n_ubatch;
        cp.n_seq_max  = cfg.n_seq_max;
        cp.n_rs_seq   = cfg.n_rs_seq;
        cp.kv_unified = true;
        cp.n_threads  = cp.n_threads_batch = 4;
        llama_context_ptr ctx(llama_init_from_model(model.get(), cp));
        GGML_ASSERT(ctx);

        std::vector<llama_pos> n_past(cfg.n_seq_max, 0);
        std::mt19937 rng(seed);
        for (const auto & step : cfg.steps) {
            int32_t n_tokens = 0;
            for (const auto & sq : step) {
                n_tokens += sq.second;
            }
            llama_batch batch = llama_batch_init(n_tokens, 0, 1);
            for (const auto & [seq, n] : step) {
                for (int i = 0; i < n; ++i) {
                    const int32_t j = batch.n_tokens++;
                    batch.token[j]     = (llama_token) (rng() % n_vocab);
                    batch.pos[j]       = n_past[seq]++;
                    batch.n_seq_id[j]  = 1;
                    batch.seq_id[j][0] = seq;
                    batch.logits[j]    = cfg.n_rs_seq > 0 || i == n - 1;
                }
            }
            const int rc = llama_decode(ctx.get(), batch);
            llama_batch_free(batch);
            if (rc != 0) {
                printf("FAIL: %s: decode of %d tokens returned %d\n", cfg.name, n_tokens, rc);
                n_fail++;
                break;
            }
            llama_synchronize(ctx.get());
        }
        printf("%s: %s\n", n_fail == 0 ? "ok" : "FAIL", cfg.name);
    }

    set_env_var("GGML_SCHED_DEBUG_REALLOC", nullptr);

    if (n_fail == 0) {
        printf("QSA row-list plan test passed\n");
    }
    return n_fail == 0 ? 0 : 1;
}

#ifdef LLAMA_TEST_INTERNALS
// qwen4exp reads the shared expert's gate and up weights as one matrix over their bytes when they lie back to back
// (qwen4exp_shexp_gate_up), which only holds for weights in the file layout. Q4_0 weights the CPU repacks into its own
// layout (CPU_REPACK) keep their two matmuls: loaded with the extra buffer types, they give the logits of the same weights
// loaded without them. The same holds for -sm tensor over the GPU devices (meta buffers). The model drops the gate and up
// scales (.scale, .input_scale), which keep the two matmuls too
static int test_shexp_gate_up_repack() {
    const size_t seed = 1234;
    init_normal_pool(seed, 0.1f); // fill_normal draws from the shared pool (upstream 8542e94350f)
    // unique per run, so that concurrent runs do not share the files
    const std::string prefix = (std::filesystem::temp_directory_path() /
        ("test-shexp-gate-up-" + std::to_string(std::random_device{}()) + "-")).string();
    temp_files files = { { prefix + "f32.gguf", prefix + "q4_0.gguf" } };
    {
        auto metadata = get_gguf_ctx(LLM_ARCH_QWEN4EXP, true);
        auto model = get_model_and_ctx(metadata.get(), nullptr, seed, 0.1f, {});
        llama_model_save_to_file(model.first.get(), files.paths[0].c_str());
    }
    // the shared expert's gate and up weights in Q4_0, a type the CPU repacks, the rest as saved
    {
        ggml_context * ctx_data = nullptr;
        gguf_context_ptr src(gguf_init_from_file(files.paths[0].c_str(), { /*.no_alloc =*/ false, /*.ctx =*/ &ctx_data }));
        ggml_context_ptr ctx_data_ptr(ctx_data);
        GGML_ASSERT(src && ctx_data);
        gguf_context_ptr dst(gguf_init_empty());
        gguf_set_kv(dst.get(), src.get());
        std::vector<ggml_context_ptr> quantized_contexts;
        for (int64_t i = 0; i < gguf_get_n_tensors(src.get()); ++i) {
            const std::string name = gguf_get_tensor_name(src.get(), i);
            ggml_tensor * t = ggml_get_tensor(ctx_data, name.c_str());
            GGML_ASSERT(t != nullptr);
            const bool gate_up = name.find("ffn_gate_shexp.") != std::string::npos || name.find("ffn_up_shexp.") != std::string::npos;
            if (gate_up && (name.find(".scale") != std::string::npos || name.find(".input_scale") != std::string::npos)) {
                continue;
            }
            if (!gate_up || name.find(".weight") == std::string::npos) {
                gguf_add_tensor(dst.get(), t);
                continue;
            }
            GGML_ASSERT(t->type == GGML_TYPE_F32 && t->ne[0] % ggml_blck_size(GGML_TYPE_Q4_0) == 0);
            ggml_init_params params = { ggml_row_size(GGML_TYPE_Q4_0, t->ne[0])*ggml_nrows(t) + ggml_tensor_overhead(), nullptr, false };
            ggml_context_ptr ctx(ggml_init(params));
            GGML_ASSERT(ctx);
            ggml_tensor * q = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_Q4_0, t->ne[0], t->ne[1]);
            ggml_set_name(q, name.c_str());
            ggml_quantize_chunk(GGML_TYPE_Q4_0, (const float *) t->data, q->data, 0, ggml_nrows(t), t->ne[0], nullptr);
            gguf_add_tensor(dst.get(), q);
            quantized_contexts.emplace_back(std::move(ctx));
        }
        GGML_ASSERT(gguf_write_to_file(dst.get(), files.paths[1].c_str(), false));
    }

    const auto logits_of = [&](llama_model * model) {
        llama_context_params cparams = llama_context_default_params();
        cparams.n_ctx           = 0;
        cparams.n_ubatch        = 64;
        cparams.n_threads       = 4;
        cparams.n_threads_batch = 4;
        cparams.op_offload      = false;
        llama_context_ptr lctx(llama_init_from_model(model, cparams));
        if (!lctx) {
            throw std::runtime_error("failed to create a context");
        }
        const auto tokens = get_tokens(16, llama_vocab_n_tokens(llama_model_get_vocab(model)), seed);
        return get_logits(model, lctx.get(), tokens);
    };

    // the layers whose gate and up weights lie back to back in a backend layout, where the merged matrix would read them
    const auto n_adjacent_in_backend_layout = [](const llama_model * model, int & n_shexp) {
        int n = 0;
        n_shexp = 0;
        for (const auto & layer : model->layers) {
            const ggml_tensor * gate = layer.ffn_gate_shexp;
            const ggml_tensor * up   = layer.ffn_up_shexp;
            if (gate == nullptr || up == nullptr) {
                continue;
            }
            GGML_ASSERT(layer.ffn_gate_shexp_s == nullptr && layer.ffn_up_shexp_s == nullptr);
            n_shexp++;
            if ((model->has_backend_layout(gate) || model->split_mode() == LLAMA_SPLIT_MODE_TENSOR) &&
                gate->buffer == up->buffer && (const char *) up->data == (const char *) gate->data + ggml_nbytes(gate)) {
                n++;
            }
        }
        return n;
    };

    std::vector<float> logits_plain;
    int n_fail = 0;
    for (int extra = 0; extra <= 1; ++extra) {
        // every layer on the CPU, through its buffer types: without a host buffer type the CPU weights take the extra
        // buffer types, the repacking one included
        ggml_backend_dev_t no_devs[] = { nullptr };
        llama_model_params mparams = llama_model_default_params();
        mparams.devices           = no_devs;
        mparams.n_gpu_layers      = 0;
        mparams.no_host           = true;
        mparams.use_extra_bufts   = extra != 0;
        mparams.progress_callback = silent_model_load_progress;
        llama_model_ptr model(llama_model_load_from_file(files.paths[1].c_str(), mparams));
        if (!model) {
            printf("FAIL: could not load the Q4_0 model\n");
            return 1;
        }

        int n_shexp = 0;
        const int n_repacked_adjacent = n_adjacent_in_backend_layout(model.get(), n_shexp);
        if (n_shexp == 0) {
            printf("FAIL: the model has no shared expert weights\n");
            return 1;
        }
        if (extra && n_repacked_adjacent == 0) {
            printf("shared expert gate/up repack test skipped: this CPU repacks no Q4_0 weights, or not back to back\n");
            continue;
        }
        GGML_ASSERT(extra || n_repacked_adjacent == 0);

        const std::vector<float> logits = logits_of(model.get());
        if (!extra) {
            logits_plain = logits;
            continue;
        }

        // the repacked kernels sum in another order: far below the error of reading repacked bytes as Q4_0 blocks
        const double err = nmse(logits_plain, logits);
        if (!(err < 1e-6)) {
            printf("FAIL: shared expert gate/up repack test: logits with and without the extra buffer types differ, nmse %g\n", err);
            n_fail++;
        } else {
            printf("shared expert gate/up repack test passed (nmse %.3g)\n", err);
        }
    }

    // -sm tensor over the GPU devices: the meta buffer places gate and up at adjacent fake addresses and maps a tensor to
    // its per-device parts by address, where the merged matrix would find the gate's parts alone
    std::vector<ggml_backend_dev_t> devs_meta;
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        if (ggml_backend_dev_buffer_type(dev) != ggml_backend_cpu_buffer_type()) {
            devs_meta.push_back(dev);
        }
    }
    if (devs_meta.empty()) {
        printf("shared expert gate/up -sm tensor test skipped: no GPU device\n");
    } else {
        devs_meta.push_back(nullptr);
        llama_model_params mparams = llama_model_default_params();
        mparams.devices           = devs_meta.data();
        mparams.split_mode        = LLAMA_SPLIT_MODE_TENSOR;
        mparams.progress_callback = silent_model_load_progress;
        llama_model_ptr model(llama_model_load_from_file(files.paths[1].c_str(), mparams));
        if (!model) {
            printf("FAIL: could not load the Q4_0 model with -sm tensor\n");
            return 1;
        }
        int n_shexp = 0;
        const int n_adjacent = n_adjacent_in_backend_layout(model.get(), n_shexp);

        // another backend's Q4_0 kernels round otherwise: far below the error of a missing up half
        const double err = nmse(logits_plain, logits_of(model.get()));
        if (!(err < 1e-3)) {
            printf("FAIL: shared expert gate/up -sm tensor test: logits differ from the CPU's, nmse %g (%d of %d layers "
                   "with gate and up back to back)\n", err, n_adjacent, n_shexp);
            n_fail++;
        } else {
            printf("shared expert gate/up -sm tensor test passed (nmse %.3g, %d of %d layers with gate and up back to back)\n",
                   err, n_adjacent, n_shexp);
        }
    }

    return n_fail > 0 ? 1 : 0;
}
#endif // LLAMA_TEST_INTERNALS
static constexpr size_t      SLOT_ORDER_SEED     = 4321;
static constexpr uint32_t    SLOT_ORDER_N_LAYER  = 8; // 4 recurrent layers at the full attention interval of 2
static constexpr uint32_t    SLOT_ORDER_N_RS_SEQ = 4;
static constexpr uint32_t    SLOT_ORDER_N_TOKENS = 8; // more than n_rs_seq + 1, so every store writes all slots
static constexpr uint32_t    SLOT_ORDER_N_CTX    = 64;
static constexpr const char * SLOT_ORDER_TENSOR  = "s_slot_rev";

struct slot_order_trace {
    int  n_slot_order     = 0;
    int  n_ops_before_set = 0; // compute ops between the slot order and the first store's SET_ROWS
    bool store_reached    = false;
};

static bool is_layout_op(ggml_op op) {
    return op == GGML_OP_NONE || op == GGML_OP_VIEW || op == GGML_OP_RESHAPE || op == GGML_OP_PERMUTE ||
           op == GGML_OP_TRANSPOSE;
}

static bool trace_slot_order_cb(struct ggml_tensor * t, bool ask, void * user_data) {
    if (!ask) {
        return false;
    }
    auto * trace = (slot_order_trace *) user_data;
    if (strcmp(t->name, SLOT_ORDER_TENSOR) == 0) {
        ++trace->n_slot_order;
    } else if (trace->n_slot_order > 0 && !trace->store_reached) {
        if (t->op == GGML_OP_SET_ROWS) {
            trace->store_reached = true;
        } else if (!is_layout_op(t->op)) {
            ++trace->n_ops_before_set;
        }
    }
    return false;
}

// the rollback stores of all conv layers share one slot order per graph, which the first store adds to the graph
static int test_conv_slot_order() {
    init_normal_pool(SLOT_ORDER_SEED, 0.1f);
    auto metadata = get_gguf_ctx(LLM_ARCH_QWEN35, false, SLOT_ORDER_N_LAYER);
    auto mp = llama_model_default_params();
    mp.progress_callback = silent_model_load_progress;
    ggml_backend_dev_t cpu_only[] = { nullptr };
    mp.devices = cpu_only;
    mp.n_gpu_layers = 0;
    tensor_data_params tensor_params = { SLOT_ORDER_SEED, 0.1f };
    llama_model_ptr model(llama_model_init_from_user(metadata.get(), set_tensor_data, &tensor_params, mp));
    GGML_ASSERT(model);

    slot_order_trace trace;
    auto cp = llama_context_default_params();
    cp.n_ctx    = SLOT_ORDER_N_CTX;
    cp.n_batch  = cp.n_ubatch = SLOT_ORDER_N_TOKENS;
    cp.n_rs_seq = SLOT_ORDER_N_RS_SEQ;
    cp.n_threads = cp.n_threads_batch = 4;
    cp.cb_eval           = trace_slot_order_cb;
    cp.cb_eval_user_data = &trace;
    llama_context_ptr ctx(llama_init_from_model(model.get(), cp));
    GGML_ASSERT(ctx);
    if (llama_n_rs_seq(ctx.get()) == 0) {
        printf("FAIL: the context has no rollback slots\n");
        return 1;
    }

    const auto tokens = get_tokens(SLOT_ORDER_N_TOKENS, llama_vocab_n_tokens(llama_model_get_vocab(model.get())), SLOT_ORDER_SEED);
    llama_batch_ext_ptr batch(llama_batch_ext_init(ctx.get()));
    add_tokens_last_output(batch.get(), tokens);
    const int rc = llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get());
    if (rc != 0) {
        printf("FAIL: decode with rollback slots returned %d\n", rc);
        return 1;
    }
    if (trace.n_slot_order != 1) {
        printf("FAIL: the graph holds %d rollback slot orders, expected 1 for all conv layers\n", trace.n_slot_order);
        return 1;
    }
    if (!trace.store_reached || trace.n_ops_before_set != 0) {
        printf("FAIL: %d ops run between the rollback slot order and the first store, expected 0\n", trace.n_ops_before_set);
        return 1;
    }
    printf("one rollback slot order per graph, added by the first store, passed\n");
    return 0;
}

static bool qwen4_rs_names(const ggml_tensor * t, const char * prefix) {
    const ggml_tensor * source = t->view_src ? t->view_src : t;
    return strncmp(source->name, prefix, strlen(prefix)) == 0;
}

struct qwen4_rs_trace {
    int64_t ssm_rows          = 0;
    int64_t conv_rows         = 0;
    int     layers            = 0;
    bool    conv_read_pending = false;
    int     store_before_conv = 0;

    static bool observe(ggml_tensor * t, bool ask, void * data) {
        if (!ask || ggml_is_empty(t)) {
            return false;
        }
        auto & trace = *static_cast<qwen4_rs_trace *>(data);
        if (t->op == GGML_OP_GATED_DELTA_NET) {
            ++trace.layers;
        } else if (t->op == GGML_OP_GET_ROWS) {
            if (qwen4_rs_names(t->src[0], "cache_s_l")) {
                trace.ssm_rows += t->ne[1];
            } else if (qwen4_rs_names(t->src[0], "cache_r_l")) {
                trace.conv_rows += t->ne[1];
            }
        } else if (t->op == GGML_OP_CONCAT && qwen4_rs_names(t->src[0], "cache_r_l")) {
            trace.conv_read_pending = true;
        } else if (t->op == GGML_OP_SSM_CONV) {
            trace.conv_read_pending = false;
        } else if (trace.conv_read_pending && (t->op == GGML_OP_CPY || t->op == GGML_OP_SET_ROWS) &&
                   qwen4_rs_names(t, "cache_r_l")) {
            // Vulkan's direct conv reads an in-place state at the conv node, so the store must come after it
            ++trace.store_before_conv;
        }
        return false;
    }
};

static void dump_qwen4_rs_state(std::ostream & out, llama_context * ctx, llama_seq_id seq) {
    constexpr auto flags = LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY;
    std::vector<uint8_t> state(llama_state_seq_get_size_ext(ctx, seq, flags));
    GGML_ASSERT(!state.empty());
    GGML_ASSERT(llama_state_seq_get_data_ext(ctx, state.data(), state.size(), seq, flags) == state.size());
    out.write(reinterpret_cast<const char *>(state.data()), state.size());
}

static int test_qwen4_rs_inplace(const char * dump_path) {
    constexpr size_t seed = 4321;
    constexpr float stdev = 0.1f;
    init_normal_pool(seed, stdev);
    auto metadata = get_gguf_ctx(LLM_ARCH_QWEN4EXP, false);
    auto mp = llama_model_default_params();
    ggml_backend_dev_t cpu_only[] = { nullptr };
    mp.devices = cpu_only;
    mp.n_gpu_layers = 0;
    mp.progress_callback = silent_model_load_progress;
    tensor_data_params tensor_params = { seed, stdev };
    llama_model_ptr model(llama_model_init_from_user(metadata.get(), set_tensor_data, &tensor_params, mp));
    GGML_ASSERT(model);

    constexpr llama_pos prompt = 4;
    constexpr llama_pos draft = 3;
    constexpr uint32_t n_seqs = 3;
    const int32_t n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model.get()));
    const auto tokens = get_tokens(n_seqs * (prompt + draft + 3), n_vocab, seed);
    std::ofstream dump;
    if (dump_path) {
        dump.exceptions(std::ios::failbit | std::ios::badbit);
        dump.open(dump_path, std::ios::binary);
    }
    qwen4_rs_trace trace;
    auto cp = llama_context_default_params();
    cp.n_ctx = 256;
    cp.n_batch = cp.n_ubatch = 16;
    cp.n_threads = cp.n_threads_batch = 1;
    cp.kv_unified = true;
    cp.cb_eval = qwen4_rs_trace::observe;
    cp.cb_eval_user_data = &trace;
    bool ok = true;

    const auto step = [&](llama_context * ctx, const char * phase, std::initializer_list<llama_seq_id> seqs,
                          llama_pos first, llama_pos end, int64_t rows_per_layer) {
        common_batch batch(ctx);
        for (llama_seq_id seq : seqs) {
            for (llama_pos pos = first; pos < end; ++pos) {
                batch.add(tokens[n_seqs * pos + seq], pos, seq, true);
            }
        }
        trace = {};
        GGML_ASSERT(llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0);
        if (trace.store_before_conv != 0) {
            printf("%s: %d conv stores between an in-place concat and its conv, expected 0\n", phase, trace.store_before_conv);
            ok = false;
        }
        if (rows_per_layer >= 0) {
            printf("%s: %d GDN layers, %" PRId64 " SSM and %" PRId64 " conv gathered rows (expected %" PRId64 " each)\n",
                   phase, trace.layers, trace.ssm_rows, trace.conv_rows, rows_per_layer * trace.layers);
            ok &= trace.layers > 0 && trace.ssm_rows == rows_per_layer * trace.layers &&
                                      trace.conv_rows == rows_per_layer * trace.layers;
        }
        if (dump_path) {
            for (size_t i = 0; i < seqs.size() * (end - first); ++i) {
                const float * logits = llama_get_logits_ith(ctx, i);
                GGML_ASSERT(logits);
                dump.write(reinterpret_cast<const char *>(logits), n_vocab * sizeof(float));
            }
            for (llama_seq_id seq : seqs) {
                dump_qwen4_rs_state(dump, ctx, seq);
            }
        }
    };

    {
        llama_context_ptr ctx(llama_init_from_model(model.get(), cp));
        GGML_ASSERT(ctx);
        step(ctx.get(), "single prompt", { 0 }, 0, prompt, -1);
        step(ctx.get(), "single decode", { 0 }, prompt, prompt + 1, 0);
    }
    cp.n_seq_max = n_seqs;
    {
        // without partial rollback every sequence reads its state in place; a cell swap moves only the swapped rows
        llama_context_ptr ctx(llama_init_from_model(model.get(), cp));
        GGML_ASSERT(ctx);
        step(ctx.get(), "multi prompt, no rollback", { 0, 1, 2 }, 0, prompt, -1);
        step(ctx.get(), "multi decode, no rollback", { 0, 1, 2 }, prompt, prompt + 1, 0);
        GGML_ASSERT(llama_memory_seq_rm(llama_get_memory(ctx.get()), 1, -1, -1));
        step(ctx.get(), "swap, no rollback", { 0, 2 }, prompt + 1, prompt + 2, 2);
    }
    // with partial rollback the states are gathered, so a rollback leaves the graph reusable
    cp.n_rs_seq = draft - 1;
    llama_context_ptr ctx(llama_init_from_model(model.get(), cp));
    GGML_ASSERT(ctx && llama_n_rs_seq(ctx.get()) == cp.n_rs_seq);
    step(ctx.get(), "multi prompt", { 0, 1, 2 }, 0, prompt, -1);
    step(ctx.get(), "multi decode", { 0, 1, 2 }, prompt, prompt + 1, n_seqs);
    const llama_pos verify = prompt + 1;
    step(ctx.get(), "verify middle sequence", { 1 }, verify, verify + draft, 1);
    // Seq 2 takes seq 1's cell: the gather reads both sequences, seq 2's moved row and seq 1's rollback snapshots.
    step(ctx.get(), "swap", { 0, 2 }, verify, verify + 1, -1);
    GGML_ASSERT(llama_memory_seq_rm(llama_get_memory(ctx.get()), 1, verify + 1, -1));
    if (dump_path) {
        dump_qwen4_rs_state(dump, ctx.get(), 1);
    }
    step(ctx.get(), "rollback replay", { 1 }, verify + 1, verify + 2, 1);
    if (dump_path) {
        dump.close();
    }
    return ok ? 0 : 1;
}

// Zero block weights keep the residual equal to the token embedding. The attention gate is sigmoid(0).

#ifdef LLAMA_TEST_VK_QWEN4_ORDER
static gguf_context_ptr qwen4_order_metadata(uint32_t layers) {
    auto meta = get_gguf_ctx(LLM_ARCH_QWEN4EXP, true, layers);
    kv_writer kv(LLM_ARCH_QWEN4EXP, meta.get());
    kv.add_kv(LLM_KV_EMBEDDING_LENGTH,             2048u);
    kv.add_kv(LLM_KV_EMBEDDING_LENGTH_PER_LAYER,    512u); // 4 PLE heads in the fixture
    kv.add_kv(LLM_KV_HYPER_CONNECTION_LOW_RANK,     256u);
    kv.add_kv(LLM_KV_ATTENTION_HEAD_COUNT,           16u);
    kv.add_kv(LLM_KV_ATTENTION_HEAD_COUNT_KV,         2u);
    kv.add_kv(LLM_KV_ATTENTION_KEY_LENGTH,          256u);
    kv.add_kv(LLM_KV_ATTENTION_VALUE_LENGTH,        256u);
    kv.add_kv(LLM_KV_ATTENTION_MAX_ALIBI_BIAS,      0.0f);
    kv.add_kv(LLM_KV_ROPE_DIMENSION_COUNT,           64u);
    kv.add_kv(LLM_KV_ATTENTION_INDEXER_HEAD_COUNT,    4u);
    kv.add_kv(LLM_KV_ATTENTION_INDEXER_KEY_LENGTH,  128u);
    kv.add_kv(LLM_KV_ATTENTION_INDEXER_TOP_K,      2048u); // 512 complete pools of four
    kv.add_kv(LLM_KV_FULL_ATTENTION_INTERVAL,         4u);
    // A non-initial PLE makes the preceding FFN post feed PLE instead of another HC mixer.
    // Choose the first interior recurrent layer for this boundary; its checkpoint ID is not required.
    kv.add_kv(LLM_KV_PLE_LAYERS, std::vector<uint32_t>{1});
    std::vector<uint32_t> ratios(layers, 0);
    for (uint32_t il = 3; il < layers; il += 4) {
        ratios[il] = 4;
    }
    kv.add_kv(LLM_KV_ATTENTION_COMPRESS_RATIOS, ratios);
    kv.add_kv(LLM_KV_SSM_GROUP_COUNT,                16u);
    kv.add_kv(LLM_KV_SSM_TIME_STEP_RANK,             32u);
    kv.add_kv(LLM_KV_SSM_INNER_SIZE,               4096u);
    kv.add_kv(LLM_KV_EXPERT_COUNT,                  256u);
    kv.add_kv(LLM_KV_EXPERT_USED_COUNT,               8u);
    kv.add_kv(LLM_KV_EXPERT_FEED_FORWARD_LENGTH,    512u);
    kv.add_kv(LLM_KV_EXPERT_SHARED_FEED_FORWARD_LENGTH, 512u);
    return meta;
}

static llama_model_ptr qwen4_vk_model(uint32_t layers, ggml_type hc_type) {
    auto meta = qwen4_order_metadata(layers);

    ggml_backend_dev_t cpu_only[] = { nullptr };
    auto mp = llama_model_default_params();
    mp.devices = cpu_only;
    mp.n_gpu_layers = 0;
    mp.no_alloc = true;
    mp.use_extra_bufts = false;
    mp.load_mode = LLAMA_LOAD_MODE_NONE;
    llama_model_ptr shapes(llama_model_init_from_user(meta.get(), nullptr, nullptr, mp));
    GGML_ASSERT(shapes);

    // The virtual loader synthesizes optional scale tensors and skips merged weights. Emit a
    // metadata-only GGUF in the converter's layout and reload it through the normal tensor loader.
    gguf_context_ptr file(gguf_init_empty());
    gguf_set_kv(file.get(), meta.get());
    ggml_context_ptr headers(ggml_init({ 6*layers*ggml_tensor_overhead(), nullptr, true }));
    std::set<const ggml_tensor *> replaced;
    const auto tn = LLM_TN(LLM_ARCH_QWEN4EXP);
    for (uint32_t il = 0; il < layers; ++il) {
        const auto & l = shapes->layers[il];
        auto merge = [&](llm_tensor name, const ggml_tensor * a, const ggml_tensor * b, ggml_type type) {
            GGML_ASSERT(a->ne[0] == b->ne[0]);
            auto * t = ggml_new_tensor_2d(headers.get(), type, a->ne[0], a->ne[1] + b->ne[1]);
            ggml_set_name(t, tn(name, "weight", il).str().c_str());
            gguf_add_tensor(file.get(), t);
            replaced.insert(a);
            replaced.insert(b);
        };
        merge(LLM_TENSOR_HC_ATTN_DOWN_INJECT, l.hc_attn_down, l.hc_attn_inject, hc_type);
        merge(LLM_TENSOR_HC_FFN_DOWN_INJECT,  l.hc_ffn_down,  l.hc_ffn_inject,  hc_type);
        if (shapes->hparams.is_recr(il)) {
            merge(LLM_TENSOR_ATTN_QKV_GATE, l.wqkv, l.wqkv_gate, GGML_TYPE_Q8_0);
            merge(LLM_TENSOR_SSM_BETA_ALPHA_CAT, l.ssm_beta, l.ssm_alpha, GGML_TYPE_BF16);
        }
        // Exercise separate routed projections, the converter's default without --fuse-gate-up-exps.
        const auto * gu = l.ffn_gate_up_exps;
        for (llm_tensor name : {LLM_TENSOR_FFN_GATE_EXPS, LLM_TENSOR_FFN_UP_EXPS}) {
            auto * t = ggml_new_tensor_3d(headers.get(), GGML_TYPE_Q4_K, gu->ne[0], gu->ne[1]/2, gu->ne[2]);
            ggml_set_name(t, tn(name, "weight", il).str().c_str());
            gguf_add_tensor(file.get(), t);
        }
        replaced.insert(gu);
    }
    for (const auto & entry : shapes->tensors_by_name) {
        const auto & name = entry.first;
        if (name.find("scale") != std::string::npos || replaced.count(entry.second)) {
            continue;
        }
        gguf_add_tensor(file.get(), entry.second);
        if (name.find(".ffn_down_exps.weight") != std::string::npos) {
            gguf_set_tensor_type(file.get(), name.c_str(), GGML_TYPE_Q6_K);
        } else if (name.find(".hc_attn_up.weight") != std::string::npos || name.find(".hc_ffn_up.weight") != std::string::npos) {
            gguf_set_tensor_type(file.get(), name.c_str(), hc_type);
        }
    }
    std::vector<uint8_t> metadata(gguf_get_meta_size(file.get()));
    gguf_get_meta_data(file.get(), metadata.data());
    return llama_model_ptr(llama_model_load_from_buffer(std::move(metadata), mp));
}

// Apply the same cache slot bookkeeping as decode without executing the graph.
static llama_memory_context_ptr qwen4_prepare_batch(llama_context * ctx, common_batch & batch,
        llama_batch_allocr & balloc, int & next_pos, int n) {
    batch.clear();
    for (int i = 0; i < n; ++i) {
        batch.add(1, next_pos++, 0, i == n - 1);
    }
    GGML_ASSERT(balloc.init(*batch.get(), llama_get_model(ctx)->vocab, false));
    auto mctx = llama_get_memory(ctx)->init_batch(balloc, n, false);
    GGML_ASSERT(mctx->get_status() == LLAMA_MEMORY_STATUS_SUCCESS && mctx->apply());
    return mctx;
}

static int test_qwen4_vk_graphs(const char * module, bool prefill, bool check_identity = false) {
    // Match the Vulkan probe results: flash attention with the QSA TOP_K_MASK,
    // not TOP_K_ROWS (unsupported on Vulkan). A CPU probe alone would select the latter.
    set_env_var("LLAMA_KV_ROWS_DISABLE", "1");
    set_env_var("LLAMA_TOP_K_MASK_DISABLE", nullptr);
    auto model = qwen4_vk_model(40, prefill ? GGML_TYPE_Q8_0 : GGML_TYPE_BF16);
    GGML_ASSERT(model);
    auto cp = llama_context_default_params();
    cp.n_ctx = prefill ? 2048 : 1024 + 8; // decode: llama-bench -p 0 -d 1024 -n 8, padded to 1280 cells
    cp.n_batch = prefill ? 2048 : 1024;
    cp.n_ubatch = prefill ? 2048 : 1;
    cp.n_threads = cp.n_threads_batch = 1;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    llama_context_ptr ctx(llama_init_from_model(model.get(), cp));
    GGML_ASSERT(ctx);
    const auto & c = ctx->get_cparams();
    GGML_ASSERT(c.flash_attn && c.fused_dsv4_hc_pre && c.fused_dsv4_hc_post &&
                !c.fused_kv_rows && c.fused_top_k_mask);

    auto * mem = llama_get_memory(ctx.get());
    if (prefill) {
        // One requested logit: the last FFN mixer is cropped to one token, the other 79 run full width.
        // Split only on the CPU: the fixture orders and places the graph once using the Vulkan
        // capability model. No model weights, cache payloads or device pipelines are allocated.
        const auto mctx = mem->init_full();
        int status = 0;
        for (const int n : {1, 8, 64, 257, 1033, 2048}) {
            if (!check_identity && n < 1033) { continue; }
            auto * graph = ctx->graph_reserve(n, 1, 1, mctx.get(), true);
            GGML_ASSERT(graph);
            status |= check_identity ? test_vk_order_identity(graph, "prefill", n, true, module)
                                     : test_vk_qwen4_hc_gemm(graph, n, module);
        }
        return status;
    }

    // Apply the same cache slot bookkeeping as decode, but do not execute any graph.
    // init_full() is not equivalent: it re-pools the entire cache and reserves recurrent copies.
    llama_batch_allocr balloc(model->hparams.n_pos_per_embd());
    common_batch batch(ctx.get());
    int next_pos = 0, status = 0;
    auto append = [&](int n, int expected_kv) {
        auto mctx = qwen4_prepare_batch(ctx.get(), batch, balloc, next_pos, n);
        if (expected_kv) {
            const auto * hyb = static_cast<const llama_memory_hybrid_idx_context *>(mctx.get());
            const auto kv = hyb->get_attn()->get_n_kv();
            GGML_ASSERT(n == 1 && kv == uint32_t(expected_kv));
            printf("decode position=%d kv=%u padded QSA pools=%u/512 pool-update width=%u recurrent zero cell=%d\n",
                    next_pos - 1, kv, hyb->get_n_kpool(), hyb->get_n_kpool_new(), hyb->get_recr()->get_rs_z());
            // CPU graph_optimize is null. Split-only preserves the builder's order and use counts.
            ggml_cgraph * graph = ctx->graph_reserve(1, 1, 1, mctx.get(), true);
            GGML_ASSERT(graph);
            status |= check_identity ? test_vk_order_identity(graph, "decode_kv", kv, true, module)
                                     : test_vk_qwen4_order(graph, kv, module);
        }
        GGML_ASSERT(!mctx->next());
    };
    append(1, 256);   // warmup on an empty sequence
    append(1022, 0);
    append(1, 1024);  // requested exact KV width
    append(1, 1280);  // first generated token after the benchmark's 1024-token prompt
    return status;
}

static constexpr uint32_t OUTPUT_DEPS_N_TOKENS = 2048;

static int count_prompt_dep_nodes(llama_context * ctx, const llama_memory_context_i * mctx, uint32_t n_outputs,
                                  const char * module, std::vector<ggml_op> & order) {
    ggml_cgraph * graph = ctx->graph_reserve(OUTPUT_DEPS_N_TOKENS, 1, n_outputs, mctx, true);
    GGML_ASSERT(graph);
    return test_vk_alloc_dep_nodes(graph, n_outputs == 0 ? "no output" : "one output", module, order);
}

// A prompt ubatch without outputs runs the cropped last layer on zero rows. Vulkan must add the same allocation
// dependencies as for a ubatch with an output: otherwise the scheduler graph changes size at the first and the last
// ubatch of every prompt, and the re-plan at the current cache size makes every later ubatch re-plan again.
static int test_qwen4_vk_output_deps(const char * module) {
    set_env_var("LLAMA_KV_ROWS_DISABLE", "1");
    set_env_var("LLAMA_TOP_K_MASK_DISABLE", nullptr);
    auto model = qwen4_vk_model(40, GGML_TYPE_Q8_0);
    GGML_ASSERT(model);
    auto cp = llama_context_default_params();
    cp.n_ctx = cp.n_batch = cp.n_ubatch = OUTPUT_DEPS_N_TOKENS;
    cp.n_threads = cp.n_threads_batch = 1;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    llama_context_ptr ctx(llama_init_from_model(model.get(), cp));
    GGML_ASSERT(ctx);
    const auto mctx = llama_get_memory(ctx.get())->init_full();
    std::vector<ggml_op> order_none, order_one;
    const int none = count_prompt_dep_nodes(ctx.get(), mctx.get(), 0, module, order_none);
    const int one  = count_prompt_dep_nodes(ctx.get(), mctx.get(), 1, module, order_one);
    // the allocator plans by node index, so the ordered ops must match too
    const bool same_order = order_none == order_one;
    const bool ok = none >= 0 && none == one && same_order;
    printf("prompt dependency nodes without / with an output: %d / %d, same op order %d: %s\n", none, one, int(same_order),
            ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}

static constexpr uint32_t WIDTH_ORDER_N_TOKENS = 2048;
// the largest query count for which the indexer reads its pooled keys through the row list, see build_qsa_sel
static constexpr uint32_t INDEXER_ROWS_MAX_QUERIES = 63;
static constexpr uint32_t WIDTH_ORDER_ROWS[]   = { 1, 8, INDEXER_ROWS_MAX_QUERIES };
static constexpr uint32_t WIDTH_ORDER_GATHER[] = { INDEXER_ROWS_MAX_QUERIES + 1, 255 };

static int prompt_order(llama_context * ctx, const llama_memory_context_i * mctx, uint32_t n_tokens, const char * module,
                        std::vector<ggml_op> & ops) {
    ggml_cgraph * graph = ctx->graph_reserve(n_tokens, 1, 1, mctx, true);
    GGML_ASSERT(graph);
    const int status = test_vk_alloc_dep_nodes(graph, "width order", module, ops) < 0 ? 1 : 0;
    // a one-token graph reuses the shared indexer weights FILL in its output-row layer: one node fewer than a wider prompt
    ops.erase(std::remove(ops.begin(), ops.end(), GGML_OP_FILL), ops.end());
    return status;
}

// the graph whose output-row layer is as wide as the prompt (one output row) may order a few of that layer's nodes differently
static constexpr uint32_t WIDTH_ORDER_OUTPUT_ROWS = 1;
static constexpr size_t WIDTH_ORDER_SWAP_SPAN = 8;

static bool orders_match_up_to_a_local_swap(const std::vector<ggml_op> & part, const std::vector<ggml_op> & base) {
    if (part.size() != base.size()) {
        return false;
    }
    const auto head = std::mismatch(part.begin(), part.end(), base.begin());
    if (head.first == part.end()) {
        return true;
    }
    const auto tail = std::mismatch(part.rbegin(), part.rend(), base.rbegin());
    const size_t first = head.first - part.begin();
    const size_t last  = part.size() - (tail.first - part.rbegin());
    return last - first <= WIDTH_ORDER_SWAP_SPAN && std::is_permutation(part.begin() + first, part.begin() + last, base.begin() + first);
}

static int compare_orders_against(llama_context * ctx, const llama_memory_context_i * mctx, const char * kind, const char * module,
                                  uint32_t base_tokens, const uint32_t * widths, size_t n_widths) {
    std::vector<ggml_op> base, part;
    int status = prompt_order(ctx, mctx, base_tokens, module, base);
    for (size_t i = 0; i < n_widths; ++i) {
        status |= prompt_order(ctx, mctx, widths[i], module, part);
        const bool same = widths[i] == WIDTH_ORDER_OUTPUT_ROWS ? orders_match_up_to_a_local_swap(part, base) : part == base;
        printf("%s prompt graph of %u tokens: same op order as %u tokens: %s\n", kind, widths[i], base_tokens, same ? "PASS" : "FAIL");
        status |= same ? 0 : 1;
    }
    return status;
}

// Up to INDEXER_ROWS_MAX_QUERIES tokens the indexer reads its keys through the row list: one GET_ROWS fewer per indexer layer
static int compare_scoring_orders(llama_context * ctx, const llama_memory_context_i * mctx, const char * module, uint32_t n_token_wide_layers) {
    std::vector<ggml_op> rows, gather;
    int status = prompt_order(ctx, mctx, INDEXER_ROWS_MAX_QUERIES, module, rows);
    status |= prompt_order(ctx, mctx, WIDTH_ORDER_N_TOKENS, module, gather);
    const auto delta = std::count(gather.begin(), gather.end(), GGML_OP_GET_ROWS) - std::count(rows.begin(), rows.end(), GGML_OP_GET_ROWS);
    const bool exact = delta == (std::ptrdiff_t) n_token_wide_layers;
    printf("scoring GET_ROWS of %u minus %u tokens: %td, token-wide indexer layers %u: %s\n", WIDTH_ORDER_N_TOKENS, INDEXER_ROWS_MAX_QUERIES, (ptrdiff_t) delta,
            n_token_wide_layers, exact ? "PASS" : "FAIL");
    status |= exact ? 0 : 1;
    status |= compare_orders_against(ctx, mctx, "scoring", module, INDEXER_ROWS_MAX_QUERIES, WIDTH_ORDER_ROWS, std::size(WIDTH_ORDER_ROWS));
    return status | compare_orders_against(ctx, mctx, "scoring", module, WIDTH_ORDER_N_TOKENS, WIDTH_ORDER_GATHER, std::size(WIDTH_ORDER_GATHER));
}

static uint32_t count_indexer_layers(const llama_model & model, uint32_t n_scanned) {
    const auto & hp = model.hparams;
    uint32_t n = 0;
    for (uint32_t il = 0; il < n_scanned; ++il) {
        n += !hp.is_recr(il) && hp.dsv4_compress_ratios[il] > 0 ? 1 : 0;
    }
    printf("test model: n_layer %u, n_layer_all %u, indexer layers among the first %u: %u\n", hp.n_layer(), hp.n_layer_all, n_scanned, n);
    return n;
}

// The last layer attends for the output rows alone, so its query width does not follow the token count
static uint32_t count_token_wide_indexer_layers(const llama_model & model) {
    return count_indexer_layers(model, model.hparams.n_layer() - 1);
}

// Order classes: scoring graphs of up to 63 tokens form their own class, all others match the 2048-token order
static int test_qwen4_vk_width_order(const char * module) {
    set_env_var("LLAMA_KV_ROWS_DISABLE", "1");
    set_env_var("LLAMA_TOP_K_MASK_DISABLE", nullptr);
    auto model = qwen4_vk_model(40, GGML_TYPE_Q8_0);
    GGML_ASSERT(model);
    auto cp = llama_context_default_params();
    cp.n_ctx = cp.n_batch = cp.n_ubatch = WIDTH_ORDER_N_TOKENS;
    cp.n_threads = cp.n_threads_batch = 1;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    llama_context_ptr ctx(llama_init_from_model(model.get(), cp));
    GGML_ASSERT(ctx);
    auto * mem = static_cast<llama_memory_hybrid_idx *>(llama_get_memory(ctx.get()));
    const auto scoring = mem->init_full();
    return compare_scoring_orders(ctx.get(), scoring.get(), module, count_token_wide_indexer_layers(*model));
}

static int test_qwen4_indexer_graphs(const char * module) {
    // Match Vulkan's mask route.
    set_env_var("LLAMA_KV_ROWS_DISABLE", "1");
    set_env_var("LLAMA_TOP_K_MASK_DISABLE", nullptr);
    set_env_var("GGML_VK_FUSE_SELECT_MASK", "1");
    auto model = qwen4_vk_model(40, GGML_TYPE_BF16); // ten QSA layers, H=4 D=128
    GGML_ASSERT(model && model->no_alloc());
    auto cp = llama_context_default_params();
    cp.n_ctx = 36864; // the cases below end at 36050 live cells
    cp.n_batch = cp.n_ubatch = 2048;
    cp.n_threads = cp.n_threads_batch = 1;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    llama_context_ptr ctx(llama_init_from_model(model.get(), cp));
    GGML_ASSERT(ctx);
    const auto & c = ctx->get_cparams();
    GGML_ASSERT(c.flash_attn && !c.fused_kv_rows && c.fused_top_k_mask);

    common_batch batch(ctx.get());
    llama_batch_allocr balloc(model->hparams.n_pos_per_embd());
    int next_pos = 0, status = 0;
    // Advance a single sequence without computing its activations. The measured-width
    // prompt cases then end at 32768 and 34816 live cells, past the 2048-token budget.
    constexpr int prefix = 32768 - 512;
    while (next_pos < prefix) {
        auto mctx = qwen4_prepare_batch(ctx.get(), batch, balloc, next_pos, std::min(2048, prefix - next_pos));
        GGML_ASSERT(!mctx->next());
    }
    constexpr std::pair<int, bool> cases[] = {{512, true}, {2048, true}, {1033, true}, {65, true}, {64, true}, {1, false}, {8, false}, {63, false}};
    constexpr int n_out = 1; // one requested logit
    const int n_indexer_layers = count_indexer_layers(*model, model->hparams.n_layer());
    for (auto [n, expect_fast] : cases) {
        auto mctx = qwen4_prepare_batch(ctx.get(), batch, balloc, next_pos, n);
        const auto * hyb = static_cast<const llama_memory_hybrid_idx_context *>(mctx.get());
        printf("QSA live cells=%d padded KV=%u padded pools=%u N=%d\n", next_pos,
                hyb->get_attn()->get_n_kv(), hyb->get_n_kpool(), n);
        // Split only: the optimizer and both shape predicates need tensor headers, not activations.
        auto * graph = ctx->graph_reserve(n, 1, n_out, mctx.get(), true);
        GGML_ASSERT(graph);
        status |= test_vk_qwen4_indexer_shape(graph, n, expect_fast, n_out, n_indexer_layers, INDEXER_ROWS_MAX_QUERIES, module);
        GGML_ASSERT(!mctx->next());
    }
    return status;
}
#endif

int main(int argc, char ** argv) {
    // init the logger at max verbosity. filter with a custom callback respecting the user-configure verbosity
    common_log_set_verbosity_thold(LOG_LEVEL_DEBUG);
    common_init();
#ifdef LLAMA_TEST_VK_QWEN4_ORDER
    const bool hc_gemm = argc == 3 && strcmp(argv[1], "--vk-qwen4-hc-gemm") == 0;
    const bool indexer = argc == 3 && strcmp(argv[1], "--vk-qwen4-indexer") == 0;
    const bool identity = argc == 3 && strcmp(argv[1], "--vk-qwen4-order-identity") == 0;
    const bool output_deps = argc == 3 && strcmp(argv[1], "--vk-qwen4-output-deps") == 0;
    const bool width_order = argc == 3 && strcmp(argv[1], "--vk-qwen4-width-order") == 0;
    if (identity || hc_gemm || indexer || output_deps || width_order || (argc == 3 && strcmp(argv[1], "--vk-qwen4-order") == 0)) {
        common_log_set_verbosity_thold(LOG_LEVEL_ERROR);
        set_env_var("GGML_DISABLE_VULKAN", "1");
        set_env_var("GGML_DISABLE_CUDA", "1");
#ifdef LLAMA_TEST_CPU_MODULE
        GGML_ASSERT(ggml_backend_load(LLAMA_TEST_CPU_MODULE));
#endif
        llama_backend_init();
        if (output_deps) {
            return test_qwen4_vk_output_deps(argv[2]);
        }
        if (width_order) {
            return test_qwen4_vk_width_order(argv[2]);
        }
        if (identity) {
            int status = test_qwen4_vk_graphs(argv[2], false, true);
            return status | test_qwen4_vk_graphs(argv[2], true, true);
        }
        return indexer ? test_qwen4_indexer_graphs(argv[2]) : test_qwen4_vk_graphs(argv[2], hc_gemm);
    }
#endif
    llama_backend_init();

#ifdef LLAMA_TEST_INTERNALS
    if (argc == 2 && strcmp(argv[1], "--idx-row-pad") == 0) {
        common_log_set_verbosity_thold(LOG_LEVEL_ERROR);
        return test_idx_row_pad();
    }
#endif

    if (argc == 2 && (strcmp(argv[1], "--mtp-shared") == 0 || strcmp(argv[1], "--mtp-shared-cpu") == 0)) {
#ifdef LLAMA_TEST_INTERNALS
        return test_mtp_shared(strcmp(argv[1], "--mtp-shared-cpu") == 0);
#else
        printf("MTP shared compute: skipped, it needs llama internals this build does not export\n");
        return 0;
#endif
    }
    if (argc == 2 && strcmp(argv[1], "--cohere-cross-attention-reuse") == 0) {
        check_cross_attention_reuse(LLM_ARCH_COHERE_ASR_V2);
        check_cross_attention_reuse(LLM_ARCH_T5);
        ggml_backend_load_all();
        for (const char * name : {"CUDA0", "Vulkan0"}) {
            if (auto device = ggml_backend_dev_by_name(name)) {
                check_cross_attention_reuse(LLM_ARCH_COHERE_ASR_V2, device);
            }
        }
        return 0;
    }
    if (argc == 2 && strcmp(argv[1], "--hadamard-contracts") == 0) {
        return test_hadamard_contracts();
    }
    if (argc == 2 && strcmp(argv[1], "--glm5-kpool-sequences") == 0) {
        return test_glm5_kpool_sequences();
    }
    if (argc == 2 && strcmp(argv[1], "--glm5-invalid-metadata") == 0) {
        return test_glm5_invalid_metadata();
    }
    if (argc == 2 && strcmp(argv[1], "--layer-inp-pos-min") == 0) {
        return test_layer_inp_pos_min();
    }
    if (argc == 2 && strcmp(argv[1], "--layer-inp-mix") == 0) {
        return test_layer_inp_mix();
    }
    if (argc == 2 && strcmp(argv[1], "--tree-verify-support") == 0) {
        return test_tree_verify_support();
    }
    if (argc == 2 && strcmp(argv[1], "--shexp-gate-up-repack") == 0) {
#ifdef LLAMA_TEST_INTERNALS
        return test_shexp_gate_up_repack();
#else
        printf("shared expert gate/up repack test: skipped, it needs llama internals this build does not export\n");
        return 0;
#endif
    }
    if (argc == 2 && strcmp(argv[1], "--layer-inp-read-event") == 0) {
        return test_layer_inp_read_event();
    }
    if (argc == 2 && strcmp(argv[1], "--fit-borrowing-draft") == 0) {
        return test_fit_borrowing_draft();
    }
    if (argc == 2 && strcmp(argv[1], "--fit-draft-repacked-weights") == 0) {
        return test_fit_draft_repacked_weights();
    }
    if (argc == 2 && strcmp(argv[1], "--fit-mapped-ranges") == 0) {
        return test_fit_mapped_ranges();
    }
    if (argc == 2 && strcmp(argv[1], "--moe-no-output-ubatches") == 0) {
        return test_moe_no_output_ubatches();
    }
    if (argc == 4 && strcmp(argv[1], "--hexagon-moe-overlap") == 0) {
        return test_hexagon_moe_overlap(argv[2], argv[3]);
    }
    if (argc == 2 && strcmp(argv[1], "--qsa-lists-plan") == 0) {
        return test_qsa_lists_plan();
    }
    if (argc == 2 && strcmp(argv[1], "--conv-slot-order") == 0) {
        return test_conv_slot_order();
    }
    if ((argc == 2 || argc == 3) && strcmp(argv[1], "--qwen4-rs-inplace") == 0) {
        common_log_set_verbosity_thold(LOG_LEVEL_ERROR);
        return test_qwen4_rs_inplace(argc == 3 ? argv[2] : nullptr);
    }
    std::random_device rd;

    std::string arch_filter;
    size_t seed = rd();
    float stdev = 0.1f;
    std::string out;
    const char * target_backend = nullptr;
    bool kv_shift = false;
    bool qsa_unified_multiseq = false;
    bool qsa_one_seq_rows     = false;
    bool qsa_dense_eval_cb    = false;
    bool rs_seq_cap           = false;
    bool qwen4_packed         = false;
    bool qsa_output_rows      = false;

    int verbosity = LOG_LEVEL_ERROR;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "-h") == 0 || strcmp(argv[i], "--help") == 0) {
            usage(argv);
            return 0;
        } else if (strcmp(argv[i], "--qsa-unified-multiseq") == 0) {
            qsa_unified_multiseq = true;
        } else if (strcmp(argv[i], "--qsa-one-seq-rows") == 0) {
            qsa_one_seq_rows = true;
        } else if (strcmp(argv[i], "--qsa-dense-eval-cb") == 0) {
            qsa_dense_eval_cb = true;
        } else if (strcmp(argv[i], "--rs-seq-cap") == 0) {
            rs_seq_cap = true;
        } else if (strcmp(argv[i], "--qwen4-packed") == 0) {
            qwen4_packed = true;
        } else if (strcmp(argv[i], "--qsa-output-rows") == 0) {
            qsa_output_rows = true;
        } else if (strcmp(argv[i], "-a") == 0 || strcmp(argv[i], "--arch") == 0) {
            if (i + 1 < argc) {
                const std::string arch_name = argv[++i];
                if (llama_arch_from_string(arch_name) != LLM_ARCH_UNKNOWN) {
                    // exact architecture name
                    arch_filter = "^" + arch_name + "$";
                } else {
                    try {
                        std::regex re(arch_name);
                        arch_filter = arch_name;
                    } catch (const std::regex_error & err) {
                        LOG_ERR("%s: invalid architecture regex: %s (%s)\n", __func__, arch_name.c_str(), err.what());
                        return 1;
                    }
                }
            } else {
                usage(argv);
                return 1;
            }
        } else if (strcmp(argv[i], "-s") == 0 || strcmp(argv[i], "--seed") == 0) {
            if (i + 1 < argc) {
                seed = std::stoull(argv[++i]);
            } else {
                usage(argv);
                return 1;
            }
        } else if (strcmp(argv[i], "-d") == 0 || strcmp(argv[i], "--stdev") == 0) {
            if (i + 1 < argc) {
                stdev = std::stof(argv[++i]);
            } else {
                usage(argv);
                return 1;
            }
        } else if (strcmp(argv[i], "-v") == 0) {
            if (i + 1 < argc) {
                verbosity = std::stoull(argv[++i]);
            } else {
                usage(argv);
                return 1;
            }
        } else if (strcmp(argv[i], "-o") == 0 || strcmp(argv[i], "--out") == 0) {
            if (i + 1 < argc) {
                out = argv[++i];
            } else {
                usage(argv);
                return 1;
            }
        } else if (strcmp(argv[i], "-b") == 0 || strcmp(argv[i], "--backend") == 0) {
            if (i + 1 < argc) {
                const char * backend_name = argv[++i];
                ggml_backend_dev_t dev = ggml_backend_dev_by_name(backend_name);
                if (dev == nullptr) {
                    LOG_ERR("%s: unknown backend device: %s\n", __func__, backend_name);
                    return 1;
                }
                target_backend = ggml_backend_dev_name(dev);
            } else {
                usage(argv);
                return 1;
            }
        } else if (strcmp(argv[i], "--kv-shift") == 0) {
            kv_shift = true;
        } else {
            LOG_ERR("%s: unknown argument: %s\n", __func__, argv[i]);
            usage(argv);
            return 1;
        }
    }
    if (stdev <= 0.0f) {
        LOG_ERR("%s: stdev must be > 0\n", __func__);
        return 1;
    }
    LOG_INF("%s: using seed %zu, stdev %f\n", __func__, seed, stdev);

    init_normal_pool(seed, stdev);

    try {
        if (qsa_unified_multiseq) {
            return test_qsa_unified_multiseq(seed, stdev);
        }
        if (qsa_one_seq_rows) {
            return test_qsa_one_seq_rows(seed, stdev);
        }
        if (qsa_dense_eval_cb) {
            return test_qsa_dense_eval_cb(seed, stdev);
        }
        if (qsa_output_rows) {
            return test_qsa_output_rows(seed, stdev);
        }
        if (qwen4_packed) {
            return test_qwen4_packed(seed, stdev);
        }
        if (rs_seq_cap) {
            return test_rs_seq_cap(seed, stdev);
        }
        if (!out.empty()) {
            return save_models(arch_filter, seed, stdev, verbosity, out);
        }
        if (kv_shift) {
            return test_kv_shift(arch_filter, seed, stdev, verbosity);
        }
        return test_backends(arch_filter, seed, stdev, verbosity, target_backend);
    } catch (const std::exception & err) {
        fprintf(stderr, "encountered runtime error: %s\n", err.what());
        return -1;
    }
}
