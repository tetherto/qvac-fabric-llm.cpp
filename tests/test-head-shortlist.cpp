// checks that ranking a head through a Q2_K shortlist picks the same top-k rows, with the same logits, as the full head
// when the full head's top-k lies inside the shortlist, and that the threaded requantize matches a single-pass one
#include "llama-head-shortlist.h"

#include "ggml-backend.h"
#include "ggml-cpp.h"
#include "ggml.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

static const int64_t N_EMBD   = 256;
static const int64_t N_VOCAB  = 2048;
static const int64_t N_ROWS   = 4;
static const int64_t TOP_K    = 16;
// planted head row j of output row r: (PLANT_BASE + j*PLANT_STEP) * h_r plus noise, at a vocab id spread by PLANT_STRIDE
static const float   PLANT_BASE    = 2.0f;
static const float   PLANT_STEP    = 0.25f;
static const int64_t PLANT_STRIDE  = 37;
static const float   HEAD_NOISE    = 0.1f;
static const float   LOGIT_RTOL    = 1e-2f;
static const int     QUANT_THREADS = 3;
static const uint32_t SEED         = 1234;

struct head_case {
    std::vector<float>   head;    // [N_VOCAB][N_EMBD]
    std::vector<float>   h;       // [N_ROWS][N_EMBD]
    std::vector<int32_t> planted; // [N_ROWS][TOP_K]
};

struct candidates {
    std::vector<int32_t> ids;    // [N_ROWS][k]
    std::vector<float>   logits; // [N_ROWS][k]
};

static int32_t planted_id(int64_t r, int64_t j) {
    return (int32_t) (((r * TOP_K + j) * PLANT_STRIDE) % N_VOCAB);
}

static void plant_row(head_case & c, int64_t r, int64_t j) {
    const int32_t id = planted_id(r, j);
    const float   a  = PLANT_BASE + j * PLANT_STEP;
    for (int64_t e = 0; e < N_EMBD; ++e) {
        c.head[id * N_EMBD + e] += a * c.h[r * N_EMBD + e];
    }
    c.planted.push_back(id);
}

static void plant_rows(head_case & c) {
    for (int64_t r = 0; r < N_ROWS; ++r) {
        for (int64_t j = 0; j < TOP_K; ++j) {
            plant_row(c, r, j);
        }
    }
}

static void fill_normal(std::vector<float> & v, float sigma, std::mt19937 & rng) {
    std::normal_distribution<float> dist(0.0f, sigma);
    for (auto & x : v) {
        x = dist(rng);
    }
}

static head_case make_case() {
    std::mt19937 rng(SEED);
    head_case c;
    c.head.resize(N_VOCAB * N_EMBD);
    c.h.resize(N_ROWS * N_EMBD);
    fill_normal(c.head, HEAD_NOISE, rng);
    fill_normal(c.h, 1.0f, rng);
    plant_rows(c);
    return c;
}

static std::vector<uint8_t> quantize(ggml_type type, const std::vector<float> & src) {
    std::vector<uint8_t> dst(ggml_row_size(type, N_EMBD) * N_VOCAB);
    ggml_quantize_chunk(type, src.data(), dst.data(), 0, N_VOCAB, N_EMBD, nullptr);
    return dst;
}

static std::vector<uint8_t> requantize(const std::vector<uint8_t> & head_q8) {
    std::vector<uint8_t> out(ggml_row_size(LLAMA_HEAD_SHORTLIST_TYPE, N_EMBD) * N_VOCAB);
    llama_head_shortlist_quantize(head_q8.data(), GGML_TYPE_Q8_0, out.data(), N_VOCAB, N_EMBD, QUANT_THREADS);
    return out;
}

static bool check_requantize(const std::vector<uint8_t> & head_q8, const std::vector<uint8_t> & got) {
    std::vector<float> f32(N_VOCAB * N_EMBD);
    ggml_get_type_traits(GGML_TYPE_Q8_0)->to_float(head_q8.data(), f32.data(), f32.size());

    const bool ok = got == quantize(LLAMA_HEAD_SHORTLIST_TYPE, f32);
    printf("%s: %d threads match a single pass: %s\n", __func__, QUANT_THREADS, ok ? "OK" : "FAIL");
    return ok;
}

template <typename T>
static std::vector<T> read_tensor(ggml_tensor * t) {
    std::vector<T> out(ggml_nelements(t));
    ggml_backend_tensor_get(t, out.data(), 0, ggml_nbytes(t));
    return out;
}

static candidates read_candidates(const llama_head_candidates & c) {
    return { read_tensor<int32_t>(c.ids), read_tensor<float>(c.logits) };
}

struct graph_out {
    candidates full;
    candidates shortlist;
    candidates coarse; // the coarse head's top LLAMA_HEAD_SHORTLIST_SIZE
};

static graph_out run_graphs(const std::vector<uint8_t> & head_q8, const std::vector<uint8_t> & head_q2, const std::vector<float> & h) {
    const ggml_init_params params = { 64 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
    ggml_context_ptr ctx(ggml_init(params));

    ggml_tensor * head   = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_Q8_0, N_EMBD, N_VOCAB);
    ggml_tensor * coarse = ggml_new_tensor_2d(ctx.get(), LLAMA_HEAD_SHORTLIST_TYPE, N_EMBD, N_VOCAB);
    ggml_tensor * hidden = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, N_EMBD, N_ROWS);

    const llama_head_candidates full      = llama_build_top_k(ctx.get(), ggml_mul_mat(ctx.get(), head, hidden), TOP_K);
    const llama_head_candidates shortlist = llama_build_head_shortlist_top_k(ctx.get(), head, coarse, hidden, LLAMA_HEAD_SHORTLIST_SIZE, TOP_K);
    const llama_head_candidates ranked    = llama_build_top_k(ctx.get(), ggml_mul_mat(ctx.get(), coarse, hidden), LLAMA_HEAD_SHORTLIST_SIZE);

    ggml_cgraph * gf = ggml_new_graph(ctx.get());
    for (ggml_tensor * t : { full.ids, full.logits, shortlist.ids, shortlist.logits, ranked.ids }) {
        ggml_build_forward_expand(gf, t);
    }

    ggml_backend_ptr        backend(ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr));
    ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors(ctx.get(), backend.get()));
    ggml_backend_tensor_set(head,   head_q8.data(), 0, head_q8.size());
    ggml_backend_tensor_set(coarse, head_q2.data(), 0, head_q2.size());
    ggml_backend_tensor_set(hidden, h.data(),       0, h.size() * sizeof(float));
    ggml_backend_graph_compute(backend.get(), gf);

    return { read_candidates(full), read_candidates(shortlist), read_candidates(ranked) };
}

static std::vector<int32_t> sorted_row(const std::vector<int32_t> & ids, int64_t r, int64_t k) {
    std::vector<int32_t> row(ids.begin() + r * k, ids.begin() + (r + 1) * k);
    std::sort(row.begin(), row.end());
    return row;
}

static float logit_of(const candidates & c, int64_t r, int32_t id) {
    for (int64_t k = 0; k < TOP_K; ++k) {
        if (c.ids[r * TOP_K + k] == id) {
            return c.logits[r * TOP_K + k];
        }
    }
    return NAN;
}

static int count_logit_mismatches(const graph_out & out, int64_t r) {
    int mismatches = 0;
    for (int64_t k = 0; k < TOP_K; ++k) {
        const float want = out.full.logits[r * TOP_K + k];
        const float got  = logit_of(out.shortlist, r, out.full.ids[r * TOP_K + k]);
        mismatches += std::fabs(got - want) <= LOGIT_RTOL * std::fabs(want) ? 0 : 1;
    }
    return mismatches;
}

static bool contains_all(const std::vector<int32_t> & haystack, const std::vector<int32_t> & needles) {
    return std::includes(haystack.begin(), haystack.end(), needles.begin(), needles.end());
}

static bool check_row(const graph_out & out, const head_case & c, int64_t r) {
    const auto full      = sorted_row(out.full.ids, r, TOP_K);
    const auto shortlist = sorted_row(out.shortlist.ids, r, TOP_K);
    const auto planted   = sorted_row(c.planted, r, TOP_K);
    const auto coarse    = sorted_row(out.coarse.ids, r, LLAMA_HEAD_SHORTLIST_SIZE);

    const bool precondition = full == planted && contains_all(coarse, full);
    const int  mismatches   = count_logit_mismatches(out, r);
    const bool ok           = precondition && shortlist == full && mismatches == 0;
    printf("row %lld: full top-%lld planted and inside the coarse top-%lld %d, same ids %d, %d logit mismatches: %s\n",
           (long long) r, (long long) TOP_K, (long long) LLAMA_HEAD_SHORTLIST_SIZE, precondition, shortlist == full,
           mismatches, ok ? "OK" : "FAIL");
    return ok;
}

static bool check_rows(const graph_out & out, const head_case & c) {
    bool ok = true;
    for (int64_t r = 0; r < N_ROWS; ++r) {
        ok &= check_row(out, c, r);
    }
    return ok;
}

int main() {
    ggml_backend_load_all();

    const head_case c = make_case();
    const std::vector<uint8_t> head_q8 = quantize(GGML_TYPE_Q8_0, c.head);
    const std::vector<uint8_t> head_q2 = requantize(head_q8);

    bool ok = check_requantize(head_q8, head_q2);
    ok &= check_rows(run_graphs(head_q8, head_q2, c.h), c);
    return ok ? 0 : 1;
}
