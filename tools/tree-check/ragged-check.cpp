// ragged ubatch check, run by hand: the same multi-sequence run in two contexts, one with ragged ubatches
// (LLAMA_RS_RAGGED=1) and one with the equal split (LLAMA_RS_RAGGED=0), must give the same logits up to the
// rounding of different batch shapes.
//
// usage: llama-ragged-check -m model.gguf [-f prompt.txt] [-nrs 7] [-ub 512] [-tol 0.25]
//
// 1. prompts of different lengths for 4 sequences in one batch (ragged ubatches vs one per sequence)
// 2. a verify-like batch of different draft counts per sequence, all logits, then a rollback of each sequence to an
//    accepted prefix (seq_rm), as speculative decoding does
// 3. 24 decode steps of one token per sequence (equal ubatches in both contexts)
// A wrong recurrent state, conv window or rollback after 1-2 moves the logits of step 3 far more than batch rounding.
// The exit code is 1 if a logit is not finite or the KL divergence of the two contexts' distributions passes -tol for
// any output.

#include "llama.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

static int n_vocab = 0;

struct run {
    llama_context * ctx = nullptr;
    std::vector<std::vector<float>> out; // the logits of the outputs of the last decode, in batch order
};

static void decode(run & r, const std::vector<llama_token> & toks, const std::vector<llama_pos> & pos,
        const std::vector<llama_seq_id> & seq, const std::vector<int8_t> & want) {
    llama_batch b = llama_batch_init((int32_t) toks.size(), 0, 1);
    for (size_t i = 0; i < toks.size(); ++i) {
        b.token[i]     = toks[i];
        b.pos[i]       = pos[i];
        b.n_seq_id[i]  = 1;
        b.seq_id[i][0] = seq[i];
        b.logits[i]    = want[i];
    }
    b.n_tokens = (int32_t) toks.size();
    if (llama_decode(r.ctx, b)) {
        fprintf(stderr, "decode failed\n");
        exit(1);
    }
    r.out.clear();
    for (size_t i = 0; i < toks.size(); ++i) {
        if (want[i]) {
            const float * l = llama_get_logits_ith(r.ctx, (int32_t) i);
            r.out.emplace_back(l, l + n_vocab);
        }
    }
    llama_batch_free(b);
}

// per output: max |diff| of the logits, the KL divergence of the two distributions and whether the argmax agrees;
// returns the worst KL, infinity if a logit of either context is not finite (std::max would drop a NaN difference).
// the KL rather than the max |diff| decides: logits deep in the tail move by units between batch shapes (Q4_0, Metal)
// while the distribution does not
static double compare(const char * what, const run & a, const run & b, int & n_argmax_diff, double & worst_diff, bool verbose) {
    double worst = 0.0;
    for (size_t o = 0; o < a.out.size(); ++o) {
        const std::vector<float> & la = a.out[o];
        const std::vector<float> & lb = b.out[o];

        double m = 0.0;
        int n_bad = 0;
        for (int i = 0; i < n_vocab; ++i) {
            if (!std::isfinite(la[i]) || !std::isfinite(lb[i])) {
                n_bad++;
                continue;
            }
            m = std::max(m, (double) std::fabs(la[i] - lb[i]));
        }

        double kl = INFINITY;
        if (n_bad == 0) {
            const double max_a = *std::max_element(la.begin(), la.end());
            const double max_b = *std::max_element(lb.begin(), lb.end());
            double sum_a = 0.0;
            double sum_b = 0.0;
            for (int i = 0; i < n_vocab; ++i) {
                sum_a += std::exp(la[i] - max_a);
                sum_b += std::exp(lb[i] - max_b);
            }
            const double lse_a = max_a + std::log(sum_a);
            const double lse_b = max_b + std::log(sum_b);
            kl = 0.0;
            for (int i = 0; i < n_vocab; ++i) {
                const double lpa = la[i] - lse_a;
                kl += std::exp(lpa)*(lpa - (lb[i] - lse_b));
            }
            kl = std::max(kl, 0.0);
        } else {
            printf("  %-24s out %2zu: %d logits not finite\n", what, o, n_bad);
        }

        const auto am = std::max_element(la.begin(), la.end()) - la.begin();
        const auto bm = std::max_element(lb.begin(), lb.end()) - lb.begin();
        n_argmax_diff += am != bm;
        if (verbose || am != bm) {
            printf("  %-24s out %2zu: max |diff| %8.4f  KL %.6f  argmax %6d %6d %s\n", what, o, m, kl, (int) am, (int) bm, am == bm ? "" : "DIFF");
        }
        worst      = std::max(worst, kl);
        worst_diff = std::max(worst_diff, m);
    }
    return worst;
}

int main(int argc, char ** argv) {
    std::string model_path;
    std::string prompt_path;
    int n_rs  = 7;
    int n_ub  = 512;
    int n_gpu = 99;
    // a KL divergence that the rounding of different batch shapes does not reach. Qwen4-35B-A3B on an M5 Ultra (Metal):
    // at most 0.072 (Q4_0) and 0.074 (Q8_0) over all the outputs, while one wrong token kept by a sequence of the ragged
    // context gives 1.23 at the next decode step (and 11.9 at the verify)
    double tol = 0.25;
    for (int i = 1; i < argc; ++i) {
        if      (!strcmp(argv[i], "-m")   && i + 1 < argc) { model_path  = argv[++i]; }
        else if (!strcmp(argv[i], "-f")   && i + 1 < argc) { prompt_path = argv[++i]; }
        else if (!strcmp(argv[i], "-nrs") && i + 1 < argc) { n_rs  = atoi(argv[++i]); }
        else if (!strcmp(argv[i], "-ub")  && i + 1 < argc) { n_ub  = atoi(argv[++i]); }
        else if (!strcmp(argv[i], "-ngl") && i + 1 < argc) { n_gpu = atoi(argv[++i]); }
        else if (!strcmp(argv[i], "-tol") && i + 1 < argc) { tol   = atof(argv[++i]); }
    }
    if (model_path.empty()) {
        fprintf(stderr, "usage: %s -m model.gguf [-f prompt.txt] [-nrs 7] [-ub 512] [-tol 0.25]\n", argv[0]);
        return 1;
    }

    llama_backend_init();

    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = n_gpu;
    llama_model * model = llama_model_load_from_file(model_path.c_str(), mp);
    if (!model) {
        return 1;
    }
    const llama_vocab * vocab = llama_model_get_vocab(model);
    n_vocab = llama_vocab_n_tokens(vocab);

    std::string text =
        "The history of the printing press begins in the fifteenth century, when movable type changed how books were made. "
        "Before that, scribes copied every page by hand, which made books rare and expensive. Within fifty years presses "
        "spread to more than two hundred cities, and the number of printed books grew into the millions. Scholars could now "
        "compare identical copies, which helped standardize spelling, grammar, and the layout of maps and tables. ";
    if (!prompt_path.empty()) {
        std::ifstream f(prompt_path);
        if (!f) {
            fprintf(stderr, "cannot read %s\n", prompt_path.c_str());
            return 1;
        }
        std::stringstream ss;
        ss << f.rdbuf();
        text = ss.str();
    }
    std::vector<llama_token> toks(text.size() + 16);
    const int n_tok = llama_tokenize(vocab, text.c_str(), (int32_t) text.size(), toks.data(), (int32_t) toks.size(), true, false);
    if (n_tok < 2) {
        fprintf(stderr, "the prompt must give at least 2 tokens (got %d)\n", n_tok);
        return 1;
    }
    toks.resize(n_tok);
    // repeat the text after the first token (BOS) until there are enough tokens
    const std::vector<llama_token> body(toks.begin() + 1, toks.end());
    while (toks.size() < 400) {
        toks.insert(toks.end(), body.begin(), body.end());
    }

    const int n_seq = 4;

    run runs[2];
    for (int k = 0; k < 2; ++k) {
#ifdef _WIN32
        _putenv_s("LLAMA_RS_RAGGED", k == 0 ? "0" : "1");
#else
        setenv("LLAMA_RS_RAGGED", k == 0 ? "0" : "1", 1);
#endif
        llama_context_params cp = llama_context_default_params();
        cp.n_ctx      = 8192;
        cp.n_batch    = 2048;
        cp.n_ubatch   = n_ub;
        cp.n_seq_max  = n_seq;
        cp.kv_unified = true;
        cp.n_rs_seq   = n_rs;
        runs[k].ctx = llama_init_from_model(model, cp);
        if (!runs[k].ctx) {
            return 1;
        }
    }

    // per sequence: its prompt length, its tokens are toks shifted by the sequence, so the sequences differ
    const int  plen[n_seq]   = { 37, 101, 5, 64 };
    const int  ndraft[n_seq] = { 3, n_rs + 1, 1, 5 };
    const int  nacc[n_seq]   = { 1, n_rs + 1, 0, 2 };
    auto tok_of = [&](int s, int p) { return toks[(size_t) (1 + 17*s + p) % toks.size()]; };

    int n_pos[n_seq] = { 0 };

    int    n_argmax_diff = 0;
    double worst1 = 0.0, worst2 = 0.0, worst3 = 0.0; // KL
    double worst_diff = 0.0;

    // 1. the prompts
    {
        std::vector<llama_token> t; std::vector<llama_pos> p; std::vector<llama_seq_id> q; std::vector<int8_t> w;
        for (int s = 0; s < n_seq; ++s) {
            for (int i = 0; i < plen[s]; ++i) {
                t.push_back(tok_of(s, i)); p.push_back(i); q.push_back(s); w.push_back(i == plen[s] - 1);
            }
            n_pos[s] = plen[s];
        }
        for (auto & r : runs) {
            decode(r, t, p, q, w);
        }
        worst1 = compare("prompt", runs[0], runs[1], n_argmax_diff, worst_diff, true);
    }

    // 2. uneven verify blocks, then the rollback to the accepted prefix
    {
        std::vector<llama_token> t; std::vector<llama_pos> p; std::vector<llama_seq_id> q; std::vector<int8_t> w;
        for (int s = 0; s < n_seq; ++s) {
            for (int i = 0; i < ndraft[s]; ++i) {
                t.push_back(tok_of(s, n_pos[s] + i)); p.push_back(n_pos[s] + i); q.push_back(s); w.push_back(1);
            }
        }
        for (auto & r : runs) {
            decode(r, t, p, q, w);
        }
        worst2 = compare("verify", runs[0], runs[1], n_argmax_diff, worst_diff, false);
        for (int s = 0; s < n_seq; ++s) {
            n_pos[s] += nacc[s];
            for (auto & r : runs) {
                if (!llama_memory_seq_rm(llama_get_memory(r.ctx), s, n_pos[s], -1)) {
                    fprintf(stderr, "seq_rm failed for seq %d\n", s);
                    return 1;
                }
            }
        }
    }

    // 3. one token per sequence
    for (int step = 0; step < 24; ++step) {
        std::vector<llama_token> t; std::vector<llama_pos> p; std::vector<llama_seq_id> q; std::vector<int8_t> w;
        for (int s = 0; s < n_seq; ++s) {
            t.push_back(tok_of(s, n_pos[s] + 50)); p.push_back(n_pos[s]); q.push_back(s); w.push_back(1);
            n_pos[s]++;
        }
        for (auto & r : runs) {
            decode(r, t, p, q, w);
        }
        char what[64];
        snprintf(what, sizeof(what), "decode %d", step);
        worst3 = std::max(worst3, compare(what, runs[0], runs[1], n_argmax_diff, worst_diff, step == 0 || step == 23));
    }

    printf("worst KL: prompt %.6f, verify %.6f, decode %.6f; worst max |diff| %.4f; argmax differences %d\n",
            worst1, worst2, worst3, worst_diff, n_argmax_diff);

    const double worst = std::max({ worst1, worst2, worst3 });
    const bool   ok    = worst <= tol;
    printf("%s: worst KL %.6f %s tolerance %.6f\n", ok ? "OK" : "FAIL", worst, ok ? "within" : "above", tol);

    for (auto & r : runs) {
        llama_free(r.ctx);
    }
    llama_model_free(model);
    llama_backend_free();

    return ok ? 0 : 1;
}
