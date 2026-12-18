// tree verify check, run by hand: the logits of the nodes of a tree batch against the same paths decoded as chains
//
// usage: llama-tree-check -m model.gguf [-ngl 99]
//
// decodes a prompt and snapshots the sequence, then a tree [a; x1 y1; x2 z2 y2; x3] (a: anchor, children follow their
// parent). From the snapshot, every root-to-leaf path is decoded as one chain batch and one token at a time: a node must
// get the logits of its path, up to the rounding of a different batch (the chain vs one-token difference gives the scale).
// A sibling seen through the mask or a conv window that slid over the batch moves them far more. Last, the tree is decoded
// again, the path a x1 x2 kept (llama_memory_tree_accept + seq_rm), and the next token must match the chain a x1 x2 t.

#include "llama.h"
#include "../../src/llama-ext.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

struct node { int parent; llama_token tok; };

static int n_vocab = 0;

static std::vector<float> logits_row(llama_context * ctx, int i) {
    const float * l = llama_get_logits_ith(ctx, i);
    return std::vector<float>(l, l + n_vocab);
}

static void compare(const char * what, const std::vector<float> & a, const std::vector<float> & b, double & worst) {
    double max_abs = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        max_abs = std::max(max_abs, (double) std::fabs(a[i] - b[i]));
    }
    const auto am = std::max_element(a.begin(), a.end()) - a.begin();
    const auto bm = std::max_element(b.begin(), b.end()) - b.begin();
    printf("  %-30s max |diff| %8.4f  argmax %6d %6d %s\n", what, max_abs, (int) am, (int) bm, am == bm ? "" : "DIFF");
    worst = std::max(worst, max_abs);
}

// decode entries (token, pos, parent; parent -2 = no tree) as one batch, return the logits of every entry
static std::vector<std::vector<float>> decode(llama_context * ctx, const std::vector<llama_token> & toks,
        const std::vector<llama_pos> & pos, const std::vector<int> & parents) {
    llama_batch_ext * be = llama_batch_ext_init(ctx);
    for (size_t i = 0; i < toks.size(); ++i) {
        const int32_t idx = llama_batch_ext_add_token(be, 0, toks[i]);
        const llama_pos p[4] = { pos[i], 0, 0, 0 };
        llama_batch_ext_set_pos(be, idx, p);
        llama_batch_ext_set_output_logits(be, idx, true);
        if (!parents.empty()) {
            llama_batch_ext_set_tree_parent(be, idx, parents[i]);
        }
    }
    if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, be)) {
        fprintf(stderr, "decode failed\n");
        exit(1);
    }
    std::vector<std::vector<float>> res;
    for (size_t i = 0; i < toks.size(); ++i) {
        res.push_back(logits_row(ctx, (int) i));
    }
    llama_batch_ext_free(be);
    return res;
}

int main(int argc, char ** argv) {
    std::string model_path;
    int ngl = 99;
    int n_extra_max = 3;
    for (int i = 1; i < argc; ++i) {
        if (!strcmp(argv[i], "-m") && i + 1 < argc) { model_path = argv[++i]; }
        else if (!strcmp(argv[i], "-ngl") && i + 1 < argc) { ngl = atoi(argv[++i]); }
        else if (!strcmp(argv[i], "-x") && i + 1 < argc) { n_extra_max = atoi(argv[++i]); }
    }
    if (model_path.empty()) {
        fprintf(stderr, "usage: %s -m model.gguf [-ngl n] [-x max extra prompt tokens]\n", argv[0]);
        return 1;
    }

    llama_backend_init();

    auto mparams = llama_model_default_params();
    mparams.n_gpu_layers = ngl;
    llama_model * model = llama_model_load_from_file(model_path.c_str(), mparams);
    if (!model) {
        return 1;
    }
    const llama_vocab * vocab = llama_model_get_vocab(model);
    n_vocab = llama_vocab_n_tokens(vocab);

    auto cparams = llama_context_default_params();
    cparams.n_ctx     = 4096;
    cparams.n_batch   = 512;
    cparams.n_ubatch  = 512;
    cparams.n_seq_max = 1;
    cparams.n_rs_seq  = 15;
    cparams.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    llama_context * ctx = llama_init_from_model(model, cparams);
    if (!ctx) {
        return 1;
    }
    if (!llama_tree_verify_supported(ctx)) {
        fprintf(stderr, "the model or its memory does not verify trees (llama_tree_verify_supported)\n");
        return 1;
    }
    llama_memory_t mem = llama_get_memory(ctx);

    auto tokenize = [&](const std::string & text, bool bos) {
        std::vector<llama_token> t(text.size() + 16);
        t.resize(llama_tokenize(vocab, text.c_str(), (int) text.size(), t.data(), (int) t.size(), bos, false));
        return t;
    };

    const auto prompt_base = tokenize("In computer science, a least recently used cache keeps the items that were used most recently and", true);
    const auto filler      = tokenize(" so on", false);
    const auto cont        = tokenize(" evicts the item that was used least recently when it is full, which keeps the hit rate high", false);

    double worst_tree = 0.0, worst_noise = 0.0, worst_acc = 0.0;

    // the prompt grows by 0 .. n_extra_max tokens, so the tree starts at every offset in the 4-cell k-pool blocks
    for (int n_extra = 0; n_extra <= n_extra_max; ++n_extra) {
        auto prompt = prompt_base;
        for (int i = 0; i < n_extra; ++i) {
            prompt.push_back(filler[i % filler.size()]);
        }
        const llama_pos pos0 = (llama_pos) prompt.size();
        printf("=== prompt of %d tokens\n", (int) pos0);

        llama_memory_seq_rm(mem, 0, -1, -1);
        {
            std::vector<llama_pos> pos(prompt.size());
            for (size_t i = 0; i < pos.size(); ++i) { pos[i] = (llama_pos) i; }
            decode(ctx, prompt, pos, {});
        }
        std::vector<uint8_t> snap(llama_state_seq_get_size(ctx, 0));
        llama_state_seq_get_data(ctx, snap.data(), snap.size(), 0);
        auto restore = [&]() {
            llama_memory_seq_rm(mem, 0, -1, -1);
            if (llama_state_seq_set_data(ctx, snap.data(), snap.size(), 0) == 0) {
                fprintf(stderr, "restore failed\n");
                exit(1);
            }
        };

        // a x1 .. x5 follow the text, the siblings are other tokens; depths 0 .. 5
        const std::vector<node> tree = {
            { -1, cont[0] },
            {  0, cont[1] }, {  0, (cont[1] + 7) % n_vocab },
            {  1, cont[2] }, {  1, (cont[2] + 11) % n_vocab }, {  2, (cont[1] + 13) % n_vocab },
            {  3, cont[3] }, {  5, (cont[2] + 5) % n_vocab },
            {  6, cont[4] },
            {  8, cont[5] },
        };
        std::vector<int> depth(tree.size());
        std::vector<llama_token> t_toks;
        std::vector<llama_pos>   t_pos;
        std::vector<int>         t_par;
        for (size_t i = 0; i < tree.size(); ++i) {
            depth[i] = tree[i].parent < 0 ? 0 : depth[tree[i].parent] + 1;
            t_toks.push_back(tree[i].tok);
            t_pos.push_back(pos0 + depth[i]);
            t_par.push_back(tree[i].parent);
        }

        restore();
        const auto l_tree = decode(ctx, t_toks, t_pos, t_par);

        for (size_t leaf = 1; leaf < tree.size(); ++leaf) {
            bool is_leaf = true;
            for (size_t j = 1; j < tree.size(); ++j) {
                is_leaf &= tree[j].parent != (int) leaf;
            }
            if (!is_leaf) {
                continue;
            }
            std::vector<int> path;
            for (int n = (int) leaf; n >= 0; n = tree[n].parent) {
                path.push_back(n);
            }
            std::reverse(path.begin(), path.end());

            std::string name;
            std::vector<llama_token> c_toks;
            std::vector<llama_pos>   c_pos;
            for (size_t k = 0; k < path.size(); ++k) {
                name += (k ? " " : "") + std::to_string(path[k]);
                c_toks.push_back(tree[path[k]].tok);
                c_pos.push_back(pos0 + (llama_pos) k);
            }
            printf("path %s\n", name.c_str());

            restore();
            const auto l_chain = decode(ctx, c_toks, c_pos, {});

            restore();
            std::vector<std::vector<float>> l_one;
            for (size_t k = 0; k < c_toks.size(); ++k) {
                l_one.push_back(decode(ctx, { c_toks[k] }, { c_pos[k] }, {})[0]);
            }

            for (size_t k = 0; k < path.size(); ++k) {
                char buf[64];
                snprintf(buf, sizeof(buf), "node %d tree vs chain", path[k]);
                compare(buf, l_tree[path[k]], l_chain[k], worst_tree);
                snprintf(buf, sizeof(buf), "node %d chain vs one", path[k]);
                compare(buf, l_chain[k], l_one[k], worst_noise);
            }
        }

        // keep a path of the tree, then decode 2 more tokens: they must match the chain of the path and the same 2
        auto check_accept = [&](const std::vector<int> & path, const char * name) {
            restore();
            decode(ctx, t_toks, t_pos, t_par);
            std::vector<char> keep(tree.size(), 0);
            for (const int n : path) {
                keep[n] = 1;
            }
            const llama_pos pos_last = pos0 + (llama_pos) path.size() - 1;
            if (!llama_memory_tree_accept(mem, 0, (const bool *) keep.data(), (int32_t) keep.size(), pos_last) ||
                !llama_memory_seq_rm(mem, 0, pos_last + 1, -1)) {
                fprintf(stderr, "tree accept failed\n");
                exit(1);
            }
            const llama_token n1 = cont[6], n2 = cont[7];
            const auto l_next = decode(ctx, { n1, n2 }, { pos_last + 1, pos_last + 2 }, {});

            restore();
            std::vector<llama_token> c_toks;
            std::vector<llama_pos>   c_pos;
            for (size_t k = 0; k < path.size(); ++k) {
                c_toks.push_back(tree[path[k]].tok);
                c_pos.push_back(pos0 + (llama_pos) k);
            }
            c_toks.push_back(n1); c_pos.push_back(pos_last + 1);
            c_toks.push_back(n2); c_pos.push_back(pos_last + 2);
            const auto l_ref = decode(ctx, c_toks, c_pos, {});
            printf("accept %s, then 2 tokens\n", name);
            compare("next 1 vs chain", l_next[0], l_ref[path.size()], worst_acc);
            compare("next 2 vs chain", l_next[1], l_ref[path.size() + 1], worst_acc);
        };
        check_accept({ 0, 1, 3, 6 },       "a x1 x2 x3");
        check_accept({ 0, 2, 5, 7 },       "a y1 y2 y3");
        check_accept({ 0, 1, 3, 6, 8, 9 }, "a x1 .. x5");
        check_accept({ 0 },                "a");
    }

    printf("worst |diff|: tree vs chain %.4f, chain vs one at a time %.4f, after accept %.4f\n", worst_tree, worst_noise, worst_acc);

    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
