#pragma once

// A GGUF for the toy templates (test/toy-templates): the architecture,
// `qvac_toy.kind` and tensor geometry their `match` and recipe sources check,
// with zero weights. Needs ggml-base.

#include "ggml.h"
#include "gguf.h"

#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

namespace toy_gguf {

// `kind` is the toy it matches ("stateless", "multi" or "state"); a `w1_rows`
// other than 32 gives toy.w1 a shape no toy template accepts.
inline bool write(const std::string & path, const std::string & kind, int64_t w1_rows = 32) {
    struct Tensor {
        const char * name;
        int64_t ne0;
        int64_t ne1;  // 0: one dimension
    };
    // Every toy's sources, in GGUF order (ne reversed from the recipe's numpy shapes).
    const std::vector<Tensor> tensors = {
        {"toy.w1", 8, w1_rows}, {"toy.b1", 32, 0}, {"toy.w2", 48, 32}, {"toy.b2", 48, 0}, {"toy.s", 32, 0}};
    size_t bytes = 0;
    for (const Tensor & t : tensors) bytes += sizeof(float) * static_cast<size_t>(t.ne0 * (t.ne1 ? t.ne1 : 1));
    ggml_init_params p{ggml_tensor_overhead() * tensors.size() + bytes + 64 * 1024, nullptr, false};
    ggml_context * ctx = ggml_init(p);
    if (ctx == nullptr) return false;
    gguf_context * g = gguf_init_empty();
    gguf_set_val_str(g, "general.architecture", "qvac-toy");
    gguf_set_val_str(g, "qvac_toy.kind", kind.c_str());
    gguf_set_val_u32(g, "qvac_toy.d_in", 8);
    for (const Tensor & t : tensors) {
        ggml_tensor * x = t.ne1 ? ggml_new_tensor_2d(ctx, GGML_TYPE_F32, t.ne0, t.ne1)
                                : ggml_new_tensor_1d(ctx, GGML_TYPE_F32, t.ne0);
        ggml_set_name(x, t.name);
        std::memset(x->data, 0, ggml_nbytes(x));
        gguf_add_tensor(g, x);
    }
    const bool ok = gguf_write_to_file(g, path.c_str(), false);
    gguf_free(g);
    ggml_free(ctx);
    return ok;
}

}  // namespace toy_gguf
