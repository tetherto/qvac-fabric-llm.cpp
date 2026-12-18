// test-coreml-recipe: grammar and static
// checks, each op of generator version 1 on hand-computed vectors, literals
// and spec patches, dtype promotion, tolerance classes and ULP distance,
// templates and matching, and (with ggml) GgufSource. Portable: Linux and macOS.

#include "generator_test_util.h"

#include "digest.h"
#include "failed.h"
#include "palettize.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstddef>
#include <cstdlib>
#include <fstream>
#include <functional>
#include <mutex>
#include <set>
#include <stdexcept>
#include <string>
#include <system_error>
#include <thread>

#include <sys/wait.h>

#if defined(__APPLE__)
#include <pthread.h>
#include <sys/qos.h>
#endif

#if defined(QVAC_COREML_HAVE_GGML)
#include "ggml.h"
#include "gguf.h"
#endif

using namespace gtest;
using recipe::BlobType;
using recipe::DType;

std::string mutate_dir;  // case_template's rejects() mutates this template dir
std::string g_tool;      // --tool: qvac-coreml-tool (built and passed whenever ggml is)

namespace {

// ---- helpers ---------------------------------------------------------------------

std::string hdr(uint64_t wbs, uint32_t blobs, const std::string & id = "t") {
    return "mlrecipe 1\ntemplate " + id + "\nspec_sha256 " + zeros64() + "\nweight_bin_size " + std::to_string(wbs) +
           "\nblobs " + std::to_string(blobs) + "\n";
}

// Parses, expecting a RecipeError whose message contains `needle`.
void expect_error(const std::string & text, const std::string & needle, int line = -1) {
    try {
        recipe::parse(text);
        CHECK_MSG(false, "parsed, expected an error containing '" + needle + "'");
    } catch (const recipe::RecipeError & e) {
        CHECK_MSG(std::string(e.what()).find(needle) != std::string::npos,
                  std::string("error '") + e.what() + "' lacks '" + needle + "'");
        if (line >= 0) CHECK_MSG(e.line == line, std::string("line of '") + e.what() + "'");
    }
}

const std::string kSrcA = "source \"a\" f32,f16 [2,3]\n";

// Evaluates a recipe over `src`; returns blob payloads.
std::vector<std::vector<uint8_t>> run(const std::string & text, recipe::TensorSource & src, Error * err = nullptr,
                                      recipe::EvalStats * stats = nullptr) {
    std::vector<std::vector<uint8_t>> out;
    recipe::Recipe r;
    try {
        r = recipe::parse(text);
    } catch (const std::exception & e) {
        CHECK_MSG(false, e.what());
        if (err) *err = Error::deterministic(e.what());
        return out;
    }
    Error e = recipe::evaluate(
        r, src,
        [&](const recipe::BlobOut & b) {
            out.emplace_back(b.data, b.data + b.bytes);
            return Error{};
        },
        stats);
    if (err) *err = e;
    CHECK_MSG(err || e.ok(), e.message);
    return out;
}

std::vector<float> f32s(const std::vector<uint8_t> & b) {
    std::vector<float> v(b.size() / 4);
    std::memcpy(v.data(), b.data(), b.size());
    return v;
}
std::vector<uint16_t> f16s(const std::vector<uint8_t> & b) {
    std::vector<uint16_t> v(b.size() / 2);
    std::memcpy(v.data(), b.data(), b.size());
    return v;
}
uint32_t bits(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    return u;
}
float from_bits(uint32_t u) {
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

// ---- grammar ---------------------------------------------------------------------------

void case_grammar_valid() {
    // Comments, blank lines and continuation lines inside ( and [.
    const std::string text = hdr(192, 1) + kSrcA +
                             "# a comment\n"
                             "\n"
                             "let x = reshape(t(\"a\"),   # comment inside an open paren\n"
                             "                [3,\n"
                             "                 2])\n"
                             "blob 64 fp16 6 f16(\n"
                             "    x)\n"
                             "end\n";
    try {
        const recipe::Recipe r = recipe::parse(text);
        CHECK(r.template_id == "t");
        CHECK(r.weight_bin_size == 192);
        CHECK(r.blob_count == 1);
        CHECK(r.sources.size() == 1 && r.sources[0].types.size() == 2);
        CHECK(r.items.size() == 2);
        CHECK(r.items[0].kind == recipe::Item::Kind::let && r.items[0].line == 9);
        CHECK(r.items[1].kind == recipe::Item::Kind::blob && r.items[1].line == 12);
        CHECK(r.items[1].expr->shape == std::vector<int64_t>({3, 2}));
        CHECK(!r.items[1].ulp);  // no op of generator version 1 is ulp
    } catch (const std::exception & e) {
        CHECK_MSG(false, e.what());
    }
    // meta lines are accepted (they enter the digest) after sources.
    try {
        recipe::parse(hdr(192, 1) + kSrcA + "meta \"x.n\" u32\nblob 64 fp16 6 f16(t(\"a\"))\nend\n");
    } catch (const std::exception & e) {
        CHECK_MSG(false, e.what());
    }
}

void case_grammar_errors() {
    const std::string blob = "blob 64 fp16 6 f16(t(\"a\"))\n";
    expect_error("template t\n", "mlrecipe");
    expect_error("mlrecipe 2\n", "version");
    expect_error(hdr(192, 1, "Bad.Id") + kSrcA + blob + "end\n", "template id");
    expect_error("mlrecipe 1\ntemplate t\nspec_sha256 abc\nweight_bin_size 128\nblobs 1\n" + kSrcA + blob + "end\n",
                 "spec_sha256");
    expect_error(hdr(192, 1) + kSrcA + blob, "missing 'end'");
    expect_error(hdr(192, 1) + kSrcA + blob + "end\nblob 1\n", "after 'end'");
    expect_error(hdr(192, 1) + kSrcA + "blob 64 fp16 6 f16(t(\"a\")\nend\n", "unclosed");
    expect_error(hdr(192, 1) + kSrcA + "blob 64 fp16 6 f16(t(\"a\")))\nend\n", "unbalanced");
    expect_error(hdr(192, 1) + "source \"a f32 [2]\n" + blob + "end\n", "unterminated string");
    expect_error(hdr(192, 1) + kSrcA + "bogus 1\n" + blob + "end\n", "unknown line");
    // Unknown and not-yet-available ops.
    expect_error(hdr(192, 1) + kSrcA + "blob 64 fp16 6 f16(frob(t(\"a\")))\nend\n", "unknown op frob");
    expect_error(hdr(192, 1) + kSrcA + "blob 64 fp16 6 f16(full([6], 1))\nend\n", "a later version adds it");
    // Bindings.
    expect_error(hdr(192, 1) + kSrcA + "blob 64 fp16 6 f16(x)\nlet x = t(\"a\")\nend\n", "used before its let", 7);
    expect_error(hdr(192, 1) + kSrcA + "let x = t(\"a\")\nlet x = t(\"a\")\n" + blob + "end\n", "already defined");
    expect_error(hdr(192, 1) + kSrcA + "let add = t(\"a\")\n" + blob + "end\n", "op name");
    expect_error(hdr(192, 1) + kSrcA + "let y = y\n" + blob + "end\n", "used before its let");
    // Sources.
    expect_error(hdr(192, 1) + kSrcA + "blob 64 fp16 6 f16(t(\"b\"))\nend\n", "no source line");
    expect_error(hdr(192, 1) + kSrcA + kSrcA + blob + "end\n", "duplicate source");
    expect_error(hdr(192, 1) + "source \"a\" f99 [2,3]\n" + blob + "end\n", "unknown ggml type");
    expect_error(hdr(192, 1) + "source \"a\" f32 [1,1,1,1,1]\n" + blob + "end\n", "at most 4 dims");
    expect_error(hdr(192, 1) + "let x = 1\n" + kSrcA + blob + "end\n", "source lines come before");
    expect_error(hdr(192, 1) + kSrcA + "meta \"k\" u99\n" + blob + "end\n", "unknown meta type");
    // Casts and dtypes.
    expect_error(hdr(192, 1) + kSrcA + "blob 64 fp16 6 f16(f64(t(\"a\")))\nend\n", "f16() takes f32, not f64");
    expect_error(hdr(192, 1) + kSrcA + "blob 64 fp16 6 t(\"a\")\nend\n", "must end in f16");
    expect_error(hdr(192, 1) + kSrcA + "blob 64 fp32 6 f16(t(\"a\"))\nend\n", "must end in f32");
    expect_error(hdr(192, 1) + kSrcA + "blob 64 fp16 6 f16(f32(f16(t(\"a\"))))\nend\n", "only the top cast");
    expect_error(hdr(192, 1) + kSrcA + "blob 64 bf16 6 f16(t(\"a\"))\nend\n", "blob dtype must be fp16, fp32");
    // Counts, offsets, sizes.
    expect_error(hdr(192, 1) + kSrcA + "blob 64 fp16 7 f16(t(\"a\"))\nend\n", "declares 7 elements");
    expect_error(hdr(192, 1) + kSrcA + "blob 128 fp16 6 f16(t(\"a\"))\nend\n", "running offset 64");
    expect_error(hdr(256, 1) + kSrcA + blob + "end\n", "weight_bin_size 256");
    expect_error(hdr(192, 2) + kSrcA + blob + "end\n", "declares 2 blobs");
    // Numbers.
    expect_error(hdr(192, 1) + kSrcA + "blob 64 fp16 6 f16(mul(t(\"a\"), 0x10))\nend\n", "malformed number");
    expect_error(hdr(192, 1) + kSrcA + "blob 64 fp16 6 f16(mul(t(\"a\"), 1e))\nend\n", "exponent");
    expect_error(hdr(192, 1) + kSrcA + "blob 64 fp16 6 f16(mul(t(\"a\"), 1e999))\nend\n", "out of range");
    // Op arguments.
    expect_error(hdr(192, 1) + kSrcA + "blob 64 fp16 6 f16(reshape(t(\"a\"), [-1,-1]))\nend\n", "one -1");
    expect_error(hdr(192, 1) + kSrcA + "blob 64 fp16 6 f16(reshape(t(\"a\"), [4,2]))\nend\n", "element count");
    expect_error(hdr(192, 1) + kSrcA + "blob 64 fp16 6 f16(permute(t(\"a\"), [0,0]))\nend\n", "permutation");
    expect_error(hdr(192, 1) + kSrcA + "blob 64 fp16 6 f16(take(t(\"a\"), 1, [3]))\nend\n", "out of range");
    expect_error(hdr(192, 1) + kSrcA + "blob 64 fp16 6 f16(take(t(\"a\"), 2, [0]))\nend\n", "axis out of range");
    expect_error(hdr(192, 1) + kSrcA + "blob 64 fp16 12 f16(concat(1, t(\"a\"), reshape(t(\"a\"), [3,2])))\nend\n",
                 "differ off the axis");
    expect_error(hdr(192, 1) + kSrcA + "blob 64 fp16 6 f16(add(t(\"a\"), reshape(t(\"a\"), [3,2])))\nend\n",
                 "do not broadcast");
    expect_error(hdr(192, 1) + kSrcA + "blob 64 fp16 6 f16(clip(t(\"a\"), 2, 1))\nend\n", "lower bound above");
    expect_error(hdr(192, 1) + kSrcA + "blob 64 fp16 6 f16(clip(t(\"a\"), t(\"a\"), 1))\nend\n", "literals");
    expect_error(hdr(192, 1) + kSrcA + "blob 64 fp16 6 f16(add(t(\"a\")))\nend\n", "takes 2 argument");
    expect_error(hdr(192, 1) + kSrcA + "blob 64 fp16 6 f16(reshape(1.0, [1]))\nend\n", "needs an array");
    expect_error(hdr(192, 1) + kSrcA + "blob 64 fp16 6 f16(1.0)\nend\n", "f16() takes f32, not weak");
}

// Shape products that overflow are RecipeErrors, never wrapped counts. The
// reshape below multiplied 2^32 * 2^32 to 0 and then divided by it.
void case_shape_overflow() {
    const std::string w = "source \"w\" f32 [2,3]\n";
    expect_error(hdr(192, 1) + w + "blob 64 fp16 6 f16(reshape(t(\"w\"), [4294967296,4294967296,-1]))\nend\n",
                 "reshape() dims shape", 7);
    expect_error(hdr(192, 1) + w + "blob 64 fp16 6 f16(reshape(t(\"w\"), [4294967296,4294967296]))\nend\n",
                 "reshape() dims shape");
    expect_error(hdr(192, 1) + w + "blob 64 fp16 6 f16(reshape(t(\"w\"), [8,1125899906842624,1024,-1]))\nend\n",
                 "reshape() dims shape");
    // A source whose dims or element count exceed the bound.
    expect_error(hdr(192, 1) + "source \"w\" f32 [9999999999999999999]\nblob 64 fp16 6 f16(t(\"w\"))\nend\n",
                 "is too large");
    expect_error(hdr(192, 1) + "source \"w\" f32 [4294967296,4294967296]\nblob 64 fp16 6 f16(t(\"w\"))\nend\n",
                 "source shape [4294967296,4294967296] has more than");
    // Broadcasting two in-bound shapes to an out-of-bound one.
    const std::string bc = "source \"r\" f32 [1073741824,1]\nsource \"c\" f32 [1,1073741824]\n";
    expect_error(hdr(192, 1) + bc + "blob 64 fp16 6 f16(add(t(\"r\"), t(\"c\")))\nend\n",
                 "shape [1073741824,1073741824] has more than", 8);
    // The same product as an intermediate whose consumer shrinks it again.
    expect_error(hdr(192, 1) + bc + "blob 64 fp16 1073741824 f16(take(add(t(\"r\"), t(\"c\")), 0, [0]))\nend\n",
                 "shape [1073741824,1073741824] has more than", 8);
    // concat() whose axis length overflows, and whose element count does.
    const std::string big = "source \"d\" f32 [1152921504606846975]\n";
    expect_error(hdr(192, 1) + big + "blob 64 fp16 6 f16(concat(0, t(\"d\"), t(\"d\")))\nend\n",
                 "axis length overflows");
    expect_error(hdr(192, 1) + "source \"d\" f32 [288230376151711744,1]\n" +
                     "blob 64 fp16 6 f16(concat(1, t(\"d\"), t(\"d\"), t(\"d\"), t(\"d\"), t(\"d\")))\nend\n",
                 "shape [288230376151711744,5] has more than");
    // Four of the largest blobs: the fourth offset needs 20 digits, which the
    // grammar rejects before any offset arithmetic could wrap.
    std::string blobs;
    uint64_t off = milblob::HEADER_BYTES;
    const uint64_t n = 1152921504606846975ull;  // the largest element count
    for (int i = 0; i < 4; ++i) {
        blobs += "blob " + std::to_string(off) + " fp32 " + std::to_string(n) + " f32(t(\"d\"))\n";
        off = milblob::align_up(off + milblob::METADATA_BYTES + n * 4);
    }
    expect_error(hdr(192, 4) + big + blobs + "end\n", "integer too large", 10);

    // The interpreter checks the shapes it is handed too: a Recipe built or
    // edited outside parse() returns a deterministic error instead of
    // allocating a wrapped count.
    recipe::Recipe r = recipe::parse(recipe_text("t", zeros64(), w, {blob("fp32", 6, "f32(reshape(t(\"w\"), [3,2]))")}));
    for (recipe::Item & it : r.items) {
        if (it.kind == recipe::Item::Kind::blob) it.expr->args[0]->shape = {4294967296, 4294967296};
    }
    MemSource src({TT{"w", T_F32, {2, 3}, {1, 2, 3, 4, 5, 6}}}, {});
    const Error e = recipe::evaluate(r, src, [](const recipe::BlobOut &) { return Error{}; });
    CHECK_MSG(!e.ok() && e.cls == ErrorClass::deterministic && e.message.find("more than") != std::string::npos,
              e.message);
}

// ---- ops on hand-computed vectors ---------------------------------------------------------

MemSource src_a(const std::vector<float> & a, const std::vector<int64_t> & shape = {2, 3}, uint32_t type = T_F32) {
    return MemSource({TT{"a", type, shape, a}}, {});
}

void case_op_t_and_casts() {
    MemSource s = src_a({1.0f, 0.5f, -2.0f, 65504.0f, 1.0f / 3.0f, -0.0f});
    auto out = run(recipe_text("t", zeros64(), kSrcA,
                               {blob("fp16", 6, "f16(t(\"a\"))"), blob("fp32", 6, "f32(t(\"a\"))"),
                                blob("fp32", 6, "f32(f64(t(\"a\")))")}),
                   s);
    CHECK(out.size() == 3);
    if (out.size() != 3) return;
    const auto h = f16s(out[0]);
    CHECK(h == std::vector<uint16_t>({0x3c00, 0x3800, 0xc000, 0x7bff, 0x3555, 0x8000}));
    const auto f = f32s(out[1]);
    CHECK(f.size() == 6 && f[4] == 1.0f / 3.0f && bits(f[5]) == 0x80000000u);
    CHECK(out[2] == out[1]);  // f64 round trip is exact
    // f16 source: t() is the exact widening.
    MemSource s16 = src_a({1.0f, 0.5f, -2.0f, 65504.0f, 0.333251953125f, 0.0f}, {2, 3}, T_F16);
    auto o16 = run(recipe_text("t", zeros64(), kSrcA, {blob("fp32", 6, "f32(t(\"a\"))")}), s16);
    CHECK(!o16.empty() && f32s(o16[0])[4] == 0.333251953125f);
}

void case_op_arith_broadcast() {
    MemSource s({TT{"a", T_F32, {2, 3}, {1, 2, 3, 4, 5, 6}}, TT{"b", T_F32, {3}, {10, 20, 40}},
                 TT{"c", T_F32, {2, 1}, {2, 4}}},
                {});
    const std::string d = "source \"a\" f32 [2,3]\nsource \"b\" f32 [3]\nsource \"c\" f32 [2,1]\n";
    auto out = run(recipe_text("t", zeros64(), d,
                               {blob("fp32", 6, "f32(add(t(\"a\"), t(\"b\")))"),
                                blob("fp32", 6, "f32(mul(t(\"a\"), t(\"c\")))"),
                                blob("fp32", 6, "f32(div(t(\"b\"), t(\"c\")))"),
                                blob("fp32", 6, "f32(add(t(\"c\"), t(\"b\")))"),
                                blob("fp32", 6, "f32(mul(2, t(\"a\")))"), blob("fp32", 1, "f32(add(1, 2))")}),
                   s);
    CHECK(out.size() == 6);
    if (out.size() != 6) return;
    CHECK(f32s(out[0]) == std::vector<float>({11, 22, 43, 14, 25, 46}));
    CHECK(f32s(out[1]) == std::vector<float>({2, 4, 6, 16, 20, 24}));
    CHECK(f32s(out[2]) == std::vector<float>({5, 10, 20, 2.5f, 5, 10}));
    CHECK(f32s(out[3]) == std::vector<float>({12, 22, 42, 14, 24, 44}));
    CHECK(f32s(out[4]) == std::vector<float>({2, 4, 6, 8, 10, 12}));
    CHECK(f32s(out[5]) == std::vector<float>({3}));
}

void case_dtype_promotion() {
    // A weak literal takes the array's dtype: div(f32, pi) divides in f32 by
    // float(pi); div(f64(x), pi) divides in f64. Find values where the two
    // differ, so the test proves which one ran.
    std::vector<float> xs;
    for (int i = 1; xs.size() < 6 && i < 100000; ++i) {
        const float x = 1.0f + static_cast<float>(i) * 0.001953125f;
        const float in_f32 = x / static_cast<float>(3.141592653589793);
        const float in_f64 = static_cast<float>(static_cast<double>(x) / 3.141592653589793);
        if (bits(in_f32) != bits(in_f64)) xs.push_back(x);
    }
    CHECK(xs.size() == 6);
    MemSource s = src_a(xs);
    auto out = run(recipe_text("t", zeros64(), kSrcA,
                               {blob("fp32", 6, "f32(div(t(\"a\"), 3.141592653589793))"),
                                blob("fp32", 6, "f32(div(f64(t(\"a\")), 3.141592653589793))"),
                                blob("fp32", 6, "f32(add(t(\"a\"), f64(t(\"a\"))))")}),
                   s);
    if (out.size() != 3) return;
    const auto p32 = f32s(out[0]), p64 = f32s(out[1]), mix = f32s(out[2]);
    for (size_t i = 0; i < xs.size(); ++i) {
        CHECK(bits(p32[i]) == bits(xs[i] / static_cast<float>(3.141592653589793)));
        CHECK(bits(p64[i]) == bits(static_cast<float>(static_cast<double>(xs[i]) / 3.141592653589793)));
        CHECK(bits(p32[i]) != bits(p64[i]));
        CHECK(mix[i] == static_cast<float>(static_cast<double>(xs[i]) * 2.0));
    }
    // The static checker's dtypes.
    const recipe::Recipe r = recipe::parse(recipe_text(
        "t", zeros64(), kSrcA,
        {let_("p = div(t(\"a\"), 2)"), let_("q = add(t(\"a\"), f64(t(\"a\")))"), let_("w = add(1, 2)"),
         blob("fp32", 6, "f32(p)")}));
    CHECK(r.items[0].expr->dtype == DType::f32);
    CHECK(r.items[1].expr->dtype == DType::f64);
    CHECK(r.items[2].expr->dtype == DType::weak);
}

void case_op_recip_clip() {
    MemSource s = src_a({2.0f, -4.0f, 0.5f, 100.0f, -100.0f, 3.0f});
    auto out = run(recipe_text("t", zeros64(), kSrcA,
                               {blob("fp32", 6, "f32(recip(t(\"a\")))"),
                                blob("fp32", 6, "f32(clip(t(\"a\"), -10, 10.5))"),
                                blob("fp32", 6, "f32(clip(recip(f64(t(\"a\"))), -0.3, 0.3))")}),
                   s);
    if (out.size() != 3) return;
    CHECK(f32s(out[0]) == std::vector<float>({0.5f, -0.25f, 2.0f, 0.01f, -0.01f, 1.0f / 3.0f}));
    CHECK(f32s(out[1]) == std::vector<float>({2.0f, -4.0f, 0.5f, 10.5f, -10.0f, 3.0f}));
    CHECK(f32s(out[2]) ==
          std::vector<float>({0.3f, -0.25f, 0.3f, 0.01f, -0.01f, 0.3f}));
    // NaN in clip() is a deterministic failure.
    MemSource sn = src_a({1, 2, std::nanf(""), 4, 5, 6});
    Error e;
    run(recipe_text("t", zeros64(), kSrcA, {blob("fp32", 6, "f32(clip(t(\"a\"), 0, 1))")}), sn, &e);
    CHECK(!e.ok() && e.cls == ErrorClass::deterministic && e.message.find("NaN") != std::string::npos);
    // Non-finite output: deterministic (fp16 overflow and fp32 inf).
    MemSource big = src_a({70000, 0, 0, 0, 0, 0});
    run(recipe_text("t", zeros64(), kSrcA, {blob("fp16", 6, "f16(t(\"a\"))")}), big, &e);
    CHECK(!e.ok() && e.cls == ErrorClass::deterministic && e.message.find("non-finite") != std::string::npos);
    MemSource zero = src_a({0, 1, 1, 1, 1, 1});
    run(recipe_text("t", zeros64(), kSrcA, {blob("fp32", 6, "f32(recip(t(\"a\")))")}), zero, &e);
    CHECK(!e.ok() && e.cls == ErrorClass::deterministic);
}

void case_op_layout() {
    // a = arange(24).reshape(2,3,4)
    std::vector<float> v(24);
    for (int i = 0; i < 24; ++i) v[i] = static_cast<float>(i);
    MemSource s({TT{"a", T_F32, {2, 3, 4}, v}}, {});
    const std::string d = "source \"a\" f32 [2,3,4]\n";
    auto out = run(recipe_text("t", zeros64(), d,
                               {blob("fp32", 24, "f32(reshape(t(\"a\"), [4,-1]))"),
                                blob("fp32", 24, "f32(permute(t(\"a\"), [2,0,1]))"),
                                blob("fp32", 18, "f32(take(t(\"a\"), 2, [3,-1,0]))"),
                                blob("fp32", 48, "f32(concat(1, t(\"a\"), t(\"a\")))"),
                                blob("fp32", 16, "f32(take(t(\"a\"), 1, [2,-1]))")}),
                   s);
    if (out.size() != 5) return;
    CHECK(f32s(out[0]) == v);
    // permute [2,0,1]: out[k,i,j] = a[i,j,k]
    std::vector<float> p;
    for (int k = 0; k < 4; ++k)
        for (int i = 0; i < 2; ++i)
            for (int j = 0; j < 3; ++j) p.push_back(static_cast<float>(i * 12 + j * 4 + k));
    CHECK(f32s(out[1]) == p);
    // take axis 2 [3,-1,0]: index -1 yields zeros
    std::vector<float> tk;
    for (int i = 0; i < 2; ++i)
        for (int j = 0; j < 3; ++j) {
            tk.push_back(static_cast<float>(i * 12 + j * 4 + 3));
            tk.push_back(0.0f);
            tk.push_back(static_cast<float>(i * 12 + j * 4));
        }
    CHECK(f32s(out[2]) == tk);
    // concat axis 1
    std::vector<float> c;
    for (int i = 0; i < 2; ++i)
        for (int rep = 0; rep < 2; ++rep)
            for (int j = 0; j < 12; ++j) c.push_back(static_cast<float>(i * 12 + j));
    CHECK(f32s(out[3]) == c);
    std::vector<float> t1;
    for (int i = 0; i < 2; ++i) {
        for (int k = 0; k < 4; ++k) t1.push_back(static_cast<float>(i * 12 + 8 + k));
        for (int k = 0; k < 4; ++k) t1.push_back(0.0f);
    }
    CHECK(f32s(out[4]) == t1);
}

void case_op_tile_audio8_bias() {
    const std::string source = "source \"bias\" f32 [2,3]\n";
    MemSource data({TT{"bias", T_F32, {2, 3}, {1, -2, 3, 4, -5, 6}}}, {});
    auto out = run(recipe_text("t", zeros64(), source,
                               {blob("fp32", 18, "f32(tile(t(\"bias\"), 1, 3))")}), data);
    CHECK(out.size() == 1);
    if (out.size() != 1) return;
    CHECK(f32s(out[0]) == std::vector<float>({1, -2, 3, 1, -2, 3, 1, -2, 3,
                                            4, -5, 6, 4, -5, 6, 4, -5, 6}));
}

void case_parler_examples() {
    // Parler DAC phase kernel on a small layer: w [IC, OC, 2s]; out[r*OC+o, i, 0] =
    // w[i,o,r+s], out[r*OC+o, i, 1] = w[i,o,r].
    const int IC = 3, OC = 2, S = 2;
    std::vector<float> w(IC * OC * 2 * S);
    for (size_t i = 0; i < w.size(); ++i) w[i] = 0.25f * static_cast<float>(i) - 3.0f;
    std::vector<float> alpha = {0.5f, 1.25f, 2.0f};
    MemSource s({TT{"w", T_F32, {IC, OC, 2 * S}, w}, TT{"alpha", T_F32, {IC}, alpha}}, {});
    const std::string d = "source \"w\" f32 [3,2,4]\nsource \"alpha\" f32 [3]\n";
    auto out = run(recipe_text("t", zeros64(), d,
                               {let_("w0 = t(\"w\")"),
                                blob("fp16", 24,
                                     "f16(reshape(permute(concat(3,\n"
                                     "      reshape(take(w0, 2, [2,3]), [3,2,2,1]),\n"
                                     "      reshape(take(w0, 2, [0,1]), [3,2,2,1])),\n"
                                     "    [2,1,0,3]), [4,3,2]))"),
                                let_("a = reshape(t(\"alpha\"), [1,3,1])"),
                                let_("inv = clip(recip(add(f64(a), 1e-9)), -60000, 60000)"),
                                blob("fp16", 3, "f16(f32(mul(inv, 9.8672466)))"),
                                blob("fp16", 3, "f16(div(a, 3.141592653589793))")}),
                   s);
    if (out.size() != 3) return;
    const auto k = f16s(out[0]);
    auto W = [&](int i, int o, int r) { return w[static_cast<size_t>((i * OC + o) * 2 * S + r)]; };
    for (int r = 0; r < S; ++r)
        for (int o = 0; o < OC; ++o)
            for (int i = 0; i < IC; ++i) {
                const size_t base = static_cast<size_t>(((r * OC + o) * IC + i) * 2);
                CHECK(k[base] == recipe::f32_to_f16(W(i, o, r + S)));
                CHECK(k[base + 1] == recipe::f32_to_f16(W(i, o, r)));
            }
    const auto coef = f16s(out[1]);
    const auto scale = f16s(out[2]);
    for (int i = 0; i < IC; ++i) {
        double inv = 1.0 / (static_cast<double>(alpha[i]) + 1e-9);
        inv = std::min(std::max(inv, -60000.0), 60000.0);
        CHECK(coef[i] == recipe::f32_to_f16(static_cast<float>(inv * 9.8672466)));
        CHECK(scale[i] == recipe::f32_to_f16(alpha[i] / static_cast<float>(3.141592653589793)));
    }
}

void case_liveness_and_observer() {
    // x is used by blobs 0 and 1, y by blob 2: x must be freed before y is
    // read, so the peak is one tensor plus one output, not both tensors.
    const int n = 256 * 1024;
    std::vector<float> a(n, 1.0f), b(n, 2.0f);
    MemSource s({TT{"a", T_F32, {n}, a}, TT{"b", T_F32, {n}, b}}, {});
    const std::string d = "source \"a\" f32 [" + std::to_string(n) + "]\nsource \"b\" f32 [" + std::to_string(n) + "]\n";
    recipe::EvalStats st;
    std::map<std::string, std::array<uint8_t, 32>> seen;
    const recipe::Recipe r = recipe::parse(recipe_text(
        "t", zeros64(), d,
        {let_("x = t(\"a\")"), let_("y = t(\"b\")"), blob("fp16", n, "f16(x)"), blob("fp16", n, "f16(x)"),
         blob("fp16", n, "f16(y)")}));
    size_t blobs = 0;
    Error e = recipe::evaluate(
        r, s,
        [&](const recipe::BlobOut &) {
            ++blobs;
            return Error{};
        },
        &st, [&](const std::string & name, const std::array<uint8_t, 32> & sha) {
            seen[name] = sha;
            return Error{};
        });
    CHECK_MSG(e.ok(), e.message);
    CHECK(blobs == 3);
    CHECK(st.tensors_read == 2);  // x is cached across its two uses
    const uint64_t one = static_cast<uint64_t>(n) * 4;
    CHECK_MSG(st.peak_bytes == one + one / 2, "peak " + std::to_string(st.peak_bytes));
    CHECK(seen.size() == 2);
    CHECK(seen["a"] == detail::sha256(s.raw_["a"].data(), s.raw_["a"].size()));
    // An observer error aborts the evaluation with its class.
    e = recipe::evaluate(
        r, s, [](const recipe::BlobOut &) { return Error{}; }, nullptr,
        [](const std::string &, const std::array<uint8_t, 32> &) { return Error::transient("changed"); });
    CHECK(!e.ok() && e.cls == ErrorClass::transient);
}

void case_golden_weight_bin() {
    // Every op of generator version 1 over awkward values; the weight.bin
    // bytes are pinned, so Linux and macOS CI prove the same bytes (IEEE per
    // op, no FMA contraction, our own fp16 rounding).
    std::vector<float> w(64);
    uint64_t x = 0x9E3779B97F4A7C15ull;
    for (float & v : w) {
        x = x * 6364136223846793005ull + 1442695040888963407ull;
        v = static_cast<float>(static_cast<double>(x >> 11) * (6.0 / 9007199254740992.0) - 3.0);
    }
    w[5] = 1e-12f;   // recip near zero: clipped
    w[9] = -0.0f;
    w[17] = 65519.0f / 4.0f;
    MemSource s({TT{"w", T_F32, {4, 16}, w}}, {});
    const std::string d = "source \"w\" f32 [4,16]\n";
    std::vector<uint8_t> file;
    const recipe::Recipe r = recipe::parse(recipe_text(
        "t", zeros64(), d,
        {let_("w = t(\"w\")"), blob("fp16", 64, "f16(w)"), blob("fp16", 64, "f16(div(w, 3.141592653589793))"),
         blob("fp16", 64, "f16(f32(mul(clip(recip(add(f64(w), 1e-9)), -6000, 6000), 9.8672466)))"),
         blob("fp32", 64, "f32(permute(reshape(w, [4,4,4]), [2,0,1]))"),
         blob("fp16", 76, "f16(concat(1, take(w, 1, [15,-1,0]), mul(w, recip(3))))"),
         blob("fp32", 16, "f32(add(f64(take(w, 0, [3])), div(take(w, 0, [1]), 7)))")}));
    milblob::Writer wr(r.blob_count, r.weight_bin_size, [&](const uint8_t * p, size_t n) {
        file.insert(file.end(), p, p + n);
        return Error{};
    });
    CHECK(wr.begin().ok());
    Error e = recipe::evaluate(r, s, [&](const recipe::BlobOut & b) {
        return wr.blob(b.offset, recipe::blob_mil_dtype(b.dtype), b.data, b.bytes);
    });
    CHECK_MSG(e.ok(), e.message);
    CHECK(wr.finish().ok());
    const std::string got = detail::to_hex(detail::sha256(file.data(), file.size()));
    // The same bytes as an independent numpy 1.26.4 reproduction of these
    // expressions (the exporters' arithmetic).
    CHECK_MSG(got == "12c3c0bcedc45c76cd8515703889829bf4d57fcd4bbec8e6cc7988d1ada43db6", "weight.bin sha256 " + got);
}

// ---- palettization: lut_indices, lut_values ---------------------------------------------

// The values of test_recipe's golden case: an LCG over [-3, 3).
std::vector<float> lcg_values(size_t n) {
    std::vector<float> w(n);
    uint64_t x = 0x9E3779B97F4A7C15ull;
    for (float & v : w) {
        x = x * 6364136223846793005ull + 1442695040888963407ull;
        v = static_cast<float>(static_cast<double>(x >> 11) * (6.0 / 9007199254740992.0) - 3.0);
    }
    return w;
}

// The smallest weighted SSE of any split of `v` into k contiguous clusters.
double brute_sse(const std::vector<double> & v, const std::vector<double> & w, size_t k) {
    const size_t n = v.size();
    double best = INFINITY;
    // Every way to place k - 1 cuts among the n - 1 gaps.
    for (uint32_t mask = 0; mask < (1u << (n - 1)); ++mask) {
        if (static_cast<size_t>(__builtin_popcount(mask)) != k - 1) continue;
        double total = 0.0;
        size_t start = 0;
        for (size_t i = 0; i < n; ++i) {
            if (i == n - 1 || (mask >> i) & 1u) {
                double sw = 0, sx = 0;
                for (size_t j = start; j <= i; ++j) sw += w[j], sx += w[j] * v[j];
                const double mu = sx / sw;
                for (size_t j = start; j <= i; ++j) total += w[j] * (v[j] - mu) * (v[j] - mu);
                start = i + 1;
            }
        }
        best = std::min(best, total);
    }
    return best;
}

// The least sum w (c - v)^2 of any split of `v` into k contiguous clusters,
// each cluster's c the best fp16 value (one of the fp16 neighbours of its mean).
double brute_fp16_sse(const std::vector<double> & v, const std::vector<double> & w, size_t k) {
    const size_t n = v.size();
    double best = INFINITY;
    for (uint32_t mask = 0; mask < (1u << (n - 1)); ++mask) {
        if (static_cast<size_t>(__builtin_popcount(mask)) != k - 1) continue;
        double total = 0.0;
        size_t start = 0;
        for (size_t i = 0; i < n; ++i) {
            if (i == n - 1 || (mask >> i) & 1u) {
                double sw = 0, sx = 0;
                for (size_t j = start; j <= i; ++j) sw += w[j], sx += w[j] * v[j];
                const uint16_t near = recipe::f32_to_f16(static_cast<float>(sx / sw));
                double least = INFINITY;
                for (int step = -2; step <= 2; ++step) {
                    // Neighbouring codes of the same sign (no -0 / +0 crossing needed here).
                    const int code = static_cast<int>(near) + step;
                    if (code < 0 || code > 0xffff || (code & 0x7c00) == 0x7c00) continue;
                    if ((code ^ near) & 0x8000) continue;
                    const double c = recipe::f16_to_f32(static_cast<uint16_t>(code));
                    double e = 0.0;
                    for (size_t j = start; j <= i; ++j) e += w[j] * (v[j] - c) * (v[j] - c);
                    least = std::min(least, e);
                }
                total += least;
                start = i + 1;
            }
        }
        best = std::min(best, total);
    }
    return best;
}

// The weighted reconstruction error of values `v` through a cluster per value and an fp16 LUT.
double lut_sse(const std::vector<double> & v, const std::vector<double> & w, const std::vector<uint32_t> & cl,
               const std::vector<uint16_t> & lut) {
    double e = 0.0;
    for (size_t i = 0; i < v.size(); ++i) {
        const double d = static_cast<double>(recipe::f16_to_f32(lut[cl[i]])) - v[i];
        e += w[i] * d * d;
    }
    return e;
}

void case_op_lut_small_groups() {
    // fp16_kmeans: the least error of any fp16 LUT on random mixed-magnitude
    // fp16 inputs (the brute-force minimum), never above kmeans1d's centroids
    // rounded to fp16 (strictly below them: op-lut-mixed-magnitude-group).
    {
        uint64_t x = 777;
        auto next = [&] {
            x = x * 6364136223846793005ull + 1442695040888963407ull;
            return x >> 33;
        };
        int off = 0, kmeans_better = 0;
        for (int trial = 0; trial < 400; ++trial) {
            std::vector<uint16_t> codes;
            const size_t want = 2 + next() % 11;
            while (codes.size() < want) {
                // Mantissa in [1, 2), exponent -12 .. 4, either sign: magnitudes from 2^-12 to 32.
                const double mag = std::ldexp(1.0 + static_cast<double>(next() % 1024) / 1024.0,
                                              static_cast<int>(next() % 17) - 12);
                const uint16_t h = recipe::f32_to_f16(static_cast<float>(next() % 2 ? -mag : mag));
                if (std::find(codes.begin(), codes.end(), h) == codes.end()) codes.push_back(h);
            }
            std::sort(codes.begin(), codes.end(),
                      [](uint16_t a, uint16_t b) { return recipe::f16_to_f32(a) < recipe::f16_to_f32(b); });
            const size_t n = codes.size(), k = 1 + next() % std::min<size_t>(n, 5);
            std::vector<double> v, w;
            for (uint16_t h : codes) {
                v.push_back(recipe::f16_to_f32(h));
                w.push_back(static_cast<double>(1 + next() % 9));
            }
            std::vector<uint32_t> cl(n);
            std::vector<uint16_t> lut(k);
            palettize::fp16_kmeans(v.data(), w.data(), n, k, cl.data(), lut.data());
            bool shape_ok = cl[0] == 0 && cl[n - 1] == k - 1;
            for (size_t i = 1; i < n; ++i) shape_ok = shape_ok && (cl[i] == cl[i - 1] || cl[i] == cl[i - 1] + 1);
            for (size_t c = 1; c < k; ++c) {
                shape_ok = shape_ok && recipe::f16_to_f32(lut[c - 1]) <= recipe::f16_to_f32(lut[c]);
            }
            const double ours = lut_sse(v, w, cl, lut), best = brute_fp16_sse(v, w, k);
            if (!shape_ok || ours > best * (1 + 1e-12) + 1e-300 || ours < best * (1 - 1e-12)) ++off;
            std::vector<uint32_t> kc(n);
            std::vector<double> ce(k);
            palettize::kmeans1d(v.data(), w.data(), n, k, kc.data(), ce.data());
            std::vector<uint16_t> klut(k);
            for (size_t c = 0; c < k; ++c) klut[c] = recipe::f32_to_f16(static_cast<float>(ce[c]));
            if (lut_sse(v, w, kc, klut) < ours * (1 - 1e-12)) ++kmeans_better;
        }
        CHECK_MSG(off == 0, std::to_string(off) + " fp16 clusterings off the brute-force optimum");
        CHECK_MSG(kmeans_better == 0, std::to_string(kmeans_better) + " inputs where kmeans1d's rounded LUT is better");
    }
    // Every value its own centroid when the palette has room.
    {
        const double v[] = {-3.5, 0.0, 0.125, 7.0};
        const double w[] = {1, 4, 2, 1};
        uint32_t cl[4];
        uint16_t lut[4];
        palettize::fp16_kmeans(v, w, 4, 4, cl, lut);
        CHECK(std::vector<uint32_t>(cl, cl + 4) == std::vector<uint32_t>({0, 1, 2, 3}));
        CHECK(std::vector<uint16_t>(lut, lut + 4) == std::vector<uint16_t>({0xc300, 0x0000, 0x3000, 0x4700}));
    }
}

void case_op_lut() {
    // The weighted 1-D k-means against coremltools' kmeans1d (pinned).
    {
        const double v[] = {0.1, 0.2, 0.25, 0.9, 1.0, 1.1, 3.0};
        const double w[] = {1, 2, 1, 1, 3, 1, 1};
        uint32_t cl[7];
        double ce[3];
        palettize::kmeans1d(v, w, 7, 3, cl, ce);
        CHECK(std::vector<uint32_t>(cl, cl + 7) == std::vector<uint32_t>({0, 0, 0, 1, 1, 1, 2}));
        CHECK(ce[0] == 0x1.8p-3 && ce[1] == 1.0 && ce[2] == 3.0);
        const double v2[] = {-0.5, -0.25, -0.125, 0.0, 0.0625, 0.125, 0.5, 0.75};
        const double w2[] = {3, 1, 1, 7, 2, 2, 1, 4};
        uint32_t cl2[8];
        double ce2[4];
        palettize::kmeans1d(v2, w2, 8, 4, cl2, ce2);
        CHECK(std::vector<uint32_t>(cl2, cl2 + 8) == std::vector<uint32_t>({0, 1, 1, 2, 2, 2, 3, 3}));
        CHECK(ce2[0] == -0x1p-1 && ce2[1] == -0x1.8p-3 && ce2[2] == 0x1.1745d1745d174p-5 &&
              ce2[3] == 0x1.6666666666666p-1);
    }
    // Optimal on random small inputs: the clustering's SSE is the brute-force minimum.
    {
        uint64_t x = 12345;
        auto next = [&] {
            x = x * 6364136223846793005ull + 1442695040888963407ull;
            return x >> 33;
        };
        int worse = 0;
        for (int trial = 0; trial < 300; ++trial) {
            const size_t n = 2 + next() % 11, k = 1 + next() % std::min<size_t>(n, 5);
            std::vector<double> v, w;
            double at = -1.0;
            for (size_t i = 0; i < n; ++i) {
                at += 0.01 + static_cast<double>(next() % 1000) / 500.0;
                v.push_back(at);
                w.push_back(static_cast<double>(1 + next() % 9));
            }
            std::vector<uint32_t> cl(n);
            std::vector<double> ce(k);
            palettize::kmeans1d(v.data(), w.data(), n, k, cl.data(), ce.data());
            double sse = 0.0;
            for (size_t i = 0; i < n; ++i) sse += w[i] * (v[i] - ce[cl[i]]) * (v[i] - ce[cl[i]]);
            const double best = brute_sse(v, w, k);
            if (sse > best * (1 + 1e-9) + 1e-12) ++worse;
        }
        CHECK_MSG(worse == 0, std::to_string(worse) + " clusterings above the optimum");
    }
    // Grouped palettization of a [32, 640] fp16 weight equals coremltools'
    // grouped_channelwise_compress(w, "KMEANS", 6, 0, 16) (both groups hold
    // 10240 values: its kmeans1d path), for any thread count.
    {
        const std::vector<float> w = lcg_values(32 * 640);
        std::vector<uint16_t> half(w.size());
        for (size_t i = 0; i < w.size(); ++i) half[i] = recipe::f32_to_f16(w[i]);
        palettize::Geometry g;
        g.shape = {32, 640};
        g.axis = 0;
        g.group = 16;
        g.nbits = 6;
        palettize::Result one, four;
        CHECK(palettize::run(half.data(), g, 1, one).ok());
        CHECK(palettize::run(half.data(), g, 4, four).ok());
        CHECK(one.indices == four.indices && one.lut == four.lut);
        CHECK(one.lut.size() == 2 * 64 && one.indices.size() == w.size());
        const std::string lut = detail::to_hex(detail::sha256(reinterpret_cast<const uint8_t *>(one.lut.data()),
                                                              one.lut.size() * 2));
        const std::string idx = detail::to_hex(detail::sha256(one.indices.data(), one.indices.size()));
        CHECK_MSG(lut == "968563f81ba30f8d1f546a969ec8191ba46b31a6ee59cb598bd32ac6eec86f9e", "lut sha256 " + lut);
        CHECK_MSG(idx == "31e859154f4934e8812217835e4472f0244a79eeea52f3b4da8195579707068f", "indices sha256 " + idx);
        CHECK(one.lut[0] == 49640 && one.lut[1] == 49593 && one.indices[0] == 11 && one.indices[1] == 42);
    }
    // The recipe ops: 2-bit indices packed from the least significant bit,
    // the LUT ascending and zero padded, -0 one value with +0.
    const std::string src4 = "source \"w\" f32 [4,3]\n";
    MemSource s({TT{"w", T_F32, {4, 3}, {0, 0, 0, 1, 1, 1, -1, -0.0f, 2, 2, 3, 5}}}, {});
    const std::string text = recipe_text("t", zeros64(), src4,
                                         {let_("w = t(\"w\")"), blob("uint2", 12, "lut_indices(w, 2, 2, 0)"),
                                          blob("fp16", 8, "f16(lut_values(w, 2, 2, 0))")});
    auto out = run(text, s);
    CHECK(out.size() == 2);
    if (out.size() == 2) {
        CHECK(out[0] == std::vector<uint8_t>({0x40, 0x05, 0xe5}));
        CHECK(f16s(out[1]) == std::vector<uint16_t>({0x0000, 0x3c00, 0x0000, 0x0000, 0xb800, 0x4000, 0x4200, 0x4500}));
    }
    const recipe::Recipe r = recipe::parse(text);
    CHECK(r.items[1].lut == recipe::LutPart::indices && r.items[2].lut == recipe::LutPart::values);
    CHECK(r.items[1].lut_key == r.items[2].lut_key && r.items[1].lut_key == "w|2|2|0");
    CHECK(r.items[2].expr->args[0]->shape == std::vector<int64_t>({2, 1, 4, 1}));
    CHECK(r.weight_bin_size == milblob::align_up(milblob::align_up(64 + 64 + 3) + 64 + 16));
    CHECK(recipe::blob_bytes(BlobType::uint6, 2304) == 1728 && recipe::blob_bytes(BlobType::uint6, 5) == 4 &&
          recipe::blob_bytes(BlobType::uint3, 3) == 2 && recipe::blob_bytes(BlobType::uint1, 9) == 2 &&
          recipe::blob_bytes(BlobType::fp32, 1152921504606846975ull) == 4611686018427387900ull &&
          recipe::blob_bytes(BlobType::uint6, 1152921504606846975ull) == 864691128455135232ull);
    // group 0: the whole axis; axis 1 puts the groups on the second dim.
    const recipe::Recipe r1 = recipe::parse(recipe_text(
        "t", zeros64(), src4,
        {let_("w = t(\"w\")"), blob("uint4", 12, "lut_indices(w, 4, 0, 1)"), blob("fp16", 16, "f16(lut_values(w, 4, 0, 1))")}));
    CHECK(r1.items[2].expr->args[0]->shape == std::vector<int64_t>({1, 1, 16, 1}));

    const std::string pre = hdr(320, 2) + src4 + "let w = t(\"w\")\n";
    expect_error(pre + "blob 64 uint6 12 f16(w)\nend\n", "must be lut_indices");
    expect_error(pre + "blob 64 uint2 12 lut_indices(w, 6, 2, 0)\nend\n", "holds 2-bit indices");
    expect_error(hdr(320, 2) + src4 + "blob 64 uint2 12 lut_indices(t(\"w\"), 2, 2, 0)\nend\n", "takes a let name");
    expect_error(pre + "blob 64 uint2 12 lut_indices(w, 2, 3, 0)\nend\n", "does not divide");
    expect_error(pre + "blob 64 uint2 12 lut_indices(w, 2, 2, 2)\nend\n", "axis out of range");
    expect_error(pre + "blob 64 uint5 12 lut_indices(w, 5, 2, 0)\nend\n", "blob dtype must be");
    expect_error(pre + "blob 64 uint4 12 lut_indices(w, 5, 2, 0)\nend\n", "nbits must be");
    expect_error(pre + "blob 64 fp16 8 f16(add(lut_values(w, 2, 2, 0), 1))\nend\n", "only the value of a blob line");
    expect_error(pre + "blob 64 fp32 8 f32(lut_values(w, 2, 2, 0))\nend\n", "only the value of a blob line");
    expect_error(hdr(192, 1) + src4 + "let w = t(\"w\")\nblob 64 uint2 12 lut_indices(w, 2, 2, 0)\nend\n",
                 "has no lut_values blob");
    expect_error(hdr(320, 2) + src4 +
                     "let w = t(\"w\")\nblob 64 uint2 12 lut_indices(w, 2, 2, 0)\nblob 192 uint2 12 lut_indices(w, 2, 2, 0)\nend\n",
                 "a second lut_indices");

    // verify: equal pairs pass; a differing pair passes on the SSE rule with
    // the source (a relabelled LUT, a worse reference) and fails without it
    // or when ours is worse.
    std::vector<uint8_t> file;
    milblob::Writer wr(r.blob_count, r.weight_bin_size, [&](const uint8_t * p, size_t n) {
        file.insert(file.end(), p, p + n);
        return Error{};
    });
    CHECK(wr.begin().ok());
    CHECK(recipe::evaluate(r, s, [&](const recipe::BlobOut & b) {
              return wr.blob(b.offset, recipe::blob_mil_dtype(b.dtype), b.data, b.bytes);
          }).ok());
    CHECK(wr.finish().ok());
    const uint64_t idx_at = r.items[1].offset + 64, lut_at = r.items[2].offset + 64;
    auto check = [&](const std::vector<uint8_t> & ours, const std::vector<uint8_t> & ref, recipe::TensorSource * src) {
        return recipe::verify_weight_bin(r, ours.data(), ours.size(), ref.data(), ref.size(), src);
    };
    auto v = check(file, file, nullptr);
    CHECK(v.pass && v.blobs[0].lut_groups == 2 && v.blobs[0].lut_groups_differing == 0);
    // Relabelled: group 1's centroids reversed and its indices remapped (3 - i).
    std::vector<uint8_t> relabel = file;
    relabel[idx_at + 1] = static_cast<uint8_t>((relabel[idx_at + 1] & 0x0f) | ((3 << 4) | (3 << 6)));  // e6, e7 -> 3
    relabel[idx_at + 2] = static_cast<uint8_t>(2 | (2 << 2) | (1 << 4) | (0 << 6));                    // e8..e11
    const uint16_t rev[4] = {0x4500, 0x4200, 0x4000, 0xb800};
    std::memcpy(relabel.data() + lut_at + 8, rev, 8);
    v = check(file, relabel, &s);
    CHECK_MSG(v.pass && v.blobs[1].lut_groups_differing == 1 && v.blobs[1].lut_worst_ratio == 1.0,
              "relabelled LUT ratio " + std::to_string(v.blobs[1].lut_worst_ratio));
    v = check(file, relabel, nullptr);
    CHECK(!v.pass && !v.blobs[0].lut_note.empty());
    // A worse reference (group 1 in one cluster at its mean, 2) passes; as
    // ours, it fails.
    std::vector<uint8_t> worse = file;
    worse[idx_at + 1] = static_cast<uint8_t>(worse[idx_at + 1] & 0x0f);
    worse[idx_at + 2] = 0;
    const uint16_t flat[4] = {0x4000, 0, 0, 0};
    std::memcpy(worse.data() + lut_at + 8, flat, 8);
    v = check(file, worse, &s);
    CHECK(v.pass && v.blobs[1].lut_worst_ratio < 0.05);
    v = check(worse, file, &s);
    CHECK(!v.pass && v.blobs[1].lut_worst_ratio > 20.0);
}

// The group that failed the verify rule on the CTC 0.6B template's twin Q
// (seed 3, q8_0): encoder.blk.1.conv.dw.weight x bn.scale, channels 336-351,
// 144 fp16 values of mixed magnitude in one 6-bit group of 16 channels, with
// coremltools' LUT and indices (scikit-learn's k-means++). kmeans1d's
// optimum with its centroids rounded to fp16 reconstructs it with 1.00396 x
// coremltools' error, over the rule's 1 + 2^-10; fp16_kmeans() never exceeds it.
void case_op_lut_mixed_magnitude_group() {
    static const uint16_t X[144] = {
        0x0077, 0x057e, 0x18e5, 0x11e1, 0x9d06, 0x1505, 0x9742, 0x9d2c, 0x1aab, 0xb72e, 0xc19d, 0x4975,
        0x4c18, 0x483e, 0xc8bf, 0xcc9e, 0xc58d, 0x4743, 0x197a, 0x993d, 0x82c8, 0x9496, 0x0be7, 0x1a88,
        0x9db6, 0x193e, 0x1e56, 0xc833, 0xc761, 0xc30a, 0x48d0, 0x4045, 0xcade, 0xbad9, 0x4b36, 0x4903,
        0x9b12, 0x9c30, 0x19d2, 0x97e5, 0x1c4c, 0x1c84, 0x1b7c, 0x1670, 0x1f23, 0x1a3c, 0x9adf, 0x9cb6,
        0x2057, 0x1c7a, 0xa031, 0x9ca1, 0x1c0d, 0x1921, 0x3aba, 0xba75, 0xa245, 0x3db6, 0x4813, 0xc0bc,
        0x3f72, 0xc4aa, 0xc6aa, 0x9c00, 0x9732, 0xa1a4, 0x9b2b, 0x0de5, 0x2229, 0x9438, 0x9931, 0x9cda,
        0x1ade, 0x1da8, 0x9321, 0x1c6c, 0x1ca8, 0x1f11, 0x0b21, 0x9e21, 0x9045, 0x3661, 0x37ee, 0x32aa,
        0xb9a5, 0x395c, 0xb58b, 0x3866, 0xb46d, 0x38a2, 0x3bcf, 0xb63f, 0x4142, 0xb0bf, 0x3f6a, 0xbb50,
        0x3994, 0xb81f, 0x3296, 0xb8c3, 0xc116, 0x4032, 0xc01a, 0xc019, 0x34a7, 0x3922, 0xbf79, 0xc140,
        0x30bb, 0x32e2, 0xba37, 0x2df2, 0xa87a, 0xb014, 0xb4b0, 0x353f, 0xb229, 0x18a5, 0x9465, 0x932b,
        0xa135, 0x985c, 0x1a08, 0x206c, 0x113d, 0x204a, 0x481c, 0xc6ce, 0x4bb1, 0x49a8, 0xc057, 0xc0d3,
        0x3723, 0xc7b7, 0x4c1b, 0xc241, 0xbe0e, 0x48ae, 0x288a, 0xc8b2, 0x2d31, 0x44fb, 0xc485, 0xc44a,
    };
    static const uint16_t REF_LUT[64] = {
        0x9c51, 0x4903, 0xc8b2, 0x4c18, 0xc241, 0xcc9e, 0x403c, 0xcade, 0xc761, 0x4743, 0xbb50, 0xc4aa,
        0x44fb, 0xc01a, 0x3884, 0x4b36, 0x481c, 0x49a8, 0xc833, 0x4bb1, 0xc6aa, 0xb5e5, 0xc58d, 0xc116,
        0x48ae, 0xbe0e, 0x4142, 0x3bcf, 0x32b6, 0x4975, 0x3db6, 0xc30a, 0x3f6e, 0xc44a, 0xb9a5, 0xc7b7,
        0x48d0, 0xb229, 0x483e, 0xc19d, 0xc0c8, 0xbf79, 0xb8c3, 0xc485, 0x36c2, 0x395b, 0x2d92, 0xc6ce,
        0x3aba, 0xb48e, 0xba56, 0xc8bf, 0xc057, 0x34f3, 0xb72e, 0xb06a, 0x30bb, 0x4813, 0xc140, 0xb81f,
        0x1d64, 0x4c1b, 0x37ee, 0xbad9,
    };
    static const uint8_t REF_IDX[144] = {
        0, 0, 60, 60, 0, 60, 0, 0, 60, 54, 39, 29, 3, 38, 51, 5, 22, 9, 60, 0, 0, 0, 0, 60,
        0, 60, 60, 18, 8, 31, 36, 6, 7, 63, 15, 1, 0, 0, 60, 0, 60, 60, 60, 60, 60, 60, 0, 0,
        60, 60, 0, 0, 60, 60, 48, 50, 0, 30, 57, 40, 32, 11, 20, 0, 0, 0, 0, 0, 60, 0, 0, 0,
        60, 60, 0, 60, 60, 60, 0, 0, 0, 44, 62, 28, 34, 45, 21, 14, 49, 14, 27, 21, 26, 55, 32, 10,
        45, 59, 28, 42, 23, 6, 13, 13, 53, 45, 41, 58, 56, 28, 50, 46, 0, 55, 49, 53, 37, 60, 0, 0,
        0, 0, 60, 60, 60, 60, 16, 47, 19, 17, 52, 40, 44, 35, 61, 4, 25, 24, 60, 2, 46, 12, 43, 33,
    };
    const size_t n = 144;
    auto sse_of = [&](const uint16_t * lut, const uint8_t * idx) {
        double s = 0.0;
        for (size_t i = 0; i < n; ++i) {
            const double d = static_cast<double>(recipe::f16_to_f32(lut[idx[i]])) - recipe::f16_to_f32(X[i]);
            s += d * d;
        }
        return s;
    };
    const double sse_ref = sse_of(REF_LUT, REF_IDX);
    // kmeans1d's clustering with its centroids rounded to fp16.
    std::vector<uint16_t> codes;
    for (size_t i = 0; i < n; ++i) codes.push_back(X[i] == 0x8000u ? 0 : X[i]);
    std::vector<uint16_t> distinct = codes;
    std::sort(distinct.begin(), distinct.end(),
              [](uint16_t a, uint16_t b) { return recipe::f16_to_f32(a) < recipe::f16_to_f32(b); });
    distinct.erase(std::unique(distinct.begin(), distinct.end()), distinct.end());
    std::vector<double> v, w;
    for (uint16_t h : distinct) {
        v.push_back(recipe::f16_to_f32(h));
        w.push_back(static_cast<double>(std::count(codes.begin(), codes.end(), h)));
    }
    const size_t k = std::min<size_t>(v.size(), 64);
    std::vector<uint32_t> cl(v.size());
    std::vector<double> ce(k);
    palettize::kmeans1d(v.data(), w.data(), v.size(), k, cl.data(), ce.data());
    std::vector<uint16_t> old_lut(64, 0);
    for (size_t c = 0; c < k; ++c) old_lut[c] = recipe::f32_to_f16(static_cast<float>(ce[c]));
    std::vector<uint8_t> old_idx(n);
    for (size_t i = 0; i < n; ++i) {
        const size_t at = static_cast<size_t>(std::find(distinct.begin(), distinct.end(), codes[i]) - distinct.begin());
        old_idx[i] = static_cast<uint8_t>(cl[at]);
    }
    const double sse_old = sse_of(old_lut.data(), old_idx.data());
    CHECK_MSG(sse_old > sse_ref * (1 + recipe::LUT_SSE_RTOL) + recipe::LUT_SSE_ATOL,
              "kmeans1d " + std::to_string(sse_old) + " vs coremltools " + std::to_string(sse_ref));
    // The generator's clustering of the group.
    std::vector<uint16_t> half(X, X + n);
    palettize::Geometry g;
    g.shape = {16, 1, 9};
    g.axis = 0;
    g.group = 16;
    g.nbits = 6;
    palettize::Result ours;
    CHECK(palettize::run(half.data(), g, 1, ours).ok());
    const double sse_ours = sse_of(ours.lut.data(), ours.indices.data());
    CHECK_MSG(sse_ours <= sse_ref, "ours " + std::to_string(sse_ours) + " vs coremltools " + std::to_string(sse_ref));
    // verify_weight_bin() on the recipe's weight.bin against one holding
    // coremltools' bytes: ours passes, kmeans1d's fails.
    std::vector<float> xf(n);
    for (size_t i = 0; i < n; ++i) xf[i] = recipe::f16_to_f32(X[i]);
    MemSource s({TT{"w", T_F32, {16, 1, 9}, xf}}, {});
    const recipe::Recipe r = recipe::parse(
        recipe_text("t", zeros64(), "source \"w\" f32 [16,1,9]\n",
                    {let_("w = t(\"w\")"), blob("uint6", n, "lut_indices(w, 6, 16, 0)"),
                     blob("fp16", 64, "f16(lut_values(w, 6, 16, 0))")}));
    std::vector<uint8_t> file;
    milblob::Writer wr(r.blob_count, r.weight_bin_size, [&](const uint8_t * p, size_t len) {
        file.insert(file.end(), p, p + len);
        return Error{};
    });
    CHECK(wr.begin().ok());
    CHECK(recipe::evaluate(r, s, [&](const recipe::BlobOut & b) {
              return wr.blob(b.offset, recipe::blob_mil_dtype(b.dtype), b.data, b.bytes);
          }).ok());
    CHECK(wr.finish().ok());
    const uint64_t idx_at = r.items[1].offset + 64, lut_at = r.items[2].offset + 64;
    auto with = [&](const uint16_t * lut, const uint8_t * idx) {
        std::vector<uint8_t> f = file;
        std::fill(f.begin() + static_cast<ptrdiff_t>(idx_at), f.begin() + static_cast<ptrdiff_t>(idx_at + 108), 0);
        for (size_t e = 0; e < n; ++e) {
            for (unsigned b = 0; b < 6; ++b) {
                const size_t bit = e * 6 + b;
                if ((idx[e] >> b) & 1u) f[idx_at + (bit >> 3)] |= static_cast<uint8_t>(1u << (bit & 7));
            }
        }
        std::memcpy(f.data() + lut_at, lut, 128);
        return f;
    };
    const std::vector<uint8_t> ref = with(REF_LUT, REF_IDX), old = with(old_lut.data(), old_idx.data());
    auto chk = recipe::verify_weight_bin(r, file.data(), file.size(), ref.data(), ref.size(), &s);
    CHECK_MSG(chk.pass && chk.blobs[0].lut_worst_ratio <= 1.0, "ratio " + std::to_string(chk.blobs[0].lut_worst_ratio));
    chk = recipe::verify_weight_bin(r, old.data(), old.size(), ref.data(), ref.size(), &s);
    CHECK_MSG(!chk.pass && chk.blobs[0].lut_worst_ratio > 1.0 + recipe::LUT_SSE_RTOL,
              "kmeans1d ratio " + std::to_string(chk.blobs[0].lut_worst_ratio));
}

// The groups of `out` that hold `plain`'s LUT (clustered), out of `groups`
// of `palette` entries; the others are still zero.
size_t groups_done(const palettize::Result & out, const palettize::Result & plain, size_t groups, size_t palette) {
    size_t done = 0;
    for (size_t g = 0; g < groups; ++g) {
        const auto a = out.lut.begin() + static_cast<std::ptrdiff_t>(g * palette);
        const auto b = plain.lut.begin() + static_cast<std::ptrdiff_t>(g * palette);
        if (std::equal(a, a + static_cast<std::ptrdiff_t>(palette), b)) {
            ++done;
        } else {
            CHECK_MSG(std::all_of(a, a + static_cast<std::ptrdiff_t>(palette), [](uint16_t h) { return h == 0; }),
                      "group " + std::to_string(g) + " holds neither its LUT nor zeros");
        }
    }
    return done;
}

// A stop predicate ends a palettization between groups and an evaluation
// between blobs, with a transient interruption; every worker asks it before
// each group it takes, and a predicate that never says yes changes nothing.
void case_stop() {
    auto interrupted = [](const Error & e) {
        return e.cls == ErrorClass::transient && e.domain == failed::ERROR_DOMAIN && e.code == failed::INTERRUPTED;
    };
    // [64, 40] in groups of one channel: 64 groups of 40 values.
    const std::vector<float> w = lcg_values(64 * 40);
    std::vector<uint16_t> half(w.size());
    for (size_t i = 0; i < w.size(); ++i) half[i] = recipe::f32_to_f16(w[i]);
    palettize::Geometry g;
    g.shape = {64, 40};
    g.axis = 0;
    g.group = 1;
    g.nbits = 2;
    palettize::Result plain, never;
    CHECK(palettize::run(half.data(), g, 1, plain).ok());
    // Every group's LUT holds a non-zero entry, so a group still all zero was never clustered.
    for (size_t grp = 0; grp < 64; ++grp) {
        CHECK(std::any_of(plain.lut.begin() + static_cast<std::ptrdiff_t>(grp * 4),
                          plain.lut.begin() + static_cast<std::ptrdiff_t>(grp * 4 + 4),
                          [](uint16_t h) { return h != 0; }));
    }
    std::atomic<int> asked{0};
    CHECK(palettize::run(half.data(), g, 4, never, [&] { return ++asked < 0; }).ok());
    CHECK(asked >= 64 && never.indices == plain.indices && never.lut == plain.lut);
    // Asked before each group any worker takes: the fourth question stops the
    // run, and no group is taken without a question that said no (one
    // thread: groups 0-2 done, the rest untouched).
    for (unsigned threads : {1u, 4u}) {
        palettize::Result out;
        std::mutex mu;
        std::set<std::thread::id> askers;
        int n = 0;
        const Error e = palettize::run(half.data(), g, threads, out, [&] {
            std::lock_guard<std::mutex> lk(mu);
            askers.insert(std::this_thread::get_id());
            return ++n > 3;
        });
        CHECK_MSG(interrupted(e), e.message);
        // A worker that saw no halt yet may still ask once after the fourth.
        CHECK_MSG(n >= 4 && n <= 3 + static_cast<int>(threads), std::to_string(n) + " questions");
        CHECK(askers.size() <= threads && (threads > 1 || askers.count(std::this_thread::get_id()) == 1));
        const size_t done = groups_done(out, plain, 64, 4);
        CHECK_MSG(threads == 1 ? done == 3 : done <= 3, std::to_string(done) + " groups done");
        if (threads == 1) CHECK(std::equal(out.lut.begin(), out.lut.begin() + 3 * 4, plain.lut.begin()));
    }
    // evaluate(): asked before each blob (and each group of a palettization).
    int sunk = 0, n = 0;
    auto sink = [&](const recipe::BlobOut &) {
        ++sunk;
        return Error{};
    };
    MemSource s = src_a({1, 2, 3, 4, 5, 6});
    const recipe::Recipe r = recipe::parse(recipe_text(
        "t", zeros64(), kSrcA,
        {blob("fp16", 6, "f16(t(\"a\"))"), blob("fp16", 6, "f16(t(\"a\"))"), blob("fp16", 6, "f16(t(\"a\"))")}));
    Error e = recipe::evaluate(r, s, sink, nullptr, nullptr, [&] { return ++n > 1; });
    CHECK_MSG(interrupted(e), e.message);
    CHECK(sunk == 1 && n == 2);
    n = sunk = 0;
    e = recipe::evaluate(r, s, sink, nullptr, nullptr, [&] { return ++n < 0; });
    CHECK(e.ok() && sunk == 3 && n == 3);
    // The palettization inside a blob: the first question is the blob's, the
    // second a group's (each of its two workers may ask once).
    MemSource s4({TT{"w", T_F32, {4, 3}, {0, 0, 0, 1, 1, 1, -1, -0.0f, 2, 2, 3, 5}}}, {});
    const recipe::Recipe rl = recipe::parse(
        recipe_text("t", zeros64(), "source \"w\" f32 [4,3]\n",
                    {let_("w = t(\"w\")"), blob("uint2", 12, "lut_indices(w, 2, 2, 0)"),
                     blob("fp16", 8, "f16(lut_values(w, 2, 2, 0))")}));
    sunk = 0;
    std::atomic<int> q{0};
    e = recipe::evaluate(rl, s4, sink, nullptr, nullptr, [&] { return ++q > 1; });
    CHECK_MSG(interrupted(e), e.message);
    CHECK_MSG(sunk == 0 && q >= 2 && q <= 3, std::to_string(q) + " questions");
}

// Every worker asks `stop` before it takes a group: a helper about to take
// another group while the calling thread is busy (here inside its own
// question, as it would be inside a slow group) sees the abandonment and
// takes none.
void case_stop_every_worker() {
    auto interrupted = [](const Error & e) {
        return e.cls == ErrorClass::transient && e.domain == failed::ERROR_DOMAIN && e.code == failed::INTERRUPTED;
    };
    const std::vector<float> w = lcg_values(64 * 40);
    std::vector<uint16_t> half(w.size());
    for (size_t i = 0; i < w.size(); ++i) half[i] = recipe::f32_to_f16(w[i]);
    palettize::Geometry g;
    g.shape = {64, 40};
    g.axis = 0;
    g.group = 1;
    g.nbits = 2;
    palettize::Result plain, out;
    CHECK(palettize::run(half.data(), g, 1, plain).ok());
    const std::thread::id caller = std::this_thread::get_id();
    std::mutex mu;
    std::condition_variable cv;
    bool gone = false, helper_told = false;
    int caller_asks = 0, helper_asks = 0;  // under mu
    const Error e = palettize::run(half.data(), g, 2, out, [&] {
        std::unique_lock<std::mutex> lk(mu);
        if (std::this_thread::get_id() == caller) {
            if (++caller_asks == 1) {
                // Each worker takes one group first.
                cv.wait_for(lk, std::chrono::seconds(10), [&] { return helper_asks >= 1; });
                return false;
            }
            // Before the caller's second group the last subscriber leaves,
            // and the caller stays busy until the helper has asked again.
            gone = true;
            cv.notify_all();
            cv.wait_for(lk, std::chrono::seconds(10), [&] { return helper_told; });
            return true;
        }
        if (++helper_asks == 1) {
            cv.notify_all();
            return false;
        }
        cv.wait_for(lk, std::chrono::seconds(10), [&] { return gone; });
        helper_told = gone;
        cv.notify_all();
        return gone;
    });
    CHECK_MSG(interrupted(e), e.message);
    CHECK(helper_told && caller_asks == 2 && helper_asks == 2);
    const size_t done = groups_done(out, plain, 64, 4);
    CHECK_MSG(done == 2, std::to_string(done) + " groups done, want the caller's and the helper's first");
}

// A helper that cannot be started leaves its groups to the others; an
// exception in any worker (the calling thread's `stop` included) halts every
// worker, joins them and comes back as a transient error.
std::atomic<int> g_hook_mode{0};  // 1: helper 2 cannot start; 2: helper 1 throws; 3: helper 1 runs out of memory
std::atomic<int> g_helpers_ran{0};
void thread_hook(unsigned helper, bool started) {
    if (started) ++g_helpers_ran;
    const int mode = g_hook_mode.load();
    if (mode == 1 && !started && helper == 2) {
        throw std::system_error(std::make_error_code(std::errc::resource_unavailable_try_again), "no thread");
    }
    if (mode == 2 && started && helper == 1) throw std::runtime_error("helper failed");
    if (mode == 3 && started && helper == 1) throw std::bad_alloc();
}

void case_palettize_failures() {
    const std::vector<float> w = lcg_values(64 * 40);
    std::vector<uint16_t> half(w.size());
    for (size_t i = 0; i < w.size(); ++i) half[i] = recipe::f32_to_f16(w[i]);
    palettize::Geometry g;
    g.shape = {64, 40};
    g.axis = 0;
    g.group = 1;
    g.nbits = 2;
    palettize::Result plain;
    CHECK(palettize::run(half.data(), g, 1, plain).ok());
    palettize::set_thread_hook_for_tests(&thread_hook);
    // Helper 2 cannot start: helper 1 and the calling thread do the work.
    g_hook_mode = 1;
    g_helpers_ran = 0;
    palettize::Result fewer;
    Error e = palettize::run(half.data(), g, 4, fewer);
    CHECK_MSG(e.ok(), e.message);
    CHECK(g_helpers_ran == 1 && fewer.indices == plain.indices && fewer.lut == plain.lut);
    // A helper throws.
    g_hook_mode = 2;
    palettize::Result out;
    e = palettize::run(half.data(), g, 4, out);
    CHECK_MSG(e.cls == ErrorClass::transient && e.message.find("helper failed") != std::string::npos, e.message);
    g_hook_mode = 3;
    e = palettize::run(half.data(), g, 4, out);
    CHECK_MSG(e.cls == ErrorClass::transient && e.domain == failed::ERROR_DOMAIN && e.code == failed::OUT_OF_MEMORY,
              e.message);
    g_hook_mode = 0;
    palettize::set_thread_hook_for_tests(nullptr);
    // `stop` throws: every worker stops (each may have asked once).
    std::atomic<int> asked{0};
    e = palettize::run(half.data(), g, 4, out, [&]() -> bool {
        ++asked;
        throw std::runtime_error("stop failed");
    });
    CHECK_MSG(e.cls == ErrorClass::transient && e.message.find("stop failed") != std::string::npos, e.message);
    CHECK_MSG(asked >= 1 && asked <= 4, std::to_string(asked) + " questions");
    // Through evaluate(): the error ends the evaluation.
    MemSource s4({TT{"w", T_F32, {4, 3}, {0, 0, 0, 1, 1, 1, -1, -0.0f, 2, 2, 3, 5}}}, {});
    const recipe::Recipe rl = recipe::parse(
        recipe_text("t", zeros64(), "source \"w\" f32 [4,3]\n",
                    {let_("w = t(\"w\")"), blob("uint2", 12, "lut_indices(w, 2, 2, 0)"),
                     blob("fp16", 8, "f16(lut_values(w, 2, 2, 0))")}));
    std::atomic<int> n{0};
    e = recipe::evaluate(
        rl, s4, [](const recipe::BlobOut &) { return Error{}; }, nullptr, nullptr, [&]() -> bool {
            if (++n == 2) throw std::runtime_error("stop failed");
            return false;
        });
    CHECK_MSG(e.cls == ErrorClass::transient && e.message.find("stop failed") != std::string::npos, e.message);
}

// evaluate() asks the predicate it was given, never a copy, before blobs and
// groups alike, and reports an exception from it the same way at both: as a
// transient error, out of memory as OUT_OF_MEMORY.
void case_stop_one_callable() {
    auto interrupted = [](const Error & e) {
        return e.cls == ErrorClass::transient && e.domain == failed::ERROR_DOMAIN && e.code == failed::INTERRUPTED;
    };
    // One group (the whole axis), so one worker: the questions come in the
    // order first blob, the group, second blob.
    MemSource s4({TT{"w", T_F32, {4, 3}, {0, 0, 0, 1, 1, 1, -1, -0.0f, 2, 2, 3, 5}}}, {});
    const recipe::Recipe rl =
        recipe::parse(recipe_text("t", zeros64(), "source \"w\" f32 [4,3]\n",
                                  {let_("w = t(\"w\")"), blob("uint2", 12, "lut_indices(w, 2, 0, 0)"),
                                   blob("fp16", 4, "f16(lut_values(w, 2, 0, 0))")}));
    int sunk = 0, calls = 0;
    auto sink = [&](const recipe::BlobOut &) {
        ++sunk;
        return Error{};
    };
    // A predicate with its own count says yes on its third question: the
    // second blob's. A copy for the groups would count apart and never stop.
    Error e = recipe::evaluate(rl, s4, sink, nullptr, nullptr, [&calls, seen = 0]() mutable {
        ++calls;
        return ++seen >= 3;
    });
    CHECK_MSG(interrupted(e), e.message);
    CHECK_MSG(sunk == 1 && calls == 3, std::to_string(sunk) + " blobs, " + std::to_string(calls) + " questions");
    // An exception at the first blob's question (1) or the group's (2).
    for (int at : {1, 2}) {
        for (bool oom : {false, true}) {
            int q = 0;
            sunk = 0;
            bool escaped = false;
            try {
                e = recipe::evaluate(rl, s4, sink, nullptr, nullptr, [&]() -> bool {
                    if (++q == at) {
                        if (oom) throw std::bad_alloc();
                        throw std::runtime_error("stop failed");
                    }
                    return false;
                });
            } catch (...) {
                escaped = true;
            }
            const std::string where = "question " + std::to_string(at) + (oom ? ", out of memory" : "");
            CHECK_MSG(!escaped, "an exception from stop escaped evaluate(): " + where);
            if (escaped) continue;
            CHECK_MSG(e.cls == ErrorClass::transient && sunk == 0, where + ": " + e.message);
            if (oom) {
                CHECK_MSG(e.domain == failed::ERROR_DOMAIN && e.code == failed::OUT_OF_MEMORY,
                          where + ": " + e.message);
            } else {
                CHECK_MSG(e.message.find("stop failed") != std::string::npos && e.code != failed::INTERRUPTED,
                          where + ": " + e.message);
            }
        }
    }
}

// Inside a group fp16_kmeans clusters (thousands of values take seconds), a
// stop or another worker's failure ends the work within STOP_EVERY_ENDS ends
// of the scan, not at the end of the group; the checks change no result.
std::atomic<bool> g_caller_in_group{false};
std::atomic<bool> g_helper_throwing{false};
void late_failure_hook(unsigned helper, bool started) {
    if (!started || helper != 1) return;
    for (int i = 0; i < 10000 && !g_caller_in_group.load(); ++i) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    g_helper_throwing = true;
    throw std::runtime_error("helper failed late");
}

void case_stop_inside_group() {
    auto interrupted = [](const Error & e) {
        return e.cls == ErrorClass::transient && e.domain == failed::ERROR_DOMAIN && e.code == failed::INTERRUPTED;
    };
    // fp16_kmeans' own seam: asked at every end; true abandons the clustering.
    {
        std::vector<double> v, w;
        for (uint16_t h = 0x3c00; h < 0x3c00 + 300; ++h) {
            v.push_back(recipe::f16_to_f32(h));
            w.push_back(static_cast<double>(1 + h % 7));
        }
        const size_t n = v.size(), k = 16;
        std::vector<uint32_t> cl0(n), cl1(n);
        std::vector<uint16_t> lut0(k), lut1(k);
        CHECK(palettize::fp16_kmeans(v.data(), w.data(), n, k, cl0.data(), lut0.data()));
        int ends = 0;
        CHECK(palettize::fp16_kmeans(v.data(), w.data(), n, k, cl1.data(), lut1.data(), [&] {
            ++ends;
            return false;
        }));
        CHECK(cl1 == cl0 && lut1 == lut0);
        CHECK_MSG(static_cast<size_t>(ends) == n + (k - 1) * n - k * (k - 1) / 2, std::to_string(ends) + " ends");
        int asked = 0;
        const bool done =
            palettize::fp16_kmeans(v.data(), w.data(), n, k, cl1.data(), lut1.data(), [&] { return ++asked == 100; });
        CHECK(!done);
        CHECK(asked == 100);
    }
    // One group of 1024 values at 64 clusters: tens of thousands of ends.
    const std::vector<float> w = lcg_values(2 * 1024);
    std::vector<uint16_t> half(w.size());
    for (size_t i = 0; i < w.size(); ++i) half[i] = recipe::f32_to_f16(w[i]);
    palettize::Geometry g;
    g.shape = {2, 1024};
    g.axis = 0;
    g.group = 1;
    g.nbits = 6;
    palettize::Result plain, out;
    CHECK(palettize::run(half.data(), g, 1, plain).ok());
    CHECK(plain.lut[63] != 0 && plain.lut[127] != 0);  // each group's largest centroid: not zero
    // A predicate that never says yes is asked about every STOP_EVERY_ENDS
    // ends besides once per group, and changes nothing.
    int asked = 0;
    CHECK(palettize::run(half.data(), g, 1, out, [&] { return ++asked < 0; }).ok());
    CHECK(out.indices == plain.indices && out.lut == plain.lut);
    CHECK_MSG(asked > 2 + 2 * 10, std::to_string(asked) + " questions");
    // Yes on the third question: the first group's, then two inside it.
    asked = 0;
    out = palettize::Result{};
    Error e = palettize::run(half.data(), g, 1, out, [&] { return ++asked == 3; });
    CHECK_MSG(interrupted(e) && asked == 3, e.message + ", " + std::to_string(asked) + " questions");
    CHECK(groups_done(out, plain, 2, 64) == 0);
    // A helper fails while the calling thread is inside its group: the caller
    // leaves the group at its next question (its LUT is never written).
    palettize::set_thread_hook_for_tests(&late_failure_hook);
    g_caller_in_group = false;
    g_helper_throwing = false;
    std::atomic<int> q{0};
    out = palettize::Result{};
    e = palettize::run(half.data(), g, 2, out, [&] {
        if (++q == 2) {
            // The caller's first question inside group 0: let the helper fail now.
            g_caller_in_group = true;
            for (int i = 0; i < 10000 && !g_helper_throwing.load(); ++i) {
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
        }
        return false;
    });
    palettize::set_thread_hook_for_tests(nullptr);
    CHECK_MSG(e.cls == ErrorClass::transient && e.message.find("helper failed late") != std::string::npos, e.message);
    CHECK_MSG(g_caller_in_group && groups_done(out, plain, 2, 64) == 0,
              "the calling thread finished its group after the helper failed");
}

// The helpers run at the calling thread's QoS class (Apple): a utility
// prepare worker never starts default-QoS k-means threads.
#if defined(__APPLE__)
std::mutex g_qos_mu;
std::vector<qos_class_t> g_helper_qos;
void qos_hook(unsigned, bool started) {
    if (!started) return;
    std::lock_guard<std::mutex> lk(g_qos_mu);
    g_helper_qos.push_back(qos_class_self());
}
#endif

void case_palettize_qos() {
#if defined(__APPLE__)
    const std::vector<float> w = lcg_values(64 * 40);
    std::vector<uint16_t> half(w.size());
    for (size_t i = 0; i < w.size(); ++i) half[i] = recipe::f32_to_f16(w[i]);
    palettize::Geometry g;
    g.shape = {64, 40};
    g.axis = 0;
    g.group = 1;
    g.nbits = 2;
    palettize::set_thread_hook_for_tests(&qos_hook);
    for (qos_class_t want : {QOS_CLASS_UTILITY, QOS_CLASS_BACKGROUND, QOS_CLASS_USER_INITIATED}) {
        g_helper_qos.clear();
        qos_class_t caller = QOS_CLASS_UNSPECIFIED;
        Error e;
        std::thread t([&] {
            pthread_set_qos_class_self_np(want, 0);
            caller = qos_class_self();
            palettize::Result out;
            e = palettize::run(half.data(), g, 4, out);
        });
        t.join();
        CHECK(e.ok() && caller == want);
        CHECK_MSG(g_helper_qos.size() == 3, std::to_string(g_helper_qos.size()) + " helpers");
        for (qos_class_t q : g_helper_qos) {
            CHECK_MSG(q == want, "helper QoS " + std::to_string(static_cast<unsigned>(q)));
        }
    }
    palettize::set_thread_hook_for_tests(nullptr);
#endif
}

// generation_peak_bytes during a palettization: the let, its fp16 copy, the
// result (kept until both blobs are written) and MAX_THREADS workers (fewer
// for fewer groups) are live at once, whatever this host's thread count.
void case_palettize_peak() {
    struct Case {
        int64_t rows, cols, group;
        uint64_t workers;
    };
    for (const Case & c : {Case{4, 3, 2, 2}, Case{64, 40, 1, palettize::MAX_THREADS}}) {
        const uint64_t elems = static_cast<uint64_t>(c.rows * c.cols);
        const uint64_t groups = static_cast<uint64_t>(c.rows / c.group);
        const std::string dims = std::to_string(c.rows) + "," + std::to_string(c.cols);
        MemSource src({TT{"w", T_F32, {c.rows, c.cols}, lcg_values(elems)}}, {});
        const std::string g = std::to_string(c.group);
        const recipe::Recipe r = recipe::parse(
            recipe_text("t", zeros64(), "source \"w\" f32 [" + dims + "]\n",
                        {let_("w = t(\"w\")"), blob("uint2", elems, "lut_indices(w, 2, " + g + ", 0)"),
                         blob("fp16", groups * 4, "f16(lut_values(w, 2, " + g + ", 0))")}));
        recipe::EvalStats st;
        const Error e = recipe::evaluate(r, src, [](const recipe::BlobOut &) { return Error{}; }, &st);
        CHECK_MSG(e.ok(), e.message);
        const uint64_t values_per_group = elems / groups;
        const uint64_t want = elems * 4 + elems * 2 + (elems + groups * 4 * 2) +
                              c.workers * palettize::worker_bytes(values_per_group, 4);
        CHECK_MSG(st.peak_bytes == want, "peak " + std::to_string(st.peak_bytes) + ", want " + std::to_string(want));
    }
    // The per-worker bound covers SMAWK's recursion: rows halve per level, so
    // the kept columns, their values and the odd rows stay under 40 B a value.
    const uint64_t base = palettize::worker_bytes(0, 64);
    CHECK(palettize::worker_bytes(65536, 64) - base >= 65536 * (126 + 4 * 64));
}

void case_op_i32() {
    // An int32 blob: integral values in range, little-endian; anything else
    // fails deterministically.
    MemSource s = src_a({0.0f, 1.0f, -2.0f, 1500.0f, 65536.0f, -0.0f});
    auto out = run(recipe_text("t", zeros64(), kSrcA, {blob("int32", 6, "i32(t(\"a\"))")}), s);
    CHECK(out.size() == 1);
    if (out.size() == 1) {
        std::vector<int32_t> v(6);
        std::memcpy(v.data(), out[0].data(), 24);
        CHECK(v == std::vector<int32_t>({0, 1, -2, 1500, 65536, 0}));
    }
    const recipe::Recipe r = recipe::parse(recipe_text("t", zeros64(), kSrcA, {blob("int32", 6, "i32(t(\"a\"))")}));
    CHECK(r.items[0].dtype == BlobType::int32 && recipe::blob_mil_dtype(BlobType::int32) == 14);
    CHECK(r.weight_bin_size == milblob::align_up(64 + 64 + 24));
    Error err;
    MemSource frac = src_a({0.5f, 1, 2, 3, 4, 5});
    (void) run(recipe_text("t", zeros64(), kSrcA, {blob("int32", 6, "i32(t(\"a\"))")}), frac, &err);
    CHECK(!err.ok() && err.message.find("not an integer") != std::string::npos);
    expect_error(hdr(192, 1) + kSrcA + "blob 64 int32 6 f32(t(\"a\"))\nend\n", "must end in i32");
    expect_error(hdr(192, 1) + kSrcA + "blob 64 fp32 6 f32(i32(t(\"a\")))\nend\n", "only the top cast");
}

// ---- number formats and tolerance -----------------------------------------------------------

void case_f16_rounding() {
    CHECK(recipe::f32_to_f16(1.0f) == 0x3c00);
    CHECK(recipe::f32_to_f16(65504.0f) == 0x7bff);
    CHECK(recipe::f32_to_f16(65519.0f) == 0x7bff);
    CHECK(recipe::f32_to_f16(65520.0f) == 0x7c00);  // ties to even overflows
    CHECK(recipe::f32_to_f16(std::ldexp(1.0f, -24)) == 0x0001);
    CHECK(recipe::f32_to_f16(std::ldexp(1.0f, -25)) == 0x0000);       // tie to even (0)
    CHECK(recipe::f32_to_f16(std::ldexp(3.0f, -25)) == 0x0002);       // tie to even (2)
    CHECK(recipe::f32_to_f16(1.0f + std::ldexp(1.0f, -11)) == 0x3c00);  // tie to even
    CHECK(recipe::f32_to_f16(1.0f + std::ldexp(3.0f, -11)) == 0x3c02);
    CHECK(recipe::f32_to_f16(-0.0f) == 0x8000);
    CHECK((recipe::f32_to_f16(std::nanf("")) & 0x7c00) == 0x7c00 && (recipe::f32_to_f16(std::nanf("")) & 0x3ff) != 0);
    // Round trip of every finite half.
    int bad = 0;
    for (uint32_t h = 0; h < 0x10000; ++h) {
        if ((h & 0x7c00) == 0x7c00) continue;
        if (recipe::f32_to_f16(recipe::f16_to_f32(static_cast<uint16_t>(h))) != h) ++bad;
    }
    CHECK(bad == 0);
#if defined(__FLT16_MAX__)
    // Against the compiler's IEEE conversion over a strided sweep of floats.
    int mismatch = 0;
    for (uint64_t u = 0; u < 0x100000000ull; u += 4099) {
        const float f = from_bits(static_cast<uint32_t>(u));
        if (std::isnan(f)) continue;
        const _Float16 ref = static_cast<_Float16>(f);
        uint16_t rb;
        std::memcpy(&rb, &ref, 2);
        if (rb != recipe::f32_to_f16(f)) ++mismatch;
    }
    CHECK(mismatch == 0);
#endif
}

void case_ulp_and_compare() {
    // ULP distance across +-0.
    CHECK(recipe::ulp_distance_f16(0x0000, 0x8000) == 0);
    CHECK(recipe::ulp_distance_f16(0x0001, 0x8001) == 2);
    CHECK(recipe::ulp_distance_f16(0x3c00, 0x3c01) == 1);
    CHECK(recipe::ulp_distance_f16(0x7c00, 0x3c00) == -1);
    CHECK(recipe::ulp_distance_f32(0.0f, -0.0f) == 0);
    CHECK(recipe::ulp_distance_f32(from_bits(1), from_bits(0x80000001u)) == 2);
    CHECK(recipe::ulp_distance_f32(1.0f, std::nextafter(1.0f, 2.0f)) == 1);
    CHECK(recipe::ulp_distance_f32(std::nanf(""), 1.0f) == -1);

    auto cmp16 = [](bool ulp, std::vector<uint16_t> a, std::vector<uint16_t> b) {
        return recipe::compare_blob(BlobType::fp16, ulp, reinterpret_cast<const uint8_t *>(a.data()),
                                    reinterpret_cast<const uint8_t *>(b.data()), a.size());
    };
    // exact: any differing bit fails, including +0 vs -0 (byte-equal rule).
    auto c = cmp16(false, {0x3c00, 0x3c01}, {0x3c00, 0x3c00});
    CHECK(!c.pass && c.differing == 1 && c.max_ulp == 1);
    c = cmp16(false, {0x0000}, {0x8000});
    CHECK(!c.pass && c.differing == 1 && c.max_ulp == 0);
    // ulp: +0 vs -0 differ in bits but are 0 ulp apart, so they pass.
    c = cmp16(true, {0x0000, 0x3c00}, {0x8000, 0x3c00});
    CHECK(c.pass && c.differing == 1 && c.max_ulp == 0);
    std::vector<float> za = {0.0f}, zb = {-0.0f};
    auto cz = recipe::compare_blob(BlobType::fp32, false, reinterpret_cast<const uint8_t *>(za.data()),
                                   reinterpret_cast<const uint8_t *>(zb.data()), 1);
    CHECK(!cz.pass && cz.differing == 1);
    cz = recipe::compare_blob(BlobType::fp32, true, reinterpret_cast<const uint8_t *>(za.data()),
                              reinterpret_cast<const uint8_t *>(zb.data()), 1);
    CHECK(cz.pass && cz.max_ulp == 0);
    // ulp: 1 ulp passes; 2 ulp passes only within 2^-10 * max|ref|.
    c = cmp16(true, {0x3c01, 0x4000}, {0x3c00, 0x4000});
    CHECK(c.pass && c.differing == 1 && c.max_ulp == 1);
    c = cmp16(true, {0x3c02}, {0x3c00});
    CHECK(!c.pass && c.max_ulp == 2);
    c = cmp16(true, {0x0002, 0x5000}, {0x0000, 0x5000});  // near zero, large max: within tolerance
    CHECK(c.pass && c.max_ulp == 2);
    c = cmp16(true, {0x7c00}, {0x7c00});  // Inf in either: failure
    CHECK(!c.pass && c.max_ulp == -1);
    std::vector<float> fa = {1.0f, 2.0f}, fb = {1.0f, std::nextafter(2.0f, 3.0f)};
    auto cf = recipe::compare_blob(BlobType::fp32, false, reinterpret_cast<const uint8_t *>(fa.data()),
                                   reinterpret_cast<const uint8_t *>(fb.data()), 2);
    CHECK(!cf.pass && cf.max_ulp == 1);
    cf = recipe::compare_blob(BlobType::fp32, true, reinterpret_cast<const uint8_t *>(fa.data()),
                              reinterpret_cast<const uint8_t *>(fb.data()), 2);
    CHECK(cf.pass);
}

// ---- verify (layout byte-equal, payloads by tolerance class) ------------------------------

// Two fp16 blobs: 3 elements (payload 6 bytes, then padding) and 1 element.
TemplateSpec verify_spec() {
    TemplateSpec s;
    s.id = "toy-verify";
    s.decls = "source \"a\" f32 [3]\nsource \"b\" f32 [1]\n";
    s.items = {blob("fp16", 3, "f16(t(\"a\"))"), blob("fp16", 1, "f16(t(\"b\"))")};
    return s;
}

std::string weight_bin(const recipe::Recipe & r, const std::vector<std::vector<uint16_t>> & blobs) {
    std::string out;
    milblob::Writer w(r.blob_count, r.weight_bin_size, [&](const uint8_t * p, size_t n) {
        out.append(reinterpret_cast<const char *>(p), n);
        return Error{};
    });
    CHECK(w.begin().ok());
    size_t i = 0;
    for (const recipe::Item & it : r.items) {
        if (it.kind != recipe::Item::Kind::blob) continue;
        const auto & b = blobs[i++];
        CHECK(w.blob(it.offset, milblob::FLOAT16, reinterpret_cast<const uint8_t *>(b.data()), 2 * b.size()).ok());
    }
    CHECK(w.finish().ok());
    return out;
}

struct Mutant {
    const char * name;
    std::function<void(std::string & ours, std::string & ref)> apply;
    bool pass;
};

// Each mutation of a byte-identical pair, and whether verify must pass it.
std::vector<Mutant> verify_mutants(const recipe::Recipe & r) {
    const uint64_t b0 = r.items[0].offset, b1 = r.items[1].offset;
    auto set_u32 = [](std::string & f, uint64_t at, uint32_t v) { std::memcpy(&f[at], &v, 4); };
    return {
        {"identical", [](std::string &, std::string &) {}, true},
        {"exact payload +0 -> -0", [=](std::string & o, std::string &) { o[b1 + 64 + 1] = static_cast<char>(0x80); },
         false},
        {"exact payload 1 ulp", [=](std::string & o, std::string &) { o[b0 + 64] ^= 1; }, false},
        {"dtype tag FLOAT16 -> FLOAT32 in ours", [=](std::string & o, std::string &) { set_u32(o, b0 + 4, 2); },
         false},
        {"dtype tag FLOAT32 in both",
         [=](std::string & o, std::string & f) {
             set_u32(o, b1 + 4, 2);
             set_u32(f, b1 + 4, 2);
         },
         false},
        {"reserved header byte", [](std::string & o, std::string &) { o[12] = 1; }, false},
        {"reserved metadata byte", [=](std::string & o, std::string &) { o[b0 + 40] = 1; }, false},
        {"padding byte", [=](std::string & o, std::string &) { o[b0 + 64 + 6] = 1; }, false},
        {"truncated padding", [](std::string & o, std::string &) { o.resize(o.size() - 62); }, false},
    };
}

void case_verify_weight_bin() {
    TempDir td;
    auto t = make_template(td / "tpl", verify_spec());
    const recipe::Recipe & r = t->recipe();
    const std::string base = weight_bin(r, {{0x3c00, 0x0000, 0xbc00}, {0x0000}});
    CHECK(base.size() == r.weight_bin_size && r.items[0].offset + 64 + 6 < r.items[1].offset);
    for (const Mutant & m : verify_mutants(r)) {
        std::string ours = base, ref = base;
        m.apply(ours, ref);
        const auto * o = reinterpret_cast<const uint8_t *>(ours.data());
        const auto * f = reinterpret_cast<const uint8_t *>(ref.data());
        const recipe::WeightBinCheck v = recipe::verify_weight_bin(r, o, ours.size(), f, ref.size());
        CHECK_MSG(v.pass == m.pass, m.name);
        CHECK_MSG(v.blobs.size() == 2, m.name);
    }
    // A ulp blob passes +0 vs -0 (0 ulp apart) and still fails a dtype change.
    recipe::Recipe ru = r;
    ru.items[1].ulp = true;
    std::string ours = base;
    ours[r.items[1].offset + 64 + 1] = static_cast<char>(0x80);
    auto v = recipe::verify_weight_bin(ru, reinterpret_cast<const uint8_t *>(ours.data()), ours.size(),
                                       reinterpret_cast<const uint8_t *>(base.data()), base.size());
    CHECK(v.pass && v.blobs[1].cmp.differing == 1 && v.blobs[1].cmp.max_ulp == 0);
    v = recipe::verify_weight_bin(r, reinterpret_cast<const uint8_t *>(ours.data()), ours.size(),
                                  reinterpret_cast<const uint8_t *>(base.data()), base.size());
    CHECK(!v.pass && v.blobs[1].cmp.differing == 1 && v.errors.empty());

#if defined(QVAC_COREML_HAVE_GGML)
    // The CLI: exit status and the PASS/FAIL line for every mutant.
    CHECK_MSG(!g_tool.empty(), "--tool is required when ggml is available");
    if (g_tool.empty()) return;
    for (const Mutant & m : verify_mutants(r)) {
        std::string ours = base, ref = base;
        m.apply(ours, ref);
        write_bytes(td / "ours.bin", ours);
        write_bytes(td / "ref.bin", ref);
        const std::string log = td / "verify.log";
        const std::string cmd = "'" + g_tool + "' verify --template '" + (td / "tpl") + "' --ours '" +
                                (td / "ours.bin") + "' --ref '" + (td / "ref.bin") + "' > '" + log + "' 2>&1";
        const int st = std::system(cmd.c_str());
        CHECK_MSG(WIFEXITED(st) && WEXITSTATUS(st) == (m.pass ? 0 : 1), m.name);
        std::ifstream in(log);
        std::string out((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
        const std::string last = m.pass ? "\nPASS\n" : "\nFAIL\n";
        CHECK_MSG(out.size() >= last.size() && out.compare(out.size() - last.size(), last.size(), last) == 0,
                  std::string(m.name) + ": " + out);
    }
#endif
}


// ---- slice, neg, zeros, ones ----------------------------------------------------------------

void case_op_slice_neg_consts() {
    MemSource s = src_a({1, 2, 3, 4, 5, 6});
    auto out = run(recipe_text("t", zeros64(), kSrcA,
                               {blob("fp32", 4, "f32(slice(t(\"a\"), 1, 1, 3))"),
                                blob("fp32", 4, "f32(slice(t(\"a\"), 1, 0, 3, 2))"),
                                blob("fp32", 3, "f32(slice(t(\"a\"), 0, 1, 2))"),
                                blob("fp32", 2, "f32(slice(t(\"a\"), 1, 2, 3, 5))"),
                                blob("fp32", 6, "f32(neg(t(\"a\")))"),
                                blob("fp32", 6, "f32(neg(f64(t(\"a\"))))"),
                                blob("fp32", 2, "f32(neg(zeros([2])))"),
                                blob("fp32", 6, "f32(zeros([2,3]))"),
                                blob("fp16", 3, "f16(ones([3]))"),
                                blob("fp32", 3, "f32(mul(slice(t(\"a\"), 0, 0, 1, 1), neg(0.5)))")}),
                   s);
    CHECK(out.size() == 10);
    if (out.size() != 10) return;
    CHECK(f32s(out[0]) == std::vector<float>({2, 3, 5, 6}));
    CHECK(f32s(out[1]) == std::vector<float>({1, 3, 4, 6}));
    CHECK(f32s(out[2]) == std::vector<float>({4, 5, 6}));
    CHECK(f32s(out[3]) == std::vector<float>({3, 6}));  // a step past the end takes one element
    CHECK(f32s(out[4]) == std::vector<float>({-1, -2, -3, -4, -5, -6}));
    CHECK(out[5] == out[4]);
    // IEEE negation: -0 has the sign bit, unlike 0 - x.
    const auto nz = f32s(out[6]);
    CHECK(bits(nz[0]) == 0x80000000u && bits(nz[1]) == 0x80000000u);
    const auto z = f32s(out[7]);
    for (float v : z) CHECK(bits(v) == 0u);
    CHECK(f16s(out[8]) == std::vector<uint16_t>({0x3c00, 0x3c00, 0x3c00}));
    CHECK(f32s(out[9]) == std::vector<float>({-0.5f, -1.0f, -1.5f}));

    const std::string b6 = "\nend\n";
    expect_error(hdr(192, 1) + kSrcA + "blob 64 fp16 6 f16(slice(t(\"a\"), 1, 2, 2))" + b6, "begin < end");
    expect_error(hdr(192, 1) + kSrcA + "blob 64 fp16 6 f16(slice(t(\"a\"), 1, 0, 4))" + b6, "end <= 3");
    expect_error(hdr(192, 1) + kSrcA + "blob 64 fp16 6 f16(slice(t(\"a\"), 1, -1, 2))" + b6, "begin < end");
    expect_error(hdr(192, 1) + kSrcA + "blob 64 fp16 6 f16(slice(t(\"a\"), 1, 0, 3, 0))" + b6, "step must be");
    expect_error(hdr(192, 1) + kSrcA + "blob 64 fp16 6 f16(slice(t(\"a\"), 2, 0, 1))" + b6, "axis out of range");
    expect_error(hdr(192, 1) + kSrcA + "blob 64 fp16 6 f16(slice(t(\"a\"), 1, 0))" + b6, "slice() takes");
    expect_error(hdr(192, 1) + kSrcA + "blob 64 fp16 6 f16(slice(t(\"a\"), 1, 0.5, 2))" + b6, "integer literal");
    expect_error(hdr(192, 1) + kSrcA + "blob 64 fp16 6 f16(zeros([]))" + b6, "1 to 8 dims");
    expect_error(hdr(192, 1) + kSrcA + "blob 64 fp16 6 f16(ones([6,0]))" + b6, "must be positive");
    expect_error(hdr(192, 1) + kSrcA + "blob 64 fp16 6 f16(zeros(t(\"a\")))" + b6, "must be a list");
    expect_error(hdr(192, 1) + kSrcA + "blob 64 fp16 6 f16(neg(t(\"a\"), 1))" + b6, "takes 1 argument");
    expect_error(hdr(192, 1) + kSrcA + "blob 64 fp16 6 f16(lit(\"r\"))" + b6, "not declared in template.json literals");
    expect_error(hdr(192, 1) + kSrcA + "blob 64 fp16 6 f16(lit(r))" + b6, "lit() takes a literal id string");
    // No op of this vocabulary is ulp.
    const recipe::Recipe r = recipe::parse(recipe_text(
        "t", zeros64(), kSrcA, {blob("fp16", 2, "f16(neg(slice(t(\"a\"), 1, 0, 1)))"), blob("fp16", 6, "f16(ones([6]))")}));
    for (const recipe::Item & it : r.items) CHECK(!it.ulp);
}

// ---- tile, exp, l2norm --------------------------------------------------------------------------

void case_op_tile() {
    // A phase-major upsample bias: torch's 1-D bias.repeat(stride) puts row
    // r * OC + c at bias[c]. With distinct values, numpy's element-wise
    // repeat ([b0, b0, ..., b1, b1, ...]) would differ at every phase but the
    // first, so the test catches either ordering mistake.
    const std::vector<float> bias = {0.25f, -1.5f, 3.0f};  // OC = 3
    const std::string kSrcB = "source \"b\" f32 [3]\n";
    MemSource sb({TT{"b", T_F32, {3}, bias}}, {});
    auto ob = run(recipe_text("t", zeros64(), kSrcB,
                              {blob("fp32", 12, "f32(tile(t(\"b\"), 0, 4))"),
                               blob("fp32", 3, "f32(tile(t(\"b\"), 0, 1))")}),
                  sb);
    CHECK(ob.size() == 2);
    if (ob.size() == 2) {
        // torch.tensor([0.25, -1.5, 3.0]).repeat(4)
        const std::vector<float> torch_repeat = {0.25f, -1.5f, 3.0f, 0.25f, -1.5f, 3.0f,
                                                 0.25f, -1.5f, 3.0f, 0.25f, -1.5f, 3.0f};
        CHECK(f32s(ob[0]) == torch_repeat);
        const std::vector<float> numpy_repeat = {0.25f, 0.25f, 0.25f, 0.25f, -1.5f, -1.5f,
                                                 -1.5f, -1.5f, 3.0f,  3.0f,  3.0f,  3.0f};
        CHECK(f32s(ob[0]) != numpy_repeat);
        CHECK(f32s(ob[1]) == bias);
        for (size_t r = 0; r < 4; ++r) {
            for (size_t c = 0; c < 3; ++c) CHECK(f32s(ob[0])[r * 3 + c] == bias[c]);
        }
    }

    // On a 2-D array: whole-array tiling along the axis (np.tile with reps on
    // that axis), and it composes with reshape like the recipe's bias line.
    MemSource s = src_a({1, 2, 3, 4, 5, 6});
    auto out = run(recipe_text("t", zeros64(), kSrcA,
                               {blob("fp32", 12, "f32(tile(t(\"a\"), 0, 2))"),
                                blob("fp32", 12, "f32(tile(t(\"a\"), 1, 2))"),
                                blob("fp32", 18, "f32(tile(reshape(t(\"a\"), [6]), 0, 3))"),
                                blob("fp16", 12, "f16(f32(tile(f64(t(\"a\")), 1, 2)))")}),
                   s);
    CHECK(out.size() == 4);
    if (out.size() != 4) return;
    CHECK(f32s(out[0]) == std::vector<float>({1, 2, 3, 4, 5, 6, 1, 2, 3, 4, 5, 6}));
    CHECK(f32s(out[1]) == std::vector<float>({1, 2, 3, 1, 2, 3, 4, 5, 6, 4, 5, 6}));
    std::vector<float> three;
    for (int k = 0; k < 3; ++k) three.insert(three.end(), {1, 2, 3, 4, 5, 6});
    CHECK(f32s(out[2]) == three);
    const auto h = f16s(out[3]);
    CHECK(h.size() == 12 && h[3] == recipe::f32_to_f16(1.0f) && h[6] == recipe::f32_to_f16(4.0f));

    const std::string b6 = "\nend\n";
    expect_error(hdr(192, 1) + kSrcA + "blob 64 fp16 6 f16(tile(t(\"a\"), 2, 2))" + b6, "tile() axis out of range");
    expect_error(hdr(192, 1) + kSrcA + "blob 64 fp16 6 f16(tile(t(\"a\"), 0, 0))" + b6, "count must be at least 1");
    expect_error(hdr(192, 1) + kSrcA + "blob 64 fp16 6 f16(tile(t(\"a\"), 0))" + b6, "takes 3 argument");
    expect_error(hdr(192, 1) + kSrcA + "blob 64 fp16 6 f16(tile(2, 0, 3))" + b6, "needs an array");
    expect_error(hdr(192, 1) + kSrcA + "blob 64 fp16 12 f16(tile(t(\"a\"), 0, 3))" + b6, "expression has 18 [6,3]");
    // A layout op: exact.
    const recipe::Recipe r = recipe::parse(recipe_text("t", zeros64(), kSrcA, {blob("fp16", 12, "f16(tile(t(\"a\"), 0, 2))")}));
    for (const recipe::Item & it : r.items) CHECK(!it.ulp);
}

void case_op_exp() {
    const std::vector<float> a = {0.0f, 1.0f, -1.0f, 0.5f, -7.25f, 10.0f};
    MemSource s = src_a(a);
    auto out = run(recipe_text("t", zeros64(), kSrcA,
                               {blob("fp32", 6, "f32(exp(t(\"a\")))"),
                                blob("fp32", 6, "f32(exp(f64(t(\"a\"))))"),
                                blob("fp32", 6, "f32(recip(exp(t(\"a\"))))"),
                                blob("fp32", 6, "f32(mul(t(\"a\"), exp(1)))"),
                                let_("e = exp(t(\"a\"))"),
                                blob("fp16", 6, "f16(e)")}),
                   s);
    CHECK(out.size() == 5);
    if (out.size() != 5) return;
    const auto e32 = f32s(out[0]);
    for (size_t i = 0; i < a.size(); ++i) {
        // round_to_dtype(libm exp in f64)
        CHECK(bits(e32[i]) == bits(static_cast<float>(std::exp(static_cast<double>(a[i])))));
    }
    CHECK(e32[0] == 1.0f);
    CHECK(f32s(out[1]) == e32);  // f64 exp then f32: the same rounding here
    const auto inv = f32s(out[2]);
    for (size_t i = 0; i < a.size(); ++i) CHECK(bits(inv[i]) == bits(1.0f / e32[i]));
    const auto m = f32s(out[3]);
    const float e1 = static_cast<float>(std::exp(1.0));  // a weak literal takes the array's dtype
    for (size_t i = 0; i < a.size(); ++i) CHECK(bits(m[i]) == bits(a[i] * e1));
    const auto h = f16s(out[4]);
    for (size_t i = 0; i < a.size(); ++i) CHECK(h[i] == recipe::f32_to_f16(e32[i]));

    // Overflow is a non-finite weight: a deterministic failure.
    MemSource big = src_a({1, 2, 3, 4, 5, 1000});
    Error err;
    run(recipe_text("t", zeros64(), kSrcA, {blob("fp32", 6, "f32(exp(t(\"a\")))")}), big, &err);
    CHECK(err.cls == ErrorClass::deterministic && err.message.find("non-finite") != std::string::npos);

    expect_error(hdr(192, 1) + kSrcA + "blob 64 fp16 6 f16(exp(t(\"a\"), 1))\nend\n", "takes 1 argument");
    // A transcendental is ulp, through a let too.
    const recipe::Recipe r = recipe::parse(recipe_text(
        "t", zeros64(), kSrcA,
        {let_("e = exp(t(\"a\"))"), blob("fp16", 6, "f16(recip(e))"), blob("fp16", 6, "f16(t(\"a\"))")}));
    std::vector<bool> ulp;
    for (const recipe::Item & it : r.items) {
        if (it.kind == recipe::Item::Kind::blob) ulp.push_back(it.ulp);
    }
    CHECK(ulp == std::vector<bool>({true, false}));
}

// sin and cos as the FastConformer encoders' relative positional table uses
// them: element-wise libm in f64, rounded to the operand's dtype, and every
// blob that reads one is `ulp`.
void case_op_sin_cos() {
    const std::vector<float> a = {0.0f, 1.0f, -2.0f, 0.5f, 3000.0f, -4999.0f};
    MemSource s = src_a(a);
    auto out = run(recipe_text("t", zeros64(), kSrcA,
                               {blob("fp32", 6, "f32(sin(t(\"a\")))"),
                                blob("fp32", 6, "f32(cos(t(\"a\")))"),
                                blob("fp32", 6, "f32(sin(f64(t(\"a\"))))"),
                                blob("fp32", 6, "f32(mul(t(\"a\"), cos(0)))")}),
                   s);
    CHECK(out.size() == 4);
    if (out.size() != 4) return;
    const auto sn = f32s(out[0]), cs = f32s(out[1]), s64 = f32s(out[2]), m = f32s(out[3]);
    for (size_t i = 0; i < a.size(); ++i) {
        const double x = static_cast<double>(a[i]);
        CHECK(bits(sn[i]) == bits(static_cast<float>(std::sin(x))));
        CHECK(bits(cs[i]) == bits(static_cast<float>(std::cos(x))));
        CHECK(bits(s64[i]) == bits(sn[i]));  // f64 in, f32 out: the same single rounding
        CHECK(bits(m[i]) == bits(a[i]));     // a weak operand stays weak: cos(0) is 1
    }
    CHECK(bits(sn[0]) == 0u && bits(cs[0]) == bits(1.0f));

    expect_error(hdr(192, 1) + kSrcA + "blob 64 fp16 6 f16(sin(t(\"a\"), 1))\nend\n", "takes 1 argument");
    expect_error(hdr(192, 1) + kSrcA + "blob 64 fp16 6 f16(cos(t(\"a\"), 1))\nend\n", "takes 1 argument");
    const recipe::Recipe r = recipe::parse(recipe_text(
        "t", zeros64(), kSrcA,
        {let_("c = cos(t(\"a\"))"), blob("fp16", 6, "f16(mul(sin(t(\"a\")), 2))"), blob("fp16", 6, "f16(c)"),
         blob("fp16", 6, "f16(t(\"a\"))")}));
    std::vector<bool> ulp;
    for (const recipe::Item & it : r.items) {
        if (it.kind == recipe::Item::Kind::blob) ulp.push_back(it.ulp);
    }
    CHECK(ulp == std::vector<bool>({true, true, false}));
}

void case_op_matmul() {
    // [2,3] x [3,2]: each output summed in order in f64, rounded once.
    MemSource s = src_a({1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f});
    auto out = run(recipe_text("t", zeros64(), kSrcA,
                               {blob("fp32", 4, "f32(matmul(t(\"a\"), permute(t(\"a\"), [1, 0])))"),
                                blob("fp32", 9, "f32(matmul(permute(t(\"a\"), [1, 0]), t(\"a\")))")}),
                   s);
    CHECK(out.size() == 2);
    if (out.size() == 2) {
        CHECK(f32s(out[0]) == std::vector<float>({14, 32, 32, 77}));
        CHECK(f32s(out[1]) == std::vector<float>({17, 22, 27, 22, 29, 36, 27, 36, 45}));
    }
    // f64 accumulation: 1e8 + 1 - 1e8 is 1, not 0 as an f32 sum would give.
    MemSource big({TT{"a", T_F32, {1, 3}, {1e8f, 1.0f, -1e8f}}, TT{"b", T_F32, {3, 1}, {1, 1, 1}}}, {});
    out = run(recipe_text("t", zeros64(), "source \"a\" f32 [1,3]\nsource \"b\" f32 [3,1]\n",
                          {blob("fp32", 1, "f32(matmul(t(\"a\"), t(\"b\")))")}),
              big);
    CHECK(out.size() == 1 && f32s(out[0])[0] == 1.0f);
    expect_error(hdr(192, 1) + kSrcA + "blob 64 fp16 6 f16(matmul(t(\"a\"), t(\"a\")))\nend\n",
                 "inner dimensions differ");
    expect_error(hdr(192, 1) + kSrcA + "blob 64 fp16 6 f16(matmul(reshape(t(\"a\"), [6]), t(\"a\")))\nend\n",
                 "two 2-D arrays");
    const recipe::Recipe r = recipe::parse(
        recipe_text("t", zeros64(), kSrcA, {blob("fp16", 4, "f16(matmul(t(\"a\"), permute(t(\"a\"), [1, 0])))")}));
    CHECK(r.items[0].ulp);
}

void case_op_l2norm() {
    MemSource s = src_a({1, 2, 3, 4, 5, 6});
    auto out = run(recipe_text("t", zeros64(), kSrcA,
                               {blob("fp32", 2, "f32(l2norm(t(\"a\"), [1]))"),
                                blob("fp32", 3, "f32(l2norm(t(\"a\"), [0]))"),
                                blob("fp32", 1, "f32(l2norm(t(\"a\"), [1, 0]))"),
                                // keepdims: [2,1] broadcasts against [2,3] row by row
                                blob("fp32", 6, "f32(div(t(\"a\"), l2norm(t(\"a\"), [1])))"),
                                blob("fp32", 2, "f32(l2norm(f64(t(\"a\")), [1]))")}),
                   s);
    CHECK(out.size() == 5);
    if (out.size() != 5) return;
    const float r0 = static_cast<float>(std::sqrt(14.0)), r1 = static_cast<float>(std::sqrt(77.0));
    CHECK(f32s(out[0]) == std::vector<float>({r0, r1}));
    CHECK(f32s(out[1]) == std::vector<float>({static_cast<float>(std::sqrt(17.0)), static_cast<float>(std::sqrt(29.0)),
                                              static_cast<float>(std::sqrt(45.0))}));
    CHECK(f32s(out[2]) == std::vector<float>({static_cast<float>(std::sqrt(91.0))}));
    CHECK(f32s(out[3]) == std::vector<float>({1 / r0, 2 / r0, 3 / r0, 4 / r1, 5 / r1, 6 / r1}));
    CHECK(f32s(out[4]) == f32s(out[0]));

    // The weight-norm fuse of a [OC, IC, K] conv weight, as the ACE-Step VAE
    // recipe writes it: v * (g / (||v|| over [1,2] + 1e-12)). The reference
    // sums in f64, in row-major order, then rounds the norm to f32.
    std::vector<float> v(2 * 3 * 4), g = {0.75f, -2.0f};
    for (size_t i = 0; i < v.size(); ++i) v[i] = 0.1f * static_cast<float>(i) - 0.9f;
    MemSource sv({TT{"v", T_F32, {2, 3, 4}, v}, TT{"g", T_F32, {2, 1, 1}, g}}, {});
    const std::string kSrcV = "source \"v\" f32 [2,3,4]\nsource \"g\" f32 [2,1,1]\n";
    auto wn = run(recipe_text("t", zeros64(), kSrcV,
                              {blob("fp32", 24, "f32(mul(t(\"v\"), div(t(\"g\"), add(l2norm(t(\"v\"), [1, 2]), 1e-12))))")}),
                  sv);
    CHECK(wn.size() == 1);
    if (wn.size() == 1) {
        const auto w = f32s(wn[0]);
        for (size_t oc = 0; oc < 2; ++oc) {
            double acc = 0.0;
            for (size_t j = 0; j < 12; ++j) acc += static_cast<double>(v[oc * 12 + j]) * static_cast<double>(v[oc * 12 + j]);
            const float norm = static_cast<float>(std::sqrt(acc));
            const float scale = g[oc] / (norm + 1e-12f);
            for (size_t j = 0; j < 12; ++j) CHECK(bits(w[oc * 12 + j]) == bits(v[oc * 12 + j] * scale));
        }
    }

    // f64 accumulation of an f32 array: 4096 squares of 2^-12 each add 2^-24
    // to 1, which an f32 running sum rounds away every time (the norm would be
    // exactly 1); in f64 they add up to 2^-12 and the f32 norm is above 1.
    std::vector<float> p(4097, std::ldexp(1.0f, -12));
    p[0] = 1.0f;
    MemSource sp({TT{"p", T_F32, {4097}, p}}, {});
    auto pd = run(recipe_text("t", zeros64(), "source \"p\" f32 [4097]\n", {blob("fp32", 1, "f32(l2norm(t(\"p\"), [0]))")}),
                  sp);
    CHECK(pd.size() == 1);
    if (pd.size() == 1) {
        const float want = static_cast<float>(std::sqrt(1.0 + 4096.0 * std::ldexp(1.0, -24)));
        CHECK(want > 1.0f);
        CHECK(bits(f32s(pd[0])[0]) == bits(want));
    }

    const std::string b6 = "\nend\n";
    expect_error(hdr(192, 1) + kSrcA + "blob 64 fp16 6 f16(l2norm(t(\"a\"), []))" + b6, "at least one axis");
    expect_error(hdr(192, 1) + kSrcA + "blob 64 fp16 6 f16(l2norm(t(\"a\"), [1, 1]))" + b6, "distinct axes");
    expect_error(hdr(192, 1) + kSrcA + "blob 64 fp16 6 f16(l2norm(t(\"a\"), [2]))" + b6, "distinct axes");
    expect_error(hdr(192, 1) + kSrcA + "blob 64 fp16 6 f16(l2norm(t(\"a\"), 1))" + b6, "must be a list");
    expect_error(hdr(192, 1) + kSrcA + "blob 64 fp16 6 f16(l2norm(t(\"a\"), [1]))" + b6, "expression has 2 [2,1]");
    expect_error(hdr(192, 1) + kSrcA + "blob 64 fp16 6 f16(l2norm(3, [0]))" + b6, "needs an array");
    // A reduction is ulp.
    const recipe::Recipe r = recipe::parse(recipe_text(
        "t", zeros64(), kSrcA, {blob("fp16", 6, "f16(div(t(\"a\"), l2norm(t(\"a\"), [1])))")}));
    for (const recipe::Item & it : r.items) CHECK(it.ulp);
}

// ---- matmul -----------------------------------------------------------------------------------

void case_op_matmul_accumulation() {
    // [2,3]·[3,2] on hand-computed values, then the same with the right
    // operand transposed in the recipe (a projection x·Wᵀ, as a recipe writes
    // a torch Linear applied to a constant table).
    MemSource s({TT{"a", T_F32, {2, 3}, {1, 2, 3, 4, 5, 6}}, TT{"b", T_F32, {3, 2}, {7, 8, 9, 10, 11, 12}},
                 TT{"w", T_F32, {2, 3}, {7, 9, 11, 8, 10, 12}}},
                {});
    const std::string d = "source \"a\" f32 [2,3]\nsource \"b\" f32 [3,2]\nsource \"w\" f32 [2,3]\n";
    auto out = run(recipe_text("t", zeros64(), d,
                               {blob("fp32", 4, "f32(matmul(t(\"a\"), t(\"b\")))"),
                                blob("fp32", 4, "f32(matmul(t(\"a\"), permute(t(\"w\"), [1, 0])))"),
                                blob("fp32", 9, "f32(matmul(t(\"b\"), t(\"a\")))"),
                                blob("fp32", 4, "f32(matmul(f64(t(\"a\")), t(\"b\")))"),
                                blob("fp16", 2, "f16(matmul(slice(t(\"a\"), 0, 1, 2), t(\"b\")))")}),
                   s);
    CHECK(out.size() == 5);
    if (out.size() != 5) return;
    CHECK(f32s(out[0]) == std::vector<float>({58, 64, 139, 154}));
    CHECK(f32s(out[1]) == f32s(out[0]));
    CHECK(f32s(out[2]) == std::vector<float>({39, 54, 69, 49, 68, 87, 59, 82, 105}));
    CHECK(f32s(out[3]) == f32s(out[0]));
    CHECK(f16s(out[4]) == std::vector<uint16_t>({recipe::f32_to_f16(139.0f), recipe::f32_to_f16(154.0f)}));

    // f64 accumulation over k ascending, one rounding: 1 + 4096 products of
    // 2^-24 each, which an f32 running sum rounds away every time (giving
    // exactly 1), add up to 1 + 2^-12 in f64.
    const size_t k = 4097;
    std::vector<float> row(k, std::ldexp(1.0f, -12)), col(k, std::ldexp(1.0f, -12));
    row[0] = 1.0f;
    col[0] = 1.0f;
    MemSource sp({TT{"r", T_F32, {1, static_cast<int64_t>(k)}, row}, TT{"c", T_F32, {static_cast<int64_t>(k), 1}, col}},
                 {});
    auto acc = run(recipe_text("t", zeros64(), "source \"r\" f32 [1,4097]\nsource \"c\" f32 [4097,1]\n",
                               {blob("fp32", 1, "f32(matmul(t(\"r\"), t(\"c\")))")}),
                   sp);
    CHECK(acc.size() == 1);
    if (acc.size() == 1) {
        const float want = static_cast<float>(1.0 + 4096.0 * std::ldexp(1.0, -24));
        CHECK(want > 1.0f);
        CHECK(bits(f32s(acc[0])[0]) == bits(want));
    }

    // Order: k ascending. 2^53 + 1 - 2^53 is 0 in f64 when summed in that
    // order and 1 when the large terms cancel first.
    MemSource so({TT{"r", T_F32, {1, 3}, {1, 1, 1}}, TT{"c", T_F32, {3, 1}, {std::ldexp(1.0f, 53), 1.0f, -std::ldexp(1.0f, 53)}}},
                 {});
    auto ord = run(recipe_text("t", zeros64(), "source \"r\" f32 [1,3]\nsource \"c\" f32 [3,1]\n",
                               {blob("fp32", 1, "f32(matmul(t(\"r\"), t(\"c\")))")}),
                   so);
    CHECK(ord.size() == 1);
    if (ord.size() == 1) CHECK(f32s(ord[0])[0] == 0.0f);

    const std::string b = "\nend\n";
    const std::string d2 = "source \"a\" f32 [2,3]\nsource \"v\" f32 [3]\n";
    expect_error(hdr(192, 1) + d2 + "blob 64 fp16 4 f16(matmul(t(\"a\"), t(\"a\")))" + b, "inner dimensions differ");
    expect_error(hdr(192, 1) + d2 + "blob 64 fp16 2 f16(matmul(t(\"a\"), t(\"v\")))" + b, "two 2-D arrays");
    expect_error(hdr(192, 1) + d2 + "blob 64 fp16 4 f16(matmul(t(\"a\")))" + b, "takes 2 argument");
    expect_error(hdr(192, 1) + d2 + "blob 64 fp16 4 f16(matmul(2, t(\"a\")))" + b, "needs an array");
    expect_error(hdr(192, 1) + d2 + "blob 64 fp16 6 f16(matmul(t(\"a\"), permute(t(\"a\"), [1, 0])))" + b,
                 "expression has 4 [2,2]");
    // A reduction is ulp.
    const recipe::Recipe r = recipe::parse(
        recipe_text("t", zeros64(), d, {blob("fp16", 4, "f16(matmul(t(\"a\"), t(\"b\")))")}));
    for (const recipe::Item & it : r.items) CHECK(it.ulp);
}

// ---- sub, sqrt -------------------------------------------------------------------------------

// One fp32 step at a time, so the expected values never contract into an FMA.
float f32_sub(float a, float b) {
    volatile float r = a - b;
    return r;
}
float f32_mul(float a, float b) {
    volatile float r = a * b;
    return r;
}
float f32_div(float a, float b) {
    volatile float r = a / b;
    return r;
}
float f32_add(float a, float b) {
    volatile float r = a + b;
    return r;
}

void case_op_sub_sqrt() {
    MemSource s({TT{"a", T_F32, {2, 3}, {1, 2, 3, 4, 5, 6}}, TT{"b", T_F32, {3}, {0.5f, 10, -1}}}, {});
    const std::string d = "source \"a\" f32 [2,3]\nsource \"b\" f32 [3]\n";
    auto out = run(recipe_text("t", zeros64(), d,
                               {blob("fp32", 6, "f32(sub(t(\"a\"), t(\"b\")))"),
                                blob("fp32", 6, "f32(sub(t(\"a\"), 1))"),
                                blob("fp32", 6, "f32(sub(2, t(\"a\")))"),
                                blob("fp32", 6, "f32(sub(t(\"a\"), t(\"a\")))"),
                                blob("fp32", 6, "f32(sqrt(t(\"a\")))"),
                                blob("fp32", 6, "f32(sqrt(f64(t(\"a\"))))"),
                                blob("fp32", 1, "f32(add(sqrt(4), zeros([1])))"),
                                blob("fp32", 6, "f32(sub(sqrt(f64(t(\"a\"))), 1.4142135))")}),
                   s);
    CHECK(out.size() == 8);
    if (out.size() != 8) return;
    CHECK(f32s(out[0]) == std::vector<float>({0.5f, -8, 4, 3.5f, -5, 7}));  // numpy broadcasting
    CHECK(f32s(out[1]) == std::vector<float>({0, 1, 2, 3, 4, 5}));
    CHECK(f32s(out[2]) == std::vector<float>({1, 0, -1, -2, -3, -4}));       // operand order kept
    for (float v : f32s(out[3])) CHECK(bits(v) == 0u);                       // x - x is +0, unlike neg(x)
    // Correctly rounded in each dtype: sqrt(2) in f32 is 0x3fb504f3; in f64
    // then rounded to f32 it is the same value (the f32 result is exact-rounded).
    const auto r32 = f32s(out[4]);
    CHECK(bits(r32[0]) == 0x3f800000u && bits(r32[1]) == 0x3fb504f3u && bits(r32[3]) == 0x40000000u);
    for (int i = 0; i < 6; ++i) CHECK(bits(r32[i]) == bits(std::sqrt(static_cast<float>(i + 1))));
    CHECK(f32s(out[5]) == r32);
    CHECK(f32s(out[6]) == std::vector<float>({2.0f}));
    // sqrt in f64 stays f64: subtracting a constant close to sqrt(2) before the
    // output cast keeps the digits an f32 sqrt would have rounded away
    // (6.2373e-8 here; an f32 sqrt gives 3.8170e-8).
    const auto r64 = f32s(out[7]);
    for (int i = 0; i < 6; ++i) CHECK(bits(r64[i]) == bits(static_cast<float>(std::sqrt(double(i + 1)) - 1.4142135)));
    CHECK(bits(r64[1]) != bits(static_cast<float>(double(std::sqrt(2.0f)) - 1.4142135)));

    // The BatchNorm fold: scale = gamma / sqrt(var + eps), shift = beta - mean * scale, in f32.
    const std::vector<float> g = {0.75f, -1.25f, 2.0f}, v = {0.1f, 3.0f, 1e-6f}, m = {0.2f, -0.3f, 5.0f},
                             be = {0.01f, 0.5f, -2.0f};
    MemSource bn({TT{"g", T_F32, {3}, g}, TT{"v", T_F32, {3}, v}, TT{"m", T_F32, {3}, m}, TT{"be", T_F32, {3}, be}}, {});
    const std::string bd = "source \"g\" f32 [3]\nsource \"v\" f32 [3]\nsource \"m\" f32 [3]\nsource \"be\" f32 [3]\n";
    auto fold = run(recipe_text("t", zeros64(), bd,
                                {blob("fp32", 3, "f32(div(t(\"g\"), sqrt(add(t(\"v\"), 1e-5))))"),
                                 blob("fp32", 3, "f32(sub(t(\"be\"), mul(t(\"m\"), div(t(\"g\"), sqrt(add(t(\"v\"), 1e-5))))))")}),
                    bn);
    CHECK(fold.size() == 2);
    if (fold.size() != 2) return;
    const auto sc = f32s(fold[0]), sh = f32s(fold[1]);
    for (int i = 0; i < 3; ++i) {
        const float want_s = f32_div(g[i], std::sqrt(f32_add(v[i], 1e-5f)));
        CHECK(bits(sc[i]) == bits(want_s));
        CHECK(bits(sh[i]) == bits(f32_sub(be[i], f32_mul(m[i], want_s))));
    }

    // sqrt of a negative value is NaN, which an output cast rejects as non-finite.
    MemSource neg = src_a({4, -1, 0, 0, 0, 0});
    Error e;
    run(recipe_text("t", zeros64(), kSrcA, {blob("fp16", 6, "f16(sqrt(t(\"a\")))")}), neg, &e);
    CHECK(!e.ok() && e.cls == ErrorClass::deterministic && e.message.find("non-finite") != std::string::npos);
    // sqrt(-0) is -0 (IEEE).
    MemSource nz = src_a({-0.0f, 0, 0, 0, 0, 0});
    auto z = run(recipe_text("t", zeros64(), kSrcA, {blob("fp32", 6, "f32(sqrt(t(\"a\")))")}), nz);
    CHECK(!z.empty() && bits(f32s(z[0])[0]) == 0x80000000u);

    const std::string b6 = "\nend\n";
    expect_error(hdr(192, 1) + kSrcA + "blob 64 fp16 6 f16(sqrt(t(\"a\"), 1))" + b6, "takes 1 argument");
    expect_error(hdr(192, 1) + kSrcA + "blob 64 fp16 6 f16(sub(t(\"a\")))" + b6, "takes 2 argument");
    expect_error(hdr(192, 1) + kSrcA + "blob 64 fp16 6 f16(sub(t(\"a\"), reshape(t(\"a\"), [3,2])))" + b6,
                 "do not broadcast");
    // Neither op is a reduction or a transcendental: every blob stays `exact`.
    const recipe::Recipe r = recipe::parse(recipe_text(
        "t", zeros64(), kSrcA, {blob("fp16", 6, "f16(sqrt(sub(t(\"a\"), 1)))"), blob("fp16", 6, "f16(sub(1, t(\"a\")))")}));
    for (const recipe::Item & it : r.items) CHECK(!it.ulp);
}

// ---- lit --------------------------------------------------------------------------------------

void case_op_lit() {
    // literals.bin: "rope" fp16 [2,2] at 0, "f" fp32 [3] at 8.
    const std::vector<uint16_t> rope = {0x3c00, 0xbc00, 0x3555, 0x0001};  // 1, -1, ~1/3, smallest subnormal
    const std::vector<float> f = {0.25f, -3.0f, 1.0e-30f};
    std::vector<uint8_t> bin(8 + 12);
    std::memcpy(bin.data(), rope.data(), 8);
    std::memcpy(bin.data() + 8, f.data(), 12);
    recipe::ParseContext ctx;
    ctx.literals.push_back(recipe::Literal{"rope", BlobType::fp16, {2, 2}, 0, bin.data()});
    ctx.literals.push_back(recipe::Literal{"f", BlobType::fp32, {3}, 8, bin.data() + 8});
    const std::string text = recipe_text("t", zeros64(), kSrcA,
                                         {blob("fp16", 4, "f16(lit(\"rope\"))"),
                                          blob("fp32", 4, "f32(lit(\"rope\"))"),
                                          blob("fp32", 3, "f32(neg(lit(\"f\")))"),
                                          blob("fp16", 2, "f16(slice(lit(\"rope\"), 0, 1, 2))")});
    MemSource s = src_a({1, 2, 3, 4, 5, 6});
    std::vector<std::vector<uint8_t>> out;
    try {
        const recipe::Recipe r = recipe::parse(text, ctx);
        CHECK(r.items[0].expr->shape == std::vector<int64_t>({2, 2}));
        CHECK(r.literals.size() == 2 && r.find_literal("f") != nullptr);
        const Error e = recipe::evaluate(r, s, [&](const recipe::BlobOut & b) {
            out.emplace_back(b.data, b.data + b.bytes);
            return Error{};
        });
        CHECK_MSG(e.ok(), e.message);
    } catch (const std::exception & e) {
        CHECK_MSG(false, e.what());
    }
    CHECK(out.size() == 4);
    if (out.size() != 4) return;
    CHECK(f16s(out[0]) == rope);  // fp16 -> f32 -> fp16 is the identity
    CHECK(f32s(out[1])[0] == 1.0f && f32s(out[1])[1] == -1.0f && f32s(out[1])[3] == std::ldexp(1.0f, -24));
    CHECK(f32s(out[2]) == std::vector<float>({-0.25f, 3.0f, -1.0e-30f}));
    CHECK(f16s(out[3]) == std::vector<uint16_t>({0x3555, 0x0001}));

    // Declarations without bytes parse, and evaluating them is a deterministic error.
    recipe::ParseContext decl;
    decl.literals.push_back(recipe::Literal{"rope", BlobType::fp16, {2, 2}, 0, nullptr});
    const recipe::Recipe r = recipe::parse(recipe_text("t", zeros64(), kSrcA, {blob("fp16", 4, "f16(lit(\"rope\"))")}), decl);
    const Error e = recipe::evaluate(r, s, [](const recipe::BlobOut &) { return Error{}; });
    CHECK_MSG(!e.ok() && e.cls == ErrorClass::deterministic && e.message.find("no bytes") != std::string::npos, e.message);
    // Duplicate ids and bad shapes.
    recipe::ParseContext dup = decl;
    dup.literals.push_back(decl.literals[0]);
    try {
        recipe::parse(recipe_text("t", zeros64(), kSrcA, {blob("fp16", 6, "f16(t(\"a\"))")}), dup);
        CHECK_MSG(false, "duplicate literal accepted");
    } catch (const recipe::RecipeError & ex) {
        CHECK_MSG(std::string(ex.what()).find("duplicate literal") != std::string::npos, ex.what());
    }
    recipe::ParseContext zero;
    zero.literals.push_back(recipe::Literal{"z", BlobType::fp32, {2, 0}, 0, nullptr});
    try {
        recipe::parse(recipe_text("t", zeros64(), kSrcA, {blob("fp16", 6, "f16(t(\"a\"))")}), zero);
        CHECK_MSG(false, "zero-sized literal accepted");
    } catch (const recipe::RecipeError & ex) {
        CHECK_MSG(std::string(ex.what()).find("must be positive") != std::string::npos, ex.what());
    }
}

// ---- patches ------------------------------------------------------------------------------------

// A fake spec of 64 bytes: a 4-byte fp16 sentinel at 16 and an 8-byte fp32 one at 40.
std::string patch_spec() {
    std::string spec(64, 'x');
    spec.replace(16, 4, "\xa5\x5a\xa5\x5a", 4);
    spec.replace(40, 8, "\x5a\xa5\x5a\xa5\x5a\xa5\x5a\xa5", 8);
    return spec;
}

recipe::ParseContext patch_ctx(const std::string & spec) {
    recipe::ParseContext ctx;
    ctx.spec = reinterpret_cast<const uint8_t *>(spec.data());
    ctx.spec_size = spec.size();
    ctx.patches = {recipe::PatchSite{16, 4, "a55aa55a"}, recipe::PatchSite{40, 8, "5aa55aa55aa55aa5"}};
    return ctx;
}

// A bad_alloc anywhere in an evaluation (an operand copy, a buffer, the sink)
// is a resource failure, as one inside a palettization is, so a second
// process that runs out of memory never promotes the record to deterministic.
void case_out_of_memory_is_resource() {
    const std::string spec = patch_spec();
    const recipe::ParseContext ctx = patch_ctx(spec);
    const std::string decls = "source \"a\" f32 [2,3]\nsource \"b\" f32 [2]\n";
    MemSource s({TT{"a", T_F32, {2, 3}, {1, 2, 3, 4, 5, 6}}, TT{"b", T_F32, {2}, {0.5f, -0.0f}}}, {});
    const std::string text =
        recipe_text("t", zeros64(), decls,
                    {patch_(16, "fp16", 2, "f16(neg(t(\"b\")))"), blob("fp16", 6, "f16(t(\"a\"))"),
                     patch_(40, "fp32", 2, "f32(mul(t(\"b\"), 4))")});
    auto expect_oom = [](const Error & e, const std::string & where) {
        CHECK_MSG(!e.ok() && e.domain == failed::ERROR_DOMAIN && e.code == failed::OUT_OF_MEMORY &&
                      failed::is_resource(e.domain, e.code),
                  where + ": " + e.domain + " " + std::to_string(e.code) + " " + e.message);
    };
    try {
        const recipe::Recipe r = recipe::parse(text, ctx);
        expect_oom(recipe::evaluate(r, s, [](const recipe::BlobOut &) -> Error { throw std::bad_alloc(); }),
                   "evaluate");
        expect_oom(recipe::evaluate_patches(r, s, [](const recipe::PatchOut &) -> Error { throw std::bad_alloc(); }),
                   "evaluate_patches");
    } catch (const std::exception & e) {
        CHECK_MSG(false, e.what());
    }
}

void expect_patch_error(const std::string & text, const recipe::ParseContext & ctx, const std::string & needle) {
    try {
        recipe::parse(text, ctx);
        CHECK_MSG(false, "parsed, expected an error containing '" + needle + "'");
    } catch (const recipe::RecipeError & e) {
        CHECK_MSG(std::string(e.what()).find(needle) != std::string::npos,
                  std::string("error '") + e.what() + "' lacks '" + needle + "'");
    }
}

void case_patches() {
    const std::string spec = patch_spec();
    const recipe::ParseContext ctx = patch_ctx(spec);
    const std::string decls = "source \"a\" f32 [2,3]\nsource \"b\" f32 [2]\n";
    MemSource s({TT{"a", T_F32, {2, 3}, {1, 2, 3, 4, 5, 6}}, TT{"b", T_F32, {2}, {0.5f, -0.0f}}}, {});
    const std::string text =
        recipe_text("t", zeros64(), decls,
                    {patch_(16, "fp16", 2, "f16(neg(t(\"b\")))"), blob("fp16", 6, "f16(t(\"a\"))"),
                     patch_(40, "fp32", 2, "f32(mul(t(\"b\"), 4))")});
    try {
        const recipe::Recipe r = recipe::parse(text, ctx);
        CHECK(r.patch_count() == 2 && r.blob_count == 1);
        std::vector<std::pair<uint64_t, std::vector<uint8_t>>> got;
        Error e = recipe::evaluate_patches(r, s, [&](const recipe::PatchOut & p) {
            got.emplace_back(p.offset, std::vector<uint8_t>(p.data, p.data + p.bytes));
            return Error{};
        });
        CHECK_MSG(e.ok(), e.message);
        CHECK(got.size() == 2 && got[0].first == 16 && got[1].first == 40);
        if (got.size() == 2) {
            CHECK(f16s(got[0].second) == std::vector<uint16_t>({0xb800, 0x0000}));  // -0.5, -(-0) = +0
            CHECK(f32s(got[1].second) == std::vector<float>({2.0f, -0.0f}));
        }
        // evaluate() writes only the blobs.
        int blobs = 0;
        e = recipe::evaluate(r, s, [&](const recipe::BlobOut &) {
            ++blobs;
            return Error{};
        });
        CHECK(e.ok() && blobs == 1);
        std::vector<uint8_t> out;
        e = recipe::patched_spec(r, s, ctx.spec, ctx.spec_size, out);
        CHECK_MSG(e.ok(), e.message);
        std::string want = spec;
        want.replace(16, 4, std::string("\x00\xb8\x00\x00", 4));
        const float w2[2] = {2.0f, -0.0f};
        want.replace(40, 8, std::string(reinterpret_cast<const char *>(w2), 8));
        CHECK(std::string(out.begin(), out.end()) == want);
        // The observer sees the patch reads.
        int seen = 0;
        e = recipe::evaluate_patches(
            r, s, [](const recipe::PatchOut &) { return Error{}; },
            [&](const std::string & n, const std::array<uint8_t, 32> &) {
                seen += n == "b" ? 1 : 0;
                return Error{};
            });
        CHECK(e.ok() && seen >= 1);
        // A non-finite patch value is deterministic, as for blobs.
        MemSource inf({TT{"a", T_F32, {2, 3}, {1, 2, 3, 4, 5, 6}}, TT{"b", T_F32, {2}, {1.0e30f, 0.0f}}}, {});
        e = recipe::evaluate_patches(r, inf, [](const recipe::PatchOut &) { return Error{}; });
        CHECK_MSG(!e.ok() && e.cls == ErrorClass::deterministic && e.message.find("non-finite") != std::string::npos,
                  e.message);
    } catch (const std::exception & e) {
        CHECK_MSG(false, e.what());
    }
    // Without a spec (a recipe on its own) only order and overlap are checked.
    try {
        recipe::parse(text);
    } catch (const std::exception & e) {
        CHECK_MSG(false, e.what());
    }
    const std::string b = "blob 64 fp16 6 f16(t(\"a\"))\n";
    const std::string h = hdr(192, 1) + decls;
    expect_patch_error(h + "patch 40 fp32 2 f32(t(\"b\"))\npatch 16 fp16 2 f16(t(\"b\"))\n" + b + "end\n", {},
                       "spec offset order");
    expect_patch_error(h + "patch 16 fp32 2 f32(t(\"b\"))\npatch 20 fp16 2 f16(t(\"b\"))\n" + b + "end\n", {},
                       "overlaps");
    expect_patch_error(h + "patch 16 fp16 2 t(\"b\")\n" + b + "end\n", {}, "must end in f16");
    expect_patch_error(h + "patch 16 fp16 3 f16(t(\"b\"))\n" + b + "end\n", {}, "declares 3 elements");
    expect_patch_error(h + "patch 16 bf16 2 f16(t(\"b\"))\n" + b + "end\n", {}, "fp16 or fp32");
    // Against the spec and its sites.
    expect_patch_error(h + "patch 16 fp16 2 f16(t(\"b\"))\n" + b + "end\n", ctx, "patch at spec offset 40 has no patch line");
    expect_patch_error(h + "patch 60 fp16 2 f16(t(\"b\"))\n" + b + "end\n", ctx, "has no template.json patches entry");
    expect_patch_error(h + "patch 62 fp16 2 f16(t(\"b\"))\n" + b + "end\n", ctx, "outside the 64-byte spec");
    expect_patch_error(h + "patch 16 fp32 2 f32(t(\"b\"))\n" + b + "end\n", ctx, "has len 4");
    std::string bad = spec;
    bad[17] = 'y';
    expect_patch_error(text, patch_ctx(bad), "not the patch's sentinel");
}

// A template with literals.bin and patches: Template::from_dir reads both and
// write_package() writes the patched spec.
void case_template_literals_patches() {
    TempDir td;
    TemplateSpec ts;
    ts.id = "toy-lit";
    ts.decls = "source \"a\" f32 [2,3]\nsource \"b\" f32 [2]\n";
    ts.items = {patch_(16, "fp16", 2, "f16(neg(t(\"b\")))"), blob("fp16", 4, "f16(lit(\"rope\"))"),
                blob("fp16", 6, "f16(t(\"a\"))"), patch_(40, "fp32", 2, "f32(t(\"b\"))")};
    ts.spec_bytes = patch_spec();
    const std::vector<uint16_t> rope = {0x3c00, 0xbc00, 0x3555, 0x0001};
    ts.literals_bin = std::string("pad!") + std::string(reinterpret_cast<const char *>(rope.data()), 8);
    ts.extra = {{"literals", json::array({{{"id", "rope"}, {"dtype", "fp16"}, {"shape", {2, 2}}, {"offset", 4}}})},
                {"patches", json::array({{{"spec_offset", 16}, {"len", 4}, {"sentinel_hex", "a55aa55a"}},
                                         {{"spec_offset", 40}, {"len", 8}, {"sentinel_hex", "5aa55aa55aa55aa5"}}})}};
    std::shared_ptr<const recipe::Template> t;
    try {
        t = make_template(td / "tpl", ts);
    } catch (const std::exception & e) {
        CHECK_MSG(false, e.what());
        return;
    }
    CHECK(t->recipe().patch_count() == 2 && t->file("literals.bin") != nullptr);
    MemSource s({TT{"a", T_F32, {2, 3}, {1, 2, 3, 4, 5, 6}}, TT{"b", T_F32, {2}, {0.5f, 2.0f}}}, {});
    Error e = cache::write_package(*t, s, td / "out.mlpackage");
    CHECK_MSG(e.ok(), e.message);
    const std::string written = read_bytes(td / "out.mlpackage/Data/com.apple.CoreML/model.mlmodel");
    std::string want = patch_spec();
    want.replace(16, 4, std::string("\x00\xb8\x00\xc0", 4));  // -0.5, -2
    const float w2[2] = {0.5f, 2.0f};
    want.replace(40, 8, std::string(reinterpret_cast<const char *>(w2), 8));
    CHECK(written == want);
    const std::string wb = read_bytes(td / "out.mlpackage/Data/com.apple.CoreML/weights/weight.bin");
    auto idx = milblob::read_index(reinterpret_cast<const uint8_t *>(wb.data()), wb.size(), nullptr);
    CHECK(idx && idx->size() == 2);
    if (idx && idx->size() == 2) {
        CHECK(std::memcmp(wb.data() + (*idx)[0].data_offset, rope.data(), 8) == 0);
    }
    // Sentinel bytes changed in the spec: the template no longer loads.
    std::string spec2 = patch_spec();
    spec2[41] = 0;
    write_bytes(td / "tpl/model.mlmodel", spec2);
    try {
        recipe::Template::from_dir(td / "tpl");
        CHECK_MSG(false, "a template whose sentinel changed loaded");
    } catch (const std::exception & ex) {
        CHECK_MSG(std::string(ex.what()).find("sentinel") != std::string::npos, ex.what());
    }
}

// ---- meta_f, meta_s, provided() and patch str ---------------------------------------------------

// A provided() implementation for the tests: out[i] = sum(a) * (i + 1) +
// meta_f("toy.k"), reading its dependencies through the restricted source.
Error toy_provided(recipe::TensorSource & src, const recipe::ProvidedCall & call, std::vector<float> & out) {
    std::vector<float> a;
    Error e = src.read_f32("a", a, nullptr);
    if (!e.ok()) return e;
    uint32_t type = 0;
    std::vector<uint8_t> k;
    if (!src.meta_canonical("toy.k", type, k) || type != recipe::GGUF_U32) {
        return Error::deterministic("toy.k is not visible");
    }
    uint32_t kv = 0;
    std::memcpy(&kv, k.data(), 4);
    double sum = 0.0;
    for (float v : a) sum += v;
    size_t n = 1;
    for (int64_t d : call.shape) n *= static_cast<size_t>(d);
    out.resize(n);
    for (size_t i = 0; i < n; ++i) out[i] = static_cast<float>(sum * static_cast<double>(i + 1) + kv);
    return {};
}

// Reads a tensor it does not list as a dependency.
Error sneaky_provided(recipe::TensorSource & src, const recipe::ProvidedCall &, std::vector<float> & out) {
    return src.read_f32("b", out, nullptr);
}

// Returns the wrong number of values.
Error short_provided(recipe::TensorSource &, const recipe::ProvidedCall &, std::vector<float> & out) {
    out.assign(1, 0.0f);
    return {};
}

recipe::ParseContext provided_ctx() {
    recipe::ParseContext ctx;
    ctx.provided = {recipe::ProvidedDecl{"toy.sum", {1, 3}}, recipe::ProvidedDecl{"toy.sneaky", {2}},
                    recipe::ProvidedDecl{"toy.short", {2}}, recipe::ProvidedDecl{"toy.unregistered", {2}}};
    return ctx;
}

void case_op_meta_provided() {
    recipe::register_provided("toy.sum", &toy_provided);
    recipe::register_provided("toy.sum", &toy_provided);  // the same function again: a no-op
    recipe::register_provided("toy.sneaky", &sneaky_provided);
    recipe::register_provided("toy.short", &short_provided);
    try {
        recipe::register_provided("toy.sum", &short_provided);
        CHECK_MSG(false, "a second function registered under one key");
    } catch (const std::logic_error & e) {
        CHECK_MSG(std::string(e.what()).find("already registered") != std::string::npos, e.what());
    }
    CHECK(recipe::find_provided_fn("toy.sum") == &toy_provided);
    CHECK(recipe::find_provided_fn("toy.unregistered") == nullptr);

    const std::string decls = "source \"a\" f32 [2]\nsource \"b\" f32 [2]\nmeta \"toy.k\" u32\n"
                              "meta \"toy.x\" f32\nmeta \"toy.name\" str\n";
    MemSource s({TT{"a", T_F32, {2}, {1.5f, 2.5f}}, TT{"b", T_F32, {2}, {1.0f, -1.0f}}},
                {TM{"toy.k", "u32", 7}, TM{"toy.x", "f32", 0.5f}, TM{"toy.name", "str", "abcd"}});
    const recipe::ParseContext ctx = provided_ctx();

    // meta_f: a weak scalar, in arithmetic and as an fp32 patch-free blob.
    {
        const std::string text = recipe_text("t", zeros64(), decls,
                                             {blob("fp16", 2, "f16(mul(t(\"a\"), meta_f(\"toy.x\")))"),
                                              blob("fp32", 1, "f32(add(meta_f(\"toy.k\"), 1))")});
        Error err;
        recipe::Recipe r = recipe::parse(text, ctx);
        CHECK(!r.items[0].ulp && !r.items[1].ulp);  // meta_f alone is exact
        auto out = run(text, s, &err);
        CHECK_MSG(err.ok(), err.message);
        if (out.size() == 2) {
            CHECK(f16s(out[0]) == std::vector<uint16_t>({recipe::f32_to_f16(0.75f), recipe::f32_to_f16(1.25f)}));
            CHECK(f32s(out[1]) == std::vector<float>({8.0f}));
        }
    }
    // provided(): the registered function over its dependencies; `ulp`.
    {
        const std::string text =
            recipe_text("t", zeros64(), decls,
                        {blob("fp16", 3, "f16(add(provided(\"toy.sum\", [t(\"a\"), meta_f(\"toy.k\")]), 0.5))")});
        recipe::Recipe r = recipe::parse(text, ctx);
        CHECK(r.items[0].ulp);
        CHECK(r.provided_keys() == std::vector<std::string>({"toy.sum"}));
        std::vector<std::vector<uint8_t>> got;
        std::vector<std::string> observed;
        Error e = recipe::evaluate(
            r, s,
            [&](const recipe::BlobOut & b) {
                CHECK(b.ulp);
                got.emplace_back(b.data, b.data + b.bytes);
                return Error{};
            },
            nullptr,
            [&](const std::string & n, const std::array<uint8_t, 32> &) {
                observed.push_back(n);
                return Error{};
            });
        CHECK_MSG(e.ok(), e.message);
        // sum(a) = 4: 4 * (i + 1) + 7 + 0.5.
        if (got.size() == 1) {
            CHECK(f16s(got[0]) == std::vector<uint16_t>({recipe::f32_to_f16(11.5f), recipe::f32_to_f16(15.5f),
                                                         recipe::f32_to_f16(19.5f)}));
        }
        // The observer sees the provided() function's read, as for t().
        CHECK(observed == std::vector<std::string>({"a"}));
    }
    // Static checks.
    const std::string h = hdr(128, 1) + decls;
    auto bad = [&](const std::string & expr, const std::string & needle, uint64_t count = 2) {
        try {
            recipe::parse(h + "blob 64 fp16 " + std::to_string(count) + " " + expr + "\nend\n", ctx);
            CHECK_MSG(false, "parsed '" + expr + "', expected '" + needle + "'");
        } catch (const recipe::RecipeError & e) {
            CHECK_MSG(std::string(e.what()).find(needle) != std::string::npos,
                      std::string("error '") + e.what() + "' lacks '" + needle + "'");
        }
    };
    bad("f16(mul(t(\"a\"), meta_f(\"toy.nope\")))", "has no meta line");
    bad("f16(mul(t(\"a\"), meta_f(\"toy.name\")))", "needs a numeric meta line");
    bad("f16(mul(t(\"a\"), meta_f(1)))", "takes a metadata key string");
    bad("f16(mul(t(\"a\"), meta_s(\"toy.name\")))", "only the value of a patch str line");
    bad("f16(provided(\"toy.nope\", [t(\"a\")]))", "is not declared in template.json provided");
    bad("f16(provided(\"toy.sneaky\", t(\"a\")))", "dependencies must be a list");
    bad("f16(provided(\"toy.sneaky\"))", "takes a key and a list");
    bad("f16(provided(\"toy.sneaky\", [t(\"zz\")]))", "has no source line");
    bad("f16(provided(\"toy.sneaky\", [meta_f(\"zz\")]))", "has no meta line");
    bad("f16(provided(\"toy.sneaky\", [add(t(\"a\"), 1)]))", "a provided() dependency is");
    bad("f16(provided(\"toy.sneaky\", [t(\"a\"), t(\"a\")]))", "twice");
    bad("f16(provided(\"toy.sum\", [t(\"a\")]))", "declares 2 elements", 2);
    // Without a declaration in the context, provided() does not parse.
    try {
        recipe::parse(h + "blob 64 fp16 2 f16(provided(\"toy.sneaky\", [t(\"a\")]))\nend\n");
        CHECK_MSG(false, "an undeclared provided() parsed");
    } catch (const recipe::RecipeError & e) {
        CHECK_MSG(std::string(e.what()).find("not declared") != std::string::npos, e.what());
    }
    // Evaluation errors are deterministic.
    auto eval_error = [&](const std::string & key, const std::string & needle) {
        const std::string text =
            recipe_text("t", zeros64(), decls, {blob("fp16", 2, "f16(provided(\"" + key + "\", [t(\"a\")]))")});
        recipe::Recipe r = recipe::parse(text, ctx);
        Error e = recipe::evaluate(r, s, [](const recipe::BlobOut &) { return Error{}; });
        CHECK_MSG(!e.ok() && e.cls == ErrorClass::deterministic && e.message.find(needle) != std::string::npos,
                  key + ": " + e.message);
    };
    eval_error("toy.sneaky", "does not list as a dependency");
    eval_error("toy.short", "returned 1 values");
    eval_error("toy.unregistered", "has no implementation");
    // A metadata value missing at generation time.
    {
        MemSource no_meta({TT{"a", T_F32, {2}, {1.5f, 2.5f}}, TT{"b", T_F32, {2}, {1.0f, -1.0f}}}, {});
        const std::string text = recipe_text("t", zeros64(), decls, {blob("fp16", 2, "f16(mul(t(\"a\"), meta_f(\"toy.x\")))")});
        recipe::Recipe r = recipe::parse(text, ctx);
        Error e = recipe::evaluate(r, no_meta, [](const recipe::BlobOut &) { return Error{}; });
        CHECK_MSG(!e.ok() && e.cls == ErrorClass::deterministic && e.message.find("toy.x") != std::string::npos,
                  e.message);
    }
}

// A fake spec of 64 bytes with an 8-character string sentinel at 8 and a
// 4-byte fp16 sentinel at 32.
std::string str_patch_spec() {
    std::string spec(64, 'x');
    spec.replace(8, 8, "SENTINEL");
    spec.replace(32, 4, "\xa5\x5a\xa5\x5a", 4);
    return spec;
}

recipe::ParseContext str_patch_ctx(const std::string & spec) {
    recipe::ParseContext ctx;
    ctx.spec = reinterpret_cast<const uint8_t *>(spec.data());
    ctx.spec_size = spec.size();
    ctx.patches = {recipe::PatchSite{8, 8, "53454e54494e454c"}, recipe::PatchSite{32, 4, "a55aa55a"}};
    return ctx;
}

void case_patch_str() {
    const std::string spec = str_patch_spec();
    const recipe::ParseContext ctx = str_patch_ctx(spec);
    const std::string decls = "source \"a\" f32 [2]\nmeta \"toy.sha\" str\nmeta \"toy.k\" u32\n";
    const std::string text = recipe_text(
        "t", zeros64(), decls,
        {patch_(8, "str", 8, "meta_s(\"toy.sha\")"), patch_(32, "fp16", 2, "f16(mul(t(\"a\"), meta_f(\"toy.k\")))"),
         blob("fp16", 2, "f16(t(\"a\"))")});
    MemSource s({TT{"a", T_F32, {2}, {0.5f, 1.0f}}}, {TM{"toy.sha", "str", "0123abcd"}, TM{"toy.k", "u32", 2}});
    try {
        const recipe::Recipe r = recipe::parse(text, ctx);
        CHECK(r.patch_count() == 2 && r.items[0].str && r.items[0].count == 8);
        std::vector<uint8_t> out;
        Error e = recipe::patched_spec(r, s, ctx.spec, ctx.spec_size, out);
        CHECK_MSG(e.ok(), e.message);
        std::string want = spec;
        want.replace(8, 8, "0123abcd");
        want.replace(32, 4, std::string("\x00\x3c\x00\x40", 4));  // 1.0, 2.0
        CHECK(std::string(out.begin(), out.end()) == want);
        // A value of another length is a deterministic failure (the GGUF stays on ggml).
        MemSource longer({TT{"a", T_F32, {2}, {0.5f, 1.0f}}}, {TM{"toy.sha", "str", "0123abcde"}, TM{"toy.k", "u32", 2}});
        e = recipe::patched_spec(r, longer, ctx.spec, ctx.spec_size, out);
        CHECK_MSG(!e.ok() && e.cls == ErrorClass::deterministic && e.message.find("is 9 bytes, the patch holds 8") !=
                                                                         std::string::npos,
                  e.message);
        MemSource missing({TT{"a", T_F32, {2}, {0.5f, 1.0f}}}, {TM{"toy.k", "u32", 2}});
        e = recipe::patched_spec(r, missing, ctx.spec, ctx.spec_size, out);
        CHECK_MSG(!e.ok() && e.cls == ErrorClass::deterministic && e.message.find("toy.sha") != std::string::npos,
                  e.message);
    } catch (const std::exception & e) {
        CHECK_MSG(false, e.what());
    }
    // Static checks of str lines: bounds, overlaps, length and value.
    const std::string b = "blob 64 fp16 2 f16(t(\"a\"))\n";
    const std::string h = hdr(128, 1) + decls;
    expect_patch_error(h + "patch 8 str 8 \"abcdefgh\"\n" + b + "end\n", {}, "a patch str line's value is meta_s");
    expect_patch_error(h + "patch 8 str 8 meta_s(\"toy.k\")\n" + b + "end\n", {}, "needs a str meta line");
    expect_patch_error(h + "patch 8 str 8 meta_s(\"toy.nope\")\n" + b + "end\n", {}, "has no meta line");
    expect_patch_error(h + "patch 8 str 0 meta_s(\"toy.sha\")\n" + b + "end\n", {}, "patch str length");
    expect_patch_error(h + "patch 8 str 8 meta_s(\"toy.sha\")\npatch 12 fp16 2 f16(t(\"a\"))\n" + b + "end\n",
                       {}, "overlaps");
    expect_patch_error(h + "patch 8 str 8 meta_s(\"toy.sha\")\npatch 16 fp16 2 f16(t(\"a\"))\n" + b + "end\n", ctx,
                       "has no template.json patches entry");
    expect_patch_error(h + "patch 8 str 9 meta_s(\"toy.sha\")\npatch 32 fp16 2 f16(t(\"a\"))\n" + b + "end\n", ctx,
                       "writes 9 bytes, its template.json entry has len 8");
    expect_patch_error(h + "patch 60 str 8 meta_s(\"toy.sha\")\n" + b + "end\n", ctx, "outside the 64-byte spec");
    std::string other = spec;
    other[9] = 'Z';
    expect_patch_error(text, str_patch_ctx(other), "not the patch's sentinel");
}

// template.json `provided` reaches the parser, and matching needs every key
// the recipe uses to have an implementation.
void case_template_provided() {
    recipe::register_provided("toy.sum", &toy_provided);
    TempDir td;
    TemplateSpec ts;
    ts.id = "toy-provided";
    ts.decls = "source \"a\" f32 [2]\nmeta \"toy.k\" u32\n";
    ts.items = {blob("fp16", 3, "f16(provided(\"toy.sum\", [t(\"a\"), meta_f(\"toy.k\")]))")};
    ts.extra = {{"provided", json::array({{{"key", "toy.sum"}, {"shape", {3}}}})}};
    std::shared_ptr<const recipe::Template> t;
    try {
        t = make_template(td / "tpl", ts);
    } catch (const std::exception & e) {
        CHECK_MSG(false, e.what());
        return;
    }
    MemSource s({TT{"a", T_F32, {2}, {1.0f, 2.0f}}}, {TM{"toy.k", "u32", 1}});
    const recipe::MatchResult m = recipe::match(*t, s);
    CHECK_MSG(m.ok, m.reason);
    Error e = cache::write_package(*t, s, td / "out.mlpackage");
    CHECK_MSG(e.ok(), e.message);
    // A key with no implementation in this library: no_template, before any
    // generation starts.
    TemplateSpec un = ts;
    un.id = "toy-unregistered";
    un.items = {blob("fp16", 3, "f16(provided(\"toy.unregistered\", [t(\"a\")]))")};
    un.extra = {{"provided", json::array({{{"key", "toy.unregistered"}, {"shape", {3}}}})}};
    try {
        auto tu = make_template(td / "tpl-un", un);
        const recipe::MatchResult mu = recipe::match(*tu, s);
        CHECK_MSG(!mu.ok && mu.reason.find("has no implementation") != std::string::npos, mu.reason);
    } catch (const std::exception & ex) {
        CHECK_MSG(false, ex.what());
    }
}

// ---- templates and matching ------------------------------------------------------------------

TemplateSpec toy_spec() {
    TemplateSpec s;
    s.id = "toy-dac";
    s.decls = "source \"a\" f32,f16 [2,3]\nmeta \"toy.n\" u32\n";
    s.items = {blob("fp16", 6, "f16(t(\"a\"))")};
    s.match = {{"architecture", "toy"}, {"metadata", {{"toy.n", 7}, {"toy.rates", {8, 4}}}}};
    return s;
}

void case_template() {
    TempDir td;
    auto t = make_template(td / "tpl", toy_spec());
    CHECK(t->id() == "toy-dac");
    CHECK(t->info().export_kind == "toy-v1");
    CHECK(t->info().functions == std::vector<std::string>({"main"}));
    CHECK(t->files().size() == 4);
    // template_sha256 by hand.
    detail::Sha256 h;
    static const char tag[] = "qvac-coreml-template";
    h.update(tag, sizeof(tag));
    for (const char * n : {"Manifest.json", "model.mlmodel", "recipe.txt", "template.json"}) {
        const std::string b = read_bytes(td / ("tpl/" + std::string(n)));
        h.str(n);
        const auto fsha = detail::sha256(b.data(), b.size());
        h.update(fsha.data(), 32);
    }
    CHECK(t->sha256() == h.finish());
    // Any file change changes the identity; reference-gguf.json does not count.
    write_bytes(td / "tpl/reference-gguf.json", "{}");
    CHECK(recipe::Template::from_dir(td / "tpl")->sha256() == t->sha256());
    write_bytes(td / "tpl/literals.bin", "x");
    CHECK(recipe::Template::from_dir(td / "tpl")->sha256() != t->sha256());
    fs::remove(td / "tpl/literals.bin");

    // Inconsistent templates are rejected.
    auto rejects = [&](const std::function<void()> & mutate, const std::string & needle) {
        TempDir d2;
        make_template(d2 / "x", toy_spec());
        const std::string dir = d2 / "x";
        try {
            mutate_dir = dir;
            mutate();
            recipe::Template::from_dir(dir);
            CHECK_MSG(false, "accepted, expected '" + needle + "'");
        } catch (const std::exception & e) {
            CHECK_MSG(std::string(e.what()).find(needle) != std::string::npos, e.what());
        }
    };
    rejects([] { write_bytes(mutate_dir + "/model.mlmodel", "other spec"); }, "spec_sha256");
    rejects(
        [] {
            json j = json::parse(read_bytes(mutate_dir + "/template.json"));
            j["id"] = "other";
            write_bytes(mutate_dir + "/template.json", j.dump());
        },
        "differs from recipe");
    rejects(
        [] {
            json j = json::parse(read_bytes(mutate_dir + "/template.json"));
            j["patches"] = json::array({{{"spec_offset", 1}}});
            write_bytes(mutate_dir + "/template.json", j.dump());
        },
        "needs spec_offset, len and sentinel_hex");
    rejects(
        [] {
            json j = json::parse(read_bytes(mutate_dir + "/template.json"));
            j["patches"] = json::array({{{"spec_offset", 1}, {"len", 2}, {"sentinel_hex", "616b"}}});
            write_bytes(mutate_dir + "/template.json", j.dump());
        },
        "has no patch line");
    rejects(
        [] {
            json j = json::parse(read_bytes(mutate_dir + "/template.json"));
            j["literals"] = json::array({{{"id", "x"}, {"dtype", "fp16"}, {"shape", {2}}, {"offset", 0}}});
            write_bytes(mutate_dir + "/template.json", j.dump());
        },
        "needs literals.bin");
    rejects(
        [] {
            json j = json::parse(read_bytes(mutate_dir + "/template.json"));
            j["literals"] = json::array({{{"id", "x"}, {"dtype", "fp16"}, {"shape", {2}}, {"offset", 0}}});
            write_bytes(mutate_dir + "/template.json", j.dump());
            write_bytes(mutate_dir + "/literals.bin", "abc");
        },
        "lies outside literals.bin");
    rejects(
        [] {
            json j = json::parse(read_bytes(mutate_dir + "/template.json"));
            j["provided"] = json::array({"k"});
            write_bytes(mutate_dir + "/template.json", j.dump());
        },
        "a provided entry needs key and shape");
    rejects(
        [] {
            json j = json::parse(read_bytes(mutate_dir + "/template.json"));
            j["provided"] = json::array({{{"key", "k"}, {"shape", {0}}}});
            write_bytes(mutate_dir + "/template.json", j.dump());
        },
        "dims must be positive integers");
    rejects([] { fs::remove(mutate_dir + "/Manifest.json"); }, "missing Manifest.json");
}

void case_match() {
    TempDir td;
    auto t = make_template(td / "tpl", toy_spec());
    const std::vector<float> six(6, 1.0f);
    auto with = [&](std::vector<TT> tt, std::vector<TM> mm) {
        MemSource s(std::move(tt), std::move(mm));
        return recipe::match(*t, s);
    };
    const std::vector<TM> meta = {{"general.architecture", "str", "toy"},
                                  {"toy.n", "u32", 7},
                                  {"toy.rates", "arr_u32", json::array({8, 4})}};
    CHECK(with({TT{"a", T_F32, {2, 3}, six}}, meta).ok);
    CHECK(with({TT{"a", T_F16, {2, 3}, six}}, meta).ok);
    auto m = with({TT{"a", 8 /* q8_0 */, {2, 3}, six}}, meta);
    CHECK(!m.ok && m.reason.find("not an allowed type") != std::string::npos);
    m = with({TT{"a", T_F32, {3, 2}, six}}, meta);
    CHECK(!m.ok && m.reason.find("ne") != std::string::npos);
    m = with({TT{"b", T_F32, {2, 3}, six}}, meta);
    CHECK(!m.ok && m.reason.find("absent") != std::string::npos);
    m = with({TT{"a", T_F32, {2, 3}, six}},
             {{"general.architecture", "str", "other"}, {"toy.n", "u32", 7}, {"toy.rates", "arr_u32", json::array({8, 4})}});
    CHECK(!m.ok && m.reason.find("architecture") != std::string::npos);
    m = with({TT{"a", T_F32, {2, 3}, six}},
             {{"general.architecture", "str", "toy"}, {"toy.n", "u32", 8}, {"toy.rates", "arr_u32", json::array({8, 4})}});
    CHECK(!m.ok && m.reason.find("toy.n") != std::string::npos);
    m = with({TT{"a", T_F32, {2, 3}, six}},
             {{"general.architecture", "str", "toy"}, {"toy.n", "f32", 7.0}, {"toy.rates", "arr_u32", json::array({8, 4})}});
    CHECK(!m.ok && m.reason.find("not u32") != std::string::npos);  // value equal, declared type differs

    // match.absent_tensors: optional tensors the traced graph folded to a
    // constant (a bias it never had). A GGUF holding one does not match.
    TemplateSpec folded = toy_spec();
    folded.id = "toy-folded";
    folded.match["absent_tensors"] = {"a.bias", "c.bias"};
    auto f = make_template(td / "folded", folded);
    CHECK(f->info().match_absent_tensors == std::vector<std::string>({"a.bias", "c.bias"}));
    auto with_folded = [&](std::vector<TT> tt) {
        MemSource s(std::move(tt), meta);
        return recipe::match(*f, s);
    };
    CHECK(with_folded({TT{"a", T_F32, {2, 3}, six}}).ok);
    m = with_folded({TT{"a", T_F32, {2, 3}, six}, TT{"a.bias", T_F32, {3}, {0.0f, 0.0f, 0.0f}}});
    CHECK_MSG(!m.ok && m.reason.find("tensor a.bias is present") != std::string::npos, m.reason);
    m = with_folded({TT{"a", T_F32, {2, 3}, six}, TT{"c.bias", T_F32, {1}, {0.5f}}});
    CHECK_MSG(!m.ok && m.reason.find("c.bias") != std::string::npos, m.reason);
    // A name the recipe reads cannot also be required absent, and every entry is a name.
    for (const json & bad : {json::array({"a"}), json::array({1}), json("a.bias")}) {
        TemplateSpec s = toy_spec();
        s.id = "toy-bad-absent";
        s.match["absent_tensors"] = bad;
        const std::string dir = td / "bad-absent";
        fs::remove_all(dir);
        bool threw = false;
        try {
            make_template(dir, s);
        } catch (const std::exception & e) {
            threw = std::string(e.what()).find("absent_tensors") != std::string::npos;
        }
        CHECK_MSG(threw, "match.absent_tensors " + bad.dump() + " is refused");
    }

    // A metadata value {"one_of": [...]}: the equivalent spellings a
    // converter writes, any of which matches.
    TemplateSpec spelled = toy_spec();
    spelled.id = "toy-one-of";
    spelled.match["metadata"]["toy.ctx"] = json{{"one_of", json::array({"None", "default"})}};
    auto o = make_template(td / "one-of", spelled);
    auto with_ctx = [&](const std::vector<TM> & extra) {
        std::vector<TM> mm = meta;
        mm.insert(mm.end(), extra.begin(), extra.end());
        MemSource src({TT{"a", T_F32, {2, 3}, six}}, mm);
        return recipe::match(*o, src);
    };
    CHECK(with_ctx({{"toy.ctx", "str", "None"}}).ok);
    CHECK(with_ctx({{"toy.ctx", "str", "default"}}).ok);
    m = with_ctx({{"toy.ctx", "str", "causal"}});
    CHECK_MSG(!m.ok && m.reason == "metadata toy.ctx is \"causal\", the template needs one of [\"None\",\"default\"]",
              m.reason);
    m = with_ctx({});
    CHECK_MSG(!m.ok && m.reason == "metadata toy.ctx is absent", m.reason);
    // Anything else that is an object is refused when the template loads.
    for (const json & bad :
         {json{{"one_of", json::array()}}, json{{"one_of", "None"}},
          json{{"one_of", json::array({"None"})}, {"also", 1}}, json{{"one_of", json::array({json{{"a", 1}}})}},
          json{{"any_of", json::array({"None"})}}}) {
        TemplateSpec sp = toy_spec();
        sp.id = "toy-bad-one-of";
        sp.match["metadata"]["toy.ctx"] = bad;
        const std::string dir = td / "bad-one-of";
        fs::remove_all(dir);
        bool threw = false;
        try {
            make_template(dir, sp);
        } catch (const std::exception & x) {
            threw = std::string(x.what()).find("match.metadata toy.ctx must be a value or") != std::string::npos;
        }
        CHECK_MSG(threw, "match.metadata " + bad.dump() + " is refused");
    }
}

// parse() warns about a palettized weight whose groups hold 4097 to 9999
// values: fp16_kmeans clusters each in seconds. Smaller groups, and groups
// from 10000 values (kmeans1d), get no warning.
void case_slow_group_warning() {
    auto warnings = [](int64_t rows, int64_t cols, int64_t group) {
        const std::string dims = "[" + std::to_string(rows) + "," + std::to_string(cols) + "]";
        const std::string elems = std::to_string(rows * cols);
        const std::string g = std::to_string(group), groups = std::to_string(rows / (group ? group : rows) * 4);
        return recipe::parse(recipe_text("t", zeros64(), "source \"w\" f32 " + dims + "\n",
                                         {let_("w = t(\"w\")"),
                                          blob("uint2", std::stoull(elems), "lut_indices(w, 2, " + g + ", 0)"),
                                          blob("fp16", std::stoull(groups), "f16(lut_values(w, 2, " + g + ", 0))")}))
            .warnings;
    };
    CHECK(warnings(8, 512, 8).empty());                           // 4096 values a group
    CHECK(warnings(8, 1250, 8).empty());                          // 10000: kmeans1d
    CHECK(warnings(16, 1024, 0).empty());                         // 16384 in the one group
    const std::vector<std::string> slow = warnings(16, 1024, 8);  // 2 groups of 8192 values
    CHECK_MSG(slow.size() == 1 && slow[0].rfind("recipe:", 0) == 0 &&
                  slow[0].find("2 groups of 8192 values") != std::string::npos,
              slow.empty() ? "no warning" : slow[0]);
    CHECK(warnings(4097, 1, 4097).size() == 1);  // 4097 values: the first slow size
    CHECK(warnings(9999, 1, 9999).size() == 1);  // 9999: the last
}

// ---- template names --------------------------------------------------------------------------

// A GGUF that stores its tensors as t0, t1, ... and lists the model's names in
// metadata, the way the Supertonic converter does.
std::vector<TM> names_meta(const std::vector<std::string> & from, const std::vector<std::string> & to,
                           const std::vector<std::string> & alias_from = {},
                           const std::vector<std::string> & alias_to = {}) {
    std::vector<TM> m = {{"m.from", "arr_str", json(from)}, {"m.to", "arr_str", json(to)}};
    if (!alias_from.empty()) m.push_back({"m.alias", "arr_str", json(alias_from)});
    if (!alias_to.empty()) m.push_back({"m.alias_to", "arr_str", json(alias_to)});
    return m;
}

TemplateSpec names_spec() {
    TemplateSpec s;
    s.id = "toy-names";
    s.decls = "source \"x\" f32 [3]\nsource \"canon.y\" f32 [3]\nsource \"canon.z\" f32 [2]\n";
    s.items = {blob("fp32", 3, "f32(t(\"x\"))"), blob("fp32", 3, "f32(t(\"canon.y\"))"),
               blob("fp32", 2, "f32(t(\"canon.z\"))")};
    s.extra = {{"names",
                {{"map", {"m.from", "m.to"}},
                 {"aliases", {"m.alias", "m.alias_to"}},
                 {"fallbacks", json::array({json::array({"canon.z", "legacy.z"}), json::array({"x", "legacy.y"})})}}}};
    return s;
}

void case_template_names() {
    TempDir td;
    auto t = make_template(td / "tpl", names_spec());
    const recipe::NameSpec & ns = t->info().names;
    CHECK(ns.map_from == "m.from" && ns.map_to == "m.to" && ns.aliases_from == "m.alias" &&
          ns.aliases_to == "m.alias_to" && ns.fallbacks.size() == 2);
    const std::vector<TT> tensors = {TT{"t0", T_F32, {3}, {1, 2, 3}}, TT{"t1", T_F32, {3}, {4, 5, 6}},
                                     TT{"t2", T_F32, {2}, {7, 8}}};
    auto blobs_of = [&](recipe::TensorSource & src) {
        std::vector<std::vector<float>> out;
        Error e = recipe::evaluate(t->recipe(), src, [&](const recipe::BlobOut & b) {
            out.push_back(f32s(std::vector<uint8_t>(b.data, b.data + b.bytes)));
            return Error{};
        });
        CHECK_MSG(e.ok(), e.message);
        return out;
    };

    // map + aliases (the current converter): x = t0, canon.y via its alias of
    // legacy.y = t1, canon.z via its alias of legacy.z = t2. The fallback
    // x -> legacy.y never replaces a name the map resolves.
    MemSource cur(tensors, names_meta({"x", "legacy.y", "legacy.z"}, {"t0", "t1", "t2"}, {"canon.y", "canon.z"},
                                      {"legacy.y", "legacy.z"}));
    recipe::RenamedSource named(cur, ns);
    CHECK(named.error().empty());
    CHECK(named.stored_name("x") == "t0" && named.stored_name("canon.y") == "t1" &&
          named.stored_name("canon.z") == "t2" && named.stored_name("t0").empty());
    CHECK(named.tensor("canon.y") && named.tensor("canon.y")->name == "canon.y");
    CHECK(named.tensor("t0") == nullptr);  // the GGUF's own names are not recipe names
    CHECK(recipe::match(*t, named).ok);
    CHECK(!recipe::match(*t, cur).ok);  // unrenamed, the recipe's names are absent
    const auto v = blobs_of(named);
    CHECK(v == std::vector<std::vector<float>>({{1, 2, 3}, {4, 5, 6}, {7, 8}}));
    digest::SourceDigest d1;
    CHECK(digest::source_digest(t->recipe(), named, d1).ok());

    // An older converter (no alias arrays): the fallbacks resolve canon.z; the
    // same weights stored in another order give the same source digest.
    MemSource old({TT{"t0", T_F32, {2}, {7, 8}}, TT{"t1", T_F32, {3}, {4, 5, 6}}, TT{"t2", T_F32, {3}, {1, 2, 3}}},
                  names_meta({"legacy.z", "canon.y", "x"}, {"t0", "t1", "t2"}));
    recipe::RenamedSource named_old(old, ns);
    CHECK(named_old.error().empty());
    CHECK(named_old.stored_name("canon.z") == "t0" && named_old.stored_name("x") == "t2");
    CHECK(recipe::match(*t, named_old).ok);
    CHECK(blobs_of(named_old) == v);
    digest::SourceDigest d2;
    CHECK(digest::source_digest(t->recipe(), named_old, d2).ok());
    CHECK(d1.digest == d2.digest);

    // An alias never replaces a name the map already resolves.
    MemSource clash(tensors, names_meta({"x", "canon.y", "legacy.z"}, {"t0", "t1", "t2"}, {"canon.y", "canon.z"},
                                        {"x", "legacy.z"}));
    recipe::RenamedSource named_clash(clash, ns);
    CHECK(named_clash.stored_name("canon.y") == "t1" && named_clash.stored_name("canon.z") == "t2");

    // A name the table does not resolve is absent; reads of it fail deterministically.
    MemSource missing(tensors, names_meta({"x", "canon.y"}, {"t0", "t1"}));
    recipe::RenamedSource named_missing(missing, ns);
    const recipe::MatchResult m = recipe::match(*t, named_missing);
    CHECK(!m.ok && m.reason.find("canon.z is absent") != std::string::npos);
    std::vector<float> f;
    Error re = named_missing.read_f32("canon.z", f, nullptr);
    CHECK(!re.ok() && re.cls == ErrorClass::deterministic);

    // Absent or malformed name arrays resolve nothing and say why.
    MemSource none(tensors, {});
    recipe::RenamedSource named_none(none, ns);
    CHECK(named_none.error().find("m.from is absent") != std::string::npos && named_none.tensor("x") == nullptr);
    MemSource uneven(tensors, names_meta({"x", "canon.y"}, {"t0"}));
    CHECK(recipe::RenamedSource(uneven, ns).error().find("differ in length") != std::string::npos);
    MemSource uneven_alias(tensors, names_meta({"x"}, {"t0"}, {"canon.y", "canon.z"}, {"x"}));
    CHECK(recipe::RenamedSource(uneven_alias, ns).error().find("differ in length") != std::string::npos);
    MemSource not_strings(tensors, {{"m.from", "arr_u32", json::array({1, 2})}, {"m.to", "arr_str", json({"t0", "t1"})}});
    CHECK(recipe::RenamedSource(not_strings, ns).error().find("not an array of strings") != std::string::npos);

    // template_source wraps only a template that declares names, and keeps the
    // opened file's identity checks.
    auto wrapped = template_source(*t, std::make_unique<MemSource>(tensors, names_meta({"x"}, {"t0"})));
    CHECK(wrapped && wrapped->tensor("x") && wrapped->tensor("t0") == nullptr);
    SourceStat st;
    CHECK(wrapped->stat_now(st));
    auto plain = make_template(td / "plain", toy_spec());
    auto raw = std::make_unique<MemSource>(tensors, std::vector<TM>{});
    const MemSource * raw_ptr = raw.get();
    CHECK(template_source(*plain, std::move(raw)).get() == raw_ptr);
    CHECK(template_source(*t, nullptr) == nullptr);

    // template.json `names` is checked when the template loads.
    auto rejects = [&](const json & names, const std::string & needle) {
        TemplateSpec bad = names_spec();
        bad.extra["names"] = names;
        TempDir d2;
        try {
            make_template(d2 / "x", bad);
            CHECK_MSG(false, "accepted, expected '" + needle + "'");
        } catch (const std::exception & e) {
            CHECK_MSG(std::string(e.what()).find(needle) != std::string::npos, e.what());
        }
    };
    rejects(json::array(), "an object with a map");
    rejects({{"aliases", {"a", "b"}}}, "an object with a map");
    rejects({{"map", json::array({"a"})}}, "names.map must be [from, to]");
    rejects({{"map", {"a", ""}}}, "names.map must be [from, to]");
    rejects({{"map", {"a", "b"}}, {"aliases", "a"}}, "names.aliases must be [from, to]");
    rejects({{"map", {"a", "b"}}, {"fallbacks", json::array({json::array({"a"})})}}, "[name, other]");
    rejects({{"map", {"a", "b"}}, {"other", 1}}, "names.other is not a known field");
}

#if defined(QVAC_COREML_HAVE_GGML)
// ---- GgufSource (ggml-base only) --------------------------------------------------------------

void case_gguf_source() {
    TempDir td;
    const std::string path = td / "src.gguf";
    // A q8_0 tensor larger than the 8 MiB read chunk, so blocks straddle chunks.
    const int64_t ne0 = 4096, ne1 = 2100;  // 8.6M floats -> ~9.1 MB of q8_0
    std::vector<float> big(static_cast<size_t>(ne0 * ne1));
    for (size_t i = 0; i < big.size(); ++i) big[i] = static_cast<float>(std::sin(0.001 * static_cast<double>(i)));
    std::vector<uint8_t> q(ggml_row_size(GGML_TYPE_Q8_0, ne0) * static_cast<size_t>(ne1));
    ggml_quantize_chunk(GGML_TYPE_Q8_0, big.data(), q.data(), 0, ne1, ne0, nullptr);
    std::vector<float> small = {1.5f, -2.25f, 3.0f};
    std::vector<ggml_fp16_t> half(4);
    for (int i = 0; i < 4; ++i) half[i] = ggml_fp32_to_fp16(0.5f * static_cast<float>(i));
    {
        gguf_context * g = gguf_init_empty();
        gguf_set_val_str(g, "general.architecture", "toy");
        gguf_set_val_u32(g, "toy.n", 7);
        const uint32_t rates[2] = {8, 4};
        gguf_set_arr_data(g, "toy.rates", GGUF_TYPE_UINT32, rates, 2);
        ggml_init_params p{ggml_tensor_overhead() * 8 + q.size() + 64 * 1024, nullptr, false};
        ggml_context * ctx = ggml_init(p);
        ggml_tensor * tq = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, ne0, ne1);
        ggml_set_name(tq, "big");
        std::memcpy(tq->data, q.data(), q.size());
        ggml_tensor * ts = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 3);
        ggml_set_name(ts, "small");
        std::memcpy(ts->data, small.data(), 12);
        ggml_tensor * th = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, 2, 2);
        ggml_set_name(th, "half");
        std::memcpy(th->data, half.data(), 8);
        gguf_add_tensor(g, tq);
        gguf_add_tensor(g, ts);
        gguf_add_tensor(g, th);
        CHECK(gguf_write_to_file(g, path.c_str(), false));
        gguf_free(g);
        ggml_free(ctx);
    }
    Error err;
    auto src = GgufSource::open(path, err);
    CHECK_MSG(src != nullptr, err.message);
    if (!src) return;
    const recipe::TensorInfo * ti = src->tensor("big");
    CHECK(ti && ti->type == GGML_TYPE_Q8_0 && ti->ne[0] == ne0 && ti->ne[1] == ne1 && ti->nbytes == q.size());
    CHECK(src->tensor("half")->ne[0] == 2 && src->tensor("half")->n_dims == 2);
    // The file is read through the open descriptor: unlinking the path changes nothing.
    fs::remove(path);
    std::vector<float> got;
    std::vector<uint8_t> tapped;
    Error e = src->read_f32("big", got, [&](const uint8_t * p, size_t n) { tapped.insert(tapped.end(), p, p + n); });
    CHECK_MSG(e.ok(), e.message);
    CHECK(tapped == q);
    std::vector<float> ref(big.size());
    ggml_get_type_traits(GGML_TYPE_Q8_0)->to_float(q.data(), ref.data(), static_cast<int64_t>(ref.size()));
    CHECK(got == ref);
    CHECK(src->read_f32("small", got, nullptr).ok() && got == small);
    CHECK(src->read_f32("half", got, nullptr).ok() && got == std::vector<float>({0.0f, 0.5f, 1.0f, 1.5f}));
    // Metadata, canonical (as the source digest hashes it) and as JSON.
    uint32_t type = 0, elem = 0;
    std::vector<uint8_t> bytes;
    CHECK(src->meta_canonical("toy.n", type, bytes, &elem) && type == recipe::GGUF_U32 &&
          bytes == std::vector<uint8_t>({7, 0, 0, 0}));
    CHECK(src->meta_canonical("general.architecture", type, bytes) && type == recipe::GGUF_STRING &&
          bytes == std::vector<uint8_t>({3, 0, 0, 0, 't', 'o', 'y'}));
    CHECK(src->meta_canonical("toy.rates", type, bytes, &elem) && type == recipe::GGUF_ARRAY &&
          elem == recipe::GGUF_U32 &&
          bytes == std::vector<uint8_t>({2, 0, 0, 0, 0, 0, 0, 0, 8, 0, 0, 0, 4, 0, 0, 0}));
    CHECK(!src->meta_canonical("missing", type, bytes));
    CHECK(src->meta_json("toy.rates") == "[8,4]");
    CHECK(src->meta_json("general.architecture") == "\"toy\"");
    SourceStat st;
    CHECK(src->stat_now(st) && st.size > q.size());
    // A file that is not a GGUF: deterministic.
    write_bytes(td / "bad.gguf", "not a gguf");
    CHECK(GgufSource::open(td / "bad.gguf", err) == nullptr && err.cls == ErrorClass::deterministic);
    CHECK(GgufSource::open(td / "absent.gguf", err) == nullptr && err.cls == ErrorClass::transient);
}

// Generation from GGUF tensors already encoded in the IQ types that need an
// importance matrix to quantise (iq2_xxs, iq2_xs, iq1_s, iq1_m; `twin` cannot
// write them): GgufSource reads each through ggml's to_float, a recipe that
// lists the type matches, and t() evaluates to those values rounded to f16.
void case_gguf_iq_blocks() {
    TempDir td;
    const int64_t ne0 = 256, ne1 = 4;  // one 256-wide block per row
    std::vector<float> x(static_cast<size_t>(ne0 * ne1));
    for (size_t i = 0; i < x.size(); ++i) x[i] = static_cast<float>(std::sin(0.37 * static_cast<double>(i)));
    const std::vector<float> importance(static_cast<size_t>(ne0), 1.0f);
    for (const ggml_type type : {GGML_TYPE_IQ2_XXS, GGML_TYPE_IQ2_XS, GGML_TYPE_IQ1_S, GGML_TYPE_IQ1_M}) {
        const std::string name = ggml_type_name(type);
        std::vector<uint8_t> q(ggml_row_size(type, ne0) * static_cast<size_t>(ne1));
        ggml_quantize_chunk(type, x.data(), q.data(), 0, ne1, ne0, importance.data());
        const std::string path = td / ("iq-" + name + ".gguf");
        {
            gguf_context * g = gguf_init_empty();
            gguf_set_val_str(g, "general.architecture", "toy");
            ggml_init_params p{ggml_tensor_overhead() * 4 + q.size() + 4096, nullptr, false};
            ggml_context * ctx = ggml_init(p);
            ggml_tensor * t = ggml_new_tensor_2d(ctx, type, ne0, ne1);
            ggml_set_name(t, "w");
            std::memcpy(t->data, q.data(), q.size());
            gguf_add_tensor(g, t);
            CHECK(gguf_write_to_file(g, path.c_str(), false));
            gguf_free(g);
            ggml_free(ctx);
        }
        Error err;
        std::unique_ptr<GgufSource> src = GgufSource::open(path, err);
        CHECK_MSG(src != nullptr, name + ": " + err.message);
        if (!src) continue;
        CHECK_MSG(src->tensor("w") && src->tensor("w")->type == static_cast<uint32_t>(type), name);
        std::vector<float> ref(x.size()), got;
        ggml_get_type_traits(type)->to_float(q.data(), ref.data(), static_cast<int64_t>(ref.size()));
        CHECK_MSG(src->read_f32("w", got, nullptr).ok() && got == ref, name + ": GgufSource reads ggml's values");
        bool finite = true;
        for (float v : ref) finite = finite && std::isfinite(v);
        CHECK_MSG(finite, name + ": the encoded blocks decode to finite values");

        TemplateSpec s;
        s.id = "toy-iq";
        s.decls = "source \"w\" f32,iq2_xxs,iq2_xs,iq1_s,iq1_m [4,256]\n";
        s.items = {blob("fp16", static_cast<uint64_t>(x.size()), "f16(t(\"w\"))")};
        s.match = {{"architecture", "toy"}};
        const std::string dir = td / ("tpl-" + name);
        auto t = make_template(dir, s);
        const recipe::MatchResult m = recipe::match(*t, *src);
        CHECK_MSG(m.ok, name + ": " + m.reason);
        std::vector<std::vector<uint8_t>> out;
        const Error e = recipe::evaluate(t->recipe(), *src, [&](const recipe::BlobOut & b) {
            out.emplace_back(b.data, b.data + b.bytes);
            return Error{};
        });
        CHECK_MSG(e.ok(), name + ": " + e.message);
        if (out.size() != 1) continue;
        const std::vector<uint16_t> h = f16s(out[0]);
        bool equal = h.size() == ref.size();
        for (size_t i = 0; equal && i < ref.size(); ++i) equal = h[i] == recipe::f32_to_f16(ref[i]);
        CHECK_MSG(equal, name + ": the generated blob is f16 of ggml's values");
    }
}

// `twin --types`: every encoding it accepts is written, and ggml reads it
// back. An encoding it cannot write (ggml has no quantiser for f64 or q8_k,
// and cannot read q8_1 back) is a usage error, exit 2, raised before the
// output file exists, never an abort.
void case_twin_types() {
    CHECK_MSG(!g_tool.empty(), "--tool is required when ggml is available");
    if (g_tool.empty()) return;
    TempDir td;
    const json stats = {{"min", -1.0}, {"max", 1.0}, {"mean", 0.0}, {"std", 0.5}};
    // "w" is quantised in the original, and its rows are a multiple of every
    // block size; "b" is f32 and stays f32.
    const json manifest = {
        {"schema", 1},
        {"metadata", json::array({{{"key", "general.architecture"}, {"gguf_type", GGUF_TYPE_STRING}, {"value", "toy"}}})},
        {"tensors", json::array({{{"name", "w"}, {"type", "q8_0"}, {"ne", {256, 2, 1, 1}}, {"n_dims", 2}, {"stats", stats}},
                                 {{"name", "b"}, {"type", "f32"}, {"ne", {2, 1, 1, 1}}, {"n_dims", 1}, {"stats", stats}}})},
    };
    write_bytes(td / "manifest.json", manifest.dump());
    auto twin = [&](const std::string & types, const std::string & out, std::string & log) {
        const std::string log_path = td / "twin.log";
        const std::string cmd = "'" + g_tool + "' twin --manifest '" + (td / "manifest.json") + "' --seed 7 --types '" +
                                types + "' -o '" + out + "' > '" + log_path + "' 2>&1";
        const int st = std::system(cmd.c_str());
        log = read_bytes(log_path);
        return WIFEXITED(st) ? WEXITSTATUS(st) : 128 + (WIFSIGNALED(st) ? WTERMSIG(st) : 0);
    };
    const std::string supported = "f32, f16, q4_0, q4_1, q5_0, q5_1, q8_0, q2_k, q3_k, q4_k, q5_k, q6_k, iq3_xxs, iq4_nl, iq3_s, iq2_s, iq4_xs, bf16, tq1_0, tq2_0";
    std::string log;
    for (size_t b = 0, e; b < supported.size(); b = e + 2) {
        e = std::min(supported.find(", ", b), supported.size());
        const std::string t = supported.substr(b, e - b);
        const std::string out = td / ("twin-" + t + ".gguf");
        CHECK_MSG(twin(t, out, log) == 0, t + ": " + log);
        Error err;
        std::unique_ptr<GgufSource> src = GgufSource::open(out, err);
        CHECK_MSG(src, t + ": " + err.message);
        if (!src) continue;
        const recipe::TensorInfo * w = src->tensor("w");
        CHECK_MSG(w && w->type == *recipe::ggml_type_from_name(t), t);
        CHECK(src->tensor("b") && src->tensor("b")->type == GGML_TYPE_F32);
        std::vector<float> v;
        CHECK_MSG(src->read_f32("w", v, nullptr).ok() && v.size() == 512, t);
    }
    for (const std::string types : {"f64", "q8_k", "q8_1", "q8_0,f64", "iq2_xxs", "iq1_s"}) {
        const std::string out = td / "rejected.gguf";
        const int rc = twin(types, out, log);
        CHECK_MSG(rc == 2, types + ": exit " + std::to_string(rc) + ": " + log);
        CHECK_MSG(log.find("cannot write") != std::string::npos &&
                      log.find("(supported: " + supported + ")") != std::string::npos,
                  types + ": " + log);
        CHECK_MSG(!fs::exists(out), types + ": the output file was created");
    }
    CHECK(twin("q9_9", td / "unknown.gguf", log) == 2 && log.find("unknown type q9_9") != std::string::npos);
    CHECK(!fs::exists(td / "unknown.gguf"));
}
#endif

}  // namespace

int main(int argc, char ** argv) {
    for (int i = 1; i + 1 < argc; ++i) {
        if (std::string(argv[i]) == "--tool") g_tool = argv[i + 1];
    }
    return run_cases(argc, argv,
                     {
                         {"grammar-valid", case_grammar_valid},
                         {"grammar-errors", case_grammar_errors},
                         {"op-t-and-casts", case_op_t_and_casts},
                         {"op-arith-broadcast", case_op_arith_broadcast},
                         {"dtype-promotion", case_dtype_promotion},
                         {"op-recip-clip", case_op_recip_clip},
                         {"op-layout", case_op_layout},
                         {"op-tile-audio8-bias", case_op_tile_audio8_bias},
                         {"op-slice-neg-consts", case_op_slice_neg_consts},
                         {"op-lit", case_op_lit},
                         {"op-sub-sqrt", case_op_sub_sqrt},
                         {"op-tile", case_op_tile},
                         {"op-exp", case_op_exp},
                         {"op-sin-cos", case_op_sin_cos},
                         {"op-matmul", case_op_matmul},
                         {"op-matmul-accumulation", case_op_matmul_accumulation},
                         {"op-l2norm", case_op_l2norm},
                         {"op-lut", case_op_lut},
                         {"op-lut-small-groups", case_op_lut_small_groups},
                         {"op-lut-mixed-magnitude-group", case_op_lut_mixed_magnitude_group},
                         {"stop", case_stop},
                         {"stop-every-worker", case_stop_every_worker},
                         {"stop-one-callable", case_stop_one_callable},
                         {"stop-inside-group", case_stop_inside_group},
                         {"palettize-failures", case_palettize_failures},
                         {"slow-group-warning", case_slow_group_warning},
                         {"palettize-qos", case_palettize_qos},
                         {"palettize-peak", case_palettize_peak},
                         {"op-i32", case_op_i32},
                         {"patches", case_patches},
                         {"out-of-memory-is-resource", case_out_of_memory_is_resource},
                         {"template-literals-patches", case_template_literals_patches},
                         {"op-meta-provided", case_op_meta_provided},
                         {"patch-str", case_patch_str},
                         {"template-provided", case_template_provided},
                         {"shape-overflow", case_shape_overflow},
                         {"parler-examples", case_parler_examples},
                         {"liveness-and-observer", case_liveness_and_observer},
                         {"golden-weight-bin", case_golden_weight_bin},
                         {"f16-rounding", case_f16_rounding},
                         {"ulp-and-compare", case_ulp_and_compare},
                         {"verify-weight-bin", case_verify_weight_bin},
                         {"template", case_template},
                         {"match", case_match},
                         {"template-names", case_template_names},
#if defined(QVAC_COREML_HAVE_GGML)
                         {"gguf-source", case_gguf_source},
                         {"gguf-iq-blocks", case_gguf_iq_blocks},
                         {"twin-types", case_twin_types},
#endif
                     },
                     "test-coreml-recipe");
}
