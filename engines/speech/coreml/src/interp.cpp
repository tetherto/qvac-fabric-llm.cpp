// Recipe interpreter: evaluation, the ops, number formats and blob tolerance.
//
// Compiled with -ffp-contract=off (qvac_coreml.cmake): every arithmetic op is
// one IEEE operation in its operand dtype, with no fused multiply-add, so the
// bytes are the same on every host. Plain portable loops only.

#include "qvac_coreml/recipe.h"

#include "failed.h"
#include "milblob.h"
#include "palettize.h"
#include "sha256.h"
#include "shape.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <thread>
#include <type_traits>

#if defined(__BYTE_ORDER__) && __BYTE_ORDER__ != __ORDER_LITTLE_ENDIAN__
#error "the Core ML generator writes little-endian blobs from host-order floats"
#endif

namespace QVAC_COREML_NS {
namespace recipe {

// ---- binary16 ------------------------------------------------------------------

uint16_t f32_to_f16(float x) {
    // numpy npy_floatbits_to_halfbits: round to nearest, ties to even.
    uint32_t f;
    std::memcpy(&f, &x, 4);
    const uint16_t h_sgn = static_cast<uint16_t>((f & 0x80000000u) >> 16);
    uint32_t f_exp = f & 0x7f800000u;
    uint32_t f_sig;
    if (f_exp >= 0x47800000u) {  // overflow, Inf or NaN
        if (f_exp == 0x7f800000u) {
            f_sig = f & 0x007fffffu;
            if (f_sig != 0) {
                uint16_t ret = static_cast<uint16_t>(0x7c00u + (f_sig >> 13));
                if (ret == 0x7c00u) ++ret;  // keep NaN a NaN
                return static_cast<uint16_t>(h_sgn + ret);
            }
        }
        return static_cast<uint16_t>(h_sgn + 0x7c00u);
    }
    if (f_exp <= 0x38000000u) {  // subnormal half or zero
        if (f_exp < 0x33000000u) return h_sgn;
        f_exp >>= 23;
        f_sig = 0x00800000u + (f & 0x007fffffu);
        f_sig >>= (113 - f_exp);
        if (((f_sig & 0x00003fffu) != 0x00001000u) || (f & 0x000007ffu)) f_sig += 0x00001000u;
        return static_cast<uint16_t>(h_sgn + (f_sig >> 13));
    }
    const uint16_t h_exp = static_cast<uint16_t>((f_exp - 0x38000000u) >> 13);
    f_sig = f & 0x007fffffu;
    if ((f_sig & 0x00003fffu) != 0x00001000u) f_sig += 0x00001000u;
    uint16_t h_sig = static_cast<uint16_t>(f_sig >> 13);
    h_sig = static_cast<uint16_t>(h_sig + h_exp);  // a carry into the exponent is correct (up to Inf)
    return static_cast<uint16_t>(h_sgn + h_sig);
}

float f16_to_f32(uint16_t h) {
    const uint32_t sign = (static_cast<uint32_t>(h) & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1fu;
    uint32_t man = h & 0x3ffu;
    uint32_t f;
    if (exp == 0) {
        if (man == 0) {
            f = sign;
        } else {
            exp = 127 - 15 + 1;
            while ((man & 0x400u) == 0) {
                man <<= 1;
                --exp;
            }
            man &= 0x3ffu;
            f = sign | (exp << 23) | (man << 13);
        }
    } else if (exp == 0x1f) {
        f = sign | 0x7f800000u | (man << 13);
    } else {
        f = sign | ((exp + 127 - 15) << 23) | (man << 13);
    }
    float out;
    std::memcpy(&out, &f, 4);
    return out;
}

namespace {

int64_t ordered16(uint16_t b) { return (b & 0x8000u) ? -static_cast<int64_t>(b & 0x7fffu) : static_cast<int64_t>(b); }
int64_t ordered32(uint32_t b) {
    return (b & 0x80000000u) ? -static_cast<int64_t>(b & 0x7fffffffu) : static_cast<int64_t>(b);
}
bool finite16(uint16_t b) { return (b & 0x7c00u) != 0x7c00u; }

}  // namespace

int64_t ulp_distance_f16(uint16_t a, uint16_t b) {
    if (!finite16(a) || !finite16(b)) return -1;
    const int64_t d = ordered16(a) - ordered16(b);
    return d < 0 ? -d : d;
}

int64_t ulp_distance_f32(float a, float b) {
    if (!std::isfinite(a) || !std::isfinite(b)) return -1;
    uint32_t x, y;
    std::memcpy(&x, &a, 4);
    std::memcpy(&y, &b, 4);
    const int64_t d = ordered32(x) - ordered32(y);
    return d < 0 ? -d : d;
}

BlobCompare compare_blob(BlobType dt, bool ulp, const uint8_t * ours, const uint8_t * ref, uint64_t count) {
    BlobCompare c;
    c.ulp = ulp;
    bool ok = true;
    double max_abs = 0.0;
    auto value = [&](const uint8_t * p, uint64_t i) -> double {
        if (dt == BlobType::fp16) {
            uint16_t b;
            std::memcpy(&b, p + 2 * i, 2);
            return f16_to_f32(b);
        }
        float f;
        std::memcpy(&f, p + 4 * i, 4);
        return f;
    };
    for (uint64_t i = 0; i < count; ++i) max_abs = std::max(max_abs, std::fabs(value(ref, i)));
    const double tol = std::ldexp(max_abs, -10);
    const size_t es = blob_type_size(dt);
    for (uint64_t i = 0; i < count; ++i) {
        const double a = value(ours, i);
        const double b = value(ref, i);
        if (!std::isfinite(a) || !std::isfinite(b)) {
            ok = false;
            c.max_ulp = -1;
            if (std::memcmp(ours + es * i, ref + es * i, es) != 0) ++c.differing;
            continue;
        }
        if (std::memcmp(ours + es * i, ref + es * i, es) == 0) continue;
        int64_t d;
        if (dt == BlobType::fp16) {
            uint16_t x, y;
            std::memcpy(&x, ours + 2 * i, 2);
            std::memcpy(&y, ref + 2 * i, 2);
            d = ulp_distance_f16(x, y);
        } else {
            d = ulp_distance_f32(static_cast<float>(a), static_cast<float>(b));
        }
        // The bits differ. An exact blob fails on any difference, including
        // +0 vs -0; only the ulp rule measures +-0 as 0 apart.
        ++c.differing;
        if (c.max_ulp >= 0) c.max_ulp = std::max(c.max_ulp, d);
        if (!ulp || !(d <= 1 || std::fabs(a - b) <= tol)) ok = false;
    }
    c.pass = ok;
    return c;
}

namespace {
// Checks the palettized pairs of a verify run (defined after the interpreter).
void check_lut_pairs(const Recipe & r, const uint8_t * ours, const uint8_t * ref,
                     const std::vector<milblob::Entry> & oi, TensorSource * src, std::vector<BlobCheck> & blobs);
}  // namespace

WeightBinCheck verify_weight_bin(const Recipe & r, const uint8_t * ours, size_t ours_size, const uint8_t * ref,
                                 size_t ref_size, TensorSource * src) {
    WeightBinCheck v;
    std::string err;
    const auto oi = milblob::read_index(ours, ours_size, &err);
    if (!oi) v.errors.push_back("ours: " + err);
    const auto ri = milblob::read_index(ref, ref_size, &err);
    if (!ri) v.errors.push_back("ref: " + err);
    if (ours_size != r.weight_bin_size || ref_size != r.weight_bin_size) {
        v.errors.push_back("size: ours " + std::to_string(ours_size) + ", ref " + std::to_string(ref_size) +
                           ", recipe " + std::to_string(r.weight_bin_size) + " bytes");
    }
    if (oi && ri && (oi->size() != r.blob_count || ri->size() != r.blob_count)) {
        v.errors.push_back("blob count: ours " + std::to_string(oi->size()) + ", ref " + std::to_string(ri->size()) +
                           ", recipe " + std::to_string(r.blob_count));
    }
    // Every byte outside the recipe's payload ranges must be equal: the
    // header, each blob's metadata (dtype, reserved fields) and the padding.
    std::vector<std::pair<uint64_t, uint64_t>> payloads;
    for (const Item & it : r.items) {
        if (it.kind != Item::Kind::blob) continue;
        const uint64_t b = it.offset + milblob::METADATA_BYTES;
        payloads.emplace_back(b, b + blob_bytes(it.dtype, it.count));
    }
    std::sort(payloads.begin(), payloads.end());
    const uint64_t common = std::min<uint64_t>(ours_size, ref_size);
    auto first_diff = [&](uint64_t from, uint64_t to) -> int64_t {
        to = std::min(to, common);
        for (uint64_t i = from; i < to; ++i) {
            if (ours[i] != ref[i]) return static_cast<int64_t>(i);
        }
        return -1;
    };
    uint64_t pos = 0;
    int64_t diff = -1;
    for (const auto & pl : payloads) {
        if (diff < 0 && pl.first > pos) diff = first_diff(pos, pl.first);
        pos = std::max(pos, pl.second);
    }
    if (diff < 0) diff = first_diff(pos, common);
    if (diff >= 0) v.errors.push_back("non-payload byte differs at offset " + std::to_string(diff));

    size_t bi = 0;
    for (const Item & it : r.items) {
        if (it.kind != Item::Kind::blob) continue;
        BlobCheck bc;
        bc.cmp.offset = it.offset;
        bc.cmp.ulp = it.ulp;
        bc.lut = it.lut;
        const milblob::Entry * o = oi && bi < oi->size() ? &(*oi)[bi] : nullptr;
        const milblob::Entry * f = ri && bi < ri->size() ? &(*ri)[bi] : nullptr;
        ++bi;
        const uint64_t bytes = blob_bytes(it.dtype, it.count);
        const uint32_t dtype = blob_mil_dtype(it.dtype);
        auto entry_ok = [&](const milblob::Entry * e, const char * who) {
            if (!e) {
                bc.layout = std::string(who) + ": missing";
            } else if (e->offset != it.offset || e->bytes != bytes) {
                bc.layout = std::string(who) + ": offset " + std::to_string(e->offset) + ", " +
                            std::to_string(e->bytes) + " bytes";
            } else if (e->dtype != dtype) {
                bc.layout = std::string(who) + ": MILBlob dtype " + std::to_string(e->dtype) + ", recipe " +
                            std::to_string(dtype);
            }
            return bc.layout.empty();
        };
        if (entry_ok(o, "ours") && entry_ok(f, "ref")) {
            const uint64_t at = o->data_offset;
            if (it.dtype == BlobType::int32) {
                bc.cmp.differing = 0;
                for (uint64_t i = 0; i < it.count; ++i) {
                    if (std::memcmp(ours + at + 4 * i, ref + at + 4 * i, 4) != 0) ++bc.cmp.differing;
                }
                bc.cmp.pass = bc.cmp.differing == 0;
            } else if (it.lut != LutPart::none) {
                // Settled per pair below; byte equality here.
                bc.cmp.differing = std::memcmp(ours + at, ref + at, bytes) == 0 ? 0 : 1;
                bc.cmp.pass = bc.cmp.differing == 0;
            } else {
                bc.cmp = compare_blob(it.dtype, it.ulp, ours + at, ref + at, it.count);
            }
            bc.cmp.offset = it.offset;
        }
        v.blobs.push_back(std::move(bc));
    }
    if (oi && ri && v.errors.empty()) check_lut_pairs(r, ours, ref, *oi, src, v.blobs);
    v.pass = v.errors.empty();
    for (const BlobCheck & b : v.blobs) v.pass = v.pass && b.layout.empty() && b.cmp.pass;
    return v;
}

// ---- Evaluation ----------------------------------------------------------------

namespace {

class EvalError {
public:
    explicit EvalError(Error e) : err(std::move(e)) {}
    Error err;
};

// Product of shape[b, e) (all of it by default). The parser bounds every
// shape, so this throws only for a Recipe that did not come from parse().
size_t count_of(const std::vector<int64_t> & shape, size_t b = 0, size_t e = SIZE_MAX) {
    e = std::min(e, shape.size());
    const std::vector<int64_t> part(shape.begin() + static_cast<std::ptrdiff_t>(std::min(b, e)),
                                    shape.begin() + static_cast<std::ptrdiff_t>(e));
    const std::optional<uint64_t> n = detail::element_count(part);
    if (!n) {
        throw EvalError(Error::deterministic("recipe: a shape has more than " + std::to_string(detail::MAX_ELEMENTS) +
                                             " elements"));
    }
    return static_cast<size_t>(*n);
}

struct Tracker {
    uint64_t live = 0;
    uint64_t peak = 0;
    void alloc(uint64_t n) {
        live += n;
        peak = std::max(peak, live);
    }
    void release(uint64_t n) { live -= n; }
};

// One value: a weak scalar or an f32/f64 array, row-major in numpy order.
struct Buf {
    explicit Buf(Tracker * t) : tr(t) {}
    ~Buf() { tr->release(bytes); }
    Buf(const Buf &) = delete;
    Buf & operator=(const Buf &) = delete;

    void alloc(DType d, std::vector<int64_t> s) {
        dt = d;
        shape = std::move(s);
        const size_t n = count_of(shape);
        if (d == DType::f32) {
            f.assign(n, 0.0f);
            account(n * sizeof(float));
        } else if (d == DType::f64) {
            g.assign(n, 0.0);
            account(n * sizeof(double));
        }
    }
    void account(uint64_t n) {
        tr->alloc(n);
        bytes += n;
    }
    size_t size() const { return dt == DType::f32 ? f.size() : dt == DType::f64 ? g.size() : 1; }

    Tracker * tr;
    DType dt = DType::weak;
    std::vector<int64_t> shape;
    std::vector<float> f;
    std::vector<double> g;
    double weak = 0.0;
    uint64_t bytes = 0;
};
using V = std::shared_ptr<Buf>;

// A GGUF metadata scalar's canonical bytes (TensorSource::meta_canonical) as a double.
std::optional<double> meta_number(uint32_t type, const std::vector<uint8_t> & b) {
    auto get = [&](auto v) -> std::optional<double> {
        if (b.size() != sizeof(v)) return std::nullopt;
        std::memcpy(&v, b.data(), sizeof(v));
        return static_cast<double>(v);
    };
    switch (type) {
        case GGUF_U8: return get(uint8_t{});
        case GGUF_I8: return get(int8_t{});
        case GGUF_U16: return get(uint16_t{});
        case GGUF_I16: return get(int16_t{});
        case GGUF_U32: return get(uint32_t{});
        case GGUF_I32: return get(int32_t{});
        case GGUF_U64: return get(uint64_t{});
        case GGUF_I64: return get(int64_t{});
        case GGUF_F32: return get(float{});
        case GGUF_F64: return get(double{});
        case GGUF_BOOL: {
            if (b.size() != 1) return std::nullopt;
            return b[0] != 0 ? 1.0 : 0.0;
        }
        default: return std::nullopt;
    }
}

// A GGUF metadata string's canonical bytes (u32le length, then the bytes).
std::optional<std::string> meta_string(uint32_t type, const std::vector<uint8_t> & b) {
    if (type != GGUF_STRING || b.size() < 4) return std::nullopt;
    uint32_t n = 0;
    std::memcpy(&n, b.data(), 4);
    if (b.size() - 4 != n) return std::nullopt;
    return std::string(reinterpret_cast<const char *>(b.data()) + 4, n);
}

// What a ProvidedFn reads: only the call's dependencies, through the job's
// source; each completed tensor read is reported to the observer like t().
class DependencySource final : public TensorSource {
public:
    DependencySource(TensorSource & src, const ProvidedCall & call, const ReadObserver & obs)
        : src_(src), call_(call), obs_(obs) {}

    const TensorInfo * tensor(const std::string & name) const override {
        return is_tensor(name) ? src_.tensor(name) : nullptr;
    }
    Error read_raw(const std::string & name, const std::function<bool(const uint8_t *, size_t)> & sink) override {
        if (!is_tensor(name)) return undeclared(name);
        return src_.read_raw(name, sink);
    }
    Error read_f32(const std::string & name, std::vector<float> & out, const RawTap & tap) override {
        if (!is_tensor(name)) return undeclared(name);
        detail::Sha256 h;
        Error e = src_.read_f32(name, out, [&](const uint8_t * p, size_t n) {
            if (obs_) h.update(p, n);
            if (tap) tap(p, n);
        });
        if (e.ok() && obs_) e = obs_(name, h.finish());
        return e;
    }
    bool meta_canonical(const std::string & key, uint32_t & gguf_type, std::vector<uint8_t> & bytes,
                        uint32_t * array_elem_type) const override {
        return is_meta(key) && src_.meta_canonical(key, gguf_type, bytes, array_elem_type);
    }
    std::string meta_json(const std::string & key) const override {
        return is_meta(key) ? src_.meta_json(key) : std::string();
    }

private:
    bool is_tensor(const std::string & n) const {
        return std::find(call_.tensors.begin(), call_.tensors.end(), n) != call_.tensors.end();
    }
    bool is_meta(const std::string & k) const {
        return std::find(call_.meta.begin(), call_.meta.end(), k) != call_.meta.end();
    }
    Error undeclared(const std::string & name) const {
        return Error::deterministic("recipe:" + std::to_string(call_.line) + ": provided(\"" + call_.key +
                                    "\") read tensor " + name + ", which it does not list as a dependency");
    }

    TensorSource & src_;
    const ProvidedCall & call_;
    const ReadObserver & obs_;
};

std::vector<size_t> strides_of(const std::vector<int64_t> & shape) {
    std::vector<size_t> s(shape.size(), 1);
    for (size_t i = shape.size(); i-- > 1;) s[i - 1] = count_of(shape, i);
    return s;
}

class Interp {
public:
    // `driver`: the items this pass evaluates in file order (blob for
    // weight.bin, patch for the spec); lets are evaluated on demand.
    Interp(const Recipe & r, TensorSource & src, const ReadObserver & obs, Item::Kind driver = Item::Kind::blob)
        : r_(r), src_(src), obs_(obs), driver_(driver) {
        for (const Item & it : r.items) {
            if (it.kind == Item::Kind::let) lets_[it.name] = &it;
        }
    }

    Tracker tracker;
    uint64_t tensors_read = 0;
    // evaluate()'s own predicate (never a copy, so a stateful one sees every
    // question), asked before each palettized group; null in a patch pass.
    const Stop * stop = nullptr;

    void plan_liveness() {
        // direct(x): the lets an expression names (not through other lets).
        std::map<std::string, std::set<std::string>> direct_let;
        std::vector<std::set<std::string>> direct_blob;
        for (const Item & it : r_.items) {
            std::set<std::string> d;
            names(*it.expr, d);
            if (it.kind == Item::Kind::let) {
                direct_let[it.name] = d;
            } else if (it.kind == driver_) {
                direct_blob.push_back(d);
            }
        }
        // first_need(L): the first blob whose transitive closure includes L.
        std::map<std::string, size_t> first;
        for (size_t b = 0; b < direct_blob.size(); ++b) {
            std::vector<std::string> stack(direct_blob[b].begin(), direct_blob[b].end());
            std::set<std::string> seen;
            while (!stack.empty()) {
                std::string n = stack.back();
                stack.pop_back();
                if (!seen.insert(n).second) continue;
                first.emplace(n, b);
                for (const std::string & m : direct_let[n]) stack.push_back(m);
            }
        }
        // A let is read when a blob names it, and when a let naming it is
        // first evaluated; it is freed after its last read.
        for (size_t b = 0; b < direct_blob.size(); ++b) {
            for (const std::string & n : direct_blob[b]) bump(n, b);
        }
        for (const auto & [l, deps] : direct_let) {
            auto f = first.find(l);
            if (f == first.end()) continue;  // never needed
            for (const std::string & n : deps) bump(n, f->second);
        }
    }

    void free_after(size_t blob) {
        for (const auto & [n, last] : last_use_) {
            if (last == blob) cache_.erase(n);
        }
    }

    V eval(const Expr & e) {
        switch (e.kind) {
            case Expr::Kind::number: {
                V v = std::make_shared<Buf>(&tracker);
                v->dt = DType::weak;
                v->weak = e.number;
                return v;
            }
            case Expr::Kind::name: {
                auto c = cache_.find(e.text);
                if (c != cache_.end()) return c->second;
                V v = eval(*lets_.at(e.text)->expr);
                cache_[e.text] = v;
                return v;
            }
            case Expr::Kind::call: return call(e);
            default: throw EvalError(Error::deterministic("recipe: a string or list is not a value"));
        }
    }

    // Drops every evaluated let (verify evaluates lets one at a time).
    void forget_all() { cache_.clear(); }

    // The blob's bytes: the top cast applied to its argument.
    std::vector<uint8_t> blob_bytes(const Item & it, Tracker & tr) {
        const Expr & top = *it.expr;
        std::vector<uint8_t> out;
        if (it.lut == LutPart::indices) {
            // lut_indices(): the palette indices packed least significant bit
            // first, as coremltools packs sub-byte types.
            Palette & p = palette(top);
            const uint32_t bits = blob_type_bits(it.dtype);
            out.assign(static_cast<size_t>(recipe::blob_bytes(it.dtype, it.count)), 0);
            tr.alloc(out.size());
            uint64_t bit = 0;
            for (uint8_t v : p.result.indices) {
                for (uint32_t b = 0; b < bits; ++b, ++bit) {
                    if ((v >> b) & 1u) out[bit >> 3] = static_cast<uint8_t>(out[bit >> 3] | (1u << (bit & 7)));
                }
            }
            p.indices_done = true;
            release_if_done(p);
            return out;
        }
        if (it.dtype == BlobType::int32) {
            V x = eval(*top.args[0]);
            const size_t n = x->size();
            out.resize(n * 4);
            tr.alloc(out.size());
            for (size_t i = 0; i < n; ++i) {
                const double v = x->dt == DType::f32 ? static_cast<double>(x->f[i]) : x->g[i];
                if (!(v == std::floor(v)) || v < -2147483648.0 || v > 2147483647.0) {
                    throw EvalError(Error::deterministic("recipe:" + std::to_string(it.line) +
                                                         ": int32 blob element " + std::to_string(i) +
                                                         " is not an integer in range"));
                }
                const int32_t k = static_cast<int32_t>(v);
                std::memcpy(out.data() + 4 * i, &k, 4);
            }
            return out;
        }
        if (it.dtype == BlobType::fp16) {
            V x = eval(*top.args[0]);
            out.resize(x->f.size() * 2);
            tr.alloc(out.size());
            for (size_t i = 0; i < x->f.size(); ++i) {
                const float v = x->f[i];
                const uint16_t h = f32_to_f16(v);
                if (!std::isfinite(v) || !finite16(h)) {
                    throw EvalError(Error::deterministic("recipe:" + std::to_string(it.line) +
                                                         ": non-finite fp16 weight at element " + std::to_string(i)));
                }
                std::memcpy(out.data() + 2 * i, &h, 2);
            }
        } else {
            V x = call(top);  // f32(...)
            std::vector<float> one;
            const std::vector<float> * src = &x->f;
            if (x->dt == DType::weak) {
                one.push_back(static_cast<float>(x->weak));
                src = &one;
            }
            out.resize(src->size() * 4);
            tr.alloc(out.size());
            for (size_t i = 0; i < src->size(); ++i) {
                if (!std::isfinite((*src)[i])) {
                    throw EvalError(Error::deterministic("recipe:" + std::to_string(it.line) +
                                                         ": non-finite fp32 weight at element " + std::to_string(i)));
                }
            }
            std::memcpy(out.data(), src->data(), out.size());
        }
        return out;
    }

private:
    void bump(const std::string & n, size_t b) {
        auto [it, inserted] = last_use_.emplace(n, b);
        if (!inserted) it->second = std::max(it->second, b);
    }

    static void names(const Expr & e, std::set<std::string> & out) {
        if (e.kind == Expr::Kind::name) out.insert(e.text);
        for (const ExprP & a : e.args) names(*a, out);
    }

    V fresh() { return std::make_shared<Buf>(&tracker); }

    V cast(const V & x, DType to) {
        if (x->dt == to) return x;
        V o = fresh();
        if (x->dt == DType::weak) {
            o->alloc(to, {});
            if (to == DType::f32) o->f[0] = static_cast<float>(x->weak);
            if (to == DType::f64) o->g[0] = x->weak;
            return o;
        }
        o->alloc(to, x->shape);
        if (to == DType::f32) {
            for (size_t i = 0; i < x->g.size(); ++i) o->f[i] = static_cast<float>(x->g[i]);
        } else {
            for (size_t i = 0; i < x->f.size(); ++i) o->g[i] = static_cast<double>(x->f[i]);
        }
        return o;
    }

    template <class T, class F>
    static void broadcast_loop(const T * a, const std::vector<int64_t> & sa, const T * b, const std::vector<int64_t> & sb,
                               T * out, const std::vector<int64_t> & so, F f) {
        const size_t n = count_of(so);
        auto same = [&](const std::vector<int64_t> & s) { return s == so; };
        auto scalar = [](const std::vector<int64_t> & s) {
            for (int64_t d : s) {
                if (d != 1) return false;
            }
            return true;
        };
        if (same(sa) && same(sb)) {
            for (size_t i = 0; i < n; ++i) out[i] = f(a[i], b[i]);
            return;
        }
        if (same(sa) && scalar(sb)) {
            for (size_t i = 0; i < n; ++i) out[i] = f(a[i], b[0]);
            return;
        }
        if (scalar(sa) && same(sb)) {
            for (size_t i = 0; i < n; ++i) out[i] = f(a[0], b[i]);
            return;
        }
        const size_t rank = so.size();
        auto aligned = [&](const std::vector<int64_t> & s) {
            std::vector<size_t> st(rank, 0);
            const std::vector<size_t> own = strides_of(s);
            for (size_t i = 0; i < s.size(); ++i) {
                const size_t d = rank - s.size() + i;
                st[d] = s[i] == 1 ? 0 : own[i];
            }
            return st;
        };
        const std::vector<size_t> ta = aligned(sa), tb = aligned(sb);
        std::vector<int64_t> idx(rank, 0);
        size_t oa = 0, ob = 0;
        for (size_t i = 0; i < n; ++i) {
            out[i] = f(a[oa], b[ob]);
            for (size_t d = rank; d-- > 0;) {
                if (++idx[d] < so[d]) {
                    oa += ta[d];
                    ob += tb[d];
                    break;
                }
                oa -= ta[d] * static_cast<size_t>(idx[d] - 1);
                ob -= tb[d] * static_cast<size_t>(idx[d] - 1);
                idx[d] = 0;
            }
        }
    }

    V binary(const Expr & e, V a, V b) {
        const std::string & op = e.text;
        auto apply = [&](auto x, auto y) {
            using T = decltype(x);
            if (op == "add") return static_cast<T>(x + y);
            if (op == "mul") return static_cast<T>(x * y);
            if (op == "sub") return static_cast<T>(x - y);
            return static_cast<T>(x / y);
        };
        if (a->dt == DType::weak && b->dt == DType::weak) {
            V o = fresh();
            o->weak = apply(a->weak, b->weak);
            return o;
        }
        const DType dt = (a->dt == DType::f64 || b->dt == DType::f64) ? DType::f64 : DType::f32;
        a = cast(a, dt);
        b = cast(b, dt);
        V o = fresh();
        o->alloc(dt, e.shape);
        if (dt == DType::f32) {
            broadcast_loop<float>(a->f.data(), a->shape, b->f.data(), b->shape, o->f.data(), o->shape,
                                  [&](float x, float y) { return apply(x, y); });
        } else {
            broadcast_loop<double>(a->g.data(), a->shape, b->g.data(), b->shape, o->g.data(), o->shape,
                                   [&](double x, double y) { return apply(x, y); });
        }
        return o;
    }

    // Shape-only ops keep the dtype and move the data when the input is a
    // temporary.
    template <class Fn>
    V relayout(const V & x, const std::vector<int64_t> & shape, Fn fn) {
        V o = fresh();
        o->alloc(x->dt, shape);
        if (x->dt == DType::f32) {
            fn(x->f.data(), o->f.data());
        } else {
            fn(x->g.data(), o->g.data());
        }
        return o;
    }

    template <class T>
    static void permute_loop(const T * in, const std::vector<int64_t> & in_shape, const std::vector<int64_t> & axes,
                             T * out, const std::vector<int64_t> & out_shape) {
        const std::vector<size_t> is = strides_of(in_shape);
        const size_t rank = out_shape.size();
        std::vector<size_t> st(rank);
        for (size_t k = 0; k < rank; ++k) st[k] = is[static_cast<size_t>(axes[k])];
        const size_t n = count_of(out_shape);
        std::vector<int64_t> idx(rank, 0);
        size_t off = 0;
        for (size_t i = 0; i < n; ++i) {
            out[i] = in[off];
            for (size_t d = rank; d-- > 0;) {
                if (++idx[d] < out_shape[d]) {
                    off += st[d];
                    break;
                }
                off -= st[d] * static_cast<size_t>(idx[d] - 1);
                idx[d] = 0;
            }
        }
    }

    static std::vector<int64_t> ints(const Expr & list) {
        std::vector<int64_t> v;
        for (const ExprP & a : list.args) v.push_back(static_cast<int64_t>(a->number));
        return v;
    }

    V read_tensor(const Expr & e) {
        const std::string & name = e.args[0]->text;
        const Source * s = r_.find_source(name);
        const TensorInfo * ti = src_.tensor(name);
        std::array<int64_t, 4> want{{1, 1, 1, 1}};
        for (size_t d = 0; d < s->shape.size(); ++d) want[d] = s->shape[s->shape.size() - 1 - d];
        if (!ti || ti->ne != want || std::find(s->types.begin(), s->types.end(), ti->type) == s->types.end()) {
            throw EvalError(Error::deterministic("recipe:" + std::to_string(e.line) + ": tensor " + name +
                                                 " does not match its source line"));
        }
        V o = fresh();
        o->dt = DType::f32;
        o->shape = s->shape;
        detail::Sha256 h;
        RawTap tap;
        if (obs_) tap = [&h](const uint8_t * p, size_t n) { h.update(p, n); };
        Error err = src_.read_f32(name, o->f, tap);
        if (!err.ok()) throw EvalError(err);
        o->account(o->f.size() * sizeof(float));
        const size_t n = count_of(s->shape);
        if (o->f.size() != n) {
            throw EvalError(Error::deterministic("recipe: tensor " + name + " read " + std::to_string(o->f.size()) +
                                                 " values, its shape has " + std::to_string(n)));
        }
        ++tensors_read;
        if (obs_) {
            err = obs_(name, h.finish());
            if (!err.ok()) throw EvalError(err);
        }
        return o;
    }

    V call(const Expr & e) {
        const std::string & op = e.text;
        if (op == "lut_values") {
            // The LUT as f32 (each value an fp16 centroid, so the top f16() is exact).
            Palette & p = palette(e);
            V o = fresh();
            o->alloc(DType::f32, e.shape);
            for (size_t i = 0; i < p.result.lut.size(); ++i) o->f[i] = f16_to_f32(p.result.lut[i]);
            p.values_done = true;
            release_if_done(p);
            return o;
        }
        if (op == "t") return read_tensor(e);
        if (op == "f32") return cast(eval(*e.args[0]), DType::f32);
        if (op == "f64") return cast(eval(*e.args[0]), DType::f64);
        if (op == "add" || op == "mul" || op == "div") return binary(e, eval(*e.args[0]), eval(*e.args[1]));
        if (op == "recip") {
            V x = eval(*e.args[0]);
            V one = fresh();
            one->weak = 1.0;
            return binary(Expr{Expr::Kind::call, 0.0, "div", {}, e.line, e.dtype, e.shape}, one, x);
        }
        if (op == "sub") return binary(e, eval(*e.args[0]), eval(*e.args[1]));
        if (op == "sqrt") {
            // std::sqrt is the IEEE square root, correctly rounded in float and double.
            V x = eval(*e.args[0]);
            V o = fresh();
            if (x->dt == DType::weak) {
                o->weak = std::sqrt(x->weak);
                return o;
            }
            o->alloc(x->dt, x->shape);
            for (size_t i = 0; i < x->f.size(); ++i) o->f[i] = std::sqrt(x->f[i]);
            for (size_t i = 0; i < x->g.size(); ++i) o->g[i] = std::sqrt(x->g[i]);
            return o;
        }
        if (op == "clip") {
            V x = eval(*e.args[0]);
            const double lo = e.args[1]->number, hi = e.args[2]->number;
            V o = fresh();
            if (x->dt == DType::weak) {
                if (std::isnan(x->weak)) throw EvalError(Error::deterministic("recipe: NaN in clip()"));
                o->weak = std::min(std::max(x->weak, lo), hi);
                return o;
            }
            o->alloc(x->dt, x->shape);
            auto run = [&](auto * in, auto * out, size_t n) {
                using T = std::remove_pointer_t<decltype(out)>;
                const T l = static_cast<T>(lo), u = static_cast<T>(hi);
                for (size_t i = 0; i < n; ++i) {
                    if (std::isnan(in[i])) {
                        throw EvalError(Error::deterministic("recipe:" + std::to_string(e.line) + ": NaN in clip()"));
                    }
                    out[i] = std::min(std::max(in[i], l), u);
                }
            };
            if (x->dt == DType::f32) {
                run(x->f.data(), o->f.data(), x->f.size());
            } else {
                run(x->g.data(), o->g.data(), x->g.size());
            }
            return o;
        }
        if (op == "reshape") {
            V x = eval(*e.args[0]);
            const size_t n = x->size();
            return relayout(x, e.shape, [n](const auto * in, auto * out) { std::copy(in, in + n, out); });
        }
        if (op == "permute") {
            V x = eval(*e.args[0]);
            const std::vector<int64_t> axes = ints(*e.args[1]);
            return relayout(x, e.shape, [&](const auto * in, auto * out) {
                permute_loop(in, x->shape, axes, out, e.shape);
            });
        }
        if (op == "take") {
            V x = eval(*e.args[0]);
            const size_t axis = static_cast<size_t>(e.args[1]->number);
            const std::vector<int64_t> idx = ints(*e.args[2]);
            const size_t outer = count_of(x->shape, 0, axis);
            const size_t inner = count_of(x->shape, axis + 1);
            const size_t dim = static_cast<size_t>(x->shape[axis]);
            return relayout(x, e.shape, [&](const auto * in, auto * out) {
                size_t w = 0;
                for (size_t o = 0; o < outer; ++o) {
                    for (int64_t i : idx) {
                        if (i >= 0) {
                            std::copy(in + (o * dim + static_cast<size_t>(i)) * inner,
                                      in + (o * dim + static_cast<size_t>(i) + 1) * inner, out + w);
                        }  // index -1 yields zeros (the buffer is zero-filled)
                        w += inner;
                    }
                }
            });
        }
        if (op == "concat") {
            const size_t axis = static_cast<size_t>(e.args[0]->number);
            std::vector<V> parts;
            for (size_t i = 1; i < e.args.size(); ++i) parts.push_back(cast(eval(*e.args[i]), e.dtype));
            V o = fresh();
            o->alloc(e.dtype, e.shape);
            const size_t outer = count_of(e.shape, 0, axis);
            const size_t inner = count_of(e.shape, axis + 1);
            size_t w = 0;
            for (size_t ot = 0; ot < outer; ++ot) {
                for (const V & p : parts) {
                    const size_t blk = static_cast<size_t>(p->shape[axis]) * inner;
                    if (e.dtype == DType::f32) {
                        std::copy(p->f.begin() + ot * blk, p->f.begin() + (ot + 1) * blk, o->f.begin() + w);
                    } else {
                        std::copy(p->g.begin() + ot * blk, p->g.begin() + (ot + 1) * blk, o->g.begin() + w);
                    }
                    w += blk;
                }
            }
            return o;
        }
        if (op == "slice") {
            V x = eval(*e.args[0]);
            const size_t axis = static_cast<size_t>(e.args[1]->number);
            const size_t begin = static_cast<size_t>(e.args[2]->number);
            const size_t step = e.args.size() == 5 ? static_cast<size_t>(e.args[4]->number) : 1;
            const size_t outer = count_of(x->shape, 0, axis);
            const size_t inner = count_of(x->shape, axis + 1);
            const size_t dim = static_cast<size_t>(x->shape[axis]);
            const size_t n = static_cast<size_t>(e.shape[axis]);
            return relayout(x, e.shape, [&](const auto * in, auto * out) {
                size_t w = 0;
                for (size_t o = 0; o < outer; ++o) {
                    for (size_t k = 0; k < n; ++k) {
                        const size_t i = begin + k * step;
                        std::copy(in + (o * dim + i) * inner, in + (o * dim + i + 1) * inner, out + w);
                        w += inner;
                    }
                }
            });
        }
        if (op == "neg") {
            V x = eval(*e.args[0]);
            V o = fresh();
            if (x->dt == DType::weak) {
                o->weak = -x->weak;
                return o;
            }
            o->alloc(x->dt, x->shape);
            for (size_t i = 0; i < x->f.size(); ++i) o->f[i] = -x->f[i];
            for (size_t i = 0; i < x->g.size(); ++i) o->g[i] = -x->g[i];
            return o;
        }
        if (op == "zeros" || op == "ones") {
            V o = fresh();
            o->alloc(DType::f32, e.shape);
            if (op == "ones") std::fill(o->f.begin(), o->f.end(), 1.0f);
            return o;
        }
        if (op == "lit") {
            const Literal * l = r_.find_literal(e.args[0]->text);
            if (l == nullptr || l->data == nullptr) {
                throw EvalError(Error::deterministic("recipe:" + std::to_string(e.line) + ": literal " +
                                                     e.args[0]->text + " has no bytes"));
            }
            V o = fresh();
            o->alloc(DType::f32, l->shape);
            if (l->dtype == BlobType::fp16) {
                for (size_t i = 0; i < o->f.size(); ++i) {
                    uint16_t h;
                    std::memcpy(&h, l->data + 2 * i, 2);
                    o->f[i] = f16_to_f32(h);
                }
            } else {
                std::memcpy(o->f.data(), l->data, o->f.size() * sizeof(float));
            }
            return o;
        }
        if (op == "meta_f") {
            const std::string & key = e.args[0]->text;
            uint32_t type = 0;
            std::vector<uint8_t> bytes;
            std::optional<double> v;
            if (src_.meta_canonical(key, type, bytes)) v = meta_number(type, bytes);
            if (!v) {
                throw EvalError(Error::deterministic("recipe:" + std::to_string(e.line) + ": metadata " + key +
                                                     " is absent or not a number"));
            }
            V o = fresh();
            o->weak = *v;
            return o;
        }
        if (op == "provided") return provided(e);
        if (op == "tile") {
            // np.concatenate of n copies along `axis` (torch's 1-D repeat(n)).
            V x = eval(*e.args[0]);
            const size_t axis = static_cast<size_t>(e.args[1]->number);
            const size_t n = static_cast<size_t>(e.args[2]->number);
            const size_t outer = count_of(x->shape, 0, axis);
            const size_t blk = count_of(x->shape, axis);
            return relayout(x, e.shape, [&](const auto * in, auto * out) {
                size_t w = 0;
                for (size_t o = 0; o < outer; ++o) {
                    for (size_t k = 0; k < n; ++k) {
                        std::copy(in + o * blk, in + (o + 1) * blk, out + w);
                        w += blk;
                    }
                }
            });
        }
        if (op == "matmul") {
            // Each output summed over k in order, products and sums in f64,
            // rounded once to the promoted dtype.
            V a = eval(*e.args[0]);
            V b = eval(*e.args[1]);
            const size_t m = static_cast<size_t>(e.shape[0]), n = static_cast<size_t>(e.shape[1]);
            const size_t k = static_cast<size_t>(a->shape[1]);
            auto at = [](const V & v, size_t i) {
                return v->dt == DType::f32 ? static_cast<double>(v->f[i]) : v->g[i];
            };
            std::vector<double> bd(k * n), row(n);
            tracker.alloc(bd.size() * 8 + row.size() * 8);
            for (size_t i = 0; i < k * n; ++i) bd[i] = at(b, i);
            V o = fresh();
            o->alloc(e.dtype, e.shape);
            for (size_t i = 0; i < m; ++i) {
                std::fill(row.begin(), row.end(), 0.0);
                for (size_t kk = 0; kk < k; ++kk) {
                    const double x = at(a, i * k + kk);
                    const double * br = bd.data() + kk * n;
                    for (size_t j = 0; j < n; ++j) row[j] += x * br[j];
                }
                for (size_t j = 0; j < n; ++j) {
                    if (e.dtype == DType::f32) {
                        o->f[i * n + j] = static_cast<float>(row[j]);
                    } else {
                        o->g[i * n + j] = row[j];
                    }
                }
            }
            tracker.release(bd.size() * 8 + row.size() * 8);
            return o;
        }
        if (op == "exp" || op == "sin" || op == "cos") {
            // round_to_dtype(libm in f64), element-wise.
            // Lambdas, not &std::exp: taking a standard function's address is
            // unspecified behaviour.
            double (*fn)(double) = op == "exp"   ? +[](double v) { return std::exp(v); }
                                   : op == "sin" ? +[](double v) { return std::sin(v); }
                                                 : +[](double v) { return std::cos(v); };
            V x = eval(*e.args[0]);
            V o = fresh();
            if (x->dt == DType::weak) {
                o->weak = fn(x->weak);
                return o;
            }
            o->alloc(x->dt, x->shape);
            for (size_t i = 0; i < x->f.size(); ++i) o->f[i] = static_cast<float>(fn(static_cast<double>(x->f[i])));
            for (size_t i = 0; i < x->g.size(); ++i) o->g[i] = fn(x->g[i]);
            return o;
        }
        if (op == "l2norm") {
            // sqrt of the sum of squares over `axes`, reduced dims kept. One
            // row-major pass over the input adds each element, in f64, to its
            // output position, so every output sums its reduced elements in
            // row-major order. The f64 sqrt is rounded to the input dtype.
            V x = eval(*e.args[0]);
            const size_t rank = x->shape.size();
            const std::vector<size_t> os = strides_of(e.shape);
            std::vector<size_t> st(rank);
            for (size_t d = 0; d < rank; ++d) st[d] = e.shape[d] == x->shape[d] ? os[d] : 0;
            V acc = fresh();
            acc->alloc(DType::f64, e.shape);
            const size_t n = x->size();
            std::vector<int64_t> idx(rank, 0);
            size_t off = 0;
            for (size_t i = 0; i < n; ++i) {
                const double v = x->dt == DType::f32 ? static_cast<double>(x->f[i]) : x->g[i];
                acc->g[off] += v * v;
                for (size_t d = rank; d-- > 0;) {
                    if (++idx[d] < x->shape[d]) {
                        off += st[d];
                        break;
                    }
                    off -= st[d] * static_cast<size_t>(idx[d] - 1);
                    idx[d] = 0;
                }
            }
            for (double & v : acc->g) v = std::sqrt(v);
            return cast(acc, x->dt);
        }
        throw EvalError(Error::deterministic("recipe: op " + op + "() cannot be evaluated"));
    }

    // One palettized weight (lut_indices / lut_values over the same let and
    // arguments): computed once, kept until both of its blobs are written.
    struct Palette {
        std::string key;
        palettize::Result result;
        bool indices_done = false;
        bool values_done = false;
        uint64_t bytes = 0;
    };

    static std::string palette_key(const Expr & e, int64_t channels) {
        const int64_t group = static_cast<int64_t>(e.args[2]->number);
        return e.args[0]->text + "|" + std::to_string(static_cast<int64_t>(e.args[1]->number)) + "|" +
               std::to_string(group == 0 ? channels : group) + "|" +
               std::to_string(static_cast<int64_t>(e.args[3]->number));
    }

    Palette & palette(const Expr & e) {
        const int axis = static_cast<int>(e.args[3]->number);
        V x = eval(*e.args[0]);
        const int64_t channels = x->shape[static_cast<size_t>(axis)];
        const std::string key = palette_key(e, channels);
        auto found = palettes_.find(key);
        if (found != palettes_.end()) return found->second;
        if (x->dt != DType::f32) {
            throw EvalError(Error::deterministic("recipe:" + std::to_string(e.line) + ": " + e.text +
                                                 "() needs f32 values"));
        }
        palettize::Geometry g;
        g.shape = x->shape;
        g.axis = axis;
        g.group = static_cast<int64_t>(e.args[2]->number);
        g.nbits = static_cast<int>(e.args[1]->number);
        std::vector<uint16_t> half(x->f.size());
        const uint64_t half_bytes = half.size() * sizeof(uint16_t);
        tracker.alloc(half_bytes);
        for (size_t i = 0; i < half.size(); ++i) {
            const float v = x->f[i];
            const uint16_t h = f32_to_f16(v);
            if (!std::isfinite(v) || !finite16(h)) {
                tracker.release(half_bytes);
                throw EvalError(Error::deterministic("recipe:" + std::to_string(e.line) +
                                                     ": non-finite fp16 weight at element " + std::to_string(i) +
                                                     " of a palettized weight"));
            }
            half[i] = h;
        }
        // The result (an index per element and each group's LUT) is
        // allocated before the clustering and kept until both blobs are
        // written; the workers' buffers (at most one group's distinct values
        // each) live through run(). The charge is MAX_THREADS workers (fewer
        // for fewer groups) whatever this host runs, so the peak a template
        // records does not depend on the host that extracted it.
        const uint64_t palette_size = uint64_t{1} << g.nbits;
        const size_t size = static_cast<size_t>(g.group == 0 ? channels : g.group);
        const uint64_t groups = size == 0 ? 0 : static_cast<uint64_t>(channels) / size;
        const uint64_t group_values = std::min<uint64_t>(half.size() / static_cast<size_t>(channels) * size, 65536);
        Palette p;
        p.bytes = half.size() + groups * palette_size * sizeof(uint16_t);
        tracker.alloc(p.bytes);
        const uint64_t workers = std::max<uint64_t>(1, std::min<uint64_t>(palettize::MAX_THREADS, groups));
        const uint64_t work = workers * palettize::worker_bytes(group_values, palette_size);
        tracker.alloc(work);
        const Stop none;
        Error pe = palettize::run(half.data(), g, lut_threads(), p.result, stop ? *stop : none);
        tracker.release(work);
        tracker.release(half_bytes);
        if (!pe.ok()) {
            tracker.release(p.bytes);
            if (pe.cls == ErrorClass::deterministic) {
                pe.message = "recipe:" + std::to_string(e.line) + ": " + pe.message;
            }
            throw EvalError(pe);
        }
        p.key = key;
        return palettes_.emplace(key, std::move(p)).first->second;
    }

    // Frees a palette once both of its blobs are written (`p` dangles after).
    void release_if_done(Palette & p) {
        if (!p.indices_done || !p.values_done) return;
        tracker.release(p.bytes);
        palettes_.erase(std::string(p.key));
    }

    // Threads of one palettization: half the host's, 1 to MAX_THREADS.
    static unsigned lut_threads() {
        const unsigned hw = std::thread::hardware_concurrency();
        return std::max(1u, std::min(palettize::MAX_THREADS, hw / 2));
    }

    V provided(const Expr & e) {
        ProvidedCall call;
        call.key = e.args[0]->text;
        call.shape = e.shape;
        call.line = e.line;
        for (const ExprP & d : e.args[1]->args) {
            (d->text == "t" ? call.tensors : call.meta).push_back(d->args[0]->text);
        }
        const ProvidedFn fn = find_provided_fn(call.key);
        if (fn == nullptr) {
            throw EvalError(Error::deterministic("recipe:" + std::to_string(e.line) + ": provided(\"" + call.key +
                                                 "\") has no implementation in this library"));
        }
        V o = fresh();
        o->dt = DType::f32;
        o->shape = e.shape;
        DependencySource deps(src_, call, obs_);
        Error err = fn(deps, call, o->f);
        if (!err.ok()) throw EvalError(err);
        o->account(o->f.size() * sizeof(float));
        if (o->f.size() != count_of(e.shape)) {
            throw EvalError(Error::deterministic("recipe:" + std::to_string(e.line) + ": provided(\"" + call.key +
                                                 "\") returned " + std::to_string(o->f.size()) + " values, its shape has " +
                                                 std::to_string(count_of(e.shape))));
        }
        return o;
    }

public:
    // A patch str line's bytes: meta_s(key), exactly `count` bytes long.
    std::vector<uint8_t> str_bytes(const Item & it) {
        const std::string & key = it.expr->args[0]->text;
        uint32_t type = 0;
        std::vector<uint8_t> bytes;
        std::optional<std::string> v;
        if (src_.meta_canonical(key, type, bytes)) v = meta_string(type, bytes);
        if (!v) {
            throw EvalError(Error::deterministic("recipe:" + std::to_string(it.line) + ": metadata " + key +
                                                 " is absent or not a string"));
        }
        if (v->size() != it.count) {
            throw EvalError(Error::deterministic("recipe:" + std::to_string(it.line) + ": meta_s(\"" + key + "\") is " +
                                                 std::to_string(v->size()) + " bytes, the patch holds " +
                                                 std::to_string(it.count)));
        }
        return std::vector<uint8_t>(v->begin(), v->end());
    }

private:

    const Recipe & r_;
    TensorSource & src_;
    const ReadObserver & obs_;
    Item::Kind driver_;
    std::map<std::string, const Item *> lets_;
    std::map<std::string, V> cache_;
    std::map<std::string, size_t> last_use_;
    std::map<std::string, Palette> palettes_;
};

uint32_t unpack_index(const uint8_t * p, uint64_t e, uint32_t bits) {
    uint32_t v = 0;
    const uint64_t bit = e * bits;
    for (uint32_t b = 0; b < bits; ++b) {
        const uint64_t at = bit + b;
        v |= static_cast<uint32_t>((p[at >> 3] >> (at & 7)) & 1u) << b;
    }
    return v;
}

void check_lut_pairs(const Recipe & r, const uint8_t * ours, const uint8_t * ref,
                     const std::vector<milblob::Entry> & oi, TensorSource * src, std::vector<BlobCheck> & blobs) {
    struct Pair {
        size_t indices = SIZE_MAX;
        size_t values = SIZE_MAX;
        const Item * idx = nullptr;
        const Item * val = nullptr;
    };
    std::map<std::string, Pair> pairs;
    size_t bi = 0;
    for (const Item & it : r.items) {
        if (it.kind != Item::Kind::blob) continue;
        if (it.lut == LutPart::indices) pairs[it.lut_key].indices = bi, pairs[it.lut_key].idx = &it;
        if (it.lut == LutPart::values) pairs[it.lut_key].values = bi, pairs[it.lut_key].val = &it;
        ++bi;
    }
    const ReadObserver none;
    std::unique_ptr<Interp> in;
    for (auto & [key, p] : pairs) {
        BlobCheck & a = blobs[p.indices];
        BlobCheck & b = blobs[p.values];
        if (!a.layout.empty() || !b.layout.empty() || p.indices >= oi.size() || p.values >= oi.size()) continue;
        const Expr & lv = *p.val->expr->args[0];  // f16(lut_values(x, nbits, group, axis))
        const std::vector<int64_t> & shape = p.idx->expr->shape;
        const uint32_t bits = static_cast<uint32_t>(lv.args[1]->number);
        const size_t axis = static_cast<size_t>(lv.args[3]->number);
        const uint64_t channels = static_cast<uint64_t>(shape[axis]);
        const uint64_t size = lv.args[2]->number == 0 ? channels : static_cast<uint64_t>(lv.args[2]->number);
        const uint64_t groups = channels / size;
        const uint64_t palette = uint64_t{1} << bits;
        uint64_t inner = 1;
        for (size_t d = axis + 1; d < shape.size(); ++d) inner *= static_cast<uint64_t>(shape[d]);
        const uint64_t n = p.idx->count;
        const uint8_t * oidx = ours + oi[p.indices].data_offset;
        const uint8_t * ridx = ref + oi[p.indices].data_offset;
        const uint8_t * olut = ours + oi[p.values].data_offset;
        const uint8_t * rlut = ref + oi[p.values].data_offset;
        auto group_of = [&](uint64_t e) { return ((e / inner) % channels) / size; };
        std::vector<bool> differs(groups, false);
        for (uint64_t g = 0; g < groups; ++g) {
            differs[g] = std::memcmp(olut + 2 * g * palette, rlut + 2 * g * palette, 2 * palette) != 0;
        }
        for (uint64_t e = 0; e < n; ++e) {
            if (unpack_index(oidx, e, bits) != unpack_index(ridx, e, bits)) differs[group_of(e)] = true;
        }
        const uint64_t differing = static_cast<uint64_t>(std::count(differs.begin(), differs.end(), true));
        bool pass = differing == 0;
        double worst = 0.0;
        std::string note;
        if (!pass && src == nullptr) {
            note = "groups differ: the SSE rule needs the source weight (--gguf)";
        } else if (!pass) {
            // The fp16 weight both sides palettized, and each differing
            // group's reconstruction error on either side.
            try {
                if (!in) in = std::make_unique<Interp>(r, *src, none);
                Expr x;
                x.kind = Expr::Kind::name;
                x.text = lv.args[0]->text;
                V w = in->eval(x);
                std::vector<double> sse_ours(groups, 0.0), sse_ref(groups, 0.0);
                for (uint64_t e = 0; e < n; ++e) {
                    const uint64_t g = group_of(e);
                    if (!differs[g]) continue;
                    const double v = f16_to_f32(f32_to_f16(w->f[e]));
                    uint16_t ho, hr;
                    std::memcpy(&ho, olut + 2 * (g * palette + unpack_index(oidx, e, bits)), 2);
                    std::memcpy(&hr, rlut + 2 * (g * palette + unpack_index(ridx, e, bits)), 2);
                    const double dO = f16_to_f32(ho) - v, dR = f16_to_f32(hr) - v;
                    sse_ours[g] += dO * dO;
                    sse_ref[g] += dR * dR;
                }
                in->forget_all();
                pass = true;
                for (uint64_t g = 0; g < groups; ++g) {
                    if (!differs[g]) continue;
                    const double ratio = sse_ref[g] > 0 ? sse_ours[g] / sse_ref[g] : (sse_ours[g] > 0 ? INFINITY : 1.0);
                    worst = std::max(worst, ratio);
                    if (!(sse_ours[g] <= sse_ref[g] * (1.0 + LUT_SSE_RTOL) + LUT_SSE_ATOL)) pass = false;
                }
            } catch (const EvalError & e) {
                pass = false;
                note = "source: " + e.err.message;
            }
        }
        for (BlobCheck * c : {&a, &b}) {
            c->lut_groups = groups;
            c->lut_groups_differing = differing;
            c->lut_worst_ratio = worst;
            c->lut_note = note;
            c->cmp.pass = pass;
        }
    }
}

}  // namespace

Error evaluate(const Recipe & r, TensorSource & src, const std::function<Error(const BlobOut &)> & sink,
               EvalStats * stats, const ReadObserver & observer, const Stop & stop) {
    Interp in(r, src, observer);
    in.stop = &stop;
    in.plan_liveness();
    size_t b = 0;
    Error result;
    try {
        for (const Item & it : r.items) {
            if (it.kind != Item::Kind::blob) continue;
            // An exception from `stop` here is reported as palettize::run
            // reports one from a group's question.
            bool stopping = false;
            try {
                stopping = stop && stop();
            } catch (...) {
                result = failed::exception_error(std::current_exception(), "recipe: stop");
                break;
            }
            if (stopping) {
                result = Error::transient("recipe: stopped", failed::ERROR_DOMAIN, failed::INTERRUPTED);
                break;
            }
            std::vector<uint8_t> bytes = in.blob_bytes(it, in.tracker);
            BlobOut out;
            out.offset = it.offset;
            out.dtype = it.dtype;
            out.count = it.count;
            out.data = bytes.data();
            out.bytes = bytes.size();
            out.ulp = it.ulp;
            out.lut = it.lut;
            out.line = it.line;
            Error e = sink(out);
            in.tracker.release(bytes.size());
            if (!e.ok()) {
                result = e;
                break;
            }
            in.free_after(b);
            ++b;
        }
    } catch (const EvalError & e) {
        result = e.err;
    } catch (const std::bad_alloc &) {
        result = Error::transient("recipe: out of memory", "qvac.coreml", 12 /* ENOMEM */);
    }
    if (stats) {
        stats->peak_bytes = in.tracker.peak;
        stats->tensors_read = in.tensors_read;
    }
    return result;
}

Error evaluate_patches(const Recipe & r, TensorSource & src, const std::function<Error(const PatchOut &)> & sink,
                       const ReadObserver & observer, EvalStats * stats) {
    Interp in(r, src, observer, Item::Kind::patch);
    in.plan_liveness();
    struct Report {
        Interp & in;
        EvalStats * stats;
        ~Report() {
            if (stats) {
                stats->peak_bytes = in.tracker.peak;
                stats->tensors_read = in.tensors_read;
            }
        }
    } report{in, stats};
    size_t p = 0;
    try {
        for (const Item & it : r.items) {
            if (it.kind != Item::Kind::patch) continue;
            std::vector<uint8_t> bytes = it.str ? in.str_bytes(it) : in.blob_bytes(it, in.tracker);
            if (it.str) in.tracker.alloc(bytes.size());
            PatchOut out;
            out.offset = it.offset;
            out.dtype = it.dtype;
            out.str = it.str;
            out.count = it.count;
            out.data = bytes.data();
            out.bytes = bytes.size();
            out.line = it.line;
            Error e = sink(out);
            in.tracker.release(bytes.size());
            if (!e.ok()) return e;
            in.free_after(p);
            ++p;
        }
    } catch (const EvalError & e) {
        return e.err;
    } catch (const std::bad_alloc &) {
        return Error::transient("recipe: out of memory", "qvac.coreml", 12 /* ENOMEM */);
    }
    return {};
}

Error patched_spec(const Recipe & r, TensorSource & src, const uint8_t * spec, size_t spec_size,
                   std::vector<uint8_t> & out, const ReadObserver & observer, EvalStats * stats) {
    out.assign(spec, spec + spec_size);
    struct Report {
        EvalStats * stats;
        size_t spec_size;
        ~Report() {
            if (stats) stats->peak_bytes += spec_size;  // the copy is live through the pass
        }
    } report{stats, spec_size};
    return evaluate_patches(
        r, src,
        [&](const PatchOut & p) -> Error {
            if (p.offset > out.size() || p.bytes > out.size() - p.offset) {
                return Error::deterministic("recipe:" + std::to_string(p.line) + ": patch outside the spec");
            }
            std::memcpy(out.data() + p.offset, p.data, p.bytes);
            return {};
        },
        observer, stats);
}

}  // namespace recipe
}  // namespace QVAC_COREML_NS
