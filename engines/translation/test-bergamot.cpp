#include "bergamot-ggml.h"
#include "ggml-backend.h"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <initializer_list>
#include <iterator>
#include <map>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {

using namespace fabric::marian;

constexpr uint64_t type_i8 = 0x0101;
constexpr uint64_t type_f32 = 0x0404;
constexpr uint64_t type_intgemm8 = 0x4101;
constexpr uint32_t width = 4;
constexpr uint32_t vocab = 4;
constexpr char first_weight[] = "encoder_l1_self_Wq";
constexpr char first_scale[] = "encoder_l1_self_Wq_QuantMultA";

struct item {
    uint64_t type;
    std::vector<uint32_t> shape;
    std::vector<uint8_t> data;
};

using items = std::map<std::string, item>;

void append_le(std::vector<uint8_t> & target, uint64_t value, size_t width_bytes) {
    for (size_t i = 0; i < width_bytes; ++i) {
        target.push_back(static_cast<uint8_t>(value >> (8 * i)));
    }
}

void append_f32(std::vector<uint8_t> & target, float value) {
    uint32_t bits;
    std::memcpy(&bits, &value, sizeof(bits));
    append_le(target, bits, sizeof(bits));
}

item floats(std::vector<uint32_t> shape, std::initializer_list<float> values) {
    item result { type_f32, std::move(shape), {} };
    for (const float value : values) {
        append_f32(result.data, value);
    }
    return result;
}

item intgemm(std::vector<uint32_t> shape, size_t elements, float multiplier, uint8_t value = 0) {
    item result { type_intgemm8, std::move(shape), std::vector<uint8_t>(elements, value) };
    append_f32(result.data, multiplier);
    return result;
}

items checkpoint_items() {
    constexpr char config[] =
        "type: transformer\n"
        "transformer-decoder-autoreg: rnn\n"
        "dec-cell: ssru\n"
        "transformer-ffn-depth: 2\n"
        "transformer-decoder-ffn-depth: 0\n"
        "transformer-preprocess: ''\n"
        "transformer-postprocess: dan\n"
        "transformer-postprocess-emb: d\n"
        "transformer-postprocess-top: ''\n"
        "transformer-train-position-embeddings: false\n"
        "tied-embeddings-all: true\n"
        "transformer-tied-layers: []\n"
        "layer-normalization: false\n"
        "transformer-pool: false\n"
        "transformer-no-affine: false\n"
        "transformer-no-projection: false\n"
        "transformer-no-bias: false\n"
        "output-omit-bias: false\n"
        "right-left: false\n"
        "lemma-dim-emb: 0\n"
        "transformer-ffn-activation: relu\n"
        "enc-depth: 1\n"
        "dec-depth: 1\n"
        "transformer-dim-ffn: 4\n"
        "transformer-heads: 2\n"
        "dim-emb: 4\n";

    items result;
    result["special:model.yml"] = { type_i8, { sizeof(config) }, { std::begin(config), std::end(config) } };
    auto projection = [&](const std::string & weight, const std::string & bias) {
        result[weight] = intgemm({ width, width }, width * width, 1.0f);
        result[weight + "_QuantMultA"] = floats({ 1, 1 }, { 1.0f });
        if (!bias.empty()) {
            result[bias] = floats({ 1, width }, { 0, 0, 0, 0 });
        }
    };
    auto norm = [&](const std::string & prefix) {
        result[prefix + "_ln_scale"] = floats({ 1, width }, { 1, 1, 1, 1 });
        result[prefix + "_ln_bias"] = floats({ 1, width }, { 0, 0, 0, 0 });
    };
    for (const std::string prefix : { "encoder_l1_self", "decoder_l1_context" }) {
        for (const char part : { 'q', 'k', 'v', 'o' }) {
            projection(prefix + "_W" + part, prefix + "_b" + part);
        }
        norm(prefix + "_Wo");
    }
    for (const std::string prefix : { "encoder_l1_ffn", "decoder_l1_ffn" }) {
        projection(prefix + "_W1", prefix + "_b1");
        projection(prefix + "_W2", prefix + "_b2");
        norm(prefix + "_ffn");
    }
    projection("decoder_l1_rnn_W", "");
    projection("decoder_l1_rnn_Wf", "decoder_l1_rnn_bf");
    norm("decoder_l1_rnn_ffn");
    result["Wemb"] = intgemm({ vocab, width }, vocab * width, 1.0f);
    result["Wemb_QuantMultA"] = intgemm({ 1, 1 }, 1, 1.0f, 1);
    result["decoder_ff_logit_out_b"] = floats({ 1, vocab }, { 0, 1, -1, 0 });
    return result;
}

void write_checkpoint(const std::filesystem::path & path, const items & checkpoint) {
    std::vector<uint8_t> bytes;
    append_le(bytes, 1, 8);
    append_le(bytes, checkpoint.size(), 8);
    for (const auto & [name, entry] : checkpoint) {
        append_le(bytes, name.size() + 1, 8);
        append_le(bytes, entry.type, 8);
        append_le(bytes, entry.shape.size(), 8);
        append_le(bytes, entry.data.size(), 8);
    }
    for (const auto & [name, entry] : checkpoint) {
        bytes.insert(bytes.end(), name.begin(), name.end());
        bytes.push_back(0);
    }
    for (const auto & [name, entry] : checkpoint) {
        for (const auto dim : entry.shape) {
            append_le(bytes, dim, 4);
        }
    }
    append_le(bytes, 0, 8);
    for (const auto & [name, entry] : checkpoint) {
        bytes.insert(bytes.end(), entry.data.begin(), entry.data.end());
    }
    std::ofstream out(path, std::ios::binary);
    if (!out.write(reinterpret_cast<const char *>(bytes.data()), static_cast<std::streamsize>(bytes.size()))) {
        throw std::runtime_error("cannot write Bergamot test checkpoint");
    }
}

bool rejects(const std::filesystem::path & path, const items & checkpoint, std::string_view expected, bool unsupported = false) {
    write_checkpoint(path, checkpoint);
    try {
        bergamot_model model(path);
    } catch (const bergamot_unsupported & error) {
        if (unsupported && std::string_view(error.what()).find(expected) != std::string_view::npos) {
            return true;
        }
        std::fprintf(stderr, "Unexpected fallback: %s\n", error.what());
        return false;
    } catch (const std::runtime_error & error) {
        if (!unsupported && std::string_view(error.what()).find(expected) != std::string_view::npos) {
            return true;
        }
        std::fprintf(stderr, "Unexpected load error: %s\n", error.what());
        return false;
    }
    std::fprintf(stderr, "Checkpoint unexpectedly loaded: %.*s\n", int(expected.size()), expected.data());
    return false;
}

bool run(const std::filesystem::path & path) {
    const auto valid = checkpoint_items();
    write_checkpoint(path, valid);
    {
        bergamot_model model(path);
        bergamot_decode_options options;
        options.max_length_factor = 1.2f;
        options.eos = 2;
        options.unk = 3;
        if (model.translate({ 1, 1, 1, 1, 2 }, options) != std::vector<int32_t>(6, 1)) {
            std::fprintf(stderr, "Expected six decode steps without EOS\n");
            return false;
        }
    }

    auto checkpoint = valid;
    checkpoint["Wemb"] = { type_f32, { vocab, width }, std::vector<uint8_t>(vocab * width * sizeof(float)) };
    if (!rejects(path, checkpoint, "F32 tied embeddings", true)) {
        return false;
    }
    checkpoint["Wemb"].shape = { vocab, 1 };
    if (!rejects(path, checkpoint, "invalid Bergamot tied embedding")) {
        return false;
    }
    checkpoint["Wemb"] = floats({ vocab, width }, { 0 });
    if (!rejects(path, checkpoint, "truncated Bergamot checkpoint tensor")) {
        return false;
    }
    checkpoint = valid;
    checkpoint[first_scale] = floats({ 1, 2 }, { 1, 1 });
    if (!rejects(path, checkpoint, first_scale)) {
        return false;
    }
    checkpoint[first_scale] = intgemm({ 1, 1 }, 1, 1.0f, 1);
    if (!rejects(path, checkpoint, first_scale)) {
        return false;
    }

    for (const float multiplier : { 1e30f, 1e-22f, 1e-19f }) {
        checkpoint = valid;
        checkpoint[first_weight] = intgemm({ width, width }, width * width, multiplier);
        checkpoint[first_scale] = floats({ 1, 1 }, { multiplier });
        if (!rejects(path, checkpoint, first_weight)) {
            return false;
        }
    }

    checkpoint = valid;
    checkpoint[first_weight] = intgemm({ width, width }, width * width, 1e-17f, 127);
    checkpoint[first_scale] = floats({ 1, 1 }, { 1e-17f });
    return rejects(path, checkpoint, first_weight);
}

}

int main(int argc, char ** argv) {
    if (argc != 2) {
        return 2;
    }
    const std::filesystem::path path(argv[1]);
    ggml_backend_load_all();
    bool ok = false;
    try {
        ok = run(path);
    } catch (const std::exception & error) {
        std::fprintf(stderr, "%s\n", error.what());
    }
    std::error_code error;
    std::filesystem::remove(path, error);
    return ok ? 0 : 1;
}
