#include "../src/llama-coreml-ffn-export.h"
#include "llama-coreml-ffn-templates.inc"

#include <cstdio>

static void check(bool ok, const char * message) {
    if (!ok) { throw std::runtime_error(message); }
}

static void test_biased_swiglu_export(const std::filesystem::path & dir, const otf_layer & weights) {
    otf_template t;
    t.channels = 2;
    t.hidden = 2;
    t.program = {1};
    t.manifest = "{}";
    t.blobs = {
        { 64, 1, 8, "up",    "data", 0, 2, 2, 2},
        {192, 1, 4, "upb",   "data", 0, 2, 2, 1},
        {320, 1, 8, "gate",  "data", 0, 2, 2, 2},
        {448, 1, 4, "gateb", "data", 0, 2, 2, 1},
        {576, 1, 8, "down",  "data", 0, 2, 2, 2},
    };
    otf_write_package(t, weights, 2, dir);
    std::ifstream file(dir / "Data/com.apple.CoreML/weights/weight.bin", std::ios::binary);
    const std::vector<char> bytes((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
    check(bytes.size() == 704, "biased SwiGLU blob layout");
    const _Float16 up[] = {24, 25, 26, 27}, up_bias[] = {-2, -1};
    const _Float16 gate[] = {14, 15, 16, 17}, gate_bias[] = {3, 4}, down[] = {32, 33, 36, 37};
    check(memcmp(bytes.data() + 128, up, sizeof(up)) == 0, "Cohere up weights");
    check(memcmp(bytes.data() + 256, up_bias, sizeof(up_bias)) == 0, "Cohere up bias");
    check(memcmp(bytes.data() + 384, gate, sizeof(gate)) == 0, "Cohere gate weights without scaling");
    check(memcmp(bytes.data() + 512, gate_bias, sizeof(gate_bias)) == 0, "Cohere gate bias");
    check(memcmp(bytes.data() + 640, down, sizeof(down)) == 0, "Cohere down weights");
}

int main() {
    try {
        const _Float16 weights[] = {-2, 0, 2, 1, 0, 0, 0, 0};
        int8_t q[8], scaled[8];
        _Float16 scale[2], half_scale[2];
        otf_quantize(weights, 4, 2, 4, 1, q, scale);
        check(q[0] == -127 && q[1] == 0 && q[2] == 127 && q[3] == 64, "symmetric quantization and round-to-even");
        check(scale[1] == 0 && q[4] == 0 && q[7] == 0, "zero weight channel");
        otf_quantize(weights, 4, 2, 4, 0.5f, scaled, half_scale);
        check(memcmp(q, scaled, sizeof(q)) == 0 && half_scale[0] == _Float16(float(scale[0]) * 0.5f), "folded gate scaling");
        const _Float16 bad[] = {_Float16(INFINITY)};
        bool rejected = false;
        try { otf_quantize(bad, 1, 1, 1, 1, q, scale); } catch (const std::runtime_error &) { rejected = true; }
        check(rejected, "non-finite weights must be rejected");
        for (auto entry : {std::make_pair(ffn_4608_layout_txt, sizeof(ffn_4608_layout_txt)),
                           std::make_pair(ffn_6144_layout_txt, sizeof(ffn_6144_layout_txt))}) {
            std::istringstream layout(std::string(reinterpret_cast<const char *>(entry.first), entry.second));
            otf_template t;
            t.parse(layout);
            check(t.hidden == 5120 && (t.channels == 4608 || t.channels == 6144), "embedded template dimensions");
            uint64_t next = 64;
            for (const auto & blob : t.blobs) {
                check(blob.offset == next, "embedded blob alignment");
                next += 64 + blob.size;
                next += (64 - next % 64) % 64;
            }
            layout.clear();
            layout.seekg(0);
            t.parse(layout);
            check(t.blobs.size() < 32, "template parsing must replace previous state");
        }
        const auto dir = std::filesystem::current_path() / ("coreml-ffn-export-test-" + std::to_string(getpid()));
        struct cleanup { std::filesystem::path path; ~cleanup() { std::filesystem::remove_all(path); } } cleanup{dir};
        otf_template t;
        t.channels = 2;
        t.hidden = 4;
        t.program = {1, 2, 3};
        t.manifest = "{}";
        t.blobs = {{64, 4, 8, "up", "data", 0, 2, 2, 4}, {192, 1, 4, "up", "scale", 0, 2, 2, 1}};
        otf_layer layer;
        layer.hidden = 4;
        layer.inter = 2;
        layer.up.assign(weights, weights + 8);
        otf_write_package(t, layer, 0, dir);
        std::ifstream input(dir / "Data/com.apple.CoreML/weights/weight.bin", std::ios::binary);
        std::vector<char> bytes((std::istreambuf_iterator<char>(input)), std::istreambuf_iterator<char>());
        check(bytes.size() == 320 && memcmp(bytes.data() + 128, q, 8) == 0, "package weight bytes");
        check(memcmp(bytes.data() + 256, scale, 4) == 0, "package scale bytes");
        // non-gated FFN with FP16 weights and an up bias (mtmd vision encoders), channels [2, 4) of 4
        otf_template f16;
        f16.channels = 2;
        f16.hidden = 2;
        f16.program = {1};
        f16.manifest = "{}";
        f16.blobs = {{64, 1, 8, "up", "data", 0, 2, 2, 2}, {192, 1, 4, "upb", "data", 0, 2, 2, 1}, {320, 1, 8, "down", "data", 0, 2, 2, 2}};
        otf_layer vision;
        vision.hidden = 2;
        vision.inter = 4;
        vision.up = {1, 2, 3, 4, 5, 6, 7, 8};
        vision.up_bias = {-1, -2, -3, -4};
        vision.down = {10, 11, 12, 13, 20, 21, 22, 23};
        otf_write_package(f16, vision, 2, dir / "f16");
        std::ifstream f16_input(dir / "f16/Data/com.apple.CoreML/weights/weight.bin", std::ios::binary);
        std::vector<char> f16_bytes((std::istreambuf_iterator<char>(f16_input)), std::istreambuf_iterator<char>());
        const _Float16 up_rows[] = {5, 6, 7, 8}, bias[] = {-3, -4}, down_cols[] = {12, 13, 22, 23};
        check(f16_bytes.size() == 448 && memcmp(f16_bytes.data() + 128, up_rows, 8) == 0, "FP16 up rows of the channel range");
        check(memcmp(f16_bytes.data() + 256, bias, 4) == 0, "FP16 up bias of the channel range");
        check(memcmp(f16_bytes.data() + 384, down_cols, 8) == 0, "FP16 down columns of the channel range");
        for (_Float16 * value : {&vision.up[4], &vision.up_bias[2], &vision.down[3]}) {
            const _Float16 saved = *value;
            *value = _Float16(INFINITY);
            bool rejected_f16 = false;
            try { otf_write_package(f16, vision, 2, dir / "f16-inf"); } catch (const std::runtime_error &) { rejected_f16 = true; }
            check(rejected_f16, "non-finite FP16 weights and up biases must be rejected");
            *value = saved;
        }

        // otf_layer::read from a GGUF: gated text FFN (blk.), non-gated vision FFN with an up bias (v.blk.)
        const auto gguf_path = dir / "ffn.gguf";
        {
            ggml_init_params ip = {64 * 1024, nullptr, false};
            std::unique_ptr<ggml_context, decltype(&ggml_free)> meta(ggml_init(ip), ggml_free);
            std::unique_ptr<gguf_context, decltype(&gguf_free)> gguf(gguf_init_empty(), gguf_free);
            auto add = [&](const char * name, ggml_type type, int64_t ne0, int64_t ne1, float base) {
                ggml_tensor * tensor = ne1 > 1 ? ggml_new_tensor_2d(meta.get(), type, ne0, ne1) : ggml_new_tensor_1d(meta.get(), type, ne0);
                ggml_set_name(tensor, name);
                for (int64_t i = 0; i < ne0 * ne1; ++i) {
                    if (type == GGML_TYPE_F16) { ((ggml_fp16_t *) tensor->data)[i] = ggml_fp32_to_fp16(base + i); }
                    else { ((float *) tensor->data)[i] = base + i; }
                }
                gguf_add_tensor(gguf.get(), tensor);
            };
            add("blk.0.ffn_gate.weight", GGML_TYPE_F16, 2, 4, 100);
            add("blk.0.ffn_up.weight", GGML_TYPE_F16, 2, 4, 200);
            add("blk.0.ffn_down.weight", GGML_TYPE_F16, 4, 2, 300);
            add("v.blk.0.ffn_up.weight", GGML_TYPE_F16, 2, 4, 10);
            add("v.blk.0.ffn_up.bias", GGML_TYPE_F32, 4, 1, -5);
            add("v.blk.0.ffn_down.weight", GGML_TYPE_F16, 4, 2, 20);
            add("a.blk.0.ffn_up.weight", GGML_TYPE_F16, 2, 4, 20);
            add("a.blk.0.ffn_up.bias", GGML_TYPE_F32, 4, 1, -4);
            add("a.blk.0.ffn_gate.weight", GGML_TYPE_F16, 2, 4, 10);
            add("a.blk.0.ffn_gate.bias", GGML_TYPE_F32, 4, 1, 1);
            add("a.blk.0.ffn_down.weight", GGML_TYPE_F16, 4, 2, 30);
            check(gguf_write_to_file(gguf.get(), gguf_path.c_str(), false), "write the test GGUF");
        }
        otf_layer gated;
        gated.read(gguf_path.string(), 0);
        check(gated.hidden == 2 && gated.inter == 4 && gated.up_bias.empty(), "gated FFN shape");
        check(gated.gate[7] == 107 && gated.up[0] == 200 && gated.down[7] == 307, "gated FFN weights");
        otf_layer encoder;
        encoder.read(gguf_path.string(), 0, "v.blk.", false);
        check(encoder.hidden == 2 && encoder.inter == 4 && encoder.gate.empty(), "non-gated FFN shape");
        check(encoder.up[7] == 17 && encoder.up_bias.size() == 4 && encoder.up_bias[3] == -2 && encoder.down[0] == 20, "non-gated FFN weights");
        bool no_bias = false;
        try { otf_layer missing; missing.read(gguf_path.string(), 0, "blk.", false); } catch (const std::runtime_error &) { no_bias = true; }
        check(no_bias, "a non-gated FFN without an up bias must be rejected");
        otf_layer cohere;
        cohere.read(gguf_path.string(), 0, "a.blk.", true, true);
        test_biased_swiglu_export(dir / "cohere", cohere);

        // bundled vision templates against their encoders (encoder_shapes in tools/mtmd/mtmd-coreml-ffn.mm):
        // Core ML takes the last channels of each layer
        const struct { const char * dir; int hidden, ffn_channels, coreml_channels; } encoders[] = {
            {"gelu-f16-h768-c2304", 768, 3072, 2304},
            {"gelu-f16-h1024-c3072", 1024, 4096, 3072},
            {"gelu-f16-h1152-c3072", 1152, 4304, 3072},
        };
        for (const auto & e : encoders) {
            otf_template v;
            v.load(std::filesystem::path(COREML_FFN_TEMPLATE_DIR) / e.dir);
            check(v.hidden == e.hidden && v.channels == e.coreml_channels, "vision template dimensions");
            otf_layer synthetic;
            synthetic.hidden = e.hidden;
            synthetic.inter = e.ffn_channels;
            synthetic.up.assign(size_t(e.ffn_channels) * e.hidden, _Float16(0.5f));
            synthetic.up_bias.assign(e.ffn_channels, _Float16(-1));
            synthetic.down.assign(size_t(e.hidden) * e.ffn_channels, _Float16(0.25f));
            const auto package = dir / "vision" / e.dir;
            otf_write_package(v, synthetic, e.ffn_channels - e.coreml_channels, package);
            const auto & last = v.blobs.back();
            check(std::filesystem::file_size(package / "Data/com.apple.CoreML/weights/weight.bin") >= last.offset + 64 + last.size,
                "vision package size");
        }

        const auto first = otf_cache_dir(dir, (dir / "Data/com.apple.CoreML/model.mlmodel").string(), t);
        t.program[0] = 9;
        check(first != otf_cache_dir(dir, (dir / "Data/com.apple.CoreML/model.mlmodel").string(), t), "template program must invalidate cache");
        printf("Core ML FFN export contracts passed\n");
        return 0;
    } catch (const std::exception & e) { fprintf(stderr, "%s\n", e.what()); return 1; }
}
