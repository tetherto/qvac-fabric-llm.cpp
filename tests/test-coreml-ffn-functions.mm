// The 512-row "main" and 64-row "small" functions of each Qwen3.5 template must compute the same rows: export a layer of
// synthetic weights, compile it, and compare the two on the CPU (CI machines have no Neural Engine).
#include "../src/llama-coreml-ffn-export.h"
#include "llama-coreml-ffn-templates.inc"

#include <cstdio>

static void check(bool ok, const std::string & message) {
    if (!ok) { throw std::runtime_error(message); }
}

static MLModel * load(NSURL * url, NSString * function) {
    MLModelConfiguration * configuration = [[MLModelConfiguration alloc] init];
    configuration.computeUnits = MLComputeUnitsCPUOnly;
    if (@available(macOS 15.0, iOS 18.0, *)) { configuration.functionName = function; }
    NSError * failure = nil;
    MLModel * model = [MLModel modelWithContentsOfURL:url configuration:configuration error:&failure];
    check(model != nil, std::string("load ") + function.UTF8String + ": " + (failure ? failure.localizedDescription.UTF8String : ""));
    return model;
}

static std::vector<float> predict(MLModel * model, std::vector<float> & x, int n, int hidden) {
    NSError * failure = nil;
    MLMultiArray * input = [[MLMultiArray alloc] initWithDataPointer:x.data() shape:@[@(n), @(hidden)]
        dataType:MLMultiArrayDataTypeFloat32 strides:@[@(hidden), @1] deallocator:nil error:&failure];
    check(input != nil, "input binding");
    MLDictionaryFeatureProvider * features = [[MLDictionaryFeatureProvider alloc] initWithDictionary:@{@"x": input} error:&failure];
    id<MLFeatureProvider> result = [model predictionFromFeatures:features error:&failure];
    check(result != nil, std::string("prediction: ") + (failure ? failure.localizedDescription.UTF8String : ""));
    MLMultiArray * y = [result featureValueForName:@"y"].multiArrayValue;
    check(y && y.dataType == MLMultiArrayDataTypeFloat32 && y.shape.count == 2 && y.shape[0].intValue == n &&
        y.shape[1].intValue == hidden, "output shape");
    const float * data = static_cast<const float *>(y.dataPointer);
    const size_t s0 = y.strides[0].unsignedLongLongValue, s1 = y.strides[1].unsignedLongLongValue;
    std::vector<float> out(size_t(n) * hidden);
    for (int r = 0; r < n; ++r) {
        for (int c = 0; c < hidden; ++c) { out[size_t(r) * hidden + c] = data[r * s0 + c * s1]; }
    }
    return out;
}

int main() {
    if (@available(macOS 15.0, iOS 18.0, *)) {} else {
        printf("multifunction Core ML models need macOS 15; skipped\n");
        return 77;
    }
    @autoreleasepool {
        const auto dir = std::filesystem::current_path() / ("coreml-ffn-functions-test-" + std::to_string(getpid()));
        struct cleanup { std::filesystem::path path; ~cleanup() { std::filesystem::remove_all(path); } } cleanup{dir};
        try {
            const struct { const char * name; const unsigned char * program; size_t program_size; const unsigned char * manifest;
                           size_t manifest_size; const unsigned char * layout; size_t layout_size; } templates[] = {
#define FFN_TEMPLATE(C) {#C, ffn_##C##_model_mlmodel, sizeof(ffn_##C##_model_mlmodel), ffn_##C##_Manifest_json, \
    sizeof(ffn_##C##_Manifest_json), ffn_##C##_layout_txt, sizeof(ffn_##C##_layout_txt)}
                FFN_TEMPLATE(h1024_c2560), FFN_TEMPLATE(h2048_c2048), FFN_TEMPLATE(h2048_c3072), FFN_TEMPLATE(h2048_c4096),
                FFN_TEMPLATE(h2560_c6144), FFN_TEMPLATE(h2560_c6656), FFN_TEMPLATE(h4096_c8192),
#undef FFN_TEMPLATE
            };
            uint32_t seed = 1;
            auto uniform = [&seed](float scale) {
                seed = seed * 1664525u + 1013904223u;
                return scale * (float(seed >> 8) / float(1u << 23) - 1.0f);
            };
            for (const auto & e : templates) {
                otf_template t;
                t.dir = e.name;
                t.program.assign(e.program, e.program + e.program_size);
                t.manifest.assign(reinterpret_cast<const char *>(e.manifest), e.manifest_size);
                t.layout_text.assign(reinterpret_cast<const char *>(e.layout), e.layout_size);
                std::istringstream layout(t.layout_text);
                t.parse(layout);
                const int hidden = int(t.hidden);
                otf_layer weights;
                weights.hidden = t.hidden;
                weights.inter = t.channels;
                for (auto * w : {&weights.gate, &weights.up, &weights.down}) {
                    w->resize(size_t(t.channels) * t.hidden);
                    for (auto & v : *w) { v = _Float16(uniform(0.05f)); }
                }
                double exported, compiled;
                NSURL * url = otf_compiled(t, dir / e.name, 0, 0, [&]() -> const otf_layer & { return weights; }, exported, compiled);
                std::vector<float> x(size_t(512) * hidden);
                for (auto & v : x) { v = uniform(1.0f); }
                std::vector<float> head(x.begin(), x.begin() + size_t(64) * hidden);
                const auto large = predict(load(url, @"main"), x, 512, hidden);
                const auto small = predict(load(url, @"small"), head, 64, hidden);
                float amax = 0, diff = 0;
                for (size_t i = 0; i < small.size(); ++i) {
                    amax = std::max(amax, std::fabs(large[i]));
                    diff = std::max(diff, std::fabs(large[i] - small[i]));
                }
                printf("%s: max |main| %.4f, max |main - small| %.6f\n", e.name, amax, diff);
                check(amax > 0.01f, std::string(e.name) + ": main output is all zero");
                check(diff <= 1e-2f * amax, std::string(e.name) + ": small differs from main");
                std::filesystem::remove_all(dir / e.name);
            }
            printf("Core ML FFN main and small functions match\n");
            return 0;
        } catch (const std::exception & e) { fprintf(stderr, "%s\n", e.what()); return 1; }
    }
}
