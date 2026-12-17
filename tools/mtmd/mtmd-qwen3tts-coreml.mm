#include "mtmd-qwen3tts-coreml.h"

#include "mtmd-subcontext.h"
#include "hash/hash.h"

#import <CoreML/CoreML.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <mutex>
#include <numeric>
#include <stdexcept>

namespace {

NSString * const contract_key = @"qwen3tts_code_predictor_contract";
NSString * const fingerprint_key = @"qwen3tts_mmproj_sha256";
NSString * const contract_version = @"2";
NSString * const prefix_key = @"prefix";
NSString * const head_index_key = @"head_index";
NSString * const logits_key = @"logits";

void require(bool valid, const char * message, NSError * failure = nil) {
    if (!valid) {
        throw std::runtime_error(failure ? failure.localizedDescription.UTF8String : message);
    }
}

bool contains_ane(NSArray<id<MLComputeDeviceProtocol>> * devices) {
    for (id<MLComputeDeviceProtocol> device in devices) {
        if ([device isKindOfClass:MLNeuralEngineComputeDevice.class]) {
            return true;
        }
    }
    return false;
}

bool has_shape(MLMultiArray * array, NSArray<NSNumber *> * shape) {
    return array && array.dataType == MLMultiArrayDataTypeFloat32 && [array.shape isEqualToArray:shape];
}

bool has_feature(NSDictionary<NSString *, MLFeatureDescription *> * features,
                 NSString * name, NSArray<NSNumber *> * shape,
                 MLMultiArrayDataType type = MLMultiArrayDataTypeFloat32) {
    MLFeatureDescription * feature = features[name];
    return feature.type == MLFeatureTypeMultiArray &&
           feature.multiArrayConstraint.dataType == type &&
           [feature.multiArrayConstraint.shape isEqualToArray:shape];
}

void verify_fingerprint(MLModel * model, const std::string & mmproj_path,
                        NSString * key = contract_key, NSString * version = contract_version) {
    NSDictionary * metadata = model.modelDescription.metadata[MLModelCreatorDefinedKey];
    require([metadata[key] isEqual:version], "unsupported Qwen3-TTS Core ML contract");

    NSString * expected = metadata[fingerprint_key];
    require([expected isKindOfClass:NSString.class] && expected.length == 64, "missing Core ML projector fingerprint");
    NSURL * url = [NSURL fileURLWithFileSystemRepresentation:mmproj_path.c_str() isDirectory:NO relativeToURL:nil];
    NSError * failure = nil;
    NSData * data = [NSData dataWithContentsOfURL:url options:NSDataReadingMappedAlways error:&failure];
    require(data != nil, "cannot read projector for Core ML fingerprint check", failure);
    const auto fingerprint = hash_sha256_hex(data.bytes, data.length);
    require([expected isEqualToString:[NSString stringWithUTF8String:fingerprint.c_str()]],
            "Core ML sidecar does not match the loaded GGUF projector");
}

void read_embedding(const ggml_tensor * tensor, int code, int group, float * out, std::vector<uint8_t> & row) {
    const size_t offset = code * tensor->nb[1] + group * tensor->nb[2];
    const size_t bytes = ggml_row_size(tensor->type, tensor->ne[0]);
    if (tensor->type == GGML_TYPE_F32) {
        ggml_backend_tensor_get(tensor, out, offset, bytes);
        return;
    }
    row.resize(bytes);
    ggml_backend_tensor_get(tensor, row.data(), offset, bytes);
    ggml_get_type_traits(tensor->type)->to_float(row.data(), out, tensor->ne[0]);
}

int32_t sample_code(const std::vector<float> & logits, int top_k, float top_p, float temperature, float draw,
                     std::vector<int32_t> & indices, std::vector<float> & probabilities) {
    require(std::all_of(logits.begin(), logits.end(), [](float value) { return std::isfinite(value); }),
            "non-finite Core ML logits");
    if (temperature == 0.0f || top_k == 1) {
        return (int32_t) (std::max_element(logits.begin(), logits.end()) - logits.begin());
    }
    std::iota(indices.begin(), indices.end(), 0);
    size_t count = indices.size();
    if (top_k > 0 && (size_t) top_k < count) {
        count = top_k;
    }
    const bool sorted = count != indices.size() || top_p < 1.0f;
    if (sorted) {
        std::partial_sort(indices.begin(), indices.begin() + count, indices.end(), [&](int32_t a, int32_t b) {
            return logits[a] == logits[b] ? a < b : logits[a] > logits[b];
        });
    }

    const float max_value = sorted ? logits[indices.front()] : *std::max_element(logits.begin(), logits.end());
    float sum = 0.0f;
    for (size_t i = 0; i < count; ++i) {
        probabilities[i] = std::exp((logits[indices[i]] - max_value) / temperature);
        sum += probabilities[i];
    }

    if (top_p < 1.0f) {
        const float limit = top_p * sum;
        sum = 0.0f;
        size_t kept = 0;
        do {
            sum += probabilities[kept++];
        } while (kept < count && sum < limit);
        count = kept;
    }

    const float target = sum * draw;
    float accumulated = 0.0f;
    for (size_t i = 0; i < count; ++i) {
        accumulated += probabilities[i];
        if (accumulated > target) {
            return indices[i];
        }
    }
    return indices[count - 1];
}

} // namespace

struct mtmd_qwen3tts_coreml {
    explicit mtmd_qwen3tts_coreml(const mtmd_model & model) :
        code0_embedding(model.gen_code_out_embd_w), acoustic_embedding(model.gen_code_embd_w),
        n_positions(model.gen_code_head_w->ne[2] + 1), n_embd(model.n_mmproj_embd()), vocab(model.gen_code_head_w->ne[1]),
        prefix(n_positions * n_embd), logits(vocab), indices(vocab), probabilities(vocab) {}

    const ggml_tensor * code0_embedding;
    const ggml_tensor * acoustic_embedding;
    const size_t n_positions;
    const size_t n_embd;
    const size_t vocab;
    std::vector<float> prefix;
    int32_t head_index = 0;
    std::vector<float> logits;
    std::vector<int32_t> indices;
    std::vector<float> probabilities;
    std::vector<uint8_t> embedding_row;

    MLModel * model = nil;
    MLDictionaryFeatureProvider * inputs = nil;
    NSArray<NSNumber *> * logits_shape = nil;
    bool reported = false;

    void bind_input_arrays();
    void predict_logits(size_t group);
    void predict(mtmd_subctx_encode_params & params);
};

void mtmd_qwen3tts_coreml::bind_input_arrays() {
    NSArray<NSNumber *> * prefix_shape = @[@1, @(n_positions), @(n_embd)];
    NSArray<NSNumber *> * head_index_shape = @[@1];
    logits_shape = @[@1, @1, @(vocab)];
    const auto * description = model.modelDescription;
    require(has_feature(description.inputDescriptionsByName, prefix_key, prefix_shape) &&
            has_feature(description.inputDescriptionsByName, head_index_key, head_index_shape, MLMultiArrayDataTypeInt32) &&
            has_feature(description.outputDescriptionsByName, logits_key, logits_shape),
            "Qwen3-TTS Core ML features do not match the projector dimensions");

    NSError * failure = nil;
    MLMultiArray * prefix_input = [[MLMultiArray alloc] initWithDataPointer:prefix.data() shape:prefix_shape
        dataType:MLMultiArrayDataTypeFloat32 strides:@[@(prefix.size()), @(n_embd), @1] deallocator:nil error:&failure];
    require(prefix_input != nil, "cannot bind Core ML prefix", failure);
    MLMultiArray * head_index_input = [[MLMultiArray alloc] initWithDataPointer:&head_index shape:head_index_shape
        dataType:MLMultiArrayDataTypeInt32 strides:@[@1] deallocator:nil error:&failure];
    require(head_index_input != nil, "cannot bind Core ML head index", failure);
    inputs = [[MLDictionaryFeatureProvider alloc] initWithDictionary:@{
        prefix_key: [MLFeatureValue featureValueWithMultiArray:prefix_input],
        head_index_key: [MLFeatureValue featureValueWithMultiArray:head_index_input],
    } error:&failure];
    require(inputs != nil, "cannot bind Core ML code predictor inputs", failure);
}

void mtmd_qwen3tts_coreml::predict_logits(size_t group) {
    head_index = (int32_t) group;
    @autoreleasepool {
        NSError * failure = nil;
        id<MLFeatureProvider> prediction = [model predictionFromFeatures:inputs error:&failure];
        require(prediction != nil, "Core ML code predictor failed", failure);
        MLMultiArray * output = [prediction featureValueForName:logits_key].multiArrayValue;
        require(has_shape(output, logits_shape), "invalid Core ML code predictor output");
        const size_t stride = output.strides[2].unsignedLongLongValue;
        const float * data = static_cast<const float *>(output.dataPointer);
        for (size_t i = 0; i < vocab; ++i) {
            logits[i] = data[i * stride];
        }
    }
}

void mtmd_qwen3tts_coreml::predict(mtmd_subctx_encode_params & params) {
    require(params.imgs->entries.size() == 1 && params.out_codes && params.out_embd,
            "invalid Qwen3-TTS code predictor inputs");
    const auto & embedding = params.imgs->entries.front().get_ro_buf();
    require(embedding.size() == n_embd && params.code0 >= 0 && params.code0 < code0_embedding->ne[1],
            "invalid Qwen3-TTS backbone hidden state or semantic code");
    require(std::isfinite(params.temp) && params.temp >= 0.0f, "invalid Qwen3-TTS sampling temperature");

    std::fill(prefix.begin(), prefix.end(), 0.0f);
    std::copy(embedding.begin(), embedding.end(), prefix.begin());
    read_embedding(code0_embedding, params.code0, 0, prefix.data() + n_embd, embedding_row);

    std::vector<int32_t> codes(n_positions);
    codes[0] = params.code0;
    std::vector<float> feedback(prefix.data() + n_embd, prefix.data() + 2 * n_embd);
    std::vector<float> last_embedding(n_embd);
    // Commit the random draws only after success so GGML can retry the same frame on failure.
    auto rng = params.gen_state->rng;
    std::uniform_real_distribution<float> draw(0.0f, 1.0f);
    for (size_t group = 0; group + 1 < n_positions; ++group) {
        predict_logits(group);
        const int32_t code = sample_code(logits, params.top_k, params.top_p, params.temp, draw(rng), indices, probabilities);
        codes[group + 1] = code;
        float * row = group + 2 < n_positions ? prefix.data() + (group + 2) * n_embd : last_embedding.data();
        read_embedding(acoustic_embedding, code, (int) group, row, embedding_row);
        for (size_t i = 0; i < n_embd; ++i) {
            feedback[i] += row[i];
        }
    }

    *params.out_codes = std::move(codes);
    *params.out_embd = std::move(feedback);
    params.gen_state->rng = rng;
    if (!reported) {
        LOG_INF("%s: Qwen3-TTS Core ML code predictor ran with CPU_AND_NE compute units\n", __func__);
        reported = true;
    }
}

mtmd_qwen3tts_coreml * mtmd_qwen3tts_coreml_load(const char * path, const std::string & mmproj_path,
                                              const mtmd_model & model, std::string & error) {
    @autoreleasepool {
        @try {
            try {
                if (@available(macOS 15.0, iOS 18.0, *)) {
                    require(contains_ane(MLModel.availableComputeDevices), "no Apple Neural Engine device available");
                } else {
                    throw std::runtime_error("Qwen3-TTS Core ML requires macOS 15 or iOS 18");
                }

                auto predictor = std::make_unique<mtmd_qwen3tts_coreml>(model);
                for (const ggml_tensor * tensor : { predictor->code0_embedding, predictor->acoustic_embedding }) {
                    require(tensor->type == GGML_TYPE_F32 || ggml_get_type_traits(tensor->type)->to_float,
                            "unsupported Qwen3-TTS embedding tensor type");
                }
                require(predictor->acoustic_embedding->ne[1] == (int64_t) predictor->vocab &&
                        predictor->acoustic_embedding->ne[2] == (int64_t) predictor->n_positions - 1,
                        "inconsistent Qwen3-TTS codebook dimensions");

                NSURL * url = [NSURL fileURLWithFileSystemRepresentation:path isDirectory:YES relativeToURL:nil];
                require([url.pathExtension isEqualToString:@"mlmodelc"], "the Core ML sidecar must be a compiled .mlmodelc directory");
                MLModelConfiguration * configuration = [[MLModelConfiguration alloc] init];
                configuration.computeUnits = MLComputeUnitsCPUAndNeuralEngine;
                NSError * failure = nil;
                predictor->model = [MLModel modelWithContentsOfURL:url configuration:configuration error:&failure];
                require(predictor->model != nil, "cannot load Core ML code predictor", failure);
                verify_fingerprint(predictor->model, mmproj_path);
                predictor->bind_input_arrays();
                return predictor.release();
            } catch (const std::exception & failure) {
                error = failure.what();
            }
        } @catch (NSException * failure) {
            const char * reason = failure.reason.UTF8String;
            error = reason ? reason : "Core ML code predictor load exception";
        }
        return nullptr;
    }
}

void mtmd_qwen3tts_coreml_free(mtmd_qwen3tts_coreml * predictor) {
    delete predictor;
}

bool mtmd_qwen3tts_coreml_predict(mtmd_qwen3tts_coreml & predictor, mtmd_subctx_encode_params & params, std::string & error) {
    @try {
        try {
            predictor.predict(params);
            return true;
        } catch (const std::exception & failure) {
            error = failure.what();
        }
    } @catch (NSException * failure) {
        const char * reason = failure.reason.UTF8String;
        error = reason ? reason : "Core ML code predictor exception";
    }
    return false;
}

struct mtmd_qwen3tts_speaker {
    MLModel * model = nil;
    int n_embd;
    NSRange frames;
    bool reported = false;
};

mtmd_qwen3tts_speaker * mtmd_qwen3tts_speaker_load(const char * path, const std::string & mmproj_path,
                                                  int n_embd, std::string & error) {
    @autoreleasepool {
        @try {
            try {
                if (@available(macOS 15.0, iOS 18.0, *)) {
                    auto speaker = std::make_unique<mtmd_qwen3tts_speaker>();
                    NSURL * url = [NSURL fileURLWithFileSystemRepresentation:path isDirectory:YES relativeToURL:nil];
                    require([url.pathExtension isEqualToString:@"mlmodelc"], "expected a compiled .mlmodelc speaker model");
                    MLModelConfiguration * config = [[MLModelConfiguration alloc] init];
                    config.computeUnits = MLComputeUnitsCPUAndGPU;
                    NSError * failure = nil;
                    MLModel * model = [MLModel modelWithContentsOfURL:url configuration:config error:&failure];
                    require(model != nil, "cannot load Core ML speaker", failure);
                    verify_fingerprint(model, mmproj_path, @"qwen3tts_speaker_contract", @"1");

                    MLModelDescription * desc = model.modelDescription;
                    MLMultiArrayConstraint * input = desc.inputDescriptionsByName[@"mels"].multiArrayConstraint;
                    require(input && input.dataType == MLMultiArrayDataTypeFloat32 &&
                            input.shape.count == 3 && input.shape[0].intValue == 1 && input.shape[1].intValue == 128 &&
                            input.shapeConstraint.type == MLMultiArrayShapeConstraintTypeRange &&
                            input.shapeConstraint.sizeRangeForDimension.count == 3 &&
                            has_feature(desc.outputDescriptionsByName, @"speaker_embedding", @[@1, @(n_embd)]),
                            "unexpected Core ML speaker features");
                    speaker->model = model;
                    speaker->n_embd = n_embd;
                    speaker->frames = input.shapeConstraint.sizeRangeForDimension[2].rangeValue;
                    return speaker.release();
                }
                error = "requires macOS 15 or iOS 18";
            } catch (const std::exception & e) {
                error = e.what();
            }
        } @catch (NSException * e) {
            error = e.reason ? e.reason.UTF8String : "Core ML speaker load exception";
        }
        return nullptr;
    }
}

void mtmd_qwen3tts_speaker_free(mtmd_qwen3tts_speaker * speaker) {
    delete speaker;
}

bool mtmd_qwen3tts_speaker_encode(mtmd_qwen3tts_speaker & speaker, const mtmd_image_f32 & mel,
                                  std::vector<float> & out, std::string & error) {
    const int frames = mel.nx();
    if (mel.ny() != 128 || frames <= 4 || !NSLocationInRange(frames, speaker.frames)) {
        return false;
    }
    @autoreleasepool {
        @try {
            try {
                const auto & data = mel.get_ro_buf();
                require(data.size() == 128 * size_t(frames), "invalid speaker mel buffer");
                NSError * failure = nil;
                MLMultiArray * mels = [[MLMultiArray alloc] initWithShape:@[@1, @128, @(frames)]
                    dataType:MLMultiArrayDataTypeFloat32 error:&failure];
                require(mels != nil, "cannot allocate speaker input", failure);
                std::copy(data.begin(), data.end(), static_cast<float *>(mels.dataPointer));
                auto * inputs = [[MLDictionaryFeatureProvider alloc] initWithDictionary:@{@"mels": mels} error:&failure];
                require(inputs != nil, "cannot bind speaker input", failure);
                id<MLFeatureProvider> result = [speaker.model predictionFromFeatures:inputs error:&failure];
                require(result != nil, "Core ML speaker prediction failed", failure);
                MLMultiArray * row = [result featureValueForName:@"speaker_embedding"].multiArrayValue;
                require(has_shape(row, @[@1, @(speaker.n_embd)]) && row.strides[1].intValue == 1,
                        "invalid Core ML speaker output");
                const float * values = static_cast<const float *>(row.dataPointer);
                require(std::all_of(values, values + speaker.n_embd, [](float x) { return std::isfinite(x); }) &&
                        std::any_of(values, values + speaker.n_embd, [](float x) { return x != 0; }),
                        "invalid Core ML speaker values");
                out.assign(values, values + speaker.n_embd);
                if (!speaker.reported) {
                    LOG_INF("%s: Qwen3-TTS Core ML speaker encoder ran with CPU_AND_GPU compute units\n", __func__);
                    speaker.reported = true;
                }
                return true;
            } catch (const std::exception & e) {
                error = e.what();
            }
        } @catch (NSException * e) {
            error = e.reason ? e.reason.UTF8String : "Core ML speaker prediction exception";
        }
        return false;
    }
}

struct mtmd_qwen3tts_decoder {
    MLModel * model = nil;
    std::mutex mutex; // multiple streams may share this model
    static constexpr size_t history_size = 128160;
    static constexpr size_t samples_per_frame = 1920;

    void predict(const std::vector<float> & features, std::vector<float> & history, std::vector<float> & pcm);
};

std::shared_ptr<mtmd_qwen3tts_decoder> mtmd_qwen3tts_decoder_load(const char * path, const std::string & mmproj_path,
                                                                    std::string & error) {
    @autoreleasepool {
        @try {
            try {
                if (@available(macOS 15.0, iOS 18.0, *)) {
                    require(contains_ane(MLModel.availableComputeDevices), "no Apple Neural Engine device available");
                } else {
                    throw std::runtime_error("Qwen3-TTS Core ML requires macOS 15 or iOS 18");
                }
                NSURL * url = [NSURL fileURLWithFileSystemRepresentation:path isDirectory:YES relativeToURL:nil];
                require([url.pathExtension isEqualToString:@"mlmodelc"], "expected a compiled .mlmodelc decoder");
                MLModelConfiguration * config = [[MLModelConfiguration alloc] init];
                config.computeUnits = MLComputeUnitsCPUAndNeuralEngine;
                NSError * failure = nil;
                MLModel * model = [MLModel modelWithContentsOfURL:url configuration:config error:&failure];
                require(model != nil, "cannot load Core ML decoder", failure);
                verify_fingerprint(model, mmproj_path, @"qwen3tts_decoder_contract", @"1");

                constexpr size_t history = mtmd_qwen3tts_decoder::history_size;
                MLModelDescription * desc = model.modelDescription;
                require(has_feature(desc.inputDescriptionsByName, @"features", @[@1, @1024, @1, @32]) &&
                        has_feature(desc.inputDescriptionsByName, @"history", @[@(history)]) &&
                        has_feature(desc.outputDescriptionsByName, @"pcm", @[@15360]) &&
                        has_feature(desc.outputDescriptionsByName, @"updated", @[@(3 * history)]),
                        "unexpected Qwen3-TTS decoder signature");
                auto decoder = std::make_shared<mtmd_qwen3tts_decoder>();
                decoder->model = model;
                return decoder;
            } catch (const std::exception & failure) {
                error = failure.what();
            }
        } @catch (NSException * failure) {
            const char * reason = failure.reason.UTF8String;
            error = reason ? reason : "Core ML decoder load exception";
        }
        return nullptr;
    }
}

void mtmd_qwen3tts_decoder::predict(const std::vector<float> & features, std::vector<float> & history,
                                    std::vector<float> & pcm) {
    constexpr size_t channels = 1024;
    constexpr size_t span = 4;
    const size_t frames = features.size() / (channels * span);
    require(frames > 0 && frames <= 8 && frames * channels * span == features.size(), "invalid DAC input size");
    if (history.empty()) {
        history.resize(history_size, 0.0f);
    }
    require(history.size() == history_size, "invalid DAC history size");

    NSError * error = nil;
    MLMultiArray * input = [[MLMultiArray alloc] initWithShape:@[@1, @1024, @1, @32]
                                                      dataType:MLMultiArrayDataTypeFloat32 error:&error];
    MLMultiArray * past = [[MLMultiArray alloc] initWithShape:@[@(history_size)]
                                                     dataType:MLMultiArrayDataTypeFloat32 error:&error];
    require(input && past, "cannot allocate DAC inputs", error);
    require(input.strides[3].intValue == 1 && input.strides[1].intValue == 32 && past.strides[0].intValue == 1,
            "unexpected DAC input layout");
    auto * dst = static_cast<float *>(input.dataPointer);
    for (size_t ch = 0; ch < channels; ++ch) {
        std::copy_n(features.data() + ch * frames * span, frames * span, dst + ch * 32);
        std::fill(dst + ch * 32 + frames * span, dst + (ch + 1) * 32, 0.0f);
    }
    std::memcpy(past.dataPointer, history.data(), history_size * sizeof(float));
    auto * inputs = [[MLDictionaryFeatureProvider alloc] initWithDictionary:@{
        @"features": [MLFeatureValue featureValueWithMultiArray:input],
        @"history":  [MLFeatureValue featureValueWithMultiArray:past],
    } error:&error];
    require(inputs != nil, "cannot bind DAC inputs", error);
    std::lock_guard<std::mutex> lock(mutex);
    id<MLFeatureProvider> result = [model predictionFromFeatures:inputs error:&error];
    require(result != nil, "Core ML decoder prediction failed", error);
    MLMultiArray * audio = [result featureValueForName:@"pcm"].multiArrayValue;
    MLMultiArray * next = [result featureValueForName:@"updated"].multiArrayValue;
    require(has_shape(audio, @[@15360]) && has_shape(next, @[@(3 * history_size)]) &&
            audio.strides[0].intValue == 1 && next.strides[0].intValue == 1, "unexpected DAC output layout");

    const auto * samples = static_cast<const float *>(audio.dataPointer);
    const size_t count = frames * samples_per_frame;
    require(std::all_of(samples, samples + count, [](float x) { return std::isfinite(x) && std::abs(x) <= 1.0f; }),
            "invalid Core ML decoder audio");
    // Other lengths are final partial chunks. Only their valid PCM prefix is consumed.
    if (frames == 2 || frames == 4 || frames == 8) {
        const size_t slot = frames == 2 ? 0 : frames == 4 ? 1 : 2;
        const auto * state = static_cast<const float *>(next.dataPointer) + slot * history_size;
        require(std::all_of(state, state + history_size, [](float x) { return std::isfinite(x); }),
                "non-finite Core ML decoder history");
        history.assign(state, state + history_size);
    }
    pcm.assign(samples, samples + count);
}

bool mtmd_qwen3tts_decoder_predict(mtmd_qwen3tts_decoder & decoder, const std::vector<float> & features,
                                    std::vector<float> & history, std::vector<float> & pcm, std::string & error) {
    @autoreleasepool {
        @try {
            try {
                decoder.predict(features, history, pcm);
                return true;
            } catch (const std::exception & failure) {
                error = failure.what();
            }
        } @catch (NSException * failure) {
            const char * reason = failure.reason.UTF8String;
            error = reason ? reason : "Core ML decoder prediction exception";
        }
        return false;
    }
}
