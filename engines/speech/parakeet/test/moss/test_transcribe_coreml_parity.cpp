#include "moss/transcribe_audio.h"
#include "moss/transcribe_coreml.h"
#include "moss/transcribe_fit.h"
#include "moss/transcribe_model.h"
#include "moss/transcribe_networks.h"
#include "moss/transcribe_text.h"

#include "mel_preprocess.h"
#include "parakeet/moss_transcribe.h"
#include "parakeet/moss_transcribe_fit.h"
#include "transcribe_fixtures.h"
#include "gguf.h"
#ifdef PARAKEET_USE_COREML
#include "coreml/parakeet-encoder.h"
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <vector>

using namespace parakeet::moss::detail;

namespace {

constexpr int SKIP = 77;
constexpr double WINDOW_COSINE = 0.999;
constexpr double TOKEN_COSINE = 0.99;
constexpr double TRANSCRIPT_AGREEMENT = 0.95;
constexpr int PARITY_THREADS = 8;
constexpr double SHORT_WINDOW_SECONDS = 3.0;
constexpr const char * MODEL_ENV = "MOSS_TRANSCRIBE_COREML_MODEL";
constexpr const char * GPU_ENV = "MOSS_TRANSCRIBE_GPU";

int failures = 0;

void check(bool condition, const std::string & label) {
    std::printf("%s: %s\n", condition ? "ok  " : "FAIL", label.c_str());
    if (!condition) {
        failures++;
    }
}

void set_env(const char * name, const char * value) {
#ifdef _WIN32
    _putenv_s(name, value);
#else
    setenv(name, value, 1);
#endif
}

void clear_env(const char * name) {
#ifdef _WIN32
    _putenv_s(name, "");
#else
    unsetenv(name);
#endif
}

double cosine(const float * a, const float * b, size_t n) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < n; ++i) {
        dot += (double) a[i] * b[i];
        na += (double) a[i] * a[i];
        nb += (double) b[i] * b[i];
    }
    return dot / (std::sqrt(na) * std::sqrt(nb) + 1e-30);
}

double worst_token_cosine(const std::vector<float> & a, const std::vector<float> & b, int width) {
    double worst = 1.0;
    for (size_t row = 0; row * width < a.size(); ++row) {
        worst = std::min(worst, cosine(a.data() + row * width, b.data() + row * width, (size_t) width));
    }
    return worst;
}

double token_agreement(const std::vector<int32_t> & a, const std::vector<int32_t> & b) {
    const size_t count = std::min(a.size(), b.size());
    size_t same = 0;
    while (same < count && a[same] == b[same]) {
        same++;
    }
    return (double) same / (double) std::max<size_t>(std::max(a.size(), b.size()), 1);
}

std::vector<float> read_wav(const std::string & path) {
    std::vector<float> pcm;
    int rate = 0;
    if (parakeet::load_wav_mono_f32(path, pcm, rate) != 0) {
        throw std::runtime_error("cannot read " + path);
    }
    return pcm;
}

std::filesystem::path scratch_dir(const char * tag) {
    const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
    const auto dir = std::filesystem::temp_directory_path() /
        ("moss-coreml-" + std::string(tag) + "-" + std::to_string(stamp));
    std::filesystem::create_directories(dir);
    return dir;
}

std::filesystem::path linked_model(const std::filesystem::path & dir, const std::string & model_path) {
    const auto link = dir / std::filesystem::path(model_path).filename();
    std::filesystem::create_symlink(std::filesystem::absolute(model_path), link);
    return link;
}

parakeet::moss::TranscribeOptions engine_options(const std::string & model_path) {
    parakeet::moss::TranscribeOptions options;
    options.model_path = model_path;
    options.n_threads = PARITY_THREADS;
    options.use_gpu = std::getenv(GPU_ENV) != nullptr;
    return options;
}

void compare_window(TranscribeModel & model, TranscribeEncoderSidecar & sidecar, const std::vector<float> & audio,
                    size_t samples, const std::string & label) {
    const TranscribeConfig & config = model.config();
    const TranscribeMel mel(config.audio, read_mel_filters(model));
    const size_t count = std::min(samples, audio.size());
    const std::vector<float> window = mel.chunk(audio.data(), count);
    const int tokens = transcribe_chunk_tokens(config, count);
    const std::vector<float> ggml = encode_audio_chunk(model, window, tokens, false).embeddings;
    std::vector<float> rows;
    check(sidecar.encode(window, rows), label + ": the sidecar predicts");
    rows.resize(ggml.size());
    const double whole = cosine(rows.data(), ggml.data(), ggml.size());
    const double worst = worst_token_cosine(rows, ggml, config.text.n_embd);
    std::printf("%s: %d tokens, cosine %.6f, worst token %.6f\n", label.c_str(), tokens, whole, worst);
    check(whole >= WINDOW_COSINE, label + ": embeddings match the ggml encoder");
    check(worst >= TOKEN_COSINE, label + ": every token matches the ggml encoder");
}

void test_windows(const std::string & model_path, const std::vector<float> & audio) {
    TranscribeModel model(model_path, std::getenv(GPU_ENV) != nullptr, PARITY_THREADS);
    auto sidecar = open_transcribe_encoder_sidecar(model_path, model.config(), {});
    check(sidecar != nullptr, "the staged sidecar loads and matches the model window");
    if (!sidecar) {
        return;
    }
    const auto & audio_config = model.config().audio;
    compare_window(model, *sidecar, audio, (size_t) audio_config.chunk_samples, "first window");
    compare_window(model, *sidecar, audio, (size_t) (SHORT_WINDOW_SECONDS * audio_config.sample_rate),
                   "zero-padded window");
}

parakeet::moss::TranscribeResult transcribe(parakeet::moss::TranscribeEngine & engine,
                                            const std::vector<float> & audio) {
    return engine.transcribe(audio.data(), audio.size(), engine.sample_rate());
}

void test_transcripts(const std::string & model_path, const std::vector<float> & audio) {
    set_env(COREML_STRICT_ENV, "1");
    parakeet::moss::TranscribeEngine coreml(engine_options(model_path));
    const auto accelerated = transcribe(coreml, audio);
    clear_env(COREML_STRICT_ENV);
    set_env(COREML_DISABLE_ENV, "1");
    parakeet::moss::TranscribeEngine ggml(engine_options(model_path));
    const auto reference = transcribe(ggml, audio);
    clear_env(COREML_DISABLE_ENV);
    check(coreml.encoder_on_coreml() && accelerated.encoder_backend.rfind("coreml", 0) == 0,
          "the engine encodes on the sidecar and reports its label (" + accelerated.encoder_backend + ")");
    check(!ggml.encoder_on_coreml() && reference.encoder_backend == GGML_ENCODER_BACKEND,
          "MOSS_COREML_DISABLE keeps the ggml encoder");
    std::printf("encode: Core ML %.0f ms, ggml %.0f ms\n", accelerated.encode_ms, reference.encode_ms);
    std::printf("transcript match: %s\n", accelerated.text == reference.text ? "exact" : "differs");
    TranscribeModel model(model_path, false, 1, "auto", true);
    const TranscribeTokenizer tokenizer(model);
    const double agreement = token_agreement(tokenizer.encode(accelerated.text), tokenizer.encode(reference.text));
    std::printf("greedy token prefix agreement: %.4f\n", agreement);
    check(agreement >= TRANSCRIPT_AGREEMENT, "the Core ML transcript follows the ggml one");
}

void test_strict_without_sidecar(const std::string & model_path, const std::vector<float> & audio) {
    const auto dir = scratch_dir("strict");
    const auto bare = linked_model(dir, model_path);
    set_env(COREML_STRICT_ENV, "1");
    bool failed = false;
    try {
        parakeet::moss::TranscribeEngine engine(engine_options(bare.string()));
        transcribe(engine, audio);
    } catch (const std::exception & e) {
        failed = std::string(e.what()).find(COREML_STRICT_ENV) != std::string::npos;
    }
    clear_env(COREML_STRICT_ENV);
    check(failed, "MOSS_COREML_STRICT fails a transcription without a sidecar");
    std::filesystem::remove_all(dir);
}

void test_invalid_sidecar(const std::string & model_path, const std::vector<float> & audio) {
    const auto dir = scratch_dir("invalid");
    const auto staged = linked_model(dir, model_path);
    std::filesystem::create_directories(transcribe_encoder_sidecar_path(staged.string()));
    parakeet::moss::TranscribeEngine engine(engine_options(staged.string()));
    check(!engine.encoder_on_coreml(), "a sidecar directory that is not a model is not attached");
    check(transcribe(engine, audio).encoder_backend == GGML_ENCODER_BACKEND,
          "an engine with an invalid sidecar transcribes on ggml");
    std::filesystem::remove_all(dir);
}

void test_fit_sidecar_route() {
    const auto model_path = moss_transcribe_fixtures::write_transcribe_model("moss-coreml-fit", 26493);
    ggml_context * metadata = nullptr;
    gguf_init_params gguf_params = {};
    gguf_params.no_alloc = true;
    gguf_params.ctx = &metadata;
    gguf_context * gguf = gguf_init_from_file(model_path.string().c_str(), gguf_params);
    check(gguf != nullptr && metadata != nullptr, "read MOSS fixture tensor metadata");
    uint64_t expected_encoder_params = 0;
    uint64_t adaptor_params = 0;
    if (metadata) {
        for (ggml_tensor * tensor = ggml_get_first_tensor(metadata); tensor;
             tensor = ggml_get_next_tensor(metadata, tensor)) {
            const char * name = ggml_get_name(tensor);
            if (std::strncmp(name, "enc.", 4) == 0 || std::strncmp(name, "adaptor.", 8) == 0) {
                expected_encoder_params += (uint64_t) ggml_nelements(tensor);
                if (std::strncmp(name, "adaptor.", 8) == 0) adaptor_params += (uint64_t) ggml_nelements(tensor);
            }
        }
    }
    if (gguf) gguf_free(gguf);
    if (metadata) ggml_free(metadata);
    TranscribeModel fixture_model(model_path.string(), false, 1, "auto", true);
    check(adaptor_params > 0 && fixture_model.encoder_parameters() == expected_encoder_params,
          "Core ML FP16 floor counts encoder and adaptor tensors");
    const auto sidecar = transcribe_encoder_sidecar_path(model_path.string());
    std::filesystem::create_directory(sidecar);
    parakeet::moss::TranscribeOptions options;
    options.model_path = model_path.string();
    const auto missing_weights = parakeet::moss::fit_params(options, {}, 0.02, 0);
    check(missing_weights.status == parakeet::FitStatus::Error &&
              missing_weights.reason == "coreml-memory-estimate-unavailable",
          "fit refuses a sidecar without measurable weights");
    set_env(COREML_DISABLE_ENV, "1");
    const auto plain = parakeet::moss::fit_params(options, {}, 0.02, 0);
    check(plain.status != parakeet::FitStatus::Error,
          "disabled Core ML keeps the ggml fit verdict");
    clear_env(COREML_DISABLE_ENV);
    std::filesystem::create_directory(std::filesystem::path(sidecar) / "weights");
    {
        std::FILE * file = std::fopen((std::filesystem::path(sidecar) / "weights" / "weight.bin").string().c_str(), "wb");
        check(file != nullptr, "create Core ML weight fixture");
        if (file != nullptr) {
            const std::string weights(16, 'w');
            check(std::fwrite(weights.data(), 1, weights.size(), file) == weights.size(), "write Core ML weight fixture");
            std::fclose(file);
        }
    }
    const auto weight_path = std::filesystem::path(sidecar) / "weights" / "weight.bin";
    std::filesystem::permissions(weight_path, std::filesystem::perms::none);
    const auto unreadable = parakeet::moss::fit_params(options, {}, 0.02, 0);
    check(unreadable.status == parakeet::FitStatus::Error &&
              unreadable.reason == "coreml-memory-estimate-unavailable",
          "fit refuses a nonempty but unreadable Core ML weight file");
    std::filesystem::permissions(weight_path, std::filesystem::perms::owner_all);
    const auto routed = parakeet::moss::fit_params(options, {}, 0.02, 0);
    check(routed.status != parakeet::FitStatus::Error && routed.coreml.bytes > 0 &&
              expected_encoder_params * 2 > 16 &&
              routed.coreml.bytes >= expected_encoder_params * 2 &&
              routed.host_bytes >= plain.host_bytes + routed.coreml.bytes &&
              routed.ggml_required_bytes > 0 && routed.coreml.fits == routed.fits,
          "fit charges the Core ML encoder alongside ggml");
#ifdef PARAKEET_USE_COREML
    const auto metadata_path = std::filesystem::path(sidecar) / "metadata.json";
    {
        std::FILE * metadata_file = std::fopen(metadata_path.string().c_str(), "wb");
        check(metadata_file != nullptr, "create oversized Core ML metadata fixture");
        if (metadata_file != nullptr) {
            const std::string schema =
                R"({"inputSchema":[{"shape":"[1,2]","dataType":"Float32"}],"outputSchema":[{"shape":"[1,2]","dataType":"Float32"}]})";
            check(std::fwrite(schema.data(), 1, schema.size(), metadata_file) == schema.size(),
                  "write Core ML metadata schema");
            const std::string chunk(1024, ' ');
            size_t written = 0;
            for (int i = 0; i < 1025; ++i) written += std::fwrite(chunk.data(), 1, chunk.size(), metadata_file);
            check(written == 1025 * chunk.size(), "write oversized Core ML metadata padding");
            std::fclose(metadata_file);
        }
    }
    check(parakeet_coreml_declared_io_bytes(sidecar.c_str()) == 0,
          "oversized Core ML metadata is not parsed");
    const auto bounded = parakeet::moss::fit_params(options, {}, 0.02, 0);
    check(bounded.coreml.bytes == routed.coreml.bytes,
          "oversized metadata falls back to configuration-derived Core ML I/O");
    std::filesystem::remove(metadata_path);
#endif
    auto tight = routed;
    tight.device_free_bytes = routed.ggml_required_bytes + routed.coreml.bytes / 2;
    finish_coreml_fit(tight, plain.host_bytes, 0);
    check(tight.ggml_only_fits && !tight.coreml.fits && !tight.fits &&
              tight.status == parakeet::FitStatus::Failure,
          "Core ML charge changes the fit verdict at an intermediate capacity");
    parakeet::FitResult separate_pool;
    separate_pool.device_shares_host_memory = false;
    check(!charge_coreml_encoder(separate_pool, routed.coreml.bytes) &&
              separate_pool.status == parakeet::FitStatus::Error &&
              separate_pool.reason == "coreml-memory-estimate-unavailable",
          "measurable Core ML sidecar on a separate device pool has no fit verdict");
    const auto exhausted = parakeet::moss::fit_params(options, {}, 0.02, UINT64_MAX);
    check(exhausted.status == parakeet::FitStatus::Failure && !exhausted.fits,
          "Core ML fit refuses an exhausted memory budget");
    std::filesystem::remove_all(sidecar);
    std::filesystem::remove(model_path);
}

} // namespace

int main(int argc, char ** argv) {
#ifndef PARAKEET_USE_COREML
    std::printf("SKIP: built without PARAKEET_COREML\n");
    return SKIP;
#endif
    test_fit_sidecar_route();
    if (failures) return 1;
    const char * model_path = std::getenv(MODEL_ENV);
    if (!model_path || argc < 2) {
        std::printf("SKIP: set %s to a GGUF with its -encoder.mlmodelc beside it, and pass a 16 kHz WAV\n",
                    MODEL_ENV);
        return SKIP;
    }
    try {
        const std::vector<float> audio = read_wav(argv[1]);
        test_windows(model_path, audio);
        test_transcripts(model_path, audio);
        test_strict_without_sidecar(model_path, audio);
        test_invalid_sidecar(model_path, audio);
    } catch (const std::exception & e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
    if (failures == 0) {
        std::printf("moss transcribe Core ML parity: OK\n");
        return 0;
    }
    std::fprintf(stderr, "moss transcribe Core ML parity: %d failures\n", failures);
    return 1;
}
