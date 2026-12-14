#include "speech_fixtures.h"
#include "../../../test/moss_precision.h"

#include "json.hpp"
#include "moss/cli.h"
#include "moss/speech_generation.h"
#include "moss/speech_codec.h"
#include "moss/speech_lm.h"
#include "moss/speech_prompt.h"
#include "moss/speech_request.h"
#include "moss/speech_tokenizer.h"

#include "../test_env_portable.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <limits>
#include <memory>
#include <new>
#include <random>
#include <string>
#include <thread>
#include <vector>

using namespace moss_speech_fixtures;
using namespace tts_cpp::moss::detail;

namespace {

constexpr uint32_t WEIGHT_SEED = 20260928;
constexpr uint32_t AUDIO_SEED = 11;
constexpr float TOLERANCE = 1e-4f;
constexpr float QUANTIZED_TOLERANCE = 0.5f;
constexpr uint64_t SMALL_CACHE_BYTES = 1024;
constexpr uint64_t LARGE_CACHE_BYTES = 2048;
constexpr uint64_t UNKNOWN_FREE_BYTES = 0;
constexpr const char * OPTIONS_MODEL = "lm.gguf";
constexpr const char * OPTIONS_CODEC = "codec.gguf";
constexpr int OPTIONS_THREADS = 4;
constexpr const char * OPTIONS_BACKENDS_DIR = "/plugins";
constexpr float LOW = -10.0f;
constexpr float HIGH = 10.0f;
constexpr int NEVER_FAIL = -1;
constexpr int CODE_STRIDE = 5;
constexpr int CODE_OFFSET = 2;
constexpr const char * FAKE_SIDECAR_LABEL = "coreml-fake";

int failures = 0;

void check(bool condition, const std::string & label) {
    if (!condition) {
        std::fprintf(stderr, "FAIL: %s\n", label.c_str());
        failures++;
    }
}

template <typename Fn>
void expect_failure(Fn && fn, const std::string & needle, const std::string & label) {
    try {
        fn();
        check(false, label + ": accepted");
    } catch (const std::runtime_error & e) {
        check(std::string(e.what()).find(needle) != std::string::npos, label + ": wrong failure: " + e.what());
    }
}

float max_abs_diff(const std::vector<float> & a, const std::vector<float> & b) {
    if (a.size() != b.size()) {
        return INFINITY;
    }
    float worst = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) {
        if (!std::isfinite(a[i]) || !std::isfinite(b[i])) return INFINITY;
        worst = std::max(worst, std::fabs(a[i] - b[i]));
    }
    return worst;
}

std::vector<float> random_signal(size_t count, uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> draw(-1.0f, 1.0f);
    std::vector<float> values(count);
    for (float & value : values) {
        value = draw(rng);
    }
    return values;
}

SpeechTokens fixture_tokens() {
    return {TOKEN_TEXT_PLACEHOLDER, TOKEN_AUDIO_PAD, TOKEN_SPEECH_START, TOKEN_SPEECH_END, TOKEN_IM_START,
            TOKEN_IM_END, TOKEN_PAD};
}

std::vector<float> peaked(size_t size, int32_t winner) {
    std::vector<float> logits(size, LOW);
    logits[(size_t) winner] = HIGH;
    return logits;
}

SpeechLogits logits_for(int32_t text, int32_t audio) {
    return {peaked(moss_fixtures::TEXT_VOCAB, text), peaked(AUDIO_VOCAB, audio)};
}

const SpeechSampling GREEDY{false, 1.0f, 1.0f, 0};

void test_generation_switches_channels() {
    std::mt19937 rng(0);
    SpeechGenerationState state(fixture_tokens(), {TOKEN_SPEECH_START, TOKEN_AUDIO_PAD}, {20, 0, 0});
    const SpeechRow first = state.next(logits_for(byte_token('x'), 7), GREEDY, rng);
    check(state.channel() == SpeechChannel::Audio, "a speech-start prompt opens the audio channel");
    check(first.text == TOKEN_TEXT_PLACEHOLDER && first.audio == 7, "audio rows carry the text placeholder");
    state.next(logits_for(byte_token('x'), TOKEN_SPEECH_END), GREEDY, rng);
    const SpeechRow text = state.next(logits_for(byte_token('y'), 3), GREEDY, rng);
    check(state.channel() == SpeechChannel::Text && text.text == byte_token('y'),
          "a speech-end code hands the turn back to text");
    state.next(logits_for(TOKEN_IM_END, 3), GREEDY, rng);
    check(state.stopping(), "im_end stops generation");
    check(speech_reply_codes(state.generated(), fixture_tokens()) == std::vector<int32_t>{7},
          "reply codes stop at the first speech-end");
}

void test_generation_constraints() {
    std::mt19937 rng(0);
    SpeechGenerationState early(fixture_tokens(), {TOKEN_SPEECH_START, TOKEN_AUDIO_PAD}, {20, 3, 0});
    std::vector<float> audio = peaked(AUDIO_VOCAB, TOKEN_SPEECH_END);
    audio[9] = HIGH - 1.0f;
    check(early.next({peaked(moss_fixtures::TEXT_VOCAB, 0), audio}, GREEDY, rng).audio == 9,
          "speech-end is masked before min_new_tokens");
    std::vector<float> beyond = peaked(AUDIO_VOCAB, AUDIO_VOCAB - 1);
    beyond[2] = 0.0f;
    check(early.next({peaked(moss_fixtures::TEXT_VOCAB, 0), beyond}, GREEDY, rng).audio == 2,
          "codes past speech-end are never sampled");
}

void test_generation_limits() {
    std::mt19937 rng(0);
    SpeechGenerationState capped(fixture_tokens(), {TOKEN_SPEECH_START, TOKEN_AUDIO_PAD}, {20, 0, 2});
    capped.next(logits_for(0, 7), GREEDY, rng);
    capped.next(logits_for(0, 8), GREEDY, rng);
    const SpeechRow forced = capped.next(logits_for(0, 9), GREEDY, rng);
    check(forced.audio == TOKEN_SPEECH_END && capped.truncated(), "max_reply_codes forces speech-end");
    SpeechGenerationState bounded(fixture_tokens(), {TOKEN_SPEECH_START, TOKEN_AUDIO_PAD}, {2, 0, 0});
    bounded.next(logits_for(0, 7), GREEDY, rng);
    bounded.next(logits_for(0, 7), GREEDY, rng);
    check(bounded.stopping() && bounded.truncated(), "max_new_tokens stops generation and marks it truncated");
    check(speech_reply_codes(bounded.generated(), fixture_tokens()) == std::vector<int32_t>{7, 7},
          "a length-limited reply keeps its last code");
    SpeechGenerationState single(fixture_tokens(), {TOKEN_SPEECH_START, TOKEN_AUDIO_PAD}, {1, 0, 0});
    single.next(logits_for(0, 9), GREEDY, rng);
    check(speech_reply_codes(single.generated(), fixture_tokens()) == std::vector<int32_t>{9},
          "a one-token limit still yields its code");
    SpeechGenerationState text(fixture_tokens(), {byte_token('a'), TOKEN_AUDIO_PAD}, {20, 0, 0});
    text.next(logits_for(TOKEN_PAD, 7), GREEDY, rng);
    check(text.stopping() && text.channel() == SpeechChannel::Text, "the pad token stops a text reply");
}

void test_generation_text_minimum() {
    std::mt19937 rng(0);
    SpeechGenerationState state(fixture_tokens(), {byte_token('a'), TOKEN_AUDIO_PAD}, {20, 2, 0});
    std::vector<float> text = peaked(moss_fixtures::TEXT_VOCAB, TOKEN_IM_END);
    text[(size_t) byte_token('b')] = HIGH - 1.0f;
    check(state.next({text, peaked(AUDIO_VOCAB, 3)}, GREEDY, rng).text == byte_token('b'),
          "im_end is masked before min_new_tokens");
    check(state.next({text, peaked(AUDIO_VOCAB, 3)}, GREEDY, rng).text == byte_token('b') && !state.stopping(),
          "im_end stays masked for min_new_tokens steps");
    state.next({text, peaked(AUDIO_VOCAB, 3)}, GREEDY, rng);
    check(state.stopping(), "im_end stops generation once the minimum is met");
}

void test_reply_codes_follow_speech() {
    const std::vector<SpeechRow> spoken_after_text{{byte_token('a'), 9}, {TOKEN_SPEECH_START, 9},
        {TOKEN_TEXT_PLACEHOLDER, 7}, {TOKEN_TEXT_PLACEHOLDER, 8}, {TOKEN_TEXT_PLACEHOLDER, TOKEN_SPEECH_END},
        {TOKEN_IM_END, 3}};
    check(speech_reply_codes(spoken_after_text, fixture_tokens()) == std::vector<int32_t>{7, 8},
          "reply codes start at the first speech row");
    const std::vector<SpeechRow> text_only{{byte_token('a'), 9}, {byte_token('b'), 10}, {TOKEN_IM_END, 3}};
    check(speech_reply_codes(text_only, fixture_tokens()).empty(), "a text reply carries no speech codes");
}

void test_generation_heads() {
    std::mt19937 rng(0);
    SpeechGenerationState state(fixture_tokens(), {TOKEN_SPEECH_START, TOKEN_AUDIO_PAD}, {20, 0, 0});
    check(state.upcoming_channel() == SpeechChannel::Audio, "speech-start announces the audio channel");
    const SpeechRow row = state.next({{}, peaked(AUDIO_VOCAB, 7)}, GREEDY, rng);
    check(row.text == TOKEN_TEXT_PLACEHOLDER && row.audio == 7, "an audio step needs no text logits");
    state.next({{}, peaked(AUDIO_VOCAB, TOKEN_SPEECH_END)}, GREEDY, rng);
    check(state.upcoming_channel() == SpeechChannel::Text, "speech-end announces the text channel");
    expect_failure([&] { state.next({{}, peaked(AUDIO_VOCAB, 3)}, GREEDY, rng); }, "text logits",
                   "a text step without text logits");
}

SpeechLmConfig fixture_config() {
    SpeechLmConfig config;
    config.tokens = fixture_tokens();
    config.audio_system_prompt = AUDIO_SYSTEM_PROMPT;
    config.text_system_prompt = TEXT_SYSTEM_PROMPT;
    return config;
}

SpeechTextTokenizer fixture_tokenizer() {
    return SpeechTextTokenizer(moss_fixtures::byte_complete_vocab(), {"a b"}, token_types());
}

std::vector<SpeechRow> text_rows(const std::string & text) {
    std::vector<SpeechRow> rows;
    for (unsigned char ch : text) {
        rows.push_back({byte_token(ch), TOKEN_AUDIO_PAD});
    }
    return rows;
}

void append(std::vector<SpeechRow> & rows, const std::vector<SpeechRow> & more) {
    rows.insert(rows.end(), more.begin(), more.end());
}

bool same_rows(const std::vector<SpeechRow> & a, const std::vector<SpeechRow> & b) {
    return a.size() == b.size() && std::equal(a.begin(), a.end(), b.begin(), [](const SpeechRow & x, const SpeechRow & y) {
        return x.text == y.text && x.audio == y.audio;
    });
}

std::vector<SpeechRow> header(const char * role) {
    std::vector<SpeechRow> rows{{TOKEN_IM_START, TOKEN_AUDIO_PAD}};
    append(rows, text_rows(std::string(role) + "\n"));
    return rows;
}

std::vector<SpeechRow> footer() {
    std::vector<SpeechRow> rows{{TOKEN_IM_END, TOKEN_AUDIO_PAD}};
    append(rows, text_rows("\n"));
    return rows;
}

void test_prompt_layout() {
    const SpeechTextTokenizer tokenizer = fixture_tokenizer();
    SpeechTurn user{SpeechTurnRole::User, {}, {7, 8}, true};
    std::vector<SpeechRow> expected = header("user");
    append(expected, {{TOKEN_SPEECH_START, TOKEN_AUDIO_PAD}, {TOKEN_TEXT_PLACEHOLDER, 7}, {TOKEN_TEXT_PLACEHOLDER, 8},
                      {TOKEN_TEXT_PLACEHOLDER, TOKEN_SPEECH_END}});
    append(expected, footer());
    append(expected, header("system"));
    append(expected, text_rows(AUDIO_SYSTEM_PROMPT));
    append(expected, footer());
    append(expected, header("assistant"));
    expected.push_back({TOKEN_SPEECH_START, TOKEN_AUDIO_PAD});
    check(same_rows(speech_prompt(fixture_config(), tokenizer, {user}, true), expected),
          "a spoken turn follows the processor grid, with the default system turn appended");
    SpeechTurn system{SpeechTurnRole::System, "hi", {}, false};
    const std::vector<SpeechRow> text = speech_prompt(fixture_config(), tokenizer, {system, user}, false);
    std::vector<SpeechRow> tail = header("assistant");
    check(std::equal(tail.rbegin(), tail.rend(), text.rbegin(),
                     [](const SpeechRow & x, const SpeechRow & y) { return x.text == y.text; }),
          "a text reply ends with the bare assistant header");
    check(same_rows(std::vector<SpeechRow>(text.begin(), text.begin() + 1), {{TOKEN_IM_START, TOKEN_AUDIO_PAD}}),
          "an explicit system turn comes first");
    expect_failure([&] { speech_prompt(fixture_config(), tokenizer, {}, true); }, "at least one turn",
                   "an empty conversation is rejected");
}

void test_reply_text() {
    const SpeechTextTokenizer tokenizer = fixture_tokenizer();
    std::vector<SpeechRow> rows = text_rows("ok");
    rows.insert(rows.begin(), {TOKEN_TEXT_PLACEHOLDER, 7});
    rows.push_back({TOKEN_IM_END, TOKEN_AUDIO_PAD});
    check(speech_reply_text(tokenizer, rows, fixture_tokens()) == "ok",
          "reply text skips control tokens and the stop row");
    check(speech_reply_text(tokenizer, text_rows("cut"), fixture_tokens()) == "cut",
          "a length-limited text reply keeps its last token");
}

void test_lm_loads_and_validates() {
    const auto path = write_lm("speech-lm", WEIGHT_SEED);
    SpeechLM lm(path.string(), {}, 1);
    check(lm.config().n_shared_layers == 1 && lm.config().audio_vocab == AUDIO_VOCAB, "configuration loads");
    expect_failure([&] { lm.step({0, 0}); }, "begin()", "running before begin() is rejected");
    lm.begin(3);
    check(lm.context() % 256 == 0 && lm.context() >= 3, "the KV context is aligned");
    expect_failure([&] { lm.begin(CONTEXT + 1); }, "context", "a context past training is rejected");
    std::filesystem::remove(path);
}

void expect_lm_rejects(const std::filesystem::path & path, const std::string & needle, const std::string & label) {
    expect_failure([&] { SpeechLM lm(path.string(), {}, 1); }, needle, label);
    std::filesystem::remove(path);
}

void test_lm_rejections() {
    expect_lm_rejects(write_lm("speech-arch", WEIGHT_SEED, [](gguf_context * f) {
        gguf_set_val_str(f, "general.architecture", "moss-tts-delay");
    }), "unsupported architecture", "wrong architecture");
    expect_lm_rejects(write_lm("speech-gqa", WEIGHT_SEED, [](gguf_context * f) {
        gguf_set_val_u32(f, "moss-speech.attention.head_count_kv", 3);
    }), "geometry", "heads must divide by key heads");
    expect_lm_rejects(write_lm("speech-rope", WEIGHT_SEED, [](gguf_context * f) {
        gguf_set_val_f32(f, "moss-speech.rope.freq_base", 0.0f);
    }), "geometry", "a zero RoPE base");
    expect_lm_rejects(write_lm("speech-token", WEIGHT_SEED, [](gguf_context * f) {
        gguf_set_val_u32(f, "moss-speech.token.speech_end", AUDIO_VOCAB);
    }), "special tokens", "a speech-end code outside the audio vocabulary");
    expect_lm_rejects(write_lm("speech-shape", WEIGHT_SEED, [](gguf_context *) {},
            {{"audio.output.weight", {EMBD, AUDIO_VOCAB - 1}}}), "audio.output.weight", "a mis-sized audio head");
    const auto healthy = write_lm("speech-threads", WEIGHT_SEED);
    expect_failure([&] { SpeechLM lm(healthy.string(), {}, 0); }, "threads", "zero threads");
    std::filesystem::remove(healthy);
}

std::vector<SpeechRow> mixed_rows() {
    std::vector<SpeechRow> rows = text_rows("hi");
    rows.push_back({TOKEN_SPEECH_START, TOKEN_AUDIO_PAD});
    rows.push_back({TOKEN_TEXT_PLACEHOLDER, 7});
    rows.push_back({TOKEN_TEXT_PLACEHOLDER, 9});
    append(rows, text_rows("ok"));
    return rows;
}

SpeechLogits prefill(SpeechLM & lm, const std::vector<SpeechRow> & rows, int batch) {
    lm.begin((int) rows.size() + 1);
    return lm.prefill(rows, batch);
}

bool close(const SpeechLogits & a, const SpeechLogits & b) {
    return max_abs_diff(a.text, b.text) < TOLERANCE && max_abs_diff(a.audio, b.audio) < TOLERANCE;
}

void test_logit_comparison_rejects_nonfinite() {
    const SpeechLogits expected{{1.0f, 2.0f}, {3.0f, 4.0f}};
    check(close(expected, expected), "equal finite speech logits pass comparison");
    SpeechLogits finite = expected;
    finite.audio[0] += 0.00005f;
    check(close(expected, finite), "near finite speech logits pass comparison");
    finite.audio[0] += 0.01f;
    check(!close(expected, finite), "divergent finite speech logits fail comparison");
    for (float value : {std::numeric_limits<float>::quiet_NaN(),
                        std::numeric_limits<float>::infinity(), -std::numeric_limits<float>::infinity()}) {
        SpeechLogits text = expected;
        text.text[0] = value;
        check(!close(expected, text), "nonfinite candidate text logits fail comparison");
        check(!close(text, expected), "nonfinite reference text logits fail comparison");
        check(!close(text, text), "matching nonfinite text logits fail comparison");
        SpeechLogits audio = expected;
        audio.audio[1] = value;
        check(!close(expected, audio), "nonfinite candidate audio logits fail comparison");
        check(!close(audio, expected), "nonfinite reference audio logits fail comparison");
        check(!close(audio, audio), "matching nonfinite audio logits fail comparison");
    }
    SpeechLogits fewer = expected;
    fewer.text.pop_back();
    check(!close(expected, fewer), "speech text logit count mismatch fails comparison");
    fewer = expected;
    fewer.audio.pop_back();
    check(!close(expected, fewer), "speech audio logit count mismatch fails comparison");
}

void test_lm_batches_and_steps() {
    const auto path = write_lm("speech-batches", WEIGHT_SEED);
    SpeechLM lm(path.string(), {}, 1);
    const std::vector<SpeechRow> rows = mixed_rows();
    const SpeechLogits whole = prefill(lm, rows, (int) rows.size());
    check(whole.text.size() == (size_t) moss_fixtures::TEXT_VOCAB && whole.audio.size() == AUDIO_VOCAB,
          "prefill returns both heads");
    lm.release_generation();
    lm.release_generation();
    check(lm.position() == 0 && lm.context() == 0, "released generation has no KV state");
    expect_failure([&] { lm.step(rows.back()); }, "begin()", "decode after release requires begin()");
    check(close(prefill(lm, rows, (int) rows.size()), whole),
          "releasing generation retains weights and permits an identical new request");
    const std::string backend = lm.backend_name();
    lm.release_weights();
    lm.release_weights();
    check(backend == lm.backend_name() && lm.config().text_vocab == moss_fixtures::TEXT_VOCAB,
          "weight eviction retains backend identity and model metadata");
    check(!lm.tokenizer_tokens().empty(), "tokenizer metadata survives weight eviction");
    expect_failure([&] { lm.step(rows.back()); }, "begin()", "decode after weight eviction requires begin()");
    check(close(prefill(lm, rows, (int) rows.size()), whole), "reloaded weights reproduce original logits");
    lm.release_weights();
    const auto moved = path.string() + ".held";
    std::filesystem::rename(path, moved);
    expect_failure([&] { lm.begin((int) rows.size() + 1); }, "reopen GGUF", "a missing reload checkpoint");
    std::filesystem::rename(moved, path);
    check(lm.context() == 0, "failed weight reload leaves no generation state");
    check(close(prefill(lm, rows, (int) rows.size()), whole), "a failed weight reload can be retried");
    check(close(prefill(lm, rows, 1), whole), "token-by-token prefill matches one batch");
    check(close(prefill(lm, rows, 3), whole), "uneven batches match one batch");
    lm.begin((int) rows.size() + 1);
    lm.prefill(std::vector<SpeechRow>(rows.begin(), rows.end() - 1), 4);
    check(close(lm.step(rows.back()), whole), "a cached step matches a full prefill");
    std::vector<SpeechRow> swapped = rows;
    swapped[3].audio = 8;
    check(!close(prefill(lm, swapped, 4), whole), "placeholder rows read the audio embedding");
    std::vector<SpeechRow> ignored = rows;
    ignored[0].audio = 8;
    check(close(prefill(lm, ignored, 4), whole), "text rows ignore the audio channel");
    int batches = 0;
    lm.begin((int) rows.size() + 1);
    lm.prefill(rows, 2, [&] { return batches++ > 0; });
    check(lm.position() == 2, "a stop request ends prefill between batches");
    const std::vector<SpeechRow> overlong((size_t) lm.context() + 1, {byte_token('a'), TOKEN_AUDIO_PAD});
    expect_failure([&] { lm.begin(1); lm.prefill(overlong, (int) overlong.size()); }, "overflow",
                   "a prefill past the aligned context");
    expect_failure([&] { lm.begin(4); lm.step({0, AUDIO_VOCAB}); }, "vocabulary", "an out-of-range code");
    std::filesystem::remove(path);
}

void test_lm_skips_the_text_head() {
    const auto path = write_lm("speech-heads", WEIGHT_SEED);
    SpeechLM lm(path.string(), {}, 1);
    const std::vector<SpeechRow> rows = mixed_rows();
    const SpeechLogits whole = prefill(lm, rows, (int) rows.size());
    const std::vector<SpeechRow> head(rows.begin(), rows.end() - 2);
    lm.begin((int) rows.size() + 1);
    lm.prefill(head, 4);
    const SpeechLogits audio_only = lm.step(rows[rows.size() - 2], {false, true});
    check(audio_only.text.empty() && !audio_only.audio.empty(), "an audio-only step returns only the audio head");
    check(close(lm.step(rows.back()), whole), "an audio-only step still fills the text branch cache");
    std::filesystem::remove(path);
}

bool holds_tensor_type(const std::filesystem::path & path, ggml_type type) {
    gguf_context * file = gguf_init_from_file(path.string().c_str(), {true, nullptr});
    bool found = false;
    for (int64_t id = 0; file && id < gguf_get_n_tensors(file) && !found; ++id) {
        found = gguf_get_tensor_type(file, id) == type;
    }
    if (file) gguf_free(file);
    return found;
}

bool finite_logits(const SpeechLogits & logits) {
    return std::all_of(logits.text.begin(), logits.text.end(), [](float v) { return std::isfinite(v); }) &&
           std::all_of(logits.audio.begin(), logits.audio.end(), [](float v) { return std::isfinite(v); });
}

void test_lm_weight_tiers() {
    const std::vector<SpeechRow> rows = mixed_rows();
    const auto reference_path = write_lm("speech-tier-f32", WEIGHT_SEED);
    SpeechLM reference(reference_path.string(), {}, 1);
    const SpeechLogits expected = prefill(reference, rows, (int) rows.size());
    for (ggml_type tier : {GGML_TYPE_Q8_0, GGML_TYPE_Q4_0}) {
        const std::string label = std::string("a ") + ggml_type_name(tier) + " LM";
        const auto path = write_lm("speech-tier", WEIGHT_SEED);
        moss_fixture_precision(path, tier);
        check(holds_tensor_type(path, tier), label + " fixture holds quantized weights");
        SpeechLM lm(path.string(), {}, 1);
        const SpeechLogits logits = prefill(lm, rows, (int) rows.size());
        check(finite_logits(logits) && max_abs_diff(logits.text, expected.text) < QUANTIZED_TOLERANCE &&
              max_abs_diff(logits.audio, expected.audio) < QUANTIZED_TOLERANCE, label + " loads and runs");
        std::filesystem::remove(path);
    }
    const auto refused = write_lm("speech-tier-q5_0", WEIGHT_SEED);
    moss_fixture_precision(refused, GGML_TYPE_Q5_0);
    expect_lm_rejects(refused, "unsupported type", "a q5_0 LM");
    std::filesystem::remove(reference_path);
}

void test_options_keep_their_field_order() {
    const tts_cpp::moss::SpeechOptions options{OPTIONS_MODEL, OPTIONS_CODEC, OPTIONS_THREADS, false,
                                               OPTIONS_BACKENDS_DIR};
    check(options.backends_dir == OPTIONS_BACKENDS_DIR && options.backend.empty(),
          "a five-field SpeechOptions initializer still sets backends_dir and leaves backend automatic");
}

void test_cache_memory_guard() {
    check_cache_memory(SMALL_CACHE_BYTES, LARGE_CACHE_BYTES);
    check_cache_memory(LARGE_CACHE_BYTES, UNKNOWN_FREE_BYTES);
    expect_failure([] { check_cache_memory(LARGE_CACHE_BYTES, SMALL_CACHE_BYTES); }, "max_new_tokens",
                   "a KV cache larger than the free memory is refused");
}

void test_stage_residency_policy() {
    constexpr uint64_t GIB = 1024ull * 1024 * 1024;
    constexpr uint64_t MIB = 1024ull * 1024;
    check(speech_stages_fit(14 * GIB, 4 * GIB), "a decoder that leaves room for a turn fits beside the LM");
    check(!speech_stages_fit(3 * GIB, 4 * GIB), "a decoder larger than the free memory does not fit");
    check(!speech_stages_fit(4 * GIB + 100 * MIB, 4 * GIB), "a decoder that leaves no room for a turn does not fit");
    check(!speech_stages_fit(UNKNOWN_FREE_BYTES, 4 * GIB), "unknown free memory does not fit");
    check(!speech_stages_fit(14 * GIB, std::numeric_limits<uint64_t>::max()), "a failed projection does not fit");
    check(speech_decode_within_plan(4 * GIB, 4 * GIB), "a decode the stages were sized for stays resident");
    check(!speech_decode_within_plan(4 * GIB, 4 * GIB + 1), "a decode beyond the plan releases the stages");
    check(!speech_decode_within_plan(4 * GIB, std::numeric_limits<uint64_t>::max()),
          "a failed decode projection releases the stages");
}

void test_stage_release_retries_prefill() {
    const auto path = write_lm("speech-retry", WEIGHT_SEED);
    SpeechLM lm(path.string(), {}, 1);
    const std::vector<SpeechRow> prompt = mixed_rows();
    const int n_ctx = (int) prompt.size() + 8;
    lm.begin(n_ctx);
    const SpeechLogits expected = lm.prefill(prompt, 4);

    int begins = 0, prefills = 0, releases = 0;
    // The KV cache allocates, then the first prefill fails partway through.
    auto attempt = [&] {
        lm.begin(n_ctx);
        ++begins;
        if (prefills++ == 0) {
            lm.prefill({prompt.front()}, 4);
            throw std::runtime_error("graph allocation failed");
        }
        return lm.prefill(prompt, 4);
    };
    const SpeechLogits logits = retry_after_releasing_stages(true, attempt, [&] { ++releases; });
    check(begins == 2 && releases == 1, "a failed prefill releases the stages and retries once");
    check(logits.text == expected.text && logits.audio == expected.audio,
          "the retry replays the prompt from a fresh KV cache");

    prefills = 0;
    releases = 0;
    bool threw = false;
    try {
        retry_after_releasing_stages(false, attempt, [&] { ++releases; });
    } catch (const std::runtime_error &) {
        threw = true;
    }
    check(threw && releases == 0, "a staged engine reports a failed prefill");

    releases = 0;
    threw = false;
    try {
        retry_after_releasing_stages(true, []() -> int { throw std::runtime_error("graph allocation failed"); },
                                     [&] { ++releases; });
    } catch (const std::runtime_error &) {
        threw = true;
    }
    check(threw && releases == 1, "a failure after releasing the stages is reported");
}

void test_stage_planning_failures_keep_staging() {
    int releases = 0;
    auto release = [&] { ++releases; };
    check(try_hold_stages([] { return true; }, release) && releases == 0, "a plan that fits holds the stages");
    check(!try_hold_stages([] { return false; }, release) && releases == 0, "a plan that does not fit stays staged");
    check(!try_hold_stages([]() -> bool { throw std::runtime_error("graph allocation failed"); }, release) &&
          releases == 1, "a failed plan releases what it held and stays staged");
    check(!try_hold_stages([]() -> bool { throw std::bad_alloc(); }, release) && releases == 2,
          "running out of memory while planning stays staged");
}

void test_generation_loop() {
    const auto path = write_lm("speech-loop", WEIGHT_SEED);
    SpeechLM lm(path.string(), {}, 1);
    const std::vector<SpeechRow> prompt = mixed_rows();
    const SpeechSampling sampled{true, 0.9f, 0.95f, 5};
    auto run = [&](const SpeechContinue & keep_going, std::vector<SpeechRow> & generated) {
        lm.begin((int) prompt.size() + 8);
        SpeechGenerationState state(fixture_tokens(), prompt.back(), {8, 0, 0});
        const bool finished = run_speech_generation(lm, state, lm.prefill(prompt, 4), sampled, AUDIO_SEED, keep_going);
        generated = state.generated();
        return finished;
    };
    std::vector<SpeechRow> first;
    std::vector<SpeechRow> second;
    check(run([](int) { return true; }, first) && run([](int) { return true; }, second) &&
          same_rows(first, second), "a seed reproduces the reply");
    std::vector<SpeechRow> stopped;
    check(!run([](int generated) { return generated < 3; }, stopped) && stopped.size() == 3,
          "the progress callback stops generation");
    std::filesystem::remove(path);
}

SpeechVqConfig vq_config() {
    SpeechVqConfig config;
    config.hop_length = 160;
    config.pooling_kernel = 4;
    return config;
}

void test_segment_arithmetic() {
    const SpeechVqConfig config = vq_config();
    check(config.samples_per_token() == 1280, "one token spans 1280 samples at 16 kHz");
    check(speech_segment_tokens(config, 57600) == 45, "3.6 s of audio yields 45 tokens");
    check(speech_segment_tokens(config, 1) == 1, "a single sample yields one token");
    check(speech_padded_samples(config, 1281) == 2560, "segments pad to whole tokens");
    std::vector<float> mel = {-12.0f, 0.0f, 1.0f};
    normalize_whisper_log_mel(mel);
    check(std::fabs(mel[0] - (1.0f - 8.0f + 4.0f) / 4.0f) < 1e-6f && std::fabs(mel[2] - 1.25f) < 1e-6f,
          "log-mel clamps to max-8 and scales by (x+4)/4");
}

void test_tokenizer_encodes() {
    const auto path = write_vq("speech-vq", WEIGHT_SEED);
    SpeechTokenizer tokenizer(path.string(), {}, 1);
    const std::vector<float> audio = random_signal(VQ_CHUNK + 40, AUDIO_SEED);
    const std::vector<int32_t> codes = tokenizer.encode(audio);
    const size_t per_token = (size_t) tokenizer.config().samples_per_token();
    check(codes.size() == VQ_CHUNK / per_token + (40 + per_token - 1) / per_token, "every segment emits its tokens");
    check(std::all_of(codes.begin(), codes.end(), [](int32_t c) { return c >= 0 && c < VQ_CODES; }),
          "codes index the codebook");
    const std::vector<int32_t> head = tokenizer.encode(std::vector<float>(audio.begin(), audio.begin() + VQ_CHUNK));
    check(std::equal(head.begin(), head.end(), codes.begin()), "segments encode independently");
    check(tokenizer.log_mel(audio.data(), 16).size() == (size_t) VQ_MELS * (per_token / VQ_HOP),
          "the log-mel covers the padded segment");
    expect_failure([&] { tokenizer.encode_segment(audio.data(), VQ_CHUNK + 1); }, "segment", "an oversized segment");
    int segments = 0;
    const std::vector<int32_t> first = tokenizer.encode(audio, [&] { return segments++ > 0; });
    check(first.size() == VQ_CHUNK / per_token, "a stop request ends encoding between segments");
    std::filesystem::remove(path);
}

void expect_tokenizer_rejects(const std::filesystem::path & path, const std::string & label) {
    expect_failure([&] { SpeechTokenizer tokenizer(path.string(), {}, 1); }, "geometry", label);
    std::filesystem::remove(path);
}

void test_tokenizer_rejections() {
    expect_tokenizer_rejects(write_vq("speech-vq-geometry", WEIGHT_SEED, [](gguf_context * f) {
        gguf_set_val_u32(f, "moss-speech-codec.vq.context_length", VQ_CTX - 1);
    }), "a window too short for the chunk");
    expect_tokenizer_rejects(write_vq("speech-vq-padding", WEIGHT_SEED, [](gguf_context * f) {
        gguf_set_val_u32(f, "moss-speech-codec.vq.chunk_samples", VQ_CHUNK + 1);
    }), "a chunk whose padded segment outgrows the window");
}

class FakeTokenizerSidecar final : public SpeechTokenizerSidecar {
public:
    FakeTokenizerSidecar(std::vector<float> states, int fail_on_call, int * calls, std::vector<float> * seen)
        : states_(std::move(states)), fail_on_call_(fail_on_call), calls_(calls), seen_(seen) {}

    bool pooled_states(const std::vector<float> & mel, std::vector<float> & states) override {
        *seen_ = mel;
        if ((*calls_)++ == fail_on_call_) {
            return false;
        }
        states = states_;
        return true;
    }

    const char * label() const override {
        return FAKE_SIDECAR_LABEL;
    }

private:
    std::vector<float> states_;
    int fail_on_call_;
    int * calls_;
    std::vector<float> * seen_;
};

std::vector<float> read_f32_tensor(const std::filesystem::path & path, const char * name) {
    ggml_context * data = nullptr;
    gguf_context * file = gguf_init_from_file(path.string().c_str(), {false, &data});
    const ggml_tensor * tensor = ggml_get_tensor(data, name);
    const float * values = (const float *) tensor->data;
    std::vector<float> out(values, values + ggml_nelements(tensor));
    ggml_free(data);
    gguf_free(file);
    return out;
}

std::vector<int32_t> planted_codes(int tokens) {
    std::vector<int32_t> codes((size_t) tokens);
    for (int t = 0; t < tokens; ++t) {
        codes[(size_t) t] = (t * CODE_STRIDE + CODE_OFFSET) % VQ_CODES;
    }
    return codes;
}

std::vector<float> codebook_rows(const std::vector<float> & codebook, const std::vector<int32_t> & codes) {
    std::vector<float> rows;
    for (int32_t code : codes) {
        rows.insert(rows.end(), codebook.begin() + (std::ptrdiff_t) code * VQ_EMBD,
                    codebook.begin() + (std::ptrdiff_t) (code + 1) * VQ_EMBD);
    }
    return rows;
}

std::unique_ptr<SpeechTokenizerSidecar> planted_sidecar(const std::filesystem::path & path, int fail_on_call,
                                                        int * calls, std::vector<float> * seen) {
    const SpeechTokenizer probe(path.string(), {}, 1);
    const SpeechSegmentCapacity capacity = speech_segment_capacity(probe.config());
    const std::vector<float> rows = codebook_rows(read_f32_tensor(path, "whispervq.codebook"),
                                                  planted_codes(capacity.tokens));
    return std::make_unique<FakeTokenizerSidecar>(rows, fail_on_call, calls, seen);
}

void test_tokenizer_capacity() {
    const auto path = write_vq("speech-vq-capacity", WEIGHT_SEED);
    const SpeechTokenizer tokenizer(path.string(), {}, 1);
    const SpeechSegmentCapacity capacity = speech_segment_capacity(tokenizer.config());
    check(capacity.tokens == VQ_CHUNK / tokenizer.config().samples_per_token(),
          "the sidecar window holds every token of a full segment");
    check(capacity.mel_frames == VQ_CHUNK / VQ_HOP, "the sidecar window holds every mel frame of a full segment");
    check(open_speech_tokenizer_sidecar(path.string(), tokenizer.config(), {}) == nullptr,
          "no staged sidecar keeps the ggml tokenizer");
    const std::filesystem::path staged = speech_tokenizer_sidecar_path(path.string());
    std::filesystem::create_directories(staged);
    check(open_speech_tokenizer_sidecar(path.string(), tokenizer.config(), {true, false}) == nullptr,
          "MOSS_COREML_DISABLE skips a staged sidecar");
    check(open_speech_tokenizer_sidecar(path.string(), tokenizer.config(), {}) == nullptr,
          "a directory that is not a loadable model keeps the ggml tokenizer");
    std::filesystem::remove_all(staged);
    std::filesystem::remove(path);
}

void test_tokenizer_sidecar_routing() {
    const auto path = write_vq("speech-vq-sidecar", WEIGHT_SEED);
    SpeechTokenizer tokenizer(path.string(), {}, 1);
    int calls = 0;
    std::vector<float> seen;
    tokenizer.attach_sidecar(planted_sidecar(path, NEVER_FAIL, &calls, &seen), false);
    tokenizer.begin_run();
    const std::vector<float> audio = random_signal(VQ_CHUNK, AUDIO_SEED);
    const std::vector<int32_t> codes = tokenizer.encode(audio);
    const std::vector<int32_t> expected = planted_codes((int) codes.size());
    check(tokenizer.on_coreml() && calls == 1, "an attached sidecar encodes a full segment");
    check(codes.size() == speech_segment_tokens(tokenizer.config(), audio.size()) && codes == expected,
          "the sidecar's pooled states are quantized to their nearest codes");
    const SpeechSegmentCapacity capacity = speech_segment_capacity(tokenizer.config());
    check(seen.size() == (size_t) VQ_MELS * capacity.mel_frames, "the sidecar sees the whole segment");
    check(tokenizer.run_backend() == FAKE_SIDECAR_LABEL, "the run reports the sidecar label");
    std::filesystem::remove(path);
}

void test_tokenizer_partial_segments_stay_on_ggml() {
    const auto path = write_vq("speech-vq-partial", WEIGHT_SEED);
    SpeechTokenizer reference(path.string(), {}, 1);
    SpeechTokenizer tokenizer(path.string(), {}, 1);
    int calls = 0;
    std::vector<float> seen;
    tokenizer.attach_sidecar(planted_sidecar(path, NEVER_FAIL, &calls, &seen), true);
    tokenizer.begin_run();
    const std::vector<float> partial = random_signal(VQ_CHUNK / 2, AUDIO_SEED);
    check(tokenizer.encode(partial) == reference.encode(partial) && calls == 0,
          "a partial segment runs on ggml, even under MOSS_COREML_STRICT");
    check(tokenizer.on_coreml() && tokenizer.run_backend() == GGML_STAGE_BACKEND,
          "the sidecar stays attached and the run reports ggml");
    tokenizer.begin_run();
    tokenizer.encode(random_signal(VQ_CHUNK + VQ_CHUNK / 2, AUDIO_SEED));
    check(calls == 1 && tokenizer.run_backend() == MIXED_STAGE_BACKEND,
          "a full segment and a partial one report mixed");
    std::filesystem::remove(path);
}

void test_tokenizer_sidecar_fallback() {
    const auto path = write_vq("speech-vq-fallback", WEIGHT_SEED);
    SpeechTokenizer reference(path.string(), {}, 1);
    SpeechTokenizer tokenizer(path.string(), {}, 1);
    int calls = 0;
    std::vector<float> seen;
    tokenizer.attach_sidecar(planted_sidecar(path, 1, &calls, &seen), false);
    tokenizer.begin_run();
    const std::vector<float> audio = random_signal(VQ_CHUNK, AUDIO_SEED);
    tokenizer.encode(audio);
    check(tokenizer.encode(audio) == reference.encode(audio), "a failed prediction reruns the segment on ggml");
    check(!tokenizer.on_coreml() && tokenizer.run_backend() == MIXED_STAGE_BACKEND,
          "a failed sidecar is retired and the run reports mixed");
    tokenizer.begin_run();
    tokenizer.encode(audio);
    check(calls == 2 && tokenizer.run_backend() == GGML_STAGE_BACKEND, "a retired sidecar is not tried again");
    std::filesystem::remove(path);
}

void test_tokenizer_sidecar_strict() {
    const auto path = write_vq("speech-vq-strict", WEIGHT_SEED);
    SpeechTokenizer tokenizer(path.string(), {}, 1);
    int calls = 0;
    std::vector<float> seen;
    const std::vector<float> audio = random_signal(VQ_CHUNK, AUDIO_SEED);
    tokenizer.attach_sidecar(planted_sidecar(path, 0, &calls, &seen), true);
    expect_failure([&] { tokenizer.encode(audio); }, COREML_STRICT_ENV,
                   "a failed prediction fails the segment under MOSS_COREML_STRICT");
    tokenizer.attach_sidecar(nullptr, true);
    expect_failure([&] { tokenizer.encode(audio); }, COREML_STRICT_ENV,
                   "a missing sidecar fails the segment under MOSS_COREML_STRICT");
    tokenizer.begin_run();
    check(tokenizer.run_backend().empty(), "a run that tokenized nothing reports no backend");
    std::filesystem::remove(path);
}

// A Core ML stage under test control: ready (with a model), not ready yet
// (pending), or without any route; optionally blocking in acquire until the
// caller's cancel flag is set.
class ScriptedStage final : public CoremlStage {
public:
    std::shared_ptr<StageModel> model;
    bool pending = false;
    bool strict_ = false;
    bool routed_ = true;
    bool block_until_cancel = false;
    // With block_until_cancel, the acquisitions before this one answer at once.
    int block_from_acquire = 1;
    std::atomic<bool> in_acquire{false};
    int acquires = 0;

    std::chrono::milliseconds last_estimate{-1};

    StageCall acquire(const std::atomic<bool> * cancel, std::chrono::milliseconds ggml_estimate) override {
        ++acquires;
        last_estimate = ggml_estimate;
        if (block_until_cancel && acquires >= block_from_acquire) {
            in_acquire = true;
            // Bounded, so a dropped cancel flag fails the test instead of hanging it.
            const auto give_up = std::chrono::steady_clock::now() + std::chrono::seconds(30);
            while (!(cancel && cancel->load()) && std::chrono::steady_clock::now() < give_up) {
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
            StageCall call;
            call.pending = pending;
            return call;
        }
        StageCall call;
        call.model = model;
        call.pending = !model && pending;
        return call;
    }
    bool strict() const override { return strict_; }
    bool routed() const override { return routed_; }
    bool ready() const override { return model != nullptr; }
    std::string state() const override { return model ? "ready" : "queued"; }
    std::string status() const override { return "{}"; }
    std::string construction_json() const override { return "{}"; }
    std::string prewarm(tts_cpp::CoremlOptions::Prewarm, bool, const std::atomic<uint64_t> &) override {
        return "{}";
    }
    bool wait(int64_t, const std::atomic<uint64_t> *) const override { return ready(); }
};

// A stage model that answers with the planted pooled states.
class PlantedModel final : public StageModel {
public:
    explicit PlantedModel(std::unique_ptr<SpeechTokenizerSidecar> sidecar) : sidecar_(std::move(sidecar)) {}
    int window() const override { return VQ_CHUNK / VQ_HOP; }
    bool predict(const std::vector<float> & input, std::vector<float> & output) override {
        return sidecar_->pooled_states(input, output);
    }
    const char * label() const override { return FAKE_SIDECAR_LABEL; }
    void retire() override {}

private:
    std::unique_ptr<SpeechTokenizerSidecar> sidecar_;
};

// A full segment acquires the stage once, before any of its work; a partial
// one never does. A run reports coreml_pending when some full segment ran on
// ggml only because the stage was not ready yet.
void test_tokenizer_stage_acquisition() {
    const auto path = write_vq("speech-vq-stage", WEIGHT_SEED);
    SpeechTokenizer reference(path.string(), {}, 1);
    SpeechTokenizer tokenizer(path.string(), {}, 1);
    auto stage = std::make_shared<ScriptedStage>();
    stage->pending = true;
    tokenizer.attach_stage(stage);
    const std::vector<float> audio = random_signal(VQ_CHUNK + VQ_CHUNK / 2, AUDIO_SEED);
    tokenizer.begin_run();
    check(tokenizer.encode(audio) == reference.encode(audio) && stage->acquires == 1,
          "a pending stage runs the full segment on ggml after one acquisition");
    check(stage->last_estimate == tokenizer_acquire_budget() && stage->last_estimate.count() > 0,
          "a full segment's acquisition carries its estimated ggml time as the bounded wait's deadline");
    check(tokenizer.run_pending() && tokenizer.run_backend() == GGML_STAGE_BACKEND,
          "the run reports coreml_pending on ggml");

    int calls = 0;
    std::vector<float> seen;
    stage->model = std::make_shared<PlantedModel>(planted_sidecar(path, NEVER_FAIL, &calls, &seen));
    tokenizer.begin_run();
    tokenizer.encode(std::vector<float>(audio.begin(), audio.begin() + VQ_CHUNK));
    check(!tokenizer.run_pending() && calls == 1 && tokenizer.run_backend() == FAKE_SIDECAR_LABEL,
          "a ready stage serves the next full segment and clears coreml_pending");

    stage->model.reset();
    stage->pending = false;
    stage->routed_ = false;
    tokenizer.begin_run();
    tokenizer.encode(std::vector<float>(audio.begin(), audio.begin() + VQ_CHUNK));
    check(!tokenizer.run_pending() && tokenizer.run_backend() == GGML_STAGE_BACKEND,
          "a stage with no route is not pending");
    std::filesystem::remove(path);
}

// Runs `encode` while a second thread sets the cancel flag once the stage is
// blocked in its acquisition; true when the call threw TokenizationCancelled.
template <typename Fn>
bool cancelled_during_acquisition(ScriptedStage & stage, std::atomic<bool> & cancel, Fn && encode) {
    cancel = false;
    stage.in_acquire = false;
    std::thread canceller([&] {
        while (!stage.in_acquire) std::this_thread::sleep_for(std::chrono::milliseconds(1));
        cancel = true;
    });
    bool cancelled = false;
    try {
        encode();
    } catch (const TokenizationCancelled &) {
        cancelled = true;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "unexpected: %s\n", e.what());
    }
    canceller.join();
    return cancelled;
}

// The engine's cancel flag ends a full segment's Core ML wait, and the whole
// tokenization then reports cancelled: no partial codes (a voice would pair
// the tail's tokens with the head's mel frames), strict included, on every
// segment count. A later tokenization is unaffected.
void test_tokenizer_cancel_during_acquisition() {
    const auto path = write_vq("speech-vq-cancel", WEIGHT_SEED);
    SpeechTokenizer reference(path.string(), {}, 1);
    SpeechTokenizer tokenizer(path.string(), {}, 1);
    auto stage = std::make_shared<ScriptedStage>();
    stage->block_until_cancel = true;
    stage->strict_ = true;
    tokenizer.attach_stage(stage);
    std::atomic<bool> cancel{false};
    tokenizer.set_cancel(&cancel);
    const std::vector<float> one = random_signal(VQ_CHUNK, AUDIO_SEED);
    const std::vector<float> longer = random_signal(VQ_CHUNK + VQ_CHUNK / 2, AUDIO_SEED);

    check(cancelled_during_acquisition(*stage, cancel, [&] { tokenizer.encode_segment(one.data(), one.size()); }),
          "a cancel during the acquisition ends the segment as cancelled");
    check(cancelled_during_acquisition(*stage, cancel, [&] { tokenizer.encode(one); }),
          "a cancelled one-segment voice reports cancelled, not a voice too short");
    std::vector<int32_t> partial;
    check(cancelled_during_acquisition(*stage, cancel, [&] { partial = tokenizer.encode(longer); }) &&
              partial.empty(),
          "a cancelled 1.5-segment tokenization returns none of the tail's codes");

    cancel = false;
    stage->block_until_cancel = false;
    stage->strict_ = false;
    check(tokenizer.encode(longer) == reference.encode(longer),
          "after a cancel, the next tokenization equals a clean tokenizer's");
    std::filesystem::remove(path);
}

// A CAM++ speaker encoder at the narrowest width campplus_embed runs (growth
// 32, 128 bottleneck channels), one layer per dense block.
constexpr int CAM_HEAD = 32;
constexpr int CAM_INIT = 32;
constexpr int CAM_GROWTH = 32;
constexpr int CAM_BOTTLENECK = 128;
constexpr int CAM_EMBD = 192;
constexpr int CAM_FCM = CAM_HEAD * (80 / 8);

void add_cam_bn(GgufBuilder & b, const std::string & base, int64_t channels) {
    b.add1(base + "/s", channels);
    b.add1(base + "/b", channels);
}

void add_cam_res_block(GgufBuilder & b, const std::string & base, bool shortcut) {
    b.add1(base + "/conv1/weight", 9 * CAM_HEAD * CAM_HEAD);
    add_cam_bn(b, base + "/bn1", CAM_HEAD);
    b.add1(base + "/conv2/weight", 9 * CAM_HEAD * CAM_HEAD);
    add_cam_bn(b, base + "/bn2", CAM_HEAD);
    if (shortcut) {
        b.add1(base + "/shortcut/0/weight", CAM_HEAD * CAM_HEAD);
        add_cam_bn(b, base + "/shortcut/1", CAM_HEAD);
    }
}

// One dense block and its transition; returns the channels after both.
int add_cam_block(GgufBuilder & b, int index, int channels) {
    const std::string block = "campplus/xvector/block" + std::to_string(index) + "/tdnnd1";
    add_cam_bn(b, block + "/nonlinear1/batchnorm", channels);
    b.add1(block + "/linear1/weight", (int64_t) channels * CAM_BOTTLENECK);
    add_cam_bn(b, block + "/nonlinear2/batchnorm", CAM_BOTTLENECK);
    b.add1(block + "/cam_layer/linear_local/weight", 3 * CAM_BOTTLENECK * CAM_GROWTH);
    b.add1(block + "/cam_layer/linear1/weight", CAM_BOTTLENECK * CAM_BOTTLENECK / 2);
    b.add1(block + "/cam_layer/linear1/bias", CAM_BOTTLENECK / 2);
    b.add1(block + "/cam_layer/linear2/weight", CAM_BOTTLENECK / 2 * CAM_GROWTH);
    b.add1(block + "/cam_layer/linear2/bias", CAM_GROWTH);
    const int grown = channels + CAM_GROWTH;
    const std::string transit = "campplus/xvector/transit" + std::to_string(index);
    add_cam_bn(b, transit + "/nonlinear/batchnorm", grown);
    b.add1(transit + "/linear/weight", (int64_t) grown * (grown / 2));
    return grown / 2;
}

void add_campplus(GgufBuilder & b) {
    gguf_set_val_u32(b.file, "campplus.feat_dim", 80);
    gguf_set_val_u32(b.file, "campplus.embedding_size", CAM_EMBD);
    gguf_set_val_u32(b.file, "campplus.init_channels", CAM_INIT);
    gguf_set_val_u32(b.file, "campplus.growth_rate", CAM_GROWTH);
    gguf_set_val_u32(b.file, "campplus.bn_size", CAM_BOTTLENECK / CAM_GROWTH);
    for (const char * key : {"campplus.block1_layers", "campplus.block2_layers", "campplus.block3_layers"}) {
        gguf_set_val_u32(b.file, key, 1);
    }
    b.add1("campplus/head/conv1/weight", 9 * CAM_HEAD);
    add_cam_bn(b, "campplus/head/bn1", CAM_HEAD);
    add_cam_res_block(b, "campplus/head/layer1/0", true);
    add_cam_res_block(b, "campplus/head/layer1/1", false);
    add_cam_res_block(b, "campplus/head/layer2/0", true);
    add_cam_res_block(b, "campplus/head/layer2/1", false);
    b.add1("campplus/head/conv2/weight", 9 * CAM_HEAD * CAM_HEAD);
    add_cam_bn(b, "campplus/head/bn2", CAM_HEAD);
    b.add1("campplus/xvector/tdnn/linear/weight", 5 * CAM_FCM * CAM_INIT);
    add_cam_bn(b, "campplus/xvector/tdnn/nonlinear/batchnorm", CAM_INIT);
    int channels = CAM_INIT;
    for (int block = 1; block <= 3; ++block) {
        channels = add_cam_block(b, block, channels);
    }
    add_cam_bn(b, "campplus/xvector/out_nonlinear/batchnorm", channels);
    b.add1("campplus/xvector/dense/linear/weight", (int64_t) channels * 2 * CAM_EMBD);
    add_cam_bn(b, "campplus/xvector/dense/nonlinear/batchnorm", CAM_EMBD);
}

// A speech codec GGUF with what SpeechCodec reads before decoding: the VQ
// tokenizer fixture, the prompt mel and Kaldi filterbanks, a CAM++ encoder
// and a default voice of `voice_samples` at the tokenizer's rate.
std::filesystem::path write_codec(const char * tag, int64_t voice_samples) {
    std::mt19937 rng(WEIGHT_SEED);
    GgufBuilder b;
    b.random = &rng;
    b.constants["whispervq.mel_filters"] = {GGML_TYPE_F32, VQ_MEL_FILTER};
    b.constants["s3gen/mel_fb/24k_80"] = {GGML_TYPE_F32, VQ_MEL_FILTER};
    b.constants["campplus/mel_fb_kaldi_80"] = {GGML_TYPE_F32, VQ_MEL_FILTER};
    add_vq_meta(b.file);
    gguf_set_val_u32(b.file, "s3gen.encoder.token_mel_ratio", 1);
    gguf_set_val_u32(b.file, "s3gen.spk_embed_dim", CAM_EMBD);
    gguf_set_val_u32(b.file, "moss-speech-codec.voice.sample_rate", VQ_SAMPLE_RATE);
    speech_add_vq_tensors(b);
    b.add1("s3gen/mel_fb/24k_80", 80 * 961);
    b.add1("campplus/mel_fb_kaldi_80", 80 * 257);
    b.add1("voice.default_audio", voice_samples);
    add_campplus(b);
    const auto path = moss_fixtures::temp_gguf(tag);
    b.write(path);
    return path;
}

bool same_conditioning(const SpeechVoice & a, const SpeechVoice & b) {
    return a.tokens == b.tokens && a.feat_frames == b.feat_frames && a.feat == b.feat;
}

// SpeechCodec caches the default voice, so a cancel while it is first
// tokenized must leave nothing behind: the call reports cancelled (never a
// voice built from the tail segment's codes against the head's mel frames),
// and the next default voice equals a clean codec's.
void test_default_voice_after_cancel() {
    const auto path = write_codec("speech-codec-voice", VQ_CHUNK * 8 + VQ_CHUNK / 2);
    SpeechCodec clean(path.string(), {}, 1);
    const SpeechVoice expected = clean.default_voice();
    check(expected.tokens.size() > (size_t) (VQ_CHUNK / 2 / clean.tokenizer().config().samples_per_token()),
          "the default voice keeps more tokens than its tail segment yields");

    SpeechCodec codec(path.string(), {}, 1);
    std::atomic<bool> cancel{true};
    codec.tokenizer().set_cancel(&cancel);
    bool cancelled = false;
    try {
        (void) codec.default_voice();
    } catch (const TokenizationCancelled &) {
        cancelled = true;
    }
    check(cancelled, "a cancel while the default voice is tokenized reports cancelled");
    cancel = false;
    check(same_conditioning(codec.default_voice(), expected),
          "after a cancel, the default voice equals a clean codec's");
    std::filesystem::remove(path);
}

// coreml_pending reports only segments that ran on ggml: a segment cancelled
// during a pending acquisition never ran, while an earlier pending segment of
// the same run that did run on ggml keeps the bit.
void test_tokenizer_pending_only_for_segments_that_ran() {
    const auto path = write_vq("speech-vq-pending", WEIGHT_SEED);
    SpeechTokenizer tokenizer(path.string(), {}, 1);
    auto stage = std::make_shared<ScriptedStage>();
    stage->pending = true;
    stage->block_until_cancel = true;
    tokenizer.attach_stage(stage);
    std::atomic<bool> cancel{false};
    tokenizer.set_cancel(&cancel);
    const std::vector<float> one = random_signal(VQ_CHUNK, AUDIO_SEED);

    tokenizer.begin_run();
    check(cancelled_during_acquisition(*stage, cancel, [&] { tokenizer.encode(one); }) && !tokenizer.run_pending(),
          "a segment cancelled during a pending acquisition is not reported pending");

    stage->acquires = 0;
    stage->block_from_acquire = 2;
    tokenizer.begin_run();
    std::vector<float> two = one;
    two.insert(two.end(), one.begin(), one.end());
    check(cancelled_during_acquisition(*stage, cancel, [&] { tokenizer.encode(two); }) && tokenizer.run_pending(),
          "an earlier segment that ran on ggml keeps the run pending after a later cancel");
    std::filesystem::remove(path);
}

// A tokenizer with no Core ML route (this fixture matches no template; a
// build without Core ML has none at all), the stage SpeechEngine reports,
// still answers in the shared schema: a schema-1 status naming the stage, and
// request groups that succeed with the stage skipped whenever their scope
// covers it.
void test_tokenizer_status_without_a_route() {
    const auto path = write_vq("speech-vq-status", WEIGHT_SEED);
    {
        SpeechTokenizer tokenizer(path.string(), {}, 1);
        const auto status = nlohmann::json::parse(tokenizer.coreml().status());
        check(status.value("schema", 0) == 1 && status.value("engine", "") == "moss" &&
                  status.contains("generation") && status["stages"].size() == 1 &&
                  status["stages"][0]["stage"] == "speech-tokenizer" && status["stages"][0]["route"] == "none",
              "the tokenizer status is schema 1 with the route-none stage (" + status.dump() + ")");
        const auto skipped = [](const std::string & group) {
            const auto j = nlohmann::json::parse(group);
            return j.value("success", false) && j["slots"].empty() && j["skipped_route_none"].size() == 1 &&
                   j["skipped_route_none"][0]["stage"] == "speech-tokenizer";
        };
        const std::atomic<uint64_t> cancels{0};
        check(skipped(tokenizer.coreml().construction_json()),
              "the default construction group skips the route-none tokenizer");
        check(skipped(tokenizer.coreml().prewarm(tts_cpp::CoremlOptions::Prewarm::all, false, cancels)),
              "a prewarm of every stage skips the route-none tokenizer");
        const auto none =
            nlohmann::json::parse(tokenizer.coreml().prewarm(tts_cpp::CoremlOptions::Prewarm::none, false, cancels));
        check(none.value("success", false) && none["skipped_route_none"].empty(), "a prewarm of nothing skips nothing");
    }
    std::filesystem::remove(path);
}

// MOSS_COREML_DISABLE wins over use = require: the effective policy is off, so
// a full segment runs on ggml instead of failing as strict.
void test_tokenizer_kill_switch_beats_require() {
    const auto path = write_vq("speech-vq-kill", WEIGHT_SEED);
    tts_cpp::CoremlOptions required;
    required.use = tts_cpp::CoremlOptions::Use::require;
    const std::vector<float> audio = random_signal(VQ_CHUNK, AUDIO_SEED);
    setenv(COREML_DISABLE_ENV, "1", 1);
    {
        SpeechTokenizer tokenizer(path.string(), {}, 1, AttentionLayout::Automatic, required);
        bool ok = true;
        try {
            tokenizer.encode(audio);
        } catch (const std::exception &) {
            ok = false;
        }
        check(ok && !tokenizer.coreml().strict(), "MOSS_COREML_DISABLE turns use = require off");
    }
    unsetenv(COREML_DISABLE_ENV);
    SpeechTokenizer strict(path.string(), {}, 1, AttentionLayout::Automatic, required);
    expect_failure([&] { strict.encode(audio); }, COREML_STRICT_ENV,
                   "use = require without a Core ML route fails a full segment");
    std::filesystem::remove(path);
}

tts_cpp::moss::SpeechRequest valid_request() {
    tts_cpp::moss::SpeechRequest request;
    request.messages.push_back({tts_cpp::moss::SpeechRole::User, {}, std::vector<float>(1600, 0.1f), 16000});
    return request;
}

void test_request_validation() {
    validate_speech_request(valid_request());
    auto reject = [](auto mutate, const char * needle, const char * label) {
        tts_cpp::moss::SpeechRequest request = valid_request();
        mutate(request);
        expect_failure([&] { validate_speech_request(request); }, needle, label);
    };
    reject([](auto & r) { r.messages.clear(); }, "messages", "no messages");
    reject([](auto & r) { r.messages.back().role = tts_cpp::moss::SpeechRole::Assistant; }, "last message",
           "an assistant turn last");
    reject([](auto & r) { r.messages.back().text = "both"; }, "exactly one", "text and audio together");
    reject([](auto & r) { r.messages.back().sample_rate = 100; }, "sample rate", "an invalid sample rate");
    reject([](auto & r) { r.temperature = 0.0f; }, "temperature", "zero temperature when sampling");
    reject([](auto & r) { r.top_p = 1.5f; }, "top_p", "top_p above one");
    reject([](auto & r) { r.max_new_tokens = -1; }, "max_new_tokens", "negative max_new_tokens");
    reject([](auto & r) { r.max_reply_seconds = NAN; }, "max_reply_seconds", "a non-finite reply limit");
    reject([](auto & r) { r.voice = {0.1f}; r.voice_sample_rate = 0; }, "voice prompt", "a voice without a rate");
    reject([](auto & r) { r.voice.assign(16000 * 61, 0.1f); r.voice_sample_rate = 16000; }, "voice prompt",
           "a voice longer than 60 s");
    auto large_budget = valid_request();
    large_budget.max_new_tokens = 4097;
    validate_speech_request(large_budget);
    check(speech_generation_budget(100, 0, 32768) == 32668,
          "default reply budget uses remaining context instead of stopping at 1000 or 4096 tokens");
    check(speech_generation_budget(30000, 0, 32768) == 2768,
          "default reply budget accounts for conversation history");
    check(speech_generation_budget(100, 4097, 32768) == 4097,
          "an explicitly requested budget above 4096 is allowed when it fits the context");
    check(speech_generation_budget(10, 20, 30) == 20, "an explicit budget fits exactly in remaining context");
    expect_failure([] { speech_generation_budget(11, 20, 30); }, "context", "explicit budget exceeds remaining context");
    expect_failure([] { speech_generation_budget(30, 0, 30); }, "context", "a full context cannot start a reply");
    expect_failure([] { speech_generation_budget(31, 0, 30); }, "context", "an oversized prompt cannot start a reply");
    expect_failure([] { speech_generation_budget(std::numeric_limits<size_t>::max(), 0, 30); }, "context",
                   "an oversized prompt is checked before converting its size");
    expect_failure([] { speech_generation_budget(10, -1, 30); }, "max_new_tokens", "a negative generation budget");
    check_speech_context(10, 20, 30);
    expect_failure([] { check_speech_context(11, 20, 30); }, "context", "a conversation past the model context");
    tts_cpp::moss::SpeechRequest greedy = valid_request();
    greedy.greedy = true;
    greedy.temperature = 0.0f;
    validate_speech_request(greedy);
}

void test_cli_flags() {
    using tts_cpp::moss::cli::CliArgs;
    using tts_cpp::moss::cli::parse_args;
    const char * full[] = {"moss-cli", "--mode", "s2s", "--model", "lm.gguf", "--codec", "codec.gguf", "--audio",
                           "q.wav", "--voice", "v.wav", "--system", "be brief", "--max-reply-seconds", "12",
                           "--max-new-tokens", "300", "--greedy", "--top-k", "5", "--seed", "7", "--text-reply"};
    CliArgs args;
    check(parse_args(23, full, args), "s2s flags parse");
    check(args.s2s_options.model_path == "lm.gguf" && args.s2s_options.codec_path == "codec.gguf" &&
          args.audio_path == "q.wav" && args.voice_path == "v.wav" && args.system_prompt == "be brief" &&
          args.s2s_request.max_reply_seconds == 12.0f && args.s2s_request.max_new_tokens == 300 &&
          args.s2s_request.greedy && args.s2s_request.top_k == 5 && args.s2s_request.seed == 7 &&
          args.s2s_request.text_reply, "s2s values land in the request");
    const char * defaults[] = {"moss-cli", "--mode", "s2s", "--model", "lm.gguf", "--codec", "c.gguf", "--audio",
                               "q.wav"};
    CliArgs plain;
    check(parse_args(9, defaults, plain) && plain.s2s_request.max_new_tokens == 0,
          "without --max-new-tokens the engine default applies");
    const char * no_codec[] = {"moss-cli", "--mode", "s2s", "--model", "lm.gguf", "--audio", "q.wav"};
    CliArgs missing;
    check(!parse_args(7, no_codec, missing), "--codec is required");
    const char * streaming[] = {"moss-cli", "--mode", "s2s", "--model", "lm.gguf", "--codec", "c.gguf", "--audio",
                                "q.wav", "--stream"};
    CliArgs stream;
    check(!parse_args(10, streaming, stream), "--stream is rejected in s2s mode");
}

} // namespace

int main() {
    try {
        test_logit_comparison_rejects_nonfinite();
        test_generation_switches_channels();
        test_generation_constraints();
        test_generation_limits();
        test_generation_heads();
        test_generation_text_minimum();
        test_reply_codes_follow_speech();
        test_prompt_layout();
        test_reply_text();
        test_lm_loads_and_validates();
        test_lm_rejections();
        test_lm_batches_and_steps();
        test_lm_skips_the_text_head();
        test_lm_weight_tiers();
        test_cache_memory_guard();
        test_stage_residency_policy();
        test_stage_release_retries_prefill();
        test_stage_planning_failures_keep_staging();
        test_options_keep_their_field_order();
        test_generation_loop();
        test_segment_arithmetic();
        test_tokenizer_encodes();
        test_tokenizer_rejections();
        test_request_validation();
        test_cli_flags();
        test_tokenizer_capacity();
        test_tokenizer_sidecar_routing();
        test_tokenizer_partial_segments_stay_on_ggml();
        test_tokenizer_sidecar_fallback();
        test_tokenizer_sidecar_strict();
        test_tokenizer_stage_acquisition();
        test_tokenizer_cancel_during_acquisition();
        test_default_voice_after_cancel();
        test_tokenizer_pending_only_for_segments_that_ran();
        test_tokenizer_kill_switch_beats_require();
        test_tokenizer_status_without_a_route();
    } catch (const std::exception & e) {
        std::fprintf(stderr, "unexpected: %s\n", e.what());
        return 1;
    }
    if (failures == 0) {
        std::printf("moss speech: OK\n");
        return 0;
    }
    std::fprintf(stderr, "moss speech: %d failures\n", failures);
    return 1;
}
