#include "conversation/adapters.h"
#include "played_speech.h"
#include "word_prefix.h"

#include <cstdlib>
#include <iostream>
#include <stdexcept>

using namespace qvac::conversation;
using namespace qvac::conversation::app;

namespace {
constexpr auto sentence =
    "The silver box contains several pictures of quiet villages and mountain roads "
    "that we visited during our summer holiday.";
constexpr auto played_clause = "The silver box contains several pictures";
constexpr auto unplayed_clause = "of quiet villages and mountain roads that we visited during our summer holiday.";

void require(bool condition, const char * message) {
    if (!condition) throw std::runtime_error(message);
}

void synthesize_clause(Synthesizer & synthesizer, const std::string & text, Audio & generated, Cancellation & stop) {
    synthesizer.synthesize({text}, [&](const float * samples, std::size_t count, int rate) {
        require(generated.samples.empty() || generated.sample_rate == rate, "TTS fixture changed sample rates");
        generated.sample_rate = rate;
        generated.samples.insert(generated.samples.end(), samples, samples + count);
        return true;
    }, stop);
}

std::size_t confirm_cut(Recognizer & recognizer, const Audio & generated, std::size_t played_frames, Cancellation & stop) {
    PlayedSpeechBuffer playback;
    playback.enable(true);
    playback.mark(std::char_traits<char>::length(sentence), false, 0);
    playback.append(generated.samples.data(), generated.samples.size(), generated.sample_rate, 0);
    playback.mark(std::char_traits<char>::length(sentence), true, generated.samples.size());
    const auto snapshot = playback.take(played_frames);
    require(snapshot.audio.samples.size() == played_frames,
            "The real-model fixture included PCM beyond the simulated playback clock");
    const auto audio = resample_played_speech(snapshot.audio);
    require(has_word_feedback_evidence(audio), "The truncated real TTS fixture has insufficient audio evidence");
    const auto transcript = recognizer.transcribe(audio, stop);
    const auto prefix = confirmed_word_prefix(sentence, transcript);
    std::cout << "Partial PCM: " << audio.samples.size() << " samples at " << audio.sample_rate
              << " Hz\nASR: " << transcript << "\nConfirmed prefix: " << std::string(sentence).substr(0, prefix) << '\n';
    require(prefix < std::char_traits<char>::length(played_clause),
            "Real played-prefix ASR confirmed a word in the unplayed clause");
    return prefix;
}

void test_partial_playback(Recognizer & recognizer, Synthesizer & synthesizer) {
    Cancellation stop;
    Audio generated;
    // The fixture joins two real TTS clauses so its playback cut has a known
    // lexical boundary without using a timing estimate or an alignment model.
    synthesize_clause(synthesizer, played_clause, generated, stop);
    const auto played_frames = generated.samples.size();
    synthesize_clause(synthesizer, unplayed_clause, generated, stop);
    require(!generated.samples.empty(), "Supertonic produced no confirmation fixture audio");
    require(played_frames > 0 && played_frames < generated.samples.size(), "TTS fixture has no unplayed sentence tail");
    struct Fraction { std::size_t numerator, denominator; };
    constexpr Fraction cuts[] = {{1, 2}, {2, 3}, {1, 1}};
    bool advanced = false;
    for (const auto cut : cuts) {
        advanced = confirm_cut(recognizer, generated, played_frames * cut.numerator / cut.denominator, stop) > 0 || advanced;
    }
    require(advanced, "No real ASR/TTS partial prefix could be confirmed conservatively");
}
} // namespace

int main() {
    const auto * asr_path = std::getenv("CONVERSATION_TEST_WORD_ASR");
    const auto * tts_path = std::getenv("CONVERSATION_TEST_WORD_TTS");
    if (!asr_path || !*asr_path || !tts_path || !*tts_path) {
        std::cout << "Word-feedback model test skipped: set CONVERSATION_TEST_WORD_ASR and CONVERSATION_TEST_WORD_TTS\n";
        return 77;
    }
    try {
        configure_runtime_logging(false);
        RecognizerConfig asr;
        asr.model_path = asr_path;
        asr.language = "en";
        SynthesizerConfig tts;
        tts.model_path = tts_path;
        auto recognizer = make_recognizer(asr);
        auto synthesizer = make_synthesizer(tts);
        test_partial_playback(*recognizer, *synthesizer);
        std::cout << "Real ASR/TTS word-feedback checks passed\n";
    } catch (const std::exception & error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
