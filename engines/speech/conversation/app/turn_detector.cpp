#include "audio.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace qvac::conversation::app {
namespace {
constexpr int milliseconds_per_second = 1000;
std::size_t samples_for_ms(int milliseconds) {
    return static_cast<std::size_t>(milliseconds) * capture_sample_rate / milliseconds_per_second;
}
}

TurnDetector::TurnDetector(CaptureOptions options) : options_(options) {
    if (!std::isfinite(options.threshold) || options.threshold <= 0 || options.threshold >= 1 ||
        options.silence_ms <= 0 || options.minimum_speech_ms <= 0 ||
        options.maximum_utterance_ms < options.silence_ms + options.minimum_speech_ms ||
        options.interruption_speech_ms <= 0 ||
        options.playback_barge_in_ms < 0 || options.playback_barge_in_ms > 5000 ||
        !std::isfinite(options.speech_probability_threshold) ||
        options.speech_probability_threshold <= 0 || options.speech_probability_threshold >= 1 ||
        options.preroll_ms < 0 || options.preroll_ms > milliseconds_per_second * 5 ||
        options.speech_preroll_ms < 0 || options.speech_preroll_ms > milliseconds_per_second * 5) {
        throw std::invalid_argument("Invalid voice activity detection settings");
    }
    audio_.reserve(samples_for_ms(options.maximum_utterance_ms));
}

bool TurnDetector::push(const float * samples, std::size_t count, bool hold_candidate) {
    if (count == 0) return false;
    double energy = 0;
    for (std::size_t i = 0; i < count; ++i) energy += samples[i] * samples[i];
    const auto probability = options_.speech_probability ? options_.speech_probability(samples, count) : 1.0f;
    if (!std::isfinite(probability) || probability > 1.0f) {
        throw std::runtime_error("Speech classifier returned an invalid probability");
    }
    const bool voiced = std::sqrt(energy / count) >= options_.threshold &&
        (!options_.speech_probability || probability >= options_.speech_probability_threshold);
    voiced_last_frame_ = voiced;
    if (!started_ && !voiced) {
        const auto desired_preroll = options_.speech_probability
            ? std::max(options_.preroll_ms, options_.speech_preroll_ms) : options_.preroll_ms;
        const auto preroll = samples_for_ms(std::min(desired_preroll, options_.maximum_utterance_ms / 2));
        if (count >= preroll) audio_.assign(samples + count - preroll, samples + count);
        else {
            if (audio_.size() + count > preroll) {
                audio_.erase(audio_.begin(), audio_.begin() + (audio_.size() + count - preroll));
            }
            audio_.insert(audio_.end(), samples, samples + count);
        }
        return false;
    }
    // Keep the endpoint while waiting for a score, but let new speech reopen it.
    if (hold_candidate && started_ && !voiced && silence_samples_ >= samples_for_ms(options_.silence_ms)) return true;
    started_ = true;
    const auto capacity = samples_for_ms(options_.maximum_utterance_ms);
    const auto accepted = std::min(count, capacity - audio_.size());
    audio_.insert(audio_.end(), samples, samples + accepted);
    if (audio_.size() == capacity) exceeded_limit_ = true;
    update_activity(voiced, count);
    if (silence_samples_ < samples_for_ms(options_.silence_ms)) return false;
    if (has_speech() || exceeded_limit_ || hold_candidate) return true;
    audio_.clear();
    started_ = false;
    speech_samples_ = silence_samples_ = 0;
    return false;
}

void TurnDetector::update_activity(bool voiced, std::size_t count) {
    if (voiced) {
        const auto limit = samples_for_ms(options_.minimum_speech_ms);
        speech_samples_ += std::min(count, limit - speech_samples_);
        silence_samples_ = 0;
    } else {
        // Before onset, isolated impulses must not accumulate into a speech turn.
        if (!has_speech()) speech_samples_ = 0;
        const auto limit = samples_for_ms(options_.silence_ms);
        silence_samples_ += std::min(count, limit - silence_samples_);
    }
}

bool TurnDetector::has_speech() const {
    return speech_samples_ >= samples_for_ms(options_.minimum_speech_ms);
}

void TurnDetector::accept_candidate() {
    if (started_) speech_samples_ = samples_for_ms(options_.minimum_speech_ms);
}

std::vector<float> TurnDetector::take() {
    if (exceeded_limit_ || !has_speech()) return {};
    return std::move(audio_);
}
}
