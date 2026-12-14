#include "duplex_capture.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>

namespace qvac::conversation::app {
namespace {
constexpr int milliseconds_per_second = 1000;
constexpr std::size_t analysis_frame_samples = capture_sample_rate / 50;
constexpr std::size_t reference_capacity = capture_sample_rate;
constexpr std::size_t maximum_echo_delay = capture_sample_rate * 2 / 5;
constexpr std::size_t echo_stride = 4;
constexpr float minimum_adaptive_threshold = 0.0015f;
constexpr float noise_multiplier = 3.0f;
constexpr float minimum_noise_rms = 0.000001f;
constexpr double minimum_echo_correlation = 0.68;
constexpr double maximum_echo_gain = 4.0;
constexpr int retained_tail_ms = 200;
constexpr int barge_in_pause_ms = 120;
constexpr int learned_barge_in_pause_ms = 560;
constexpr int learned_barge_in_minimum_ms = 60;
constexpr int maximum_interjection_guard_ms = 10000;
constexpr auto reference_expiration = std::chrono::milliseconds(500);

std::size_t sample_count(int milliseconds) {
    return static_cast<std::size_t>(milliseconds) * capture_sample_rate / milliseconds_per_second;
}

float rms(const float * samples, std::size_t count) {
    double energy = 0;
    for (std::size_t index = 0; index < count; ++index) energy += double(samples[index]) * samples[index];
    return count ? static_cast<float>(std::sqrt(energy / count)) : 0.0f;
}

AudioClock::duration frame_duration(std::size_t count) {
    using CaptureSamples = std::chrono::duration<std::size_t, std::ratio<1, capture_sample_rate>>;
    return std::chrono::duration_cast<AudioClock::duration>(CaptureSamples(count));
}

struct EchoMatch {
    double correlation = 0;
    double gain = 0;
    std::size_t start = 0;
};

EchoMatch match_echo(const float * samples, std::size_t count, const std::vector<float> & reference,
                     std::size_t start, std::size_t stride) {
    double dot = 0, input_energy = 0, reference_energy = 0;
    for (std::size_t index = 0; index < count; index += stride) {
        dot += double(samples[index]) * reference[start + index];
        input_energy += double(samples[index]) * samples[index];
        reference_energy += double(reference[start + index]) * reference[start + index];
    }
    if (reference_energy < std::numeric_limits<double>::epsilon() || input_energy < std::numeric_limits<double>::epsilon()) return {};
    return {std::abs(dot) / std::sqrt(reference_energy * input_energy), dot / reference_energy, start};
}

std::vector<CaptureUpdate> wrap_capture_update(CaptureUpdate update) {
    std::vector<CaptureUpdate> updates;
    updates.push_back(std::move(update));
    return updates;
}
}

std::optional<capture_detail::EchoSearchWindow> capture_detail::find_echo_search_window(const std::vector<float> & reference,
    std::size_t frame_samples, std::size_t maximum_delay) {
    if (!frame_samples || reference.size() < frame_samples) return std::nullopt;
    const auto last_start = reference.size() - frame_samples;
    const auto first_start = last_start > maximum_delay ? last_start - maximum_delay : 0;
    const auto audible = std::any_of(reference.begin() + first_start, reference.end(),
        [](float sample) { return sample != 0.0f; });
    if (!audible) return std::nullopt;
    return EchoSearchWindow{first_start, last_start};
}

DuplexCaptureProcessor::DuplexCaptureProcessor(CaptureOptions options, bool playback_echo_cancelled)
    : options_(options), detector_(options), effective_threshold_(options.threshold),
      playback_echo_cancelled_(playback_echo_cancelled) {
    if (options.priming_ms < 0 || options.priming_ms > milliseconds_per_second * 5 ||
        options.preroll_ms < 0 || options.preroll_ms > milliseconds_per_second * 5) {
        throw std::invalid_argument("Microphone priming and preroll must be between zero and five seconds");
    }
    if (options.interjection_guard_silence_ms <= 0 ||
        options.interjection_guard_max_ms < options.interjection_guard_silence_ms ||
        options.interjection_guard_max_ms > maximum_interjection_guard_ms) {
        throw std::invalid_argument("Interjection guard requires a positive quiet interval within a bounded duration");
    }
    priming_.reserve(sample_count(options.priming_ms) + analysis_frame_samples);
    if (!playback_echo_cancelled_) reference_.reserve(reference_capacity);
}

void DuplexCaptureProcessor::set_responding(bool responding) {
    if (!responding && guarding_interjection_) {
        guarding_interjection_ = false;
        reset_detector();
    }
    if (responding && !responding_) {
        interruption_speech_samples_ = 0;
        interruption_quiet_samples_ = 0;
        overlap_candidate_ = overlap_completed_ = false;
        voiced_onset_ = {};
        response_playback_sequence_ = audible_playback_sequence_.load(std::memory_order_relaxed);
        if (options_.speech_probability_reset) options_.speech_probability_reset();
    }
    responding_ = responding;
}

void DuplexCaptureProcessor::record_playback(const float * samples, std::size_t count, int rate) {
    if (!count) return;
    if (!samples || rate < 8000 || rate > 192000) throw std::invalid_argument("Invalid playback reference PCM");
    // The device callback supplies its actual output, including zero-filled
    // underruns. Queued synthesis and silent callbacks cannot start the guard.
    if (std::any_of(samples, samples + count, [](float sample) { return sample != 0.0f; })) {
        audible_playback_sequence_.fetch_add(1, std::memory_order_relaxed);
    }
    if (playback_echo_cancelled_) return;
    std::lock_guard<std::mutex> lock(reference_mutex_);
    if (rate != reference_rate_) { reference_fraction_ = 0; reference_rate_ = rate; }
    const double ratio = static_cast<double>(rate) / capture_sample_rate;
    const auto produced = static_cast<std::size_t>(std::max(0.0, std::ceil((double(count) - reference_fraction_) / ratio)));
    double first = reference_fraction_;
    if (produced >= reference_capacity) {
        reference_.clear();
        first += (produced - reference_capacity) * ratio;
    } else if (reference_.size() + produced > reference_capacity) {
        reference_.erase(reference_.begin(), reference_.begin() + (reference_.size() + produced - reference_capacity));
    }
    for (double index = first; index < count; index += ratio) {
        reference_.push_back(samples[static_cast<std::size_t>(index)]);
    }
    const auto consumed = std::ceil((double(count) - reference_fraction_) / ratio);
    reference_fraction_ += consumed * ratio - count;
    reference_time_ = std::chrono::steady_clock::now();
}

void DuplexCaptureProcessor::calibrate() {
    if (options_.adaptive_threshold) {
        std::sort(calibration_rms_.begin(), calibration_rms_.end());
        const auto noise = calibration_rms_.empty() ? 0.0f : calibration_rms_[calibration_rms_.size() / 5];
        effective_threshold_ = std::min(options_.threshold, std::max(minimum_adaptive_threshold, noise * noise_multiplier));
    }
    reset_detector(false);
    ready_ = true;
}

void DuplexCaptureProcessor::reset_detector(bool reset_classifier) {
    auto calibrated = options_;
    calibrated.threshold = effective_threshold_;
    detector_ = TurnDetector(calibrated);
    interruption_speech_samples_ = streamed_samples_ = 0;
    interruption_quiet_samples_ = 0;
    overlap_candidate_ = overlap_completed_ = false;
    voiced_onset_ = last_voiced_ = {};
    streaming_ = false;
    if (reset_classifier && options_.speech_probability_reset) options_.speech_probability_reset();
}

void DuplexCaptureProcessor::append_live_audio(CaptureUpdate & update) {
    const auto & audio = detector_.audio_samples();
    if (!streaming_) { streaming_ = true; update.speech_started = true; }
    update.live_samples.insert(update.live_samples.end(), audio.begin() + streamed_samples_, audio.end());
    streamed_samples_ = audio.size();
}

bool DuplexCaptureProcessor::can_endpoint() const noexcept {
    return ready_ && !guarding_interjection_ && !overlap_candidate_ && detector_.has_speech() && !detector_.exceeded_limit();
}

CaptureUpdate DuplexCaptureProcessor::force_endpoint(bool guard_until_pause) {
    CaptureUpdate update;
    if (!can_endpoint()) return update;
    append_live_audio(update);
    update.completed = true;
    update.speech_end = last_voiced_;
    update.samples = detector_.take();
    reset_detector();
    guarding_interjection_ = guard_until_pause;
    guard_playback_started_ = false;
    guard_playback_sequence_ = audible_playback_sequence_.load(std::memory_order_relaxed);
    guard_samples_ = guard_silence_samples_ = 0;
    return update;
}

bool DuplexCaptureProcessor::suppress_continuation(const float * samples, std::size_t count) {
    if (!guarding_interjection_) return false;
    if (!guard_playback_started_) {
        if (audible_playback_sequence_.load(std::memory_order_relaxed) == guard_playback_sequence_) return true;
        guard_playback_started_ = true;
        reset_detector();
    }
    detector_.push(samples, count);
    guard_samples_ += count;
    if (detector_.voiced_last_frame()) guard_silence_samples_ = 0;
    else guard_silence_samples_ += count;
    if (guard_silence_samples_ >= sample_count(options_.interjection_guard_silence_ms) ||
        guard_samples_ >= sample_count(options_.interjection_guard_max_ms)) {
        guarding_interjection_ = false;
        reset_detector();
    }
    return true;
}

std::vector<float> DuplexCaptureProcessor::remove_echo(const float * samples, std::size_t count) {
    std::vector<float> result(samples, samples + count);
    if (playback_echo_cancelled_) return result;
    std::vector<float> reference;
    {
        std::lock_guard<std::mutex> lock(reference_mutex_);
        if (std::chrono::steady_clock::now() - reference_time_ > reference_expiration) return result;
        reference = reference_;
    }
    const auto window = capture_detail::find_echo_search_window(reference, count, maximum_echo_delay);
    if (!window) return result;
    double input_energy = 0;
    for (std::size_t index = 0; index < count; index += echo_stride) input_energy += double(samples[index]) * samples[index];
    if (input_energy < std::numeric_limits<double>::epsilon()) return result;
    const auto last_start = window->last_start;
    const auto first_start = window->first_start;
    EchoMatch best{0, 0, first_start};
    for (auto start = first_start; start <= last_start; ++start) {
        const auto candidate = match_echo(samples, count, reference, start, echo_stride);
        if (candidate.correlation > best.correlation) best = candidate;
    }
    const auto refine_begin = best.start > echo_stride ? best.start - echo_stride : 0;
    const auto refine_end = std::min(last_start, best.start + echo_stride);
    best = match_echo(samples, count, reference, best.start, 1);
    for (auto start = refine_begin; start <= refine_end; ++start) {
        const auto candidate = match_echo(samples, count, reference, start, 1);
        if (candidate.correlation > best.correlation) best = candidate;
    }
    if (best.correlation < minimum_echo_correlation || std::abs(best.gain) > maximum_echo_gain) return result;
    for (std::size_t index = 0; index < count; ++index) result[index] -= static_cast<float>(best.gain * reference[best.start + index]);
    return result;
}

bool DuplexCaptureProcessor::track_interruption(const float * pcm, std::size_t count, bool completed, CaptureUpdate & update) {
    const auto interruption_samples = sample_count(options_.speech_probability
        ? options_.interruption_speech_ms : options_.minimum_speech_ms);
    if (detector_.voiced_last_frame()) {
        if (!interruption_speech_samples_) {
            voiced_onset_ = last_voiced_ - frame_duration(count);
            overlap_candidate_ = (options_.playback_barge_in_ms > 0 || options_.playback_yield) &&
                audible_playback_sequence_.load(std::memory_order_relaxed) != response_playback_sequence_;
        }
        interruption_speech_samples_ += count;
        interruption_quiet_samples_ = 0;
    } else if (overlap_candidate_) {
        interruption_quiet_samples_ += count;
    } else {
        interruption_speech_samples_ = 0;
    }
    const bool learned = options_.playback_yield && overlap_candidate_;
    const auto decision = options_.playback_yield ? options_.playback_yield(pcm, count, learned && responding_) :
        AmphionLiveDecision{};
    update.playback_yield_score = decision.score;
    const bool model_yield = learned && responding_ && !decision.duration_fallback &&
        update.playback_yield_score.value_or(0.0f) >= options_.playback_yield_threshold &&
        interruption_speech_samples_ >= sample_count(learned_barge_in_minimum_ms);
    const auto required = overlap_candidate_
        ? std::max(interruption_samples, sample_count(options_.playback_barge_in_ms)) : interruption_samples;
    const bool duration_enabled = !learned || decision.duration_fallback || options_.playback_barge_in_ms > 0 || !responding_;
    const bool duration_yield = detector_.has_speech() &&
        ((duration_enabled && interruption_speech_samples_ >= required) || (!overlap_candidate_ && completed));
    if (model_yield || duration_yield) {
        if (model_yield) detector_.accept_candidate();
        if (responding_) {
            update.interrupted = true;
            update.interruption_onset = voiced_onset_;
        }
        responding_ = false;
        overlap_candidate_ = false;
    } else if (overlap_candidate_) {
        const bool wait_for_score = learned && responding_ && !decision.duration_fallback;
        if ((!wait_for_score && completed) ||
            interruption_quiet_samples_ >= sample_count(wait_for_score ? learned_barge_in_pause_ms : barge_in_pause_ms)) {
            if (learned) options_.playback_yield(pcm, 0, false);
            reset_detector();
            return false;
        }
        overlap_completed_ = completed && wait_for_score;
    }
    return true;
}

void DuplexCaptureProcessor::process_frame(const float * samples, std::size_t count, CaptureUpdate & update) {
    const auto cleaned = remove_echo(samples, count);
    if (suppress_continuation(cleaned.data(), cleaned.size())) {
        if (options_.playback_yield) options_.playback_yield(cleaned.data(), count, false);
        return;
    }
    // A pending learned score can arrive after the candidate audio has ended.
    const bool completed = overlap_completed_ ||
        detector_.push(cleaned.data(), cleaned.size(), overlap_candidate_ && responding_ && bool(options_.playback_yield));
    if (detector_.voiced_last_frame()) last_voiced_ = AudioClock::now();
    if (responding_ || overlap_candidate_) {
        if (!track_interruption(cleaned.data(), count, completed, update)) return;
    } else if (options_.playback_yield) {
        options_.playback_yield(cleaned.data(), count, false);
    }
    if (overlap_candidate_) return;
    if (!responding_ && detector_.has_speech()) append_live_audio(update);
    if (!completed) return;
    update.discarded = detector_.exceeded_limit();
    update.completed = true;
    update.speech_end = last_voiced_;
    update.samples = detector_.take();
    const auto closing_silence = sample_count(options_.silence_ms);
    const auto retained_tail = sample_count(std::min(options_.silence_ms, retained_tail_ms));
    if (update.samples.size() > closing_silence) update.samples.resize(update.samples.size() - closing_silence + retained_tail);
    reset_detector();
}

std::vector<CaptureUpdate> DuplexCaptureProcessor::replay_priming() {
    std::vector<CaptureUpdate> updates;
    CaptureUpdate update;
    update.became_ready = true;
    for (std::size_t offset = 0; offset < priming_.size(); offset += analysis_frame_samples) {
        const auto frame_count = std::min(analysis_frame_samples, priming_.size() - offset);
        update.rms = rms(priming_.data() + offset, frame_count);
        process_frame(priming_.data() + offset, frame_count, update);
        if (update.completed) {
            updates.push_back(std::move(update));
            update = {};
        }
    }
    priming_.clear();
    if (updates.empty() || update.speech_started || update.interrupted || !update.live_samples.empty()) {
        updates.push_back(std::move(update));
    }
    return updates;
}

std::vector<CaptureUpdate> DuplexCaptureProcessor::push_updates(const float * samples, std::size_t count) {
    CaptureUpdate update;
    if (!count) return {};
    if (!samples || count > analysis_frame_samples) throw std::invalid_argument("Capture frames must contain at most 20 ms of mono 16 kHz PCM");
    for (std::size_t index = 0; index < count; ++index) {
        if (!std::isfinite(samples[index])) throw std::invalid_argument("Capture PCM must be finite");
    }
    update.rms = rms(samples, count);
    if (!ready_) {
        priming_.insert(priming_.end(), samples, samples + count);
        if (update.rms > minimum_noise_rms && update.rms < options_.threshold) calibration_rms_.push_back(update.rms);
        if (priming_.size() < sample_count(options_.priming_ms)) return wrap_capture_update(std::move(update));
        calibrate();
        return replay_priming();
    }
    process_frame(samples, count, update);
    return wrap_capture_update(std::move(update));
}

CaptureUpdate DuplexCaptureProcessor::push(const float * samples, std::size_t count) {
    auto updates = push_updates(samples, count);
    if (updates.size() > 1) {
        throw std::logic_error("Priming produced multiple capture updates; use push_updates to preserve turn order");
    }
    return updates.empty() ? CaptureUpdate{} : std::move(updates.front());
}

} // namespace qvac::conversation::app
