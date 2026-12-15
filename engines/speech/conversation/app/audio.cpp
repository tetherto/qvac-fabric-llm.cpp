#include "audio.h"
#include "duplex_capture.h"
#include "playback_progress.h"
#include "terminal_display.h"
#include "miniaudio.h"
#ifdef CONVERSATION_HAS_VOICE_PROCESSING_IO
#include "voice_processing_audio.h"
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <condition_variable>
#include <deque>
#include <exception>
#include <filesystem>
#include <iostream>
#include <iterator>
#include <mutex>
#include <stdexcept>
#include <thread>

namespace qvac::conversation::app {
namespace {
constexpr int poll_ms = 10;
constexpr int analysis_frame_samples = capture_sample_rate / 50;
constexpr int capture_buffer_seconds = 2;
constexpr int playback_buffer_seconds = 2;
constexpr int milliseconds_per_second = 1000;
constexpr int playback_tail_margin_ms = 50;
constexpr int playback_period_ms = 20;
constexpr int playback_period_count = 2;
constexpr auto input_level_interval = std::chrono::milliseconds(50);

float frame_rms(const float * samples, std::size_t count) {
    double energy = 0;
    for (std::size_t index = 0; index < count; ++index) energy += double(samples[index]) * samples[index];
    return static_cast<float>(std::sqrt(energy / count));
}

void require_audio(ma_result result, const char * action) {
    if (result != MA_SUCCESS) throw std::runtime_error(std::string(action) + ": " + ma_result_description(result));
}

class AudioContext {
public:
    AudioContext() { require_audio(ma_context_init(nullptr, 0, nullptr, &context), "Initialize audio"); }
    ~AudioContext() { ma_context_uninit(&context); }
    ma_context context{};
};

ma_device_id device_id(ma_context & context, int index, bool capture) {
    ma_device_info * outputs = nullptr;
    ma_device_info * inputs = nullptr;
    ma_uint32 output_count = 0, input_count = 0;
    require_audio(ma_context_get_devices(&context, &outputs, &output_count, &inputs, &input_count), "Enumerate audio devices");
    const auto count = capture ? input_count : output_count;
    if (index < 0 || static_cast<ma_uint32>(index) >= count) throw std::invalid_argument("Audio device index is out of range; use --list-devices");
    return (capture ? inputs : outputs)[index].id;
}

class SampleRing {
public:
    explicit SampleRing(std::size_t capacity) : data_(capacity) {}
    std::size_t write(const float * data, std::size_t count) {
        std::lock_guard<std::mutex> lock(mutex_);
        const auto accepted = std::min(count, data_.size() - size_);
        for (std::size_t i = 0; i < accepted; ++i) data_[(read_ + size_ + i) % data_.size()] = data[i];
        size_ += accepted;
        return accepted;
    }
    std::size_t read(float * data, std::size_t count) {
        std::lock_guard<std::mutex> lock(mutex_);
        const auto accepted = std::min(count, size_);
        for (std::size_t i = 0; i < accepted; ++i) data[i] = data_[(read_ + i) % data_.size()];
        read_ = (read_ + accepted) % data_.size();
        size_ -= accepted;
        return accepted;
    }
    bool empty() { std::lock_guard<std::mutex> lock(mutex_); return size_ == 0; }
    void clear() { std::lock_guard<std::mutex> lock(mutex_); read_ = size_ = 0; }
    void reset_playback() {
        clear();
        consumed_frames_.store(0);
        std::lock_guard<std::mutex> lock(reference_mutex_);
        first_submitted_ = last_submitted_ = {};
    }
    void report_consumed(std::size_t count) {
        if (!muted()) consumed_frames_.fetch_add(count);
    }
    std::uint64_t consumed_frames() const noexcept { return consumed_frames_.load(); }
    void set_reference(std::function<void(const float *, std::size_t, int)> reference, int sample_rate) {
        std::lock_guard<std::mutex> lock(reference_mutex_);
        reference_ = std::move(reference);
        sample_rate_ = sample_rate;
    }
    void report_reference(const float * samples, std::size_t count) noexcept {
        std::lock_guard<std::mutex> lock(reference_mutex_);
        if (reference_) {
            mark_submission(samples, count);
            try { reference_(samples, count, sample_rate_); }
            catch (...) { reference_failed_.store(true); }
        }
    }
    PlaybackTiming playback_timing(std::chrono::milliseconds buffer_delay) {
        std::lock_guard<std::mutex> lock(reference_mutex_);
        return {first_submitted_, last_submitted_, buffer_delay};
    }
    bool reference_failed() const noexcept { return reference_failed_.load(); }
    void set_mute_flags(const std::atomic<bool> * stop, const std::atomic<bool> * interrupted) {
        stop_ = stop;
        interrupted_ = interrupted;
    }
    bool muted() const noexcept { return (stop_ && stop_->load()) || (interrupted_ && interrupted_->load()); }
private:
    std::vector<float> data_;
    std::mutex mutex_;
    std::size_t read_ = 0, size_ = 0;
    std::mutex reference_mutex_;
    std::function<void(const float *, std::size_t, int)> reference_;
    std::atomic<bool> reference_failed_{false};
    std::atomic<std::uint64_t> consumed_frames_{0};
    int sample_rate_ = 0;
    AudioClock::time_point first_submitted_;
    AudioClock::time_point last_submitted_;
    const std::atomic<bool> * stop_ = nullptr;
    const std::atomic<bool> * interrupted_ = nullptr;

    void mark_submission(const float * samples, std::size_t count) {
        const auto first = std::find_if(samples, samples + count, [](float sample) { return sample != 0.0f; });
        if (first == samples + count) return;
        const auto last = std::find_if(std::make_reverse_iterator(samples + count), std::make_reverse_iterator(first),
            [](float sample) { return sample != 0.0f; });
        const auto now = AudioClock::now();
        using Seconds = std::chrono::duration<double>;
        if (first_submitted_ == AudioClock::time_point{}) {
            first_submitted_ = now + std::chrono::duration_cast<AudioClock::duration>(Seconds(double(first - samples) / sample_rate_));
        }
        last_submitted_ = now + std::chrono::duration_cast<AudioClock::duration>(Seconds(double(last.base() - samples) / sample_rate_));
    }
};

struct CaptureState {
    SampleRing ring{capture_sample_rate * capture_buffer_seconds};
    std::atomic<bool> overflow{false};

    void write(const float * samples, std::size_t count) {
        if (ring.write(samples, count) != count) overflow.store(true);
    }
};

void capture_callback(ma_device * device, void *, const void * input, ma_uint32 count) {
    if (!input) return;
    auto & state = *static_cast<CaptureState *>(device->pUserData);
    state.write(static_cast<const float *>(input), count);
}
void render_playback(SampleRing & ring, float * samples, std::size_t count) {
    if (ring.muted()) {
        ring.clear();
        std::fill(samples, samples + count, 0.0f);
    } else {
        const auto copied = ring.read(samples, count);
        std::fill(samples + copied, samples + count, 0.0f);
        if (ring.muted()) std::fill(samples, samples + count, 0.0f);
        else ring.report_consumed(copied);
    }
    ring.report_reference(samples, count);
}
void playback_callback(ma_device * device, void * output, const void *, ma_uint32 count) {
    render_playback(*static_cast<SampleRing *>(device->pUserData), static_cast<float *>(output), count);
}

#ifdef CONVERSATION_HAS_VOICE_PROCESSING_IO
class VoiceCapture {
public:
    explicit VoiceCapture(int rate) : resample_(rate != capture_sample_rate) {
        if (!resample_) return;
        const auto config = ma_linear_resampler_config_init(ma_format_f32, 1, rate, capture_sample_rate);
        require_audio(ma_linear_resampler_init(&config, nullptr, &resampler_), "Initialize voice capture resampler");
    }
    ~VoiceCapture() {
        if (resample_) ma_linear_resampler_uninit(&resampler_, nullptr);
    }
    void write(const float * samples, std::size_t count) noexcept {
        if (!resample_) {
            state.write(samples, count);
            return;
        }
        ma_uint64 consumed = count;
        ma_uint64 produced = converted_.size();
        if (ma_linear_resampler_process_pcm_frames(&resampler_, samples, &consumed, converted_.data(), &produced) != MA_SUCCESS ||
            consumed != count) {
            failed.store(true);
            return;
        }
        state.write(converted_.data(), produced);
    }
    CaptureState state;
    std::atomic<bool> failed{false};
private:
    const bool resample_;
    ma_linear_resampler resampler_{};
    std::vector<float> converted_ = std::vector<float>(capture_sample_rate * capture_buffer_seconds);
};
#endif
}

class DuplexAudioDevice {
public:
#ifdef CONVERSATION_HAS_VOICE_PROCESSING_IO
    explicit DuplexAudioDevice(int rate) : rate_(rate), capture_(rate), device_(rate, this, capture, playback) {}

    bool capture_failed() const { return device_.capture_error() != noErr || capture_.failed.load(); }
    CaptureState & capture_state() { return capture_.state; }
    std::chrono::milliseconds playback_delay() const {
        return std::chrono::ceil<std::chrono::milliseconds>(std::chrono::duration<double>(device_.playback_latency())) +
            std::chrono::milliseconds(playback_tail_margin_ms);
    }
#else
    bool capture_failed() const { return false; }
    CaptureState & capture_state() { return capture_; }
    std::chrono::milliseconds playback_delay() const { return {}; }
#endif

    int rate() const { return rate_; }
    void set_playback(SampleRing * ring) {
        std::lock_guard<std::mutex> lock(playback_mutex_);
        playback_ = ring;
    }

private:
    int rate_ = 0;
    std::mutex playback_mutex_;
    SampleRing * playback_ = nullptr;
#ifdef CONVERSATION_HAS_VOICE_PROCESSING_IO
    VoiceCapture capture_;
    VoiceProcessingAudio device_;

    static void capture(void * context, const float * samples, std::size_t count) noexcept {
        static_cast<DuplexAudioDevice *>(context)->capture_.write(samples, count);
    }

    static void playback(void * context, float * samples, std::size_t count) noexcept {
        auto & duplex = *static_cast<DuplexAudioDevice *>(context);
        std::lock_guard<std::mutex> lock(duplex.playback_mutex_);
        if (duplex.playback_) render_playback(*duplex.playback_, samples, count);
        else std::fill_n(samples, count, 0.0f);
    }
#else
    CaptureState capture_;
#endif
};

std::shared_ptr<DuplexAudioDevice> open_voice_processing_audio(int capture_device, int playback_device,
    int playback_rate, const std::function<void(const std::string &)> & on_fallback) {
#ifdef CONVERSATION_HAS_VOICE_PROCESSING_IO
    if (capture_device >= 0 || playback_device >= 0 || playback_rate <= 0) return {};
    try {
        return std::make_shared<DuplexAudioDevice>(playback_rate);
    } catch (const std::runtime_error & error) {
        if (on_fallback) on_fallback(std::string("Using playback-reference echo suppression. ") + error.what());
    }
#else
    (void) capture_device;
    (void) playback_device;
    (void) playback_rate;
    (void) on_fallback;
#endif
    return {};
}

AudioDevices audio_devices() {
    AudioContext context;
    ma_device_info * outputs = nullptr, * inputs = nullptr;
    ma_uint32 output_count = 0, input_count = 0;
    require_audio(ma_context_get_devices(&context.context, &outputs, &output_count, &inputs, &input_count), "Enumerate audio devices");
    AudioDevices devices;
    for (ma_uint32 i = 0; i < input_count; ++i) devices.capture.push_back({static_cast<int>(i), inputs[i].name, inputs[i].isDefault != 0});
    for (ma_uint32 i = 0; i < output_count; ++i) devices.playback.push_back({static_cast<int>(i), outputs[i].name, outputs[i].isDefault != 0});
    return devices;
}

void list_audio_devices() {
    const auto devices = audio_devices();
    std::cout << "Capture devices:\n";
    for (const auto & device : devices.capture) std::cout << "  " << device.index << ": " << escape_terminal_text(device.name) << (device.is_default ? " (default)" : "") << '\n';
    std::cout << "Playback devices:\n";
    for (const auto & device : devices.playback) std::cout << "  " << device.index << ": " << escape_terminal_text(device.name) << (device.is_default ? " (default)" : "") << '\n';
}

std::vector<float> capture_turn(const CaptureOptions & options, const std::atomic<bool> & stop,
                                const std::function<void()> & on_ready,
                                const std::function<void()> & on_limit,
                                const std::function<void(float)> & on_level,
                                const CaptureObserver & on_capture) {
    if (stop.load()) return {};
    PersistentAudioInput input(options, stop, on_ready, on_limit, on_level, {}, on_capture);
    input.wait_ready();
    return input.wait_turn();
}
std::vector<float> read_audio_file(const std::string & path, int maximum_ms) {
    if (maximum_ms <= 0) throw std::invalid_argument("Maximum input audio duration must be positive");
    const auto limit = static_cast<std::size_t>(maximum_ms) * capture_sample_rate / milliseconds_per_second;
    std::vector<float> audio(limit + 1);
    ma_decoder decoder{};
    auto config = ma_decoder_config_init(ma_format_f32, 1, capture_sample_rate);
    require_audio(ma_decoder_init_file(path.c_str(), &config, &decoder), "Open input audio");
    ma_uint64 read = 0;
    const auto result = ma_decoder_read_pcm_frames(&decoder, audio.data(), audio.size(), &read);
    ma_decoder_uninit(&decoder);
    if (result != MA_SUCCESS && result != MA_AT_END) require_audio(result, "Read input audio");
    if (read > limit) throw std::invalid_argument("Input audio exceeds --max-utterance-ms");
    audio.resize(static_cast<std::size_t>(read));
    if (audio.empty()) throw std::invalid_argument("Input audio is empty");
    return audio;
}

class PersistentAudioInput::Impl {
public:
    Impl(const CaptureOptions & options, const std::atomic<bool> & stop,
         std::function<void()> ready, std::function<void()> limit,
         std::function<void(float)> level, std::function<void(const std::string &)> notice,
         CaptureObserver on_capture, std::shared_ptr<DuplexAudioDevice> duplex)
        : stop_(stop), duplex_(std::move(duplex)), processor_(options, bool(duplex_)), on_ready_(std::move(ready)),
          on_limit_(std::move(limit)), on_level_(std::move(level)), on_notice_(std::move(notice)),
          on_capture_(std::move(on_capture)) {
        try {
            if (!duplex_) open_microphone(options.device);
            worker_ = std::thread([this] { capture(); });
        } catch (...) { close_microphone(); throw; }
    }

    ~Impl() {
        done_.store(true);
        condition_.notify_all();
        worker_.join();
        close_microphone();
    }

    void wait_ready() {
        std::unique_lock<std::mutex> lock(mutex_);
        condition_.wait(lock, [this] { return announced_ready_ || ended_ || failure_; });
        if (failure_) std::rethrow_exception(failure_);
    }

    std::vector<float> wait_turn() {
        std::unique_lock<std::mutex> lock(mutex_);
        condition_.wait(lock, [this] { return !turns_.empty() || ended_ || failure_; });
        if (failure_) std::rethrow_exception(failure_);
        return take_turn();
    }

    std::optional<std::vector<float>> wait_turn_for(std::chrono::milliseconds timeout) {
        if (timeout.count() < 0) throw std::invalid_argument("Capture wait timeout must not be negative");
        std::unique_lock<std::mutex> lock(mutex_);
        const auto available = condition_.wait_for(lock, timeout, [this] {
            return !turns_.empty() || ended_ || failure_ || stopped();
        });
        if (failure_) std::rethrow_exception(failure_);
        if (!available) return std::nullopt;
        return take_turn();
    }

    bool request_endpoint(bool guard_until_pause) {
        std::lock_guard<std::mutex> lock(mutex_);
        if (stopped() || !turns_.empty() || endpoint_update_ || !processor_.can_endpoint()) return false;
        endpoint_update_ = processor_.force_endpoint(guard_until_pause);
        return endpoint_update_->completed;
    }

    std::vector<float> take_turn() {
        if (turns_.empty()) return {};
        auto result = std::move(turns_.front());
        turns_.pop_front();
        return result;
    }

    void set_responding(bool value) {
        std::lock_guard<std::mutex> lock(mutex_);
        processor_.set_responding(value);
    }

    void set_interrupt_handler(std::function<void(AudioClock::time_point)> handler) {
        std::lock_guard<std::mutex> lock(interrupt_mutex_);
        on_interrupt_ = std::move(handler);
    }

    void record_playback(const float * pcm, std::size_t count, int rate) {
        processor_.record_playback(pcm, count, rate);
    }

    float effective_threshold() const {
        std::lock_guard<std::mutex> lock(mutex_);
        return processor_.effective_threshold();
    }

private:
    const std::atomic<bool> & stop_;
    std::shared_ptr<DuplexAudioDevice> duplex_;
    std::unique_ptr<AudioContext> context_;
    CaptureState state_;
    ma_device device_{};
    bool device_open_ = false;
    DuplexCaptureProcessor processor_;
    mutable std::mutex mutex_;
    std::mutex interrupt_mutex_;
    std::condition_variable condition_;
    std::deque<std::vector<float>> turns_;
    std::optional<CaptureUpdate> endpoint_update_;
    std::function<void()> on_ready_, on_limit_;
    std::function<void(AudioClock::time_point)> on_interrupt_;
    std::function<void(float)> on_level_;
    std::function<void(const std::string &)> on_notice_;
    CaptureObserver on_capture_;
    std::atomic<bool> done_{false};
    bool announced_ready_ = false, ended_ = false;
    std::exception_ptr failure_;
    std::thread worker_;

    void open_microphone(int index) {
        context_ = std::make_unique<AudioContext>();
        auto config = ma_device_config_init(ma_device_type_capture);
        config.capture.format = ma_format_f32;
        config.capture.channels = 1;
        config.sampleRate = capture_sample_rate;
        config.dataCallback = capture_callback;
        config.pUserData = &state_;
        ma_device_id selected{};
        if (index >= 0) {
            selected = device_id(context_->context, index, true);
            config.capture.pDeviceID = &selected;
        }
        require_audio(ma_device_init(&context_->context, &config, &device_), "Open microphone");
        device_open_ = true;
        require_audio(ma_device_start(&device_), "Start microphone");
    }

    void close_microphone() {
        if (device_open_) ma_device_uninit(&device_);
    }

    bool stopped() const { return stop_.load() || done_.load(); }

    void deliver_requested_endpoint() {
        std::optional<CaptureUpdate> update;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            update = std::move(endpoint_update_);
            endpoint_update_.reset();
        }
        if (update) deliver(std::move(*update));
    }

    void deliver(CaptureUpdate update) {
        if (stopped()) return;
        if (update.became_ready && on_ready_) on_ready_();
        if (update.became_ready) {
            { std::lock_guard<std::mutex> lock(mutex_); announced_ready_ = true; }
            condition_.notify_all();
        }
        if (update.discarded && on_limit_) on_limit_();
        if (update.interrupted) {
            std::lock_guard<std::mutex> lock(interrupt_mutex_);
            if (on_interrupt_) on_interrupt_(update.interruption_onset);
        }
        bool dropped = false;
        if (update.completed && !update.samples.empty()) {
            std::lock_guard<std::mutex> lock(mutex_);
            dropped = !turns_.empty();
            update.discarded = update.discarded || dropped;
        }
        if (on_capture_ && (update.speech_started || !update.live_samples.empty() || update.completed)) {
            dropped = !on_capture_(update) || dropped;
        }
        if (update.completed && !update.samples.empty()) {
            if (!dropped) {
                std::lock_guard<std::mutex> lock(mutex_);
                turns_.push_back(std::move(update.samples));
            } else if (on_notice_) {
                on_notice_("Another utterance is still being processed. Please repeat your last turn.");
            }
            condition_.notify_all();
        }
    }

    void capture_frames() {
        auto & state = duplex_ ? duplex_->capture_state() : state_;
        float frame[analysis_frame_samples]{};
        std::size_t filled = 0;
        auto last_level = std::chrono::steady_clock::now() - input_level_interval;
        while (!stopped()) {
            deliver_requested_endpoint();
            if (duplex_ && duplex_->capture_failed()) throw std::runtime_error("Voice-processing microphone capture failed");
            if (state.overflow.load()) throw std::runtime_error("Microphone buffer overflow; capture cannot keep up");
            filled += state.ring.read(frame + filled, analysis_frame_samples - filled);
            if (filled != analysis_frame_samples) {
                std::this_thread::sleep_for(std::chrono::milliseconds(poll_ms));
                continue;
            }
            filled = 0;
            std::vector<CaptureUpdate> updates;
            { std::lock_guard<std::mutex> lock(mutex_); updates = processor_.push_updates(frame, analysis_frame_samples); }
            const auto now = std::chrono::steady_clock::now();
            const bool publish_level = processor_.ready() && on_level_ && now - last_level >= input_level_interval;
            const auto level = updates.empty() ? 0 : updates.back().rms;
            for (auto & update : updates) deliver(std::move(update));
            if (publish_level && !stopped()) { on_level_(level); last_level = now; }
        }
    }

    void capture() noexcept {
        try { capture_frames(); }
        catch (...) { std::lock_guard<std::mutex> lock(mutex_); failure_ = std::current_exception(); }
        { std::lock_guard<std::mutex> lock(mutex_); ended_ = true; }
        condition_.notify_all();
    }
};

PersistentAudioInput::PersistentAudioInput(const CaptureOptions & options, const std::atomic<bool> & stop,
    std::function<void()> ready, std::function<void()> limit, std::function<void(float)> level,
    std::function<void(const std::string &)> notice, CaptureObserver on_capture,
    std::shared_ptr<DuplexAudioDevice> duplex)
    : impl_(std::make_unique<Impl>(options, stop, std::move(ready), std::move(limit), std::move(level), std::move(notice),
                                   std::move(on_capture), std::move(duplex))) {}
PersistentAudioInput::~PersistentAudioInput() = default;
void PersistentAudioInput::wait_ready() { impl_->wait_ready(); }
std::vector<float> PersistentAudioInput::wait_turn() { return impl_->wait_turn(); }
std::optional<std::vector<float>> PersistentAudioInput::wait_turn_for(std::chrono::milliseconds timeout) {
    return impl_->wait_turn_for(timeout);
}
bool PersistentAudioInput::request_endpoint(bool guard_until_pause) { return impl_->request_endpoint(guard_until_pause); }
void PersistentAudioInput::set_responding(bool value) { impl_->set_responding(value); }
void PersistentAudioInput::set_interrupt_handler(std::function<void(AudioClock::time_point)> handler) {
    impl_->set_interrupt_handler(std::move(handler));
}
void PersistentAudioInput::record_playback(const float * pcm, std::size_t count, int rate) { impl_->record_playback(pcm, count, rate); }
float PersistentAudioInput::effective_threshold() const { return impl_->effective_threshold(); }

Audio resample_played_speech(const Audio & audio) {
    if (audio.samples.empty() || audio.sample_rate <= 0) return {};
    if (audio.sample_rate == capture_sample_rate) return audio;
    const auto count = ma_convert_frames(nullptr, 0, ma_format_f32, 1, capture_sample_rate,
        audio.samples.data(), audio.samples.size(), ma_format_f32, 1, audio.sample_rate);
    if (!count) return {};
    Audio converted;
    converted.samples.resize(static_cast<std::size_t>(count));
    const auto written = ma_convert_frames(converted.samples.data(), count, ma_format_f32, 1,
        capture_sample_rate, audio.samples.data(), audio.samples.size(), ma_format_f32, 1, audio.sample_rate);
    converted.samples.resize(static_cast<std::size_t>(written));
    return converted;
}

class AudioOutput::Impl {
public:
    Impl(bool play, int device, std::string path, const std::atomic<bool> & stop,
         std::shared_ptr<DuplexAudioDevice> duplex, std::string input_path)
        : play_(play), device_index_(device), path_(std::move(path)), input_path_(std::move(input_path)),
          stop_(stop), duplex_(std::move(duplex)) {}
    ~Impl() {
        progress_done_.store(true);
        if (progress_worker_.joinable()) progress_worker_.join();
        if (duplex_) duplex_->set_playback(nullptr);
        if (device_open_) ma_device_uninit(&device_);
        if (encoder_open_) ma_encoder_uninit(&encoder_);
    }
    void open(int rate) {
        if (rate <= 0) throw std::invalid_argument("Invalid TTS output sample rate");
        if (duplex_ && duplex_->rate() != rate) throw std::runtime_error("TTS sample rate differs from voice-processing playback");
        if (sample_rate_) {
            if (sample_rate_ != rate) throw std::runtime_error("TTS changed output sample rate during the session");
            return;
        }
        if (!path_.empty()) open_recording(rate);
        sample_rate_ = rate;
        if (!play_) return;
        ring_ = std::make_unique<SampleRing>(static_cast<std::size_t>(rate) * playback_buffer_seconds);
        ring_->set_mute_flags(&stop_, &interrupted_);
        ring_->set_reference(reference_, rate);
        if (duplex_) {
            playback_delay_ = duplex_->playback_delay();
            duplex_->set_playback(ring_.get());
        } else {
            open_speaker(rate);
        }
        progress_worker_ = std::thread([this] { monitor_progress(); });
    }
    void open_recording(int rate) {
        if (!input_path_.empty() && std::filesystem::exists(path_) &&
            std::filesystem::equivalent(input_path_, path_)) {
            throw std::invalid_argument("--output-wav resolves to the same file as --input-wav");
        }
        auto config = ma_encoder_config_init(ma_encoding_format_wav, ma_format_f32, 1, rate);
        require_audio(ma_encoder_init_file(path_.c_str(), &config, &encoder_), "Open output WAV");
        encoder_open_ = true;
    }
    void open_speaker(int rate) {
        context_ = std::make_unique<AudioContext>();
        auto config = ma_device_config_init(ma_device_type_playback);
        config.playback.format = ma_format_f32;
        config.playback.channels = 1;
        config.sampleRate = rate;
        config.periodSizeInMilliseconds = playback_period_ms;
        config.periods = playback_period_count;
        config.dataCallback = playback_callback;
        config.pUserData = ring_.get();
        ma_device_id selected{};
        if (device_index_ >= 0) { selected = device_id(context_->context, device_index_, false); config.playback.pDeviceID = &selected; }
        require_audio(ma_device_init(&context_->context, &config, &device_), "Open speaker");
        device_open_ = true;
        const auto frames = static_cast<std::uint64_t>(device_.playback.internalPeriodSizeInFrames) *
                            std::max<ma_uint32>(1, device_.playback.internalPeriods);
        const auto hardware_rate = std::max<ma_uint32>(1, device_.playback.internalSampleRate);
        playback_delay_ = std::chrono::milliseconds(frames * milliseconds_per_second / hardware_rate + playback_tail_margin_ms);
        require_audio(ma_device_start(&device_), "Start speaker");
        device_started_ = true;
    }
    void write(const float * samples, std::size_t count, int rate) {
        {
            std::lock_guard<std::mutex> lock(device_mutex_);
            if (interrupted_.load() || stop_.load()) return;
            open(rate);
        }
        if (encoder_open_ && !stop_.load() && !interrupted_.load()) {
            ma_uint64 written = 0;
            require_audio(ma_encoder_write_pcm_frames(&encoder_, samples, count, &written), "Write output WAV");
            if (written != count) throw std::runtime_error("Incomplete output WAV write");
        }
        if (!play_) return;
        std::size_t written = 0;
        while (written < count && !stop_.load() && !interrupted_.load()) {
            if (ring_->reference_failed()) throw std::runtime_error("Playback reference callback failed");
            if (progress_failed_.load()) throw std::runtime_error("Playback progress callback failed");
            const auto accepted = ring_->write(samples + written, count - written);
            played_speech_.append(samples + written, accepted, rate, submitted_frames_);
            written += accepted;
            submitted_frames_ += accepted;
            if (written < count) std::this_thread::sleep_for(std::chrono::milliseconds(poll_ms));
        }
    }
    void drain() {
        if (!ring_) return;
        while (!ring_->empty() && !stop_.load() && !interrupted_.load()) std::this_thread::sleep_for(std::chrono::milliseconds(poll_ms));
        // The last callback has submitted audio to the hardware queue.
        const auto tail_ms = playback_delay_.count();
        for (std::int64_t elapsed = 0; elapsed < tail_ms && !stop_.load() && !interrupted_.load(); elapsed += poll_ms) {
            std::this_thread::sleep_for(std::chrono::milliseconds(poll_ms));
        }
        if (!stop_.load() && !interrupted_.load()) {
            std::lock_guard<std::mutex> lock(device_mutex_);
            audible_frames_ = ring_->consumed_frames();
            observed_frames_ = audible_frames_;
            frame_observations_.clear();
        }
        report_progress();
        if (progress_failed_.load()) throw std::runtime_error("Playback progress callback failed");
    }
    void interrupt() {
        interrupted_.store(true);
        {
            std::lock_guard<std::mutex> lock(device_mutex_);
            if (ring_) {
                const auto audible = audible_frames();
                progress_.advance(audible);
                played_speech_.interrupt(audible);
            }
            if (ring_) ring_->clear();
            // Keep duplex capture and echo cancellation running during barge-in.
            if (duplex_) duplex_->set_playback(nullptr);
            if (device_open_ && device_started_) {
                require_audio(ma_device_stop(&device_), "Stop interrupted playback");
                device_started_ = false;
            }
            progress_.interrupt();
            progress_generation_.fetch_add(1);
        }
        report_progress();
    }
    void reset_interrupt() {
        std::lock_guard<std::mutex> lock(device_mutex_);
        if (ring_) ring_->reset_playback();
        submitted_frames_ = 0;
        audible_frames_ = 0;
        observed_frames_ = 0;
        frame_observations_.clear();
        progress_.reset();
        played_speech_.reset();
        progress_generation_.fetch_add(1);
        if (duplex_ && ring_) duplex_->set_playback(ring_.get());
        if (device_open_ && !device_started_ && !stop_.load()) {
            require_audio(ma_device_start(&device_), "Resume playback");
            device_started_ = true;
        }
        interrupted_.store(false);
    }
    PlaybackTiming playback_timing() {
        std::lock_guard<std::mutex> lock(device_mutex_);
        return ring_ ? ring_->playback_timing(playback_delay_) : PlaybackTiming{};
    }
    void mark_speech_boundary(std::size_t text_end, bool finished) {
        std::lock_guard<std::mutex> lock(device_mutex_);
        if (!play_ || interrupted_.load() || stop_.load()) return;
        progress_.mark(text_end, finished, submitted_frames_);
        played_speech_.mark(text_end, finished, submitted_frames_);
    }
    void enable_word_feedback(bool enabled) { played_speech_.enable(enabled && play_); }
    PlayedSpeechSnapshot take_played_speech() {
        PlayedSpeechSnapshot result;
        {
            std::lock_guard<std::mutex> lock(device_mutex_);
            if (!play_ || !ring_) return {};
            result = played_speech_.take(interrupted_.load() ? audible_frames_ : audible_frames());
        }
        result.audio = resample_played_speech(result.audio);
        return result;
    }
    void set_speech_progress(std::function<void(std::size_t, std::size_t)> callback) {
        std::lock_guard<std::mutex> lock(progress_callback_mutex_);
        on_progress_ = std::move(callback);
        progress_reported_ = false;
    }
    void set_playback_reference(std::function<void(const float *, std::size_t, int)> reference) {
        std::lock_guard<std::mutex> lock(device_mutex_);
        reference_ = std::move(reference);
        if (ring_) ring_->set_reference(reference_, sample_rate_);
    }
private:
    std::uint64_t audible_frames() {
        const auto now = std::chrono::steady_clock::now();
        const auto consumed = ring_->consumed_frames();
        if (observed_frames_ != consumed) {
            frame_observations_.push_back({consumed, now + playback_delay_});
            observed_frames_ = consumed;
        }
        while (!frame_observations_.empty() && frame_observations_.front().audible_after <= now) {
            audible_frames_ = frame_observations_.front().frames;
            frame_observations_.pop_front();
        }
        return audible_frames_;
    }
    void report_progress() noexcept {
        try { report_progress_impl(); }
        catch (...) { progress_failed_.store(true); }
    }
    void report_progress_impl() {
        SpeechProgress progress;
        std::uint64_t generation;
        {
            std::lock_guard<std::mutex> lock(device_mutex_);
            if (!ring_) return;
            generation = progress_generation_.load();
            if (stop_.load()) progress_.interrupt();
            const auto audible = interrupted_.load() ? audible_frames_ : audible_frames();
            progress = progress_.advance(audible);
            played_speech_.advance(audible);
        }
        std::lock_guard<std::mutex> lock(progress_callback_mutex_);
        if (generation != progress_generation_.load() || !on_progress_) return;
        if (progress_reported_ && progress.spoken_chars == last_progress_.spoken_chars &&
            progress.speaking_chars == last_progress_.speaking_chars) return;
        last_progress_ = progress;
        progress_reported_ = true;
        try { on_progress_(progress.spoken_chars, progress.speaking_chars); }
        catch (...) { progress_failed_.store(true); }
    }
    void monitor_progress() noexcept {
        while (!progress_done_.load()) {
            report_progress();
            std::this_thread::sleep_for(std::chrono::milliseconds(poll_ms));
        }
    }
    bool play_, device_open_ = false, encoder_open_ = false, device_started_ = false;
    int device_index_, sample_rate_ = 0;
    std::string path_, input_path_;
    const std::atomic<bool> & stop_;
    std::shared_ptr<DuplexAudioDevice> duplex_;
    std::unique_ptr<AudioContext> context_;
    std::unique_ptr<SampleRing> ring_;
    ma_device device_{};
    ma_encoder encoder_{};
    std::atomic<bool> interrupted_{false};
    std::mutex device_mutex_;
    std::function<void(const float *, std::size_t, int)> reference_;
    PlaybackProgress progress_;
    PlayedSpeechBuffer played_speech_;
    struct FrameObservation {
        std::uint64_t frames;
        std::chrono::steady_clock::time_point audible_after;
    };
    std::deque<FrameObservation> frame_observations_;
    std::uint64_t audible_frames_ = 0;
    std::uint64_t observed_frames_ = 0;
    std::chrono::milliseconds playback_delay_{0};
    std::uint64_t submitted_frames_ = 0;
    std::atomic<std::uint64_t> progress_generation_{0};
    std::atomic<bool> progress_done_{false}, progress_failed_{false};
    std::thread progress_worker_;
    std::mutex progress_callback_mutex_;
    std::function<void(std::size_t, std::size_t)> on_progress_;
    SpeechProgress last_progress_;
    bool progress_reported_ = false;
};

AudioOutput::AudioOutput(bool play, int device, std::string path, const std::atomic<bool> & stop,
                         std::shared_ptr<DuplexAudioDevice> duplex, std::string input_path)
    : impl_(std::make_unique<Impl>(play, device, std::move(path), stop, std::move(duplex), std::move(input_path))) {}
AudioOutput::~AudioOutput() = default;
void AudioOutput::write(const float * samples, std::size_t count, int rate) { impl_->write(samples, count, rate); }
void AudioOutput::drain() { impl_->drain(); }
void AudioOutput::interrupt() { impl_->interrupt(); }
void AudioOutput::reset_interrupt() { impl_->reset_interrupt(); }
void AudioOutput::set_playback_reference(std::function<void(const float *, std::size_t, int)> callback) {
    impl_->set_playback_reference(std::move(callback));
}
PlaybackTiming AudioOutput::playback_timing() { return impl_->playback_timing(); }
void AudioOutput::mark_speech_boundary(std::size_t text_end, bool finished) {
    impl_->mark_speech_boundary(text_end, finished);
}
void AudioOutput::set_speech_progress(std::function<void(std::size_t, std::size_t)> callback) {
    impl_->set_speech_progress(std::move(callback));
}
void AudioOutput::enable_word_feedback(bool enabled) { impl_->enable_word_feedback(enabled); }
PlayedSpeechSnapshot AudioOutput::take_played_speech() { return impl_->take_played_speech(); }
}
