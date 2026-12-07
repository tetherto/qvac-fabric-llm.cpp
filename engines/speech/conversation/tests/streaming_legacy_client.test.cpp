#include "parakeet/engine.h"
#include "streaming_abi_probe.h"

#include <cmath>
#include <cstdlib>
#include <iostream>
#include <new>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <sys/mman.h>
#include <unistd.h>
#endif

namespace {
constexpr int skip_without_model = 77;
constexpr int fixture_sample_rate = 16000;
constexpr int fixture_seconds = 4;
constexpr float fixture_amplitude = 0.1f;
constexpr double fixture_radians_per_sample = 6.283185307179586 * 440 / fixture_sample_rate;

class GuardedOptions {
public:
    GuardedOptions() {
#ifdef _WIN32
        SYSTEM_INFO information{};
        GetSystemInfo(&information);
        page_size_ = information.dwPageSize;
        memory_ = VirtualAlloc(nullptr, page_size_ * 2, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
        DWORD previous = 0;
        if (!memory_ || !VirtualProtect(static_cast<char *>(memory_) + page_size_, page_size_, PAGE_NOACCESS, &previous)) {
            if (memory_) VirtualFree(memory_, 0, MEM_RELEASE);
            throw std::runtime_error("Cannot allocate guarded legacy options");
        }
#else
        const auto page_size = sysconf(_SC_PAGESIZE);
        if (page_size <= 0) throw std::runtime_error("Cannot determine page size");
        page_size_ = static_cast<std::size_t>(page_size);
        memory_ = mmap(nullptr, page_size_ * 2, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (memory_ == MAP_FAILED) throw std::runtime_error("Cannot allocate guarded legacy options");
        if (mprotect(static_cast<char *>(memory_) + page_size_, page_size_, PROT_NONE)) {
            munmap(memory_, page_size_ * 2);
            throw std::runtime_error("Cannot protect legacy options boundary");
        }
#endif
        options_ = new (static_cast<char *>(memory_) + page_size_ - sizeof(parakeet::StreamingOptions)) parakeet::StreamingOptions;
    }
    ~GuardedOptions() {
        options_->~StreamingOptions();
#ifdef _WIN32
        VirtualFree(memory_, 0, MEM_RELEASE);
#else
        munmap(memory_, page_size_ * 2);
#endif
    }
    parakeet::StreamingOptions & get() { return *options_; }
private:
    void * memory_ = nullptr;
    std::size_t page_size_ = 0;
    parakeet::StreamingOptions * options_ = nullptr;
};

void check_shared_boundary(parakeet::StreamingOptions & options) {
    int received = 0;
    options.chunk_ms = 2000;
    options.emit_partials = true;
    options.enable_energy_vad = true;
    options.energy_vad_threshold_db = -30;
    options.energy_vad_window_ms = 40;
    options.energy_vad_hangover_ms = 321;
    options.on_event = [&](const parakeet::StreamEvent &) { ++received; };
    if (!conversation_accept_legacy_streaming_options(&options, sizeof(options)) || received != 1) {
        throw std::runtime_error("Current shared library rejected the frozen-header caller's layout or callback");
    }
    options.on_event = {};
    options.enable_energy_vad = false;
}

int check_exported_stream_start(parakeet::StreamingOptions & options) {
    const auto * model = std::getenv("CONVERSATION_TEST_ASR");
    if (!model || !*model) {
        std::cout << "Legacy exported streaming test skipped: set CONVERSATION_TEST_ASR to a full TranscribePsy EU GGUF\n";
        return skip_without_model;
    }
    parakeet::EngineOptions configuration;
    configuration.model_gguf_path = model;
    configuration.n_gpu_layers = 0;
    configuration.n_threads = 4;
    parakeet::Engine engine(configuration);
    int segments = 0;
    auto stream = engine.stream_start(options, [&](const parakeet::StreamingSegment &) { ++segments; });
    std::vector<float> samples(fixture_sample_rate * fixture_seconds);
    for (std::size_t index = 0; index < samples.size(); ++index) {
        samples[index] = fixture_amplitude * std::sin(index * fixture_radians_per_sample);
    }
    stream->feed_pcm_f32(samples.data(), static_cast<int>(samples.size()));
    if (segments) throw std::runtime_error("Legacy automatic-language caller did not retain the 20-second probe");
    stream->finalize();
    return 0;
}
}

int main(int argc, char **) {
    try {
        GuardedOptions storage;
        auto & options = storage.get();
        check_shared_boundary(options);
        if (argc > 1) return check_exported_stream_start(options);
        std::cout << "Frozen-header streaming ABI test passed (" << sizeof(options) << " bytes)\n";
        return 0;
    } catch (const std::exception & error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
