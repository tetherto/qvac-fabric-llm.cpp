#include "audio_activity.h"

#include <iostream>
#include <stdexcept>

using qvac::conversation::detail::has_minimum_rms;

namespace {
void require(bool value, const char * message) {
    if (!value) throw std::runtime_error(message);
}
void test_short_voice_is_not_diluted_by_preroll_and_closing_silence() {
    constexpr float threshold = 0.001f;
    constexpr std::size_t sample_rate = 16000;
    std::vector<float> recording(sample_rate / 2, 0);
    recording.insert(recording.end(), sample_rate / 5, threshold * 2);
    recording.insert(recording.end(), sample_rate * 3 / 2, 0);
    require(has_minimum_rms(recording, threshold), "Valid quiet speech was diluted by capture silence");
    std::fill(recording.begin(), recording.end(), 0);
    require(!has_minimum_rms(recording, threshold), "Silence passed the framed activity guard");
}

void test_activity_threshold() {
    constexpr float threshold = 0.125f;
    require(!has_minimum_rms({}, threshold), "Empty audio was treated as speech");
    require(!has_minimum_rms({0, 0, 0, 0}, threshold), "Silence was treated as speech");
    require(!has_minimum_rms({threshold / 2, -threshold / 2}, threshold), "Quiet audio exceeded the RMS threshold");
    require(has_minimum_rms({threshold, -threshold}, threshold), "Threshold-level audio was rejected");
    require(has_minimum_rms({threshold * 2, -threshold * 2}, threshold), "Loud audio was rejected");
    require(has_minimum_rms({0, 0}, 0), "Zero threshold failed to disable the guard");
    require(!has_minimum_rms({}, 0), "Disabled guard accepted empty input");
}
}

int main() {
    try {
        test_activity_threshold();
        test_short_voice_is_not_diluted_by_preroll_and_closing_silence();
        std::cout << "Audio activity tests passed\n";
        return 0;
    } catch (const std::exception & error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
