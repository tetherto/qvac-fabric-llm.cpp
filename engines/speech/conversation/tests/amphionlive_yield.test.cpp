#include "amphionlive_yield.h"

#include <array>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <stdexcept>

using qvac::conversation::AmphionLiveYieldHead;

namespace {
using EncoderRow = std::array<float, AmphionLiveYieldHead::encoder_width>;
constexpr float logit_tolerance = 0.025f;
constexpr int minimum_frames = 40;

void test_missing_weights() {
    try {
        AmphionLiveYieldHead missing({}, "cpu", 1);
    } catch (const std::runtime_error &) {
        return;
    }
    throw std::runtime_error("Missing AmphionLive weights were accepted");
}

void check_parity(const char * model, const char * fixture, const std::string & backend) {
    AmphionLiveYieldHead head(model, backend, 4);
    std::ifstream file(fixture, std::ios::binary);
    if (!file) throw std::runtime_error("Could not open AmphionLive parity data");
    EncoderRow features{};
    float first = 0.0f;
    EncoderRow start{};
    float maximum_error = 0.0f;
    int frames = 0;
    while (file.read(reinterpret_cast<char *>(features.data()), sizeof(features))) {
        float expected = 0.0f;
        if (!file.read(reinterpret_cast<char *>(&expected), sizeof(expected)) || !std::isfinite(expected)) {
            throw std::runtime_error("Invalid reference logit");
        }
        const auto actual = head.push(features.data());
        if (!frames++) {
            first = actual;
            start = features;
        }
        maximum_error = std::max(maximum_error, std::abs(expected - actual));
    }
    if (frames < minimum_frames || file.gcount()) throw std::runtime_error("Incomplete parity fixture");
    head.reset();
    if (std::abs(first - head.push(start.data())) > logit_tolerance || maximum_error > logit_tolerance) {
        throw std::runtime_error("AmphionLive logit mismatch: " + std::to_string(maximum_error));
    }
    std::cout << backend << ": " << frames << " frames, max logit error " << maximum_error << '\n';
}
} // namespace

int main(int argc, char ** argv) {
    try {
        if (argc == 3 || argc == 4) check_parity(argv[1], argv[2], argc == 4 ? argv[3] : "cpu");
        else if (argc == 1) test_missing_weights();
        else throw std::invalid_argument("Usage: test-conversation-amphionlive-yield [MODEL FIXTURE [BACKEND]]");
    } catch (const std::exception & error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
