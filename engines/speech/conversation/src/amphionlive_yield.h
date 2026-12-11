#pragma once

#include <memory>
#include <string>

namespace qvac::conversation {

class AmphionLiveYieldHead {
public:
    static constexpr int encoder_width = 1024;
    AmphionLiveYieldHead(const std::string & path, const std::string & backend, int threads);
    ~AmphionLiveYieldHead();
    float push(const float * encoder_frame);
    void reset();

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace qvac::conversation
