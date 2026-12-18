#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <span>

#include "model-interface/ImagePreprocessor.hpp"
#include "model-interface/Runtime.hpp"

namespace prep = classification_ggml::preprocess;

namespace {
void check(std::span<const uint8_t> bytes, uint32_t width, uint32_t height,
           uint32_t channels) {
  try {
    const auto tensor = prep::preprocessToTensor(bytes, width, height, channels);
    if (tensor.size() != prep::INPUT_SIZE * prep::INPUT_SIZE * prep::CHANNELS)
      std::abort();
  } catch (const classification_ggml::StatusError& error) {
    // Malformed input is expected. Surface internal errors and other exceptions.
    if (error.code() != classification_ggml::ErrorCode::InvalidArgument)
      throw;
  }
}
} // namespace

extern "C" int LLVMFuzzerTestOneInput(const uint8_t* data, size_t size) {
  const std::span<const uint8_t> input(data, size);
  check(input, 0, 0, 0);
  // Raw seeds prefix their RGB pixels with width, height and channel count.
  if (size >= 3)
    check(input.subspan(3), data[0], data[1], data[2]);
  return 0;
}
