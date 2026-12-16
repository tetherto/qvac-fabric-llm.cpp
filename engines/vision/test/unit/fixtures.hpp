#pragma once

#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace vision_test {

// Fail the affected test before it can skip or select synthetic weights.
inline std::string checkpointPath(const char* name) {
  const char* flag = std::getenv("QVAC_VISION_REQUIRE_CHECKPOINTS");
  const std::string_view mode = flag ? flag : "";
  if (!mode.empty() && mode != "0" && mode != "public" && mode != "1")
    throw std::runtime_error("QVAC_VISION_REQUIRE_CHECKPOINTS must be 0, public or 1");

  const std::string_view key(name);
  const bool inRegistry = key == "QVAC_MEGALOC_F16_MODEL_PATH" ||
                          key == "QVAC_MEGALOC_MIXED_MODEL_PATH" ||
                          key == "QVAC_RTMDET_MODEL_PATH";
  const char* path = std::getenv(name);
  if (path && *path) {
    if (!std::filesystem::is_regular_file(path))
      throw std::runtime_error(std::string(name) + " must point to a file");
    return path;
  }
  if (mode == "1" || (mode == "public" && inRegistry))
    throw std::runtime_error(std::string(name) + " is not set");
  return {};
}

inline std::string mobileNetPath() {
  const char* path = std::getenv("QVAC_CLASSIFICATION_MODEL_PATH");
  return path && *path ? path : QVAC_VISION_DIR "/weights/mobilenetv3_3class_v3_fp16.gguf";
}

inline std::vector<uint8_t> mealImage() {
  std::ifstream input(QVAC_VISION_DIR "/test/images/meal_1.jpg", std::ios::binary);
  return {std::istreambuf_iterator<char>(input), std::istreambuf_iterator<char>()};
}

} // namespace vision_test
