#pragma once

#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

namespace vision_test {

inline std::string mobileNetPath() {
  const char* path = std::getenv("QVAC_CLASSIFICATION_MODEL_PATH");
  return path && *path ? path : QVAC_VISION_DIR "/weights/mobilenetv3_3class_v3_fp16.gguf";
}

inline std::vector<uint8_t> mealImage() {
  std::ifstream input(QVAC_VISION_DIR "/test/images/meal_1.jpg", std::ios::binary);
  return {std::istreambuf_iterator<char>(input), std::istreambuf_iterator<char>()};
}

} // namespace vision_test
