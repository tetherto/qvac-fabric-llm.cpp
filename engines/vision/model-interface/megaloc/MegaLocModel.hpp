#pragma once

#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include "model-interface/Runtime.hpp"
#include "model-interface/GgmlBackend.hpp"
#include "model-interface/ImageInput.hpp"

namespace classification_ggml::megaloc {

inline constexpr int IMAGE_SIZE = 322;
inline constexpr int PATCH_SIZE = 14;
inline constexpr int PATCH_COUNT = 529;
inline constexpr int PATCH_WIDTH = 588;
inline constexpr int DESCRIPTOR_LENGTH = 8448;

struct Config {
  std::string modelPath;
  std::string backendsDir;
  std::string backend;
  int threads = DEFAULT_THREADS;
};

class MegaLocModel {
public:
  explicit MegaLocModel(Config config);
  ~MegaLocModel();
  MegaLocModel(const MegaLocModel&) = delete;
  MegaLocModel& operator=(const MegaLocModel&) = delete;

  void load();
  [[nodiscard]] std::string getName() const;
  std::any process(const std::any& input);
  [[nodiscard]] RuntimeStats runtimeStats() const;

  // The buffers a load with `config` plus one inference would allocate. Reads
  // only GGUF metadata and allocates none of them.
  static MeasuredBuffers measure(
      const Config& config, int width = IMAGE_SIZE, int height = IMAGE_SIZE);
  // The buffers this loaded model holds.
  [[nodiscard]] BufferFootprint allocatedBuffers() const;

private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
  Config config_;
  mutable std::mutex mutex_;
  double lastInferenceMs_ = 0;
};

uint64_t preprocessingBytes(int width, int height);
std::vector<float> preprocess(const ImageInput& input);
using classification_ggml::backendId;

} // namespace classification_ggml::megaloc
