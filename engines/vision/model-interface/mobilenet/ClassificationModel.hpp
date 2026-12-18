#pragma once

#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <variant>
#include <vector>

#include <ggml-backend.h>

#include "model-interface/Runtime.hpp"
#include "MobileNetGraph.hpp"
#include "model-interface/ImageInput.hpp"

namespace classification_ggml {

/// Raw classify input. `rawRgb` present = caller-supplied RGB bytes;
/// absent = encoded JPEG/PNG, dimensions come from the decoder.
struct ClassifyInput : ImageInput {
  uint32_t topK = 0; // 0 = no topK filter
};

struct ClassifyResult {
  std::string label;
  float confidence;
};

/// Sorted by confidence descending.
struct ClassifyOutput {
  std::vector<ClassifyResult> results;
};

/// MobileNetV3-Small 3-class classifier on libggml's CPU backend.
class ClassificationModel {
public:
  explicit ClassificationModel(std::string modelPath);

  ClassificationModel(const ClassificationModel&) = delete;
  ClassificationModel& operator=(const ClassificationModel&) = delete;

  [[nodiscard]] std::string getName() const;
  std::any process(const std::any& input);
  [[nodiscard]] RuntimeStats runtimeStats() const;

  /// Load the weights and warm up the graph synchronously.
  void load();

  /// Legacy option, ignored. The host registers backend modules before load().
  void setBackendsDir(std::string backendsDir);

  /// The buffers load() would allocate. Reads only GGUF metadata and
  /// allocates none of them.
  static MeasuredBuffers
  measure(const std::string& modelPath, const std::string& backendsDir);
  /// The buffers this loaded model holds.
  [[nodiscard]] BufferFootprint allocatedBuffers() const;

private:
  std::string modelPath_;
  std::string backendsDir_;
  // Members are destroyed in reverse order. Keep the backend alive until
  // both the graph and weight buffers have been freed.
  std::unique_ptr<ggml_backend, decltype(&ggml_backend_free)> backend_{
      nullptr, ggml_backend_free};
  graph::WeightsBundle weights_;
  graph::ComputeGraph compute_;
  std::vector<std::string> labels_;
  uint64_t lastInferenceUs_ = 0;
  mutable std::mutex mutex_;
};

} // namespace classification_ggml
