#pragma once

#include <any>
#include <array>
#include <atomic>
#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <string>

#include "WorldGround3DConfig.hpp"
#include "WorldGround3DDecode.hpp"
#include "WorldGround3DQuery.hpp"
#include "model-interface/ImageInput.hpp"
#include "model-interface/ModelFootprint.hpp"
#include "model-interface/Runtime.hpp"

namespace classification_ggml::worldground3d {

// Images above this many pixels are rejected before decoding.
inline constexpr uint64_t MAX_IMAGE_PIXELS = uint64_t{8192} * 8192;

// The fit's allowance for the image copied from JS and its decoding
// (ModelFootprint::hostStagingBytes), checked in worldground3d_decode_test.
// It covers encoded files up to INPUT_BYTES_PER_PIXEL: an uncompressed 16-bit
// RGBA PNG is 8 B/px, raw RGB input 3. A file can be made larger without
// changing its pixels (small chunks, deflate blocks that hold nothing), so no
// bound by pixel count covers every file. Each byte of file past 9 a pixel
// can cost up to 4 more: 1 in the copy and 3 while stb_image's compressed
// buffer grows, when the old and the doubled buffer are both held.
inline constexpr uint64_t INPUT_BYTES_PER_PIXEL = 9;

// Peak bytes while stb_image decodes such a file, a width x height 16-bit
// RGBA PNG, interlaced and barely compressed, the costliest input. stb
// collects the compressed data in a buffer that grows by doubling, up to
// twice the data, 2 x 9 B/px. It inflates into a buffer sized for the rows,
// 8 B/px and one filter byte a row, which an interlaced image outgrows by
// its extra filter bytes: the doubling then holds three times that buffer.
// One more byte a pixel covers stb's smaller allocations. JPEG and 8-bit PNG
// stay far below.
inline constexpr uint64_t decodePeakBytes(uint64_t width, uint64_t height) {
  return (2 * INPUT_BYTES_PER_PIXEL + 3 * 8 + 1) * width * height + 3 * height;
}

struct Config {
  // The detector head GGUF, which names the bundle.
  std::string modelPath;
  // The Qwen3.5 text GGUF and the mmproj GGUF of the same bundle.
  std::string textModelPath;
  std::string mmprojPath;
  std::string backendsDir;
  std::string backend;
  int threads = DEFAULT_THREADS;
};

// One image and one query.
struct DetectInput {
  // JPEG/PNG, or packed RGB with its dimensions.
  ImageInput image;
  Query query;
  // Row-major pinhole K of the source image in pixels. Without it the camera
  // head predicts K.
  std::optional<std::array<double, 9>> intrinsics;
  // Category and referring queries only; the head's defaults otherwise.
  std::optional<float> scoreThreshold;
  std::optional<uint32_t> topK;
};

struct DetectOutput {
  uint32_t width = 0;
  uint32_t height = 0;
  QueryKind kind = QueryKind::Category;
  Decoded decoded;
};

// A single-slot scheduler calls jobStarting() under its admission lock so
// cancellation reaches a job even before process() starts.
class WorldGround3DModel {
public:
  explicit WorldGround3DModel(Config config);
  ~WorldGround3DModel();

  // Checks that the three files form one bundle, then loads the head, the
  // text model and the vision projector on the configured backend.
  void load();

  // The memory load() and one detect take on the device load() selects,
  // measured from the bundle's metadata without reading weights or
  // allocating buffers (see ModelFootprint). `width` x `height` is the
  // source image. The checks load() runs throw as they do there.
  static ModelFootprint
  measure(const Config& config, uint32_t width, uint32_t height);
  // The head configuration; throws when the model is not loaded.
  [[nodiscard]] HeadConfig headConfig() const;
  [[nodiscard]] std::string getName() const;
  // DetectInput in, DetectOutput out. Runs one job at a time.
  //
  // One instance is driven either by direct process(input) calls or by a
  // job scheduler (jobStarting(id), then process(input, id)), never both:
  // the first call picks the mode and a call of the other one throws, as
  // the two would share the running job's cancellation state.
  std::any process(const std::any& input);
  // The same, for the job the scheduler admitted as `id`; a job cancelled
  // between jobStarting(id) and this call fails with "Job cancelled" before
  // it checks its input.
  std::any process(const std::any& input, uint64_t id);
  // Marks `id` as the running job; the scheduler calls it under its
  // admission lock before process(input, id). Use a nonzero ID for each
  // job and never reuse an ID on this instance, even after cancellation.
  // Finish one job before admitting the next.
  void jobStarting(uint64_t id);
  // Release the cached image prefix when idle. Waits for any running job.
  void forgetImage();
  [[nodiscard]] RuntimeStats runtimeStats() const;
  // Stops the process() call running now with "Job cancelled", at the next
  // text decode step or between stages; a call that starts later is not
  // affected. A no-op when nothing runs. Never blocks.
  void cancel() const;
  // As cancel(), when the running job is `id`; otherwise a no-op.
  void cancelById(uint64_t id) const;

private:
  struct Impl;
  Config config_;
  std::unique_ptr<Impl> impl_;
  std::mutex runMutex_;
  // Readers see the last completed job without waiting for inference.
  mutable std::mutex statsMutex_;
  uint32_t lastTokens_ = 0;
  bool lastReusedImage_ = false;
  size_t keptImageBytes_ = 0;
  double lastInferenceMs_ = 0;
  enum class Mode : uint8_t { Unset, Direct, Scheduled };
  // Picks `mode` on the first call; throws when the other one was picked.
  void claim(Mode mode);
  std::any run(const std::any& input, uint64_t id);
  std::atomic<Mode> mode_{Mode::Unset};
  std::atomic<uint64_t> directJobs_{0};
  // An admitted job may already be cancelled when process() starts.
  std::atomic<uint64_t> admitted_{0};
  // Only the active job's ID can be cleared by cancelById(). Zero means
  // there is no cancellable job (idle, finished, or already cancelled).
  mutable std::atomic<uint64_t> cancellable_{0};
};

} // namespace classification_ggml::worldground3d
