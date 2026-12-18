# Fabric vision

`fabric-vision` is a C++20 static library built against Fabric's ggml target.
It contains the native inference code from
[`@qvac/classification-ggml`](https://github.com/tetherto/qvac/tree/407dfdf5b2b589b1259fcfc527d4f368b14d1abb/packages/classification-ggml).
The SDK owns the JavaScript bindings, job scheduling and model converters.
The engine has no Bare or inference-addon dependency.

## Build

Run these commands from the Fabric root. The engine is opt-in. CMake looks for
`stb_image.h` and `stb_image_resize2.h` in the same directory and downloads the
SDK's pinned stb revision if needed. For offline builds, pass
`-DVISION_STB_INCLUDE_DIR=/path/to/stb`.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DBUILD_LLAMA=OFF -DFABRIC_BUILD_VISION=ON
cmake --build build --config Release --target fabric-vision -j
```

## Use the library

Link your target with `target_link_libraries(my_app PRIVATE fabric-vision)`.
For dynamic backends, the host registers modules before calling the engine.
A standalone executable can call `ggml_backend_load_all()` once at startup.
The SDK uses its shared runtime's discovery routine. A model's legacy
`backendsDir` argument is ignored.

```cpp
#include "model-interface/mobilenet/ClassificationModel.hpp"

classification_ggml::ClassifyOutput classify(
    const std::string& path, std::vector<uint8_t> jpeg) {
  using namespace classification_ggml;
  ClassificationModel model(path);
  model.load();
  ClassifyInput input;
  input.data = std::move(jpeg);
  input.topK = 1;
  return std::any_cast<ClassifyOutput>(model.process(input));
}
```

Reuse a loaded model for subsequent calls. The table uses names relative to
`classification_ggml`. The input and return values of `process` use `std::any`.

| Model | Input | Output |
| --- | --- | --- |
| [ClassificationModel](model-interface/mobilenet/ClassificationModel.hpp) | `ClassifyInput` | `ClassifyOutput` with ranked labels and probabilities |
| [megaloc::MegaLocModel](model-interface/megaloc/MegaLocModel.hpp) | `ImageInput` | `std::vector<float>` with 8,448 descriptor values |
| [bridgedepth::BridgeDepthModel](model-interface/bridgedepth/BridgeDepthModel.hpp) | `bridgedepth::StereoInput` | `bridgedepth::DisparityOutput` at the original resolution |
| [cleanpose::CleanPoseModel](model-interface/cleanpose/CleanPoseModel.hpp) | `cleanpose::PoseInput` | `cleanpose::PoseOutput` with rotation, translation, size and keypoints |
| [rtmdet::RtmDetModel](model-interface/rtmdet/RtmDetModel.hpp) | `rtmdet::SegmentationInput` | `rtmdet::SegmentationOutput` with boxes, scores and packed masks |

MobileNet runs on CPU. The other models accept a ggml device name or an empty
string for automatic selection. Use [`fit::assessModelFit`](model-interface/ModelFit.hpp)
for a memory check before loading. [`measureFootprint`](model-interface/ModelFootprint.hpp)
returns the individual estimates. Pass the source image dimensions for MegaLoc
so the estimate covers decoding and resize buffers. For compatibility, two
zero dimensions assume a 322×322 source. [`StatusError`](model-interface/Runtime.hpp)
distinguishes invalid inputs from internal failures.

## Tests

Install GoogleTest with its CMake config and enable the tests in the same build.

```sh
cmake -S . -B build -DVISION_BUILD_TESTS=ON
cmake --build build --config Release --target test-vision -j
ctest --test-dir build -C Release -R '^test-vision$' --output-on-failure
```

The default suite uses the bundled three-class MobileNet weights and builds a
synthetic RTMDet GGUF from the SDK's tensor table and head biases. It also tests
preprocessing, graph validation, mask decoding and memory accounting. To run
the checkpoint-dependent cases, set the following variables to absolute GGUF
paths before invoking CTest. The [SDK model manifest](https://github.com/tetherto/qvac/blob/407dfdf5b2b589b1259fcfc527d4f368b14d1abb/packages/classification-ggml/test/integration/models.manifest.json)
lists the expected files and checksums.

| Environment variable | Checkpoint |
| --- | --- |
| `QVAC_CLASSIFICATION_MODEL_PATH` | Optional replacement for the bundled MobileNet weights |
| `QVAC_MEGALOC_F16_MODEL_PATH` | MegaLoc F16 |
| `QVAC_MEGALOC_MIXED_MODEL_PATH` | MegaLoc F16 with a Q6_K projection |
| `QVAC_BRIDGEDEPTH_MODEL_PATH` | BridgeDepth ViT-S F32 |
| `QVAC_CLEANPOSE_REAL275_MODEL_PATH` | CleanPose REAL275 with reconstruction tensors |
| `QVAC_CLEANPOSE_HOUSECAT6D_MODEL_PATH` | CleanPose HouseCat6D |
| `QVAC_RTMDET_MODEL_PATH` | RTMDet-Ins-m COCO F16 in place of the synthetic model |

`QVAC_FOOTPRINT_BACKEND` selects the device for fit and buffer comparisons.
`QVAC_BRIDGEDEPTH_BACKEND` selects the device for stereo reference tests.
Both default to CPU.

Set `QVAC_VISION_REQUIRE_CHECKPOINTS=public` to require both MegaLoc models and
RTMDet, or `1` to require all six external checkpoints. Missing required paths
fail the affected tests. The Linux dynamic backend job downloads the public
models and checks their SHA-256 digests. Pushes to `temp-12429` and manual runs
also test the full set from the SDK bucket, including BridgeDepth and CleanPose.

With Clang and libFuzzer, configure with `-DVISION_BUILD_FUZZING=ON` and build
`vision-preprocess-fuzz`. It accepts a corpus of JPEG and PNG files or RGB
buffers prefixed by three bytes for width, height and channels. The Linux
AddressSanitizer job runs 250 iterations with all three seed formats.
