# Fabric vision

`fabric-vision` is a C++20 static library built against Fabric's ggml target.
It contains the native inference code from
[`@qvac/classification-ggml`](https://github.com/tetherto/qvac/tree/407dfdf5b2b589b1259fcfc527d4f368b14d1abb/packages/classification-ggml).
The [WorldGround3D implementation](https://github.com/tetherto/qvac/pull/6347) also uses
Fabric's llama, llama-common and mtmd libraries.
The SDK owns the JavaScript bindings, job scheduling and model converters.
The engine has no Bare or inference-addon dependency.

## Build

Run these commands from the Fabric root. The engine is opt-in. CMake looks for
`stb_image.h` and `stb_image_resize2.h` in the same directory and downloads the
SDK's pinned stb revision if needed. For offline builds, pass
`-DVISION_STB_INCLUDE_DIR=/path/to/stb`.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DBUILD_LLAMA=OFF -DFABRIC_BUILD_VISION=ON -DVISION_WORLDGROUND3D=OFF
cmake --build build --config Release --target fabric-vision -j
```

For all six models, enable WorldGround3D and the llama runtime in the same build.
The ggml-only configuration above keeps the original five models.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DFABRIC_BUILD_VISION=ON \
    -DBUILD_LLAMA=ON -DVISION_WORLDGROUND3D=ON -DLLAMA_BUILD_TOOLS=OFF \
    -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_APP=OFF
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
| [worldground3d::WorldGround3DModel](model-interface/worldground3d/WorldGround3DModel.hpp) | `worldground3d::DetectInput` | `worldground3d::DetectOutput` with 2D and 3D boxes for category, referring and visual queries |

For WorldGround3D, pass the head, text and projector GGUFs from the same
[bundle](https://github.com/tetherto/qvac/blob/222173aaefe749a9e519c0b84e89bf3a3ec171c9/packages/classification-ggml/docs/worldground3d-conversion.md)
to `worldground3d::Config`. For a fit check, use the head as the model path,
supply the source image dimensions, and pass the text and projector paths
after `maxInstances`. Fit checks receive dimensions before the input format
is known, so they reserve enough host memory to decode an interlaced 16-bit
RGBA PNG. This can overestimate the memory needed for JPEG or packed RGB.
Call `forgetImage()` when idle to release the cached prefix. The next query
will encode its image again.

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
ctest --test-dir build -C Release -R '^test-vision(-worldground3d)?$' --output-on-failure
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
RTMDet, or `1` to require all six external checkpoints and, when
WorldGround3D is enabled, its complete bundle and reference pack. Missing required paths
fail the affected tests. The Linux dynamic backend job downloads the public
models and checks their SHA-256 digests. Pushes to `temp-12429` and manual runs
also test the full set from the SDK bucket, including BridgeDepth and CleanPose.

With `VISION_WORLDGROUND3D=ON`, the suite uses a converted tiny head and
a tiny synthetic Qwen3.5 model and vision projector. Every enabled PR build
runs CPU detection, image-prefix reuse and fit checks without downloads.
For full model tests, set `QVAC_WORLDGROUND3D_HEAD`, `QVAC_WORLDGROUND3D_TEXT`
and `QVAC_WORLDGROUND3D_MMPROJ` to the three GGUF paths. Set
`QVAC_WORLDGROUND3D_PACK` to the [reference pack](test/unit/worldground3d_reference.hpp)
directory for comparisons and `QVAC_WORLDGROUND3D_BACKEND` to select a device.
A head alone can run the saved head references. Setting either companion
path requires all three GGUFs. Run just
the bundle and reference checks with `ctest --test-dir build -C Release -R
'^test-vision-worldground3d$' --output-on-failure`. They have a 30-minute
timeout for CPU inference. The regular suite retains its 10-minute timeout.

With Clang and libFuzzer, configure with `-DVISION_BUILD_FUZZING=ON` and build
`vision-preprocess-fuzz`. It accepts a corpus of JPEG and PNG files or RGB
buffers prefixed by three bytes for width, height and channels. The Linux
AddressSanitizer job runs 250 iterations with all three seed formats.
