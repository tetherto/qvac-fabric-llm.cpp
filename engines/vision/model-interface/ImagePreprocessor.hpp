#pragma once

#include <array>
#include <cstdint>
#include <span>
#include <vector>

#include "ImageInput.hpp"

namespace classification_ggml::preprocess {

constexpr uint32_t INPUT_SIZE = 224;
constexpr uint32_t CHANNELS = 3;
/// OOM defence — reject inputs larger than this on either axis.
constexpr uint32_t MAX_IMAGE_DIMENSION = 16384;

// Peak bytes per pixel while stb_image decodes one view to 8-bit RGB: a 16-bit
// RGBA PNG holds its inflated rows (8 B/px) and its 16-bit output (8 B/px) at
// once in stbi__parse_png_file. JPEG and 8-bit PNG peak at 6 B/px, stb's
// result plus the copy decodeToRgb makes.
constexpr uint64_t DECODE_PEAK_BYTES_PER_PIXEL = 16;

/// ImageNet per-channel normalization, matching torchvision's MobileNetV3.
constexpr std::array<float, 3> IMAGENET_MEAN = {0.485F, 0.456F, 0.406F};
constexpr std::array<float, 3> IMAGENET_STD = {0.229F, 0.224F, 0.225F};

/// True for JPEG/PNG magic bytes; false routes to the raw-RGB path.
bool isEncodedImage(std::span<const uint8_t> buffer);

/// Read dimensions without allocating a decoded image.
bool imageSize(std::span<const uint8_t> encoded, int& width, int& height);

/// Decode JPEG/PNG to packed RGB. Throws StatusError on any failure.
std::vector<uint8_t> decodeToRgb(
    std::span<const uint8_t> encodedBuffer, uint32_t& outWidth,
    uint32_t& outHeight);

/// Throws StatusError if the buffer doesn't match the declared shape,
/// channels != 3, or dimensions exceed `MAX_IMAGE_DIMENSION`.
void validateRawRgb(
    std::span<const uint8_t> rawBuffer, uint32_t width, uint32_t height,
    uint32_t channels);

/// Bilinear resize (stb_image_resize2) to `INPUT_SIZE` square.
std::vector<uint8_t> resizeToInput(
    std::span<const uint8_t> srcRgb, uint32_t srcWidth, uint32_t srcHeight);

/// `INPUT_SIZE` × `INPUT_SIZE` RGB → FP32 WHCN tensor, ImageNet-normalized.
std::vector<float> normalizeToWhcn(std::span<const uint8_t> rgb224);

/// An explicit raw shape is always validated, including an all-zero shape.
std::vector<float> preprocessToTensor(const ImageInput& image);

/// Legacy entry point. Three zero dimensions select encoded input.
std::vector<float> preprocessToTensor(
    std::span<const uint8_t> input, uint32_t declaredWidth,
    uint32_t declaredHeight, uint32_t declaredChannels);

} // namespace classification_ggml::preprocess
