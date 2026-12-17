#pragma once

#include <cstdint>

// Bits of the resolved route switches the backend reports through ggml_backend_vk_mmvq_wmma_wide_switches.
static constexpr uint32_t VK_MMVQ_WMMA_WIDE_F16_BIT  = 1u;
static constexpr uint32_t VK_MMVQ_WMMA_WIDE_INT8_BIT = 2u;
