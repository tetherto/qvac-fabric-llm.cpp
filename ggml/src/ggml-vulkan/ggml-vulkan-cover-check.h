#pragma once

// A test build runs the pattern searches graph_optimize skips on a clear cover bit and counts the matches a skip would
// hide; other builds compile the plain cover and searches.
#ifdef GGML_VULKAN_TEST_HOOKS
#include <cstdint>
#include <vector>

std::vector<uint8_t> ggml_vk_checkable_cover(std::vector<uint8_t> cover, std::vector<int> & depth_mix_len,
                                             std::vector<int> & l2_clip_len);
bool ggml_vk_counted_search(uint8_t bit, int node, bool hit);

#define VK_CHECKABLE_COVER(cover, depth_mix_len, l2_clip_len) ggml_vk_checkable_cover(cover, depth_mix_len, l2_clip_len)
#define VK_COUNTED_SEARCH(bit, ...) [search = __VA_ARGS__](int n) -> bool { return ggml_vk_counted_search(bit, n, search(n)); }
#else
#define VK_CHECKABLE_COVER(cover, depth_mix_len, l2_clip_len) cover
#define VK_COUNTED_SEARCH(bit, ...) __VA_ARGS__
#endif
