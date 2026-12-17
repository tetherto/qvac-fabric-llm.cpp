#pragma once

#include <cstddef>

namespace parakeet { struct StreamingOptions; }

#if defined(_WIN32)
#if defined(CONVERSATION_ABI_PROBE_BUILD)
#define CONVERSATION_ABI_PROBE_API __declspec(dllexport)
#else
#define CONVERSATION_ABI_PROBE_API __declspec(dllimport)
#endif
#else
#define CONVERSATION_ABI_PROBE_API __attribute__((visibility("default")))
#endif

extern "C" CONVERSATION_ABI_PROBE_API bool conversation_accept_legacy_streaming_options(
    const parakeet::StreamingOptions * options, std::size_t caller_size);
