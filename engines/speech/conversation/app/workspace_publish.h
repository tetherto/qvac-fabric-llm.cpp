#pragma once

#include <filesystem>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

namespace qvac::conversation::app::detail {

// Publish a complete sibling file. Creation must fail if another writer won.
inline bool publish_document(const std::filesystem::path & temporary,
                             const std::filesystem::path & destination, bool replace) {
#if defined(_WIN32)
    return MoveFileExW(temporary.c_str(), destination.c_str(), replace ? MOVEFILE_REPLACE_EXISTING : 0) != 0;
#else
    std::error_code error;
    if (replace) std::filesystem::rename(temporary, destination, error);
    else std::filesystem::create_hard_link(temporary, destination, error);
    return !error;
#endif
}

} // namespace qvac::conversation::app::detail
