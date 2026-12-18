#pragma once

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>

#include <algorithm>
#include <cstddef>
#include <cstring>
#include <new>
#include <string>
#include <vector>
#elif defined(__unix__) || defined(__APPLE__)
#include <cstdio>
#include <unistd.h>
#endif

namespace qvac::conversation::app::detail {

// Publish a complete sibling file. Creation must fail if another writer won.
#if defined(_WIN32)
inline bool publish_document(HANDLE directory, HANDLE staged, const std::wstring & destination, bool replace) {
    const auto name_bytes = destination.size() * sizeof(wchar_t);
    const auto size = std::max(sizeof(FILE_RENAME_INFO), offsetof(FILE_RENAME_INFO, FileName) + name_bytes + sizeof(wchar_t));
    std::vector<std::max_align_t> buffer((size + sizeof(std::max_align_t) - 1) / sizeof(std::max_align_t));
    auto * info = new (buffer.data()) FILE_RENAME_INFO{};
    info->ReplaceIfExists = replace;
    info->RootDirectory = directory;
    info->FileNameLength = static_cast<DWORD>(name_bytes);
    // FileName is the first element of the variable-length UTF-16 name.
    std::memcpy(info->FileName, destination.c_str(), name_bytes + sizeof(wchar_t));
    return SetFileInformationByHandle(staged, FileRenameInfo, info, static_cast<DWORD>(size)) != 0;
}
#elif defined(__unix__) || defined(__APPLE__)
inline bool publish_document(int directory, const char * staged, const char * destination, bool replace) {
    if (replace) return ::renameat(directory, staged, directory, destination) == 0;
    return ::linkat(directory, staged, directory, destination, 0) == 0;
}
#endif

} // namespace qvac::conversation::app::detail
