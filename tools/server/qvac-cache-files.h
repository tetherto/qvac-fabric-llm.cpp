// Copyright 2026 Tether Operations Limited.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "qvac-cache-ledger.h"

#include <atomic>
#include <filesystem>
#include <fstream>
#include <list>
#include <memory>
#include <string>

namespace qvac_cache {

// Used by the cooperative context owner. Reads token manifests without restoring sequence state.
class file_index {
    static constexpr size_t max_files = 256;
    static constexpr size_t max_bytes = size_t(64) << 20;
    static constexpr size_t max_ledger_words = LEDGER_HEADER_WORDS + LEDGER_ENTRY_WORDS * ((size_t(1) << 20) + 1);

    struct entry {
        std::string path;
        uintmax_t size = 0;
        std::filesystem::file_time_type modified;
        std::shared_ptr<const std::vector<llama_token>> words;
        Ledger ledger;
        bool check_due = true;
        bool unreadable = false;

        size_t bytes() const {
            return ledger.entries.size() * sizeof(Entry) + (words ? words->size() * sizeof(llama_token) : 0);
        }
    };
    std::list<entry> files;
    inline static std::atomic<uint64_t> write_epoch{0};
    uint64_t checked_epoch = 0;

    auto find(const std::string & path) {
        return std::find_if(files.begin(), files.end(), [&](const entry & file) { return file.path == path; });
    }

    static void refresh(entry & file) {
        file.check_due = false;
        const auto path = std::filesystem::path(std::u8string(file.path.begin(), file.path.end()));
        std::error_code error;
        if (!std::filesystem::is_regular_file(path, error)) {
            file.words.reset();
            file.ledger = {};
            file.size = 0;
            return;
        }
        const auto size = std::filesystem::file_size(path, error);
        if (error) {
            file.words.reset();
            file.ledger = {};
            file.size = 0;
            return;
        }
        const auto modified = std::filesystem::last_write_time(path, error);
        if (!error && size == file.size && modified == file.modified) {
            return;
        }
        file.size = error ? 0 : size;
        file.modified = modified;
        file.words.reset();
        file.ledger = {};
        file.unreadable = true;

        uint32_t header[3]{};
        std::ifstream input(path, std::ios::binary);
        if (size < sizeof(header) || !input.read(reinterpret_cast<char *>(header), sizeof(header)) ||
            header[0] != LLAMA_STATE_SEQ_MAGIC || header[1] != LLAMA_STATE_SEQ_VERSION ||
            header[2] > max_ledger_words || header[2] > (size - sizeof(header)) / sizeof(llama_token)) {
            return;
        }
        auto words = std::make_shared<std::vector<llama_token>>(header[2]);
        if (!input.read(reinterpret_cast<char *>(words->data()), std::streamsize(words->size() * sizeof(llama_token)))) {
            return;
        }
        try {
            file.ledger = deserialize(words->data(), words->size()).ledger;
            file.words = std::move(words);
            file.unreadable = false;
        } catch (const std::runtime_error &) {
            // The malformed manifest may be replaced by a later save.
        }
    }

    void trim_bytes() {
        size_t bytes = 0;
        for (const auto & file : files) {
            bytes += file.bytes();
        }
        while (files.size() > 1 && bytes > max_bytes) {
            bytes -= files.back().bytes();
            files.pop_back();
        }
    }

public:
    struct match {
        std::string path;
        std::shared_ptr<const std::vector<llama_token>> words;
        size_t prefix = 0;
    };

    bool empty() const { return files.empty(); }

    void note(const std::string & path) {
        if (path.empty()) {
            return;
        }
        auto it = find(path);
        if (it == files.end()) {
            files.emplace_front();
            files.front().path = path;
            if (files.size() > max_files) {
                files.pop_back();
            }
        } else {
            files.splice(files.begin(), files, it);
            files.front().check_due = true;
        }
    }

    void record_write(const std::string & path) {
        note(path);
        write_epoch.fetch_add(1, std::memory_order_relaxed);
        if (!files.empty() && files.front().path == path) {
            // Two writes in the same filesystem clock tick can have the same size.
            files.front().size = 0;
        }
    }

    void mark_unusable(const std::string & path) {
        auto it = find(path);
        if (it != files.end()) {
            it->unreadable = true;
            it->words.reset();
            it->ledger = {};
        }
    }

    match longest_prefix(const Ledger & prompt, const std::string & exclude, bool trimmable, size_t minimum) {
        const auto epoch = write_epoch.load(std::memory_order_relaxed);
        const bool check_all = epoch != checked_epoch;
        checked_epoch = epoch;
        size_t bytes = 0;
        for (auto it = files.begin(); it != files.end(); ++it) {
            if (it->path != exclude && (check_all || it->check_due)) {
                refresh(*it);
            }
            bytes += it->bytes();
            if (bytes > max_bytes) {
                files.erase(std::next(it), files.end());
                break;
            }
        }
        // Refresh a candidate before offering it, then re-rank if its file changed.
        std::list<entry>::iterator selected = files.end();
        size_t prefix = minimum;
        for (auto it = files.begin(); it != files.end(); ++it) {
            if (it->path == exclude || it->unreadable || !it->words) {
                continue;
            }
            if (reusable_prefix(it->ledger, prompt, trimmable) > prefix) {
                refresh(*it);
                const auto cells = reusable_prefix(it->ledger, prompt, trimmable);
                if (!it->unreadable && it->words && cells > prefix) {
                    selected = it;
                    prefix = cells;
                }
            }
        }
        match result;
        if (selected != files.end()) {
            result = { selected->path, selected->words, prefix };
            files.splice(files.begin(), files, selected);
        }
        trim_bytes();
        return result;
    }
};

}  // namespace qvac_cache
