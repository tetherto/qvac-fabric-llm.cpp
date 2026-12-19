#pragma once

#include "common.h"

#include <algorithm>
#include <array>
#include <functional>
#include <limits>
#include <unordered_map>

// Prompt lookup, adapted from Gufo's MIT-licensed PromptLookup.
class common_ngram_copy {
public:
    static constexpr int32_t max_rows = 64;
    static constexpr int32_t initial_rows = 8;
    static constexpr int32_t grow_after = 2;
    static constexpr size_t min_match = 12;
    static constexpr size_t low_trust_match = 24;
    static constexpr size_t resume_match = 5;
    static constexpr size_t min_draft = 3;

    void begin(const llama_tokens & prompt) {
        source = prompt;
        heads.clear();
        links.clear();
        resume = none;
        trust = 1.0f;
        rows = initial_rows;
        streak = 0;
        first = true;
        proposed = 0;
        index_prompt();
    }

    bool match(const llama_tokens & history, llama_token anchor, int32_t cap, float temp) {
        const bool skip = first;
        first = false;
        proposed = 0;
        const size_t limit = std::min(rows - 1, cap);
        if (skip || temp != 0.0f || limit < min_draft || history.size() < source.size() || source.size() <= key_tokens) {
            return false;
        }
        const size_t query = std::min(max_match, history.size() + 1 - source.size());
        const size_t minimum = trust < low_trust ? low_trust_match : min_match;
        if (query < (resume == none ? minimum : resume_match)) {
            return false;
        }
        start = find(history, anchor, query, minimum);
        if (start != none) {
            proposed = std::min(limit, source.size() - start);
            return true;
        }
        resume = none;
        streak = 0;
        return false;
    }

    void draft(llama_tokens & result) const {
        GGML_ASSERT(proposed > 0);
        result.assign(source.begin() + start, source.begin() + start + proposed);
    }

    void accept(size_t accepted) {
        if (proposed == 0) {
            return;
        }
        trust = (1.0f - trust_weight) * trust + trust_weight * (float) accepted / (float) proposed;
        resume = 2 * accepted >= proposed ? start + accepted : none;
        if (accepted < proposed) {
            rows = initial_rows;
            streak = 0;
        } else if (proposed + 1 == (size_t) rows && ++streak == grow_after) {
            rows = std::min(2 * rows, max_rows);
            streak = 0;
        }
        proposed = 0;
    }

private:
    static constexpr size_t key_tokens = 3;
    static_assert(key_tokens == 3, "the index and lookup keys are built from three tokens");
    static constexpr size_t max_match = 64;
    static constexpr size_t max_candidates = 16;
    static constexpr size_t resume_back = 8;
    static constexpr size_t resume_window = 512;
    static constexpr size_t none = std::numeric_limits<size_t>::max();
    static constexpr float low_trust = 0.5f;
    static constexpr float trust_weight = 0.3f;
    static constexpr size_t hash_mix = 0x9e3779b9U;

    using key = std::array<llama_token, key_tokens>;

    struct key_hash {
        size_t operator()(const key & tokens) const {
            size_t h = 0;
            for (const auto token : tokens) {
                h ^= std::hash<llama_token>{}(token) + hash_mix + (h << 6) + (h >> 2);
            }
            return h;
        }
    };

    void index_prompt() {
        if (source.size() <= key_tokens) {
            return;
        }
        links.resize(source.size(), none);
        heads.reserve(source.size() - key_tokens);
        for (size_t end = key_tokens; end < source.size(); ++end) {
            const key k = { source[end - 3], source[end - 2], source[end - 1] };
            const auto inserted = heads.emplace(k, end);
            if (!inserted.second) {
                links[end] = inserted.first->second;
                inserted.first->second = end;
            }
        }
    }

    size_t find(const llama_tokens & history, llama_token anchor, size_t query, size_t minimum) const {
        const size_t end = history.size();
        const auto head = heads.find({ history[end - 2], history[end - 1], anchor });
        if (head == heads.end()) {
            return none;
        }
        size_t best = none;
        size_t best_len = 0;
        size_t candidate = head->second;
        for (size_t n = 0; n < max_candidates && candidate != none; ++n, candidate = links[candidate]) {
            if (source.size() - candidate < min_draft) {
                continue;
            }
            size_t len = key_tokens;
            while (len < std::min(query, candidate) && source[candidate - len - 1] == history[end - len]) {
                ++len;
            }
            const bool resumes = resume != none && candidate + resume_back >= resume && candidate <= resume + resume_window;
            if (len > best_len && (len >= minimum || (resumes && len >= resume_match))) {
                best = candidate;
                best_len = len;
                if (len == query) {
                    break;
                }
            }
        }
        return best;
    }

    llama_tokens source;
    std::unordered_map<key, size_t, key_hash> heads;
    std::vector<size_t> links;
    size_t resume = none;
    size_t start = none;
    size_t proposed = 0;
    float trust = 1.0f;
    int32_t rows = initial_rows;
    int32_t streak = 0;
    bool first = true;
};
