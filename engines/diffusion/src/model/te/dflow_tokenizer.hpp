#ifndef __SD_MODEL_TE_DFLOW_TOKENIZER_HPP__
#define __SD_MODEL_TE_DFLOW_TOKENIZER_HPP__
#include <cctype>
#include "json.hpp"
#include "model/common/dflow_native.hpp"
#include "tokenizers/hf_tokenizer.h"

namespace DFlowNative {
    inline std::vector<int> tokenize(const std::string& prompt, const std::string& path) {
        require(prompt.size() <= 65536, "prompt exceeds 65536 bytes");
        HFTokenizer tokenizer(path);
        tokenizer.validate_vocab_size(262144);
        std::vector<int> probe;
        std::string error;
        require(tokenizer.encode(prompt, probe, nullptr, &error), error);
        std::vector<std::pair<size_t, size_t>> spans;
        bool structured = false;
        if (!prompt.empty() && prompt.find_first_not_of(" \r\n\t") != std::string::npos && prompt[prompt.find_first_not_of(" \r\n\t")] == '{') {
            auto value = nlohmann::json::parse(prompt, [](int depth, nlohmann::json::parse_event_t, nlohmann::json&) {
            require(depth < 128, "layout prompt exceeds nesting limit");
            return true; }, false);
            structured = value.is_object() && value.contains("summary") && value.contains("items");
        }
        if (structured) {
            bool text_key   = false;
            size_t previous = 0;
            for (size_t i = 0; i < prompt.size();) {
                if (prompt[i] != '"') {
                    ++i;
                    continue;
                }
                const size_t start = i++;
                while (i < prompt.size() && prompt[i] != '"')
                    i += prompt[i] == '\\' ? 2 : 1;
                require(i < prompt.size(), "unterminated JSON string");
                const size_t end = ++i;
                size_t next      = end;
                while (next < prompt.size() && std::isspace(static_cast<unsigned char>(prompt[next])))
                    ++next;
                if (next < prompt.size() && prompt[next] == ':') {
                    text_key = prompt.compare(start, end - start, "\"text\"") == 0;
                } else {
                    auto between = prompt.substr(previous, start - previous);
                    auto begin = between.find_first_not_of(" \t\r\n"), last = between.find_last_not_of(" \t\r\n");
                    if (text_key && begin != std::string::npos && between.substr(begin, last - begin + 1) == ":") {
                        spans.emplace_back(start, end);
                    } else {
                        size_t first = std::string::npos;
                        for (size_t k = start + 1; k + 1 < end; ++k)
                            if (prompt[k] == '\\') {
                                if (prompt[k + 1] == '"') {
                                    if (first == std::string::npos)
                                        first = k;
                                    else {
                                        spans.emplace_back(first, k + 2);
                                        first = std::string::npos;
                                    }
                                }
                                ++k;
                            }
                    }
                    text_key = false;
                }
                previous = end;
            }
        } else {
            for (size_t i = 0; i < prompt.size();) {
                size_t opening = 0;
                std::string close;
                if (prompt[i] == '"') {
                    opening = 1;
                    close   = "\"";
                } else if (prompt.compare(i, 3, "\xe2\x80\x9c") == 0) {
                    opening = 3;
                    close   = "\xe2\x80\x9d";
                }
                if (!opening) {
                    ++i;
                    continue;
                }
                auto end = prompt.find(close, i + opening), newline = prompt.find('\n', i + opening);
                if (end == std::string::npos || (newline != std::string::npos && newline < end)) {
                    i += opening;
                    continue;
                }
                spans.emplace_back(i, end + close.size());
                i = end + close.size();
            }
        }
        std::vector<int> ids;
        if (tokenizer.BOS_TOKEN_ID >= 0)
            ids.push_back(tokenizer.BOS_TOKEN_ID);
        auto append = [&](const std::string& piece) {
            std::vector<int> part;
            require(tokenizer.encode(piece, part, nullptr, &error), error);
            require(part.size() <= 6144 - ids.size(), "prompt exceeds 6144 tokens");
            ids.insert(ids.end(), part.begin(), part.end());
        };
        size_t cursor = 0;
        for (const auto& span : spans) {
            if (span.first > cursor)
                append(prompt.substr(cursor, span.first - cursor));
            for (size_t i = span.first; i < span.second;) {
                const unsigned char lead = prompt[i];
                size_t bytes             = lead < 0x80 ? 1 : lead < 0xe0 ? 2
                                                         : lead < 0xf0   ? 3
                                                                         : 4;
                append(prompt.substr(i, bytes));
                i += bytes;
            }
            cursor = span.second;
        }
        if (cursor < prompt.size())
            append(prompt.substr(cursor));
        if (tokenizer.EOS_TOKEN_ID >= 0)
            ids.push_back(tokenizer.EOS_TOKEN_ID);
        require(!ids.empty() && ids.size() <= 6144, "invalid prompt token count");
        return ids;
    }
}
#endif
