#pragma once

#include <sys/ioctl.h>
#include <unistd.h>

#include <algorithm>
#include <clocale>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cwchar>
#include <cwctype>
#include <iostream>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace qwen_chat {

inline bool set_utf8_locale() {
    return std::setlocale(LC_CTYPE, "en_US.UTF-8") ||
           std::setlocale(LC_CTYPE, "C.UTF-8") ||
           std::setlocale(LC_CTYPE, "UTF-8");
}

template <typename... Args>
std::string formatted(const char * format, Args... args) {
    char       buffer[160];
    const auto size = std::snprintf(buffer, sizeof(buffer), format, args...);
    if (size < 0 || static_cast<size_t>(size) >= sizeof(buffer)) {
        throw std::runtime_error("Invalid metric line");
    }
    return std::string(buffer, size);
}

struct Metrics {
    int                   threads                = 0;
    int                   prefill                = 0;
    int                   output                 = 0;
    int                   decode_steps           = 0;
    int                   position               = 0;
    int                   context                = 0;
    double                wall_seconds           = 0;
    double                cpu_seconds            = 0;
    double                prefill_seconds        = 0;
    double                decode_seconds         = 0;
    double                visible_decode_seconds = 0;
    double                setup_seconds          = 0;
    double                model_load_seconds     = 0;
    std::optional<double> first;
    std::optional<uint64_t> footprint;
    std::optional<uint64_t> peak_footprint;
    std::optional<uint64_t> rss;
    std::optional<uint64_t> ssd;
    uint64_t              cache          = 0;
    uint64_t              budget         = 0;
    uint64_t              cache_fill     = 0;
    uint64_t              direct_read    = 0;
    uint64_t              hits           = 0;
    uint64_t              misses         = 0;
    bool                  direct_io      = false;
    std::string           status         = "Prefill";

    double throughput() const {
        return output > 1 && visible_decode_seconds > 0 ? (output - 1) / visible_decode_seconds : 0.0;
    }

    std::vector<std::string> lines() const {
        constexpr double mib    = 1024.0 * 1024.0;
        constexpr double gib    = 1024.0 * mib;
        const auto       routes = hits + misses;
        const auto       rate   = throughput();
        return {
            status,
            first ? formatted("First token   %.2f s", *first) : "First token   —",
            formatted("Wall / CPU    %.2f s / %.2f s", wall_seconds, cpu_seconds),
            formatted("Prefill       %d tok · %.2f s", prefill, prefill_seconds),
            formatted("Output        %d tok · %s", output, rate ? formatted("%.2f tok/s", rate).c_str() : "—"),
            formatted("Decode        %d steps · %.2f s", decode_steps, decode_seconds),
            formatted("Context       %d/%d tok", position, context),
            formatted("Threads       %d CPU", threads),
            footprint ? formatted("RAM footprint %.2f GiB", *footprint / gib) : "RAM footprint —",
            peak_footprint ? formatted("RAM peak sampled %.2f GiB", *peak_footprint / gib) : "RAM peak sampled —",
            rss ? formatted("RSS           %.2f GiB", *rss / gib) : "RSS           —",
            budget ? formatted("Expert cache  %.2f/%g GiB", cache / gib, budget / gib) : "Expert cache  —",
            routes ? formatted("Cache hits    %.1f%% · %llu/%llu", 100.0 * hits / routes,
                               static_cast<unsigned long long>(hits), static_cast<unsigned long long>(routes)) :
                     "Cache hits    —",
            ssd ? formatted("Process reads %.1f MiB", *ssd / mib) : "Process reads —",
            formatted("Cache fill    %.1f MiB", cache_fill / mib),
            formatted("Direct reads  %.1f MiB · %s", direct_read / mib, direct_io ? "active" : "off"),
            formatted("Setup / load  %.2f s / %.2f s", setup_seconds, model_load_seconds),
        };
    }
};

struct wrapped_line {
    std::string text;
    size_t      columns = 0;
};

inline std::vector<wrapped_line> wrap(std::string_view text, size_t width) {
    std::vector<wrapped_line> result;
    wrapped_line              line;
    size_t                    last_space    = 0;
    size_t                    space_columns = 0;
    std::mbstate_t            state{};
    for (size_t position = 0; position < text.size();) {
        wchar_t codepoint = 0;
        size_t  count     = std::mbrtowc(&codepoint, text.data() + position, text.size() - position, &state);
        if (count == static_cast<size_t>(-2)) {
            break;
        }
        if (count == static_cast<size_t>(-1)) {
            state = {};
            ++position;
            continue;
        }
        if (count == 0) {
            count = 1;
        }
        const auto bytes = text.substr(position, count);
        position += count;
        if (codepoint == 0) {
            continue;
        }
        if (codepoint == L'\n') {
            result.push_back(std::move(line));
            line       = {};
            last_space = 0;
            continue;
        }
        const bool tab   = codepoint == L'\t';
        const int  cells = tab ? static_cast<int>(std::min<size_t>(width, 4 - line.columns % 4)) : wcwidth(codepoint);
        if (cells < 0 || static_cast<size_t>(cells) > width) {
            continue;
        }
        while (line.columns + static_cast<size_t>(cells) > width) {
            if (last_space) {
                result.push_back({ line.text.substr(0, last_space), space_columns });
                line.text.erase(0, last_space);
                line.columns -= space_columns;
            } else {
                result.push_back(std::move(line));
                line = {};
            }
            last_space = 0;
        }
        if (tab) {
            line.text.append(cells, ' ');
        } else {
            line.text.append(bytes);
        }
        line.columns += static_cast<size_t>(cells);
        if (std::iswspace(codepoint)) {
            last_space    = line.text.size();
            space_columns = line.columns;
        }
    }
    result.push_back(std::move(line));
    return result;
}

inline std::string rule(size_t count) {
    std::string result;
    for (size_t i = 0; i < count; ++i) {
        result += "─";
    }
    return result;
}

inline std::string column(const wrapped_line & line, size_t width) {
    return " " + line.text + std::string(line.columns < width ? width - line.columns : 0, ' ') + " │";
}

inline std::vector<std::string> table(std::string_view answer, const Metrics & metrics, size_t width) {
    const auto                details     = metrics.lines();
    const bool                split       = width >= 65;
    const size_t              right_width = split ? std::clamp<size_t>(width / 3, 34, 44) : width;
    const size_t              left_width  = split ? width - right_width - 7 : width;
    const auto                left        = wrap(answer, left_width);
    std::vector<wrapped_line> right;
    for (const auto & detail : details) {
        auto rows = wrap(detail, right_width);
        right.insert(right.end(), rows.begin(), rows.end());
    }
    if (!split) {
        std::vector<std::string> result{ "Qwen4" };
        for (const auto & item : left) {
            result.push_back(item.text);
        }
        result.push_back("Turn metrics");
        for (const auto & item : right) {
            result.push_back(item.text);
        }
        return result;
    }
    const auto               a = rule(left_width + 2), b = rule(right_width + 2);
    std::vector<std::string> result{
        "┌" + a + "┬" + b + "┐",
        "│" + column({ "Qwen4", 5 }, left_width) + column({ "Turn metrics", 12 }, right_width),
        "├" + a + "┼" + b + "┤",
    };
    const wrapped_line blank;
    for (size_t n = 0; n < std::max(left.size(), right.size()); ++n) {
        result.push_back("│" + column(n < left.size() ? left[n] : blank, left_width) +
                         column(n < right.size() ? right[n] : blank, right_width));
    }
    result.push_back("└" + a + "┴" + b + "┘");
    return result;
}

class terminal_view {
  public:
    terminal_view() : live(isatty(STDOUT_FILENO) && std::getenv("TERM") && std::string_view(std::getenv("TERM")) != "dumb") {}

    void clear_preview() {
        if (drawn) {
            std::cout << "\x1b[" << drawn << "A\r\x1b[J";
        }
        drawn = 0;
    }

    void show(std::string_view answer, const Metrics & metrics, bool final = false) {
        if (!live && !final) {
            return;
        }
        winsize screen{};
        ioctl(STDOUT_FILENO, TIOCGWINSZ, &screen);
        const auto width  = screen.ws_col > 1 ? std::min<size_t>(132, screen.ws_col - 1) : 111;
        const auto height = screen.ws_row > 3 ? screen.ws_row - 3 : 24;
        if (final) {
            was_truncated = false;
        }
        if (!final && was_truncated) {
            show_progress(metrics, width);
            return;
        }
        auto rows = table(answer, metrics, width);
        if (!final && rows.size() > static_cast<size_t>(height)) {
            show_progress(metrics, width);
            return;
        }
        clear_preview();
        for (const auto & row : rows) {
            std::cout << row << '\n';
        }
        std::cout << std::flush;
        if (!final) {
            drawn = rows.size();
        }
    }

  private:
    void show_progress(const Metrics & metrics, size_t width) {
        auto progress = formatted("%s · %d tokens · Full response follows", metrics.status.c_str(), metrics.output);
        clear_preview();
        std::cout << wrap(progress, width).front().text << '\n'
                  << std::flush;
        drawn         = 1;
        was_truncated = true;
    }

    bool   live;
    size_t drawn         = 0;
    bool   was_truncated = false;
};

}  // namespace qwen_chat
