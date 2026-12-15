#pragma once

#include "../src/terminal_text.h"

#include <cstddef>
#include <functional>
#include <iosfwd>
#include <mutex>
#include <string>
#include <string_view>

namespace qvac::conversation::app {
using detail::escape_terminal_text;

class TerminalDisplay {
public:
    using Columns = std::function<std::size_t()>;
    explicit TerminalDisplay(std::ostream & output);
    TerminalDisplay(std::ostream & output, Columns columns);

    void write(std::string_view text);
    void diagnostic(std::ostream & output, std::string_view text);
    void preview(int turn, const std::string & text);
    void transcript(int turn, const std::string & text);
    void clear_preview();

private:
    void erase_preview();
    void draw_preview();
    void write_locked(std::string_view text);

    std::ostream & output_;
    Columns columns_;
    std::mutex mutex_;
    int preview_turn_ = 0;
    std::string preview_text_;
    bool preview_visible_ = false;
    bool line_start_ = true;
};
} // namespace qvac::conversation::app
