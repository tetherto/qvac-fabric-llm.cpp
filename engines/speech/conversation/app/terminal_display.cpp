#include "terminal_display.h"

#include <algorithm>
#include <cstdlib>
#include <ostream>
#include <utility>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <sys/ioctl.h>
#include <unistd.h>
#endif

namespace qvac::conversation::app {
namespace {
constexpr std::string_view preview_label = "You (live): ";
constexpr std::string_view omitted_text = "... ";
constexpr auto erase_line = "\r\x1b[2K";

std::size_t terminal_columns() {
#ifdef _WIN32
    const auto output = GetStdHandle(STD_OUTPUT_HANDLE);
    DWORD mode = 0;
    CONSOLE_SCREEN_BUFFER_INFO info{};
    if (!GetConsoleMode(output, &mode) || !(mode & ENABLE_VIRTUAL_TERMINAL_PROCESSING) ||
        !GetConsoleScreenBufferInfo(output, &info)) return 0;
    return info.srWindow.Right - info.srWindow.Left + 1;
#else
    const auto term = std::getenv("TERM");
    winsize size{};
    if ((term && std::string_view(term) == "dumb") ||
        ioctl(STDOUT_FILENO, TIOCGWINSZ, &size) != 0) return 0;
    return size.ws_col;
#endif
}

std::string single_line(const std::string & text) {
    auto result = escape_terminal_text(text);
    std::replace(result.begin(), result.end(), '\n', ' ');
    return result;
}

std::string_view preview_tail(std::string_view text, std::size_t available) {
    // UTF-8 bytes conservatively bound display columns. Start at a character boundary.
    auto offset = text.size() - available;
    while (offset < text.size() && (static_cast<unsigned char>(text[offset]) & 0xc0) == 0x80) ++offset;
    return text.substr(offset);
}
}

TerminalDisplay::TerminalDisplay(std::ostream & output) : TerminalDisplay(output, terminal_columns) {}

TerminalDisplay::TerminalDisplay(std::ostream & output, Columns columns)
    : output_(output), columns_(std::move(columns)) {}

void TerminalDisplay::erase_preview() {
    if (preview_visible_) output_ << erase_line;
    preview_visible_ = false;
}

void TerminalDisplay::draw_preview() {
    if (!line_start_ || preview_text_.empty()) return;
    const auto columns = columns_();
    // Leave the final column free so a preview never triggers terminal autowrap.
    if (columns <= preview_label.size() + omitted_text.size() + 1) return;
    const auto available = columns - preview_label.size() - 1;
    output_ << preview_label;
    if (preview_text_.size() <= available) output_ << preview_text_;
    else output_ << omitted_text << preview_tail(preview_text_, available - omitted_text.size());
    preview_visible_ = true;
}

void TerminalDisplay::write_locked(std::string_view text) {
    if (text.empty()) return;
    erase_preview();
    output_ << text;
    line_start_ = text.back() == '\n';
    draw_preview();
    output_ << std::flush;
}

void TerminalDisplay::write(std::string_view text) {
    std::lock_guard<std::mutex> lock(mutex_);
    write_locked(text);
}

void TerminalDisplay::diagnostic(std::ostream & output, std::string_view text) {
    std::lock_guard<std::mutex> lock(mutex_);
    const bool redraw = preview_visible_;
    if (redraw) {
        erase_preview();
        output_.flush();
    }
    output << text << std::flush;
    if (redraw) {
        draw_preview();
        output_.flush();
    }
}

void TerminalDisplay::preview(int turn, const std::string & text) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (text.empty() && turn != preview_turn_) return;
    if (!columns_()) {
        if (!text.empty()) write_locked("\n" + std::string(preview_label) + escape_terminal_text(text) + '\n');
        return;
    }
    erase_preview();
    preview_turn_ = turn;
    preview_text_ = single_line(text);
    draw_preview();
    output_.flush();
}

void TerminalDisplay::transcript(int turn, const std::string & text) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (turn == preview_turn_) preview_text_.clear();
    write_locked("You: " + escape_terminal_text(text) + '\n');
}

void TerminalDisplay::clear_preview() {
    std::lock_guard<std::mutex> lock(mutex_);
    erase_preview();
    preview_text_.clear();
    output_.flush();
}
} // namespace qvac::conversation::app
