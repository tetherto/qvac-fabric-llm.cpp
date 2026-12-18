#include "terminal_display.h"
#include "events.h"

#include <iostream>
#include <sstream>
#include <stdexcept>

using namespace qvac::conversation::app;
using namespace std::string_literals;

namespace {
void require(bool condition, const char * message) {
    if (!condition) throw std::runtime_error(message);
}

void test_native_display_escapes_controls() {
    const std::string text = "Hello\x1b[2J\r\b\0"s + "\t\x7f\xc2\x9b" "31m\nnext";
    require(escape_terminal_text(text) == "Hello\\x1b[2J\\x0d\\x08\\x00\\x09\\x7f\\x9b31m\nnext",
            "Native model text retained terminal control commands");
    require(escape_terminal_text("\x1b]52;c;clipboard\x07") == "\\x1b]52;c;clipboard\\x07",
            "Native display retained an OSC clipboard command");
    require(escape_terminal_text(std::string(1, '\x9b')) == "\\x9b", "Invalid UTF-8 C1 byte remained executable");
    const std::string unicode = "Ol\xc3\xa1 \xe6\x97\xa5\xe6\x9c\xac\n";
    require(escape_terminal_text(unicode) == unicode, "Display escaping damaged normal UTF-8 or line breaks");
}

void test_json_retains_original_model_payload() {
    const std::string text = "Hello\x1b[2J\nnext";
    std::ostringstream plain;
    plain << escape_terminal_text(text);
    require(plain.str() == "Hello\\x1b[2J\nnext", "Native display did not render model controls literally");
    std::ostringstream json;
    EventWriter events(true, json);
    events.text("assistant_text", text, 1);
    require(json.str() == "{\"type\":\"assistant_text\",\"text\":\"Hello\\u001b[2J\\nnext\",\"turn\":1}\n",
            "Display escaping changed the original JSON event payload");
}

constexpr auto erase_line = "\r\x1b[2K";

bool ends_with(std::string_view text, std::string_view suffix) {
    return text.size() >= suffix.size() && text.substr(text.size() - suffix.size()) == suffix;
}

void test_preview_is_replaced_and_committed() {
    std::ostringstream output;
    TerminalDisplay display(output, [] { return 80; });
    display.preview(1, "Hello, can you hear");
    require(output.str() == "You (live): Hello, can you hear", "The first preview must leave the cursor on its line");
    display.preview(1, "Hello");
    require(ends_with(output.str(), std::string(erase_line) + "You (live): Hello"),
            "A shorter hypothesis must erase the rest of the previous one");
    display.transcript(1, "Hello.");
    display.write("Hi!\n");
    require(ends_with(output.str(), std::string(erase_line) + "You: Hello.\nHi!\n"),
            "The final transcript must replace the preview before the answer begins");
}

void test_preview_survives_other_turn_output() {
    std::ostringstream output;
    TerminalDisplay display(output, [] { return 80; });
    display.write("Previous answer ");
    display.preview(2, "New question");
    require(output.str() == "Previous answer ", "Preview must wait for a fresh output line");
    display.preview(1, {});
    display.write("\n[turn 1]\n");
    require(ends_with(output.str(), "[turn 1]\nYou (live): New question"),
            "Earlier turn output must preserve the pending preview");
    display.preview(2, {});
    require(ends_with(output.str(), erase_line), "Discarding the current preview must clear its line");
}

void test_preview_fits_terminal_width() {
    std::ostringstream output;
    TerminalDisplay display(output, [] { return 22; });
    display.preview(1, "long speech \xe6\x97\xa5\nend");
    require(output.str() == "You (live): ...  end",
            "Clipping must keep the last words, avoid wrapping, and skip a split UTF-8 character");
}

void test_redirected_display_stays_plain() {
    std::ostringstream output;
    TerminalDisplay display(output, [] { return 0; });
    display.preview(1, "Hello");
    display.preview(1, "Hello there");
    display.transcript(1, "Hello there.");
    require(output.str() == "\nYou (live): Hello\n\nYou (live): Hello there\nYou: Hello there.\n",
            "Redirected output must remain a sequence of plain log lines");
}
}

int main() {
    try {
        test_native_display_escapes_controls();
        test_json_retains_original_model_payload();
        test_preview_is_replaced_and_committed();
        test_preview_survives_other_turn_output();
        test_preview_fits_terminal_width();
        test_redirected_display_stays_plain();
        std::cout << "Native terminal display tests passed\n";
    } catch (const std::exception & error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
