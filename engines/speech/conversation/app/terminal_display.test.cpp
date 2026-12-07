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
}

int main() {
    try {
        test_native_display_escapes_controls();
        test_json_retains_original_model_payload();
        std::cout << "Native terminal display tests passed\n";
    } catch (const std::exception & error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
