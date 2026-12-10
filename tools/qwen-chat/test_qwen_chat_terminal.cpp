#undef NDEBUG
#include "qwen_chat_terminal.h"

#include <cassert>
#include <clocale>

int main() {
    std::setlocale(LC_CTYPE, "C");
    assert(qwen_chat::set_utf8_locale());
    std::string response;
    for (int i = 1; i <= 50; ++i) {
        if (!response.empty()) response += '\n';
        response += qwen_chat::formatted("response line %02d", i);
    }
    qwen_chat::Metrics metrics;
    metrics.threads = 8;
    metrics.output = 120;
    metrics.status = "End of response";
    const auto rows = qwen_chat::table(response, metrics, 90);
    assert(rows.size() == 54);
    for (int i = 1; i <= 50; ++i) {
        assert(rows[i + 2].find(qwen_chat::formatted("response line %02d", i)) != std::string::npos);
    }
    assert(std::any_of(rows.begin(), rows.end(), [](const auto &row) { return row.find("8 CPU") != std::string::npos; }));
    const auto wide = qwen_chat::wrap("日本語", 4);
    assert(wide.size() == 2 && wide[0].columns == 4 && wide[1].columns == 2);
    const auto wide_after_break = qwen_chat::wrap(" abc日", 4);
    std::string joined;
    for (const auto & line : wide_after_break) {
        assert(line.columns <= 4);
        joined += line.text;
    }
    assert(joined == " abc日");
    const auto sanitized = qwen_chat::wrap("hola\x1b[31m\0", 20);
    assert(sanitized[0].text.find('\x1b') == std::string::npos);
    assert(qwen_chat::wrap("\tcode", 20)[0].text == "    code");
    metrics.output = 2;
    metrics.decode_steps = 2;
    metrics.decode_seconds = 2.0;
    metrics.visible_decode_seconds = 0.5;
    assert(metrics.throughput() == 2.0);
    metrics.output = 1;
    assert(metrics.throughput() == 0.0);
}
