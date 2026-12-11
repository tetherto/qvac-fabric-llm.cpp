#pragma once

#include <string>

namespace qvac::conversation::detail {
// Prepare only the TTS copy. Keep the original text for display and history.
// Remove emoji presentation/sequences and common bare heart/smile decorations;
// preserve explicit text presentation and ordinary Unicode letters/symbols.
// Decorative arithmetic glyphs become their ASCII operators, retaining meaning.
// Strip bold asterisk runs, including unmatched delimiters at segment boundaries;
// preserve single multiplication asterisks and numeric exponent expressions.
// Invalid UTF-8 byte runs become separators. Otherwise unchanged text is exact.
std::string speech_text(const std::string & text);
} // namespace qvac::conversation::detail
