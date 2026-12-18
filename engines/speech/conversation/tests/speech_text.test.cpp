#include "speech_text.h"

#include <iostream>
#include <stdexcept>
#include <string>

using qvac::conversation::detail::speech_text;

namespace {
void expect(const std::string & input, const std::string & expected, const char * label) {
    if (speech_text(input) != expected) throw std::runtime_error(label);
}

void test_common_emoji() {
    expect(u8"Hello \U0001F600 world.", "Hello world.", "Default face was not removed");
    expect(u8"Hello\U0001F600world", "Hello world", "Removing emoji joined adjacent words");
    expect(u8"Great \U0001F389\U0001F680!", "Great!", "Trailing emoji damaged punctuation spacing");
    expect(u8"\U0001FAEA Ready", "Ready", "Unicode 17 emoji presentation was not recognized");
    expect(u8"A \U0001F44D\U0001F3FD B", "A B", "Skin tone remained after its emoji");
    expect(u8"A \U0001F3FD B", "A B", "Standalone skin tone remained in speech");
    expect(u8"A \u261D\U0001F3FD B", "A B", "Text-presentation emoji with a skin tone remained in speech");
    expect(u8"Love \u2764 today", "Love today", "Common bare heart remained in speech");
    expect(u8"Love \u2764\uFE0F today", "Love today", "Heart variation selector remained in speech");
    expect(u8"Hello \u263A\u2639 there", "Hello there", "Bare smile/frown decorations remained in speech");
    expect(u8"A \u00A9\uFE0F B", "A B", "Explicit emoji presentation of a text symbol remained");
    expect(u8"A \u2194\uFE0F B", "A B", "Explicit emoji presentation of an arrow remained");
}

void test_joined_sequences() {
    expect(u8"A \U0001F468\u200D\U0001F469\u200D\U0001F467\u200D\U0001F466 B", "A B",
           "Family sequence left emoji or joiners in speech");
    expect(u8"A \U0001F469\U0001F3FD\u200D\u2695\uFE0F B", "A B",
           "Profession sequence left gender, tone or selectors in speech");
    expect(u8"A \u2764\uFE0F\u200D\U0001F525 B", "A B", "Joined heart sequence was split incorrectly");
    expect(u8"A \U0001F3F3\uFE0F\u200D\U0001F308 B", "A B", "Joined flag sequence was not removed");
    expect(u8"A \U0001F1F5\U0001F1F9 B", "A B", "Regional flag indicators remained in speech");
    expect(u8"A \U0001F3F4\U000E0067\U000E0062\U000E0065\U000E006E\U000E0067\U000E007F B", "A B",
           "Subdivision flag tags remained in speech");
    expect(u8"A \U0001F600\u200D123 B", "A 123 B", "An incomplete emoji join swallowed an ordinary digit");
}

void test_keycaps_keep_their_base() {
    expect(u8"I have 2\uFE0F\u20E3 apples.", "I have 2 apples.", "Keycap digit was discarded");
    expect(u8"1\u20E32\uFE0F\u20E3", "1 2", "Keycap decorations joined adjacent digits");
    expect(u8"#\uFE0F\u20E3", "#", "Keycap hash base was discarded");
    expect(u8"*\u20E3", "*", "Keycap asterisk base was discarded");
    expect("0123456789 # * 12.5 + 3 = 15.5", "0123456789 # * 12.5 + 3 = 15.5",
           "Emoji property removed ordinary ASCII numbers or punctuation");
}

void test_ordinary_unicode_is_preserved() {
    const auto portuguese = u8"Ol\u00e1, explica\u00e7\u00e3o em portugu\u00eas; a\u00e7\u00e3o e caf\u00e9.";
    expect(portuguese, portuguese, "Portuguese accents were changed");
    const auto international = u8"\u4F60\u597D \u4E16\u754C; \u65E5\u672C\u8A9E; \u0627\u0644\u0639\u0631\u0628\u064A\u0629";
    expect(international, international, "Non-ASCII letters were changed");
    const auto symbols = u8"2 \u00D7 3 = 6; \u2211 \u221E \u267E \u2260 \u221A \u2716; \u20AC \u00A3 \u00A5 $; \u2194 \u21AA \u2606 \u2624 \u00A9 \u00AE \u2122";
    expect(symbols, symbols, "Ordinary math, currency, arrows or text symbols were changed");
    const auto indic = u8"\u0915\u094D\u200D\u0937";
    expect(indic, indic, "An ordinary Indic joiner was removed");
    expect(std::string(indic) + u8" \U0001F600", indic, "Emoji cleanup removed an unrelated Indic joiner");
    expect(u8"A \u2764\uFE0E B", u8"A \u2764\uFE0E B", "Explicit text presentation of a heart was removed");
    expect(u8"A \u00A9\uFE0E B", u8"A \u00A9\uFE0E B", "Explicit text presentation of copyright was changed");
    expect("  Ordinary\ntext\tstays  exact.  ", "  Ordinary\ntext\tstays  exact.  ",
           "Unchanged text was reformatted unnecessarily");
    expect("...!?", "...!?", "Ordinary punctuation-only input was erased");
}

void test_arithmetic_glyphs_keep_their_meaning() {
    expect(u8"1\u27951\U0001F7F02", "1+1=2", "Decorative operators were deleted between operands");
    expect(u8"3\u2796\uFE0F2\u27971", "3-2/1", "Minus or division meaning was discarded");
    expect(u8"2\u2716\uFE0F3", "2*3", "Emoji multiply glyph was discarded");
    expect(u8"2\u27163", u8"2\u27163", "Ordinary text multiplication glyph was unnecessarily changed");
    expect(u8"1\u2795\uFE0E1", u8"1\u2795\uFE0E1", "Explicit text presentation of an operator was changed");
    expect(u8"\U0001F600\u2796", "-", "Emoji punctuation cleanup discarded a retained arithmetic operator");
}

void test_empty_and_spacing_cleanup() {
    expect("", "", "Empty text changed");
    expect(u8"\U0001F600\U0001F389", "", "Emoji-only text did not become empty");
    expect(u8"\U0001F600.", "", "Emoji-only sentence left a period to synthesize");
    expect(u8"\U0001F600!", "", "Emoji-only sentence left an exclamation to synthesize");
    expect(u8"(\U0001F600)...", "", "Emoji-only sentence left punctuation residue");
    expect(u8" \U0001F600\t\n ", "", "Emoji-only whitespace did not become empty");
    expect(u8"One \U0001F600\n\t\u00A0 two", "One two", "Emoji cleanup left repeated or Unicode whitespace");
    expect(u8" A\U0001F600B \U0001F600 ", "A B", "Emoji cleanup failed to trim outside whitespace");
    expect(u8"\u20AC \U0001F4B0", u8"\u20AC", "Removing emoji discarded a currency symbol");
}

void test_malformed_utf8() {
    expect(std::string("left") + "\xFF\xC0\xAF" + "right", "left right", "Invalid bytes joined words or remained in output");
    expect(std::string("left") + "\xED\xA0\x80" + "right", "left right", "UTF-8 encoded surrogate was accepted");
    expect(std::string("left") + "\xF4\x90\x80\x80" + "right", "left right", "Out-of-range scalar was accepted");
    expect(std::string("A") + "\xE2\x82" + u8"\u00E9B", u8"A \u00E9B", "Malformed prefix damaged the following valid scalar");
    expect(std::string("tail") + "\xF0\x9F", "tail", "Truncated UTF-8 tail was retained");
    expect("\x80\xBF\xF5", "", "Malformed-only input did not become empty");
}

void test_bold_markers() {
    expect("Bitcoin uses a **public ledger**.", "Bitcoin uses a public ledger.", "Bold markers reached speech");
    expect("***Important***: listen.", "Important: listen.", "Combined emphasis markers reached speech");
    expect("**First sentence.", "First sentence.", "Opening delimiter in a streamed segment remained");
    expect("Last sentence.**", "Last sentence.", "Closing delimiter in a streamed segment remained");
    expect("**", "", "Markup-only segment did not become silent");
    expect(" **! ", "", "Markup-only punctuation remained in speech");
    expect(u8"**Ol\u00e1** \U0001F600!", u8"Ol\u00e1!", "Bold cleanup damaged multilingual emoji cleanup");
    expect("2 * 3 = 6; 2**3 = 8; 2**-3 = 0.125", "2 * 3 = 6; 2**3 = 8; 2**-3 = 0.125",
           "Bold cleanup changed numeric operators");
}
} // namespace

int main() {
    try {
        test_common_emoji();
        test_joined_sequences();
        test_keycaps_keep_their_base();
        test_ordinary_unicode_is_preserved();
        test_arithmetic_glyphs_keep_their_meaning();
        test_empty_and_spacing_cleanup();
        test_malformed_utf8();
        test_bold_markers();
        std::cout << "Speech text sanitizer tests passed\n";
        return 0;
    } catch (const std::exception & error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
