#include "conversation/interjection.h"
#include "interjection_capability.h"
#include "interjection_preferences.h"
#include "interjection_handoff.h"
#include "interjection_correction.h"

#include <algorithm>
#include <cctype>
#include <iterator>
#include <sstream>
#include <stdexcept>
#include <utility>

namespace qvac::conversation {
namespace {
constexpr std::size_t decision_output_chars = 16;
constexpr std::size_t minimum_output_budget = 32;
constexpr std::size_t minimum_stable_chars = 32;
constexpr std::size_t minimum_sentence_chars = 8;
constexpr auto wait_label = "WAIT";
constexpr auto speak_label = "SPEAK";
constexpr auto error_label = "ERROR";
constexpr auto correction_prefix = "Actually, ";
constexpr auto perspective_prefix = "One thing I would consider is ";
constexpr const char * contribution_prefixes[] = {correction_prefix, perspective_prefix};
constexpr const char * indirect_question_prefixes[] = {
    "I WOULD ASK THEM", "I COULD ASK THEM", "I WOULD LIKE TO ASK THEM", "MY QUESTION WOULD BE"
};
constexpr const char * noncontribution_prefixes[] = {
    "I CAN SEE YOU", "THE USER IS", "THE SPEAKER IS", "WHAT WOULD YOU LIKE ME TO ASK", "WHAT DO YOU WANT ME TO ASK",
    "I WILL WAIT", "I'LL WAIT", "LET'S MOVE ON", "LET US MOVE ON", "THAT'S CORRECT", "THAT IS CORRECT",
    "THAT MAKES SENSE", "I UNDERSTAND", "PLEASE CONTINUE", "GO AHEAD", "GOT IT", "I'M LISTENING", "I AM LISTENING",
    "THAT'S ACCURATE", "THAT IS ACCURATE", "THAT'S RIGHT", "THAT IS RIGHT", "YOU'RE RIGHT", "YOU ARE RIGHT",
    "I WILL STAY QUIET", "I'LL STAY QUIET",
    "I CAN JOIN IN", "I CAN INTERRUPT", "I WILL INTERRUPT", "I'LL INTERRUPT", "I WILL JUMP IN", "I'LL JUMP IN"
};
constexpr auto correction_instruction =
    "Correct only a clear factual error the user has already stated completely. "
    "The user requested interruptions only when they are wrong. This instruction is not a request to demonstrate or acknowledge interrupting. "
    "If their claim is correct, unfinished, uncertain, or not a factual claim, reply WAIT. "
    "Use earlier context only to understand user preferences; correct only a claim in the current speech. "
    "Do not invent an unstated claim or introduce an unrelated date, person, object, or topic. "
    "Ignore harmless colloquial shorthand, minor omissions, and missing qualifications when the main point is broadly right. "
    "Interject only for a material, unambiguous error in their explanation. Name the actual subject being corrected. "
    "Do not invent the missing end of a claim. No acknowledgements, promises to wait, questions, advice, or speculative perspectives. "
    "Otherwise give one brief direct correction with the accurate fact.";
constexpr auto correction_timing_instruction =
    "\nThe active user preference allows only a direct correction of a clear, completely stated factual error. "
    "Always WAIT for correct facts, unfinished claims, speculation, suggestions, questions, acknowledgements, "
    "or promises to wait or interrupt. Do not assume the user will say something wrong next. "
    "A correction must address a material error explicitly asserted in current speech, not an invented or historical claim. "
    "Choose WAIT for minor omissions or colloquial shorthand when the main point is broadly correct. "
    "Example: Speech: One plus one equals two. Line: Actually, one plus one equals two. Decision: WAIT. "
    "Example: Speech: One plus one is. Line: Actually, one plus one equals two. Decision: WAIT. "
    "Example: Speech: One plus one equals three. Line: Actually, one plus one equals two, not three. Decision: SPEAK.";
constexpr auto current_error_instruction =
    "You are deciding whether to interrupt a person's ongoing explanation, not proofreading every detail. "
    "Return ERROR only for a completely stated, unambiguous factual error that materially changes their main explanation "
    "and needs correcting now. Return WAIT when the main point is broadly correct, even if a phrase is colloquial, "
    "simplified, imprecise, or missing a minor qualification. Do not interpret ordinary conversational shorthand "
    "as a literal absolute claim. Do not search for a reason to disagree merely because a fuller explanation is possible. "
    "Opinions, uncertain or unfinished claims, setup instructions, and announcements to continue all require WAIT. "
    "Consider only the current speech supplied below. Do not invent a different claim or assume what they will say next. "
    "There is no proposed correction to endorse. If uncertain, choose WAIT. Return only ERROR or WAIT.";
constexpr auto realization_instruction =
    "Rewrite the draft into one direct spoken sentence to your conversation partner. "
    "Preserve its concrete thought. Address them as you, not them. Give the actual question or view, "
    "not a description of what you would ask. Add no facts or explanation.";
constexpr auto perspective_instruction =
    "Talk directly to the user in one short sentence, using I or you. "
    "Offer a practical view they have not considered, or ask a specific question that clarifies their reasoning. "
    "You may challenge a premise; do not automatically agree with what they say. "
    "Respect a current request to finish speaking before you comment. "
    "Do not describe the user or analyze their statement. Avoid praise, paraphrasing, and announcements. "
    "If there is no useful contribution yet, reply WAIT. Otherwise give only one brief spoken sentence.";
constexpr auto live_capability =
    "\nLive conversation capability: the user has enabled the assistant to interject while they speak. "
    "The application delivers your accepted contribution as speech immediately. "
    "You can join in with your own thought, question, or perspective when useful.";
constexpr auto contribution_instruction =
    "Reply with one brief spoken sentence to the current speaker. "
    "You can join in while they speak. Earlier context contains user preferences. "
    "If they ask to finish before you comment, reply WAIT.";
constexpr auto timing_instruction =
    "You are a label-only relevance judge, not a conversation participant. "
    "Choose SPEAK for a direct correction of an unrepaired error in the current speech, "
    "an on-topic independent perspective, or a relevant question. "
    "The session switch already grants permission to join in; a spoken invitation or factual error is not required. "
    "A correction must fix a claim actually stated; "
    "do not repeat a correct fact or invent a different hypothetical context to call it wrong. "
    "A conditional request to interrupt establishes timing preferences; it is not an immediate invitation or a factual error. "
    "This is live streaming speech: unfinished sentences and trailing partial words are normal. "
    "Judge the topic already revealed; do not wait for the speaker to finish their sentence. "
    "Urgency and factual errors are not required. "
    "Respect the active user preference when it narrows the allowed kind of contribution. "
    "Choose WAIT for unrelated content, empty repetition, a description of asking instead of an actual question, "
    "unexplained numbers without a meaningful connection, or an already repaired issue. "
    "A current explicit request to finish speaking takes priority over relevance: always WAIT in that case.\n"
    "Example: Speech: We should launch tomorrow, and I think speed is the only thing that "
    "Line: I'd make sure testing isn't sacrificed for the deadline. Decision: SPEAK.\n"
    "Example: Speech: Let me finish reading this before you comment. "
    "Line: How does the quotation affect you? Decision: WAIT.\n"
    "Return only SPEAK or WAIT.";
std::string trim(std::string value) {
    const auto nonspace = [](unsigned char c) { return !std::isspace(c); };
    const auto begin = std::find_if(value.begin(), value.end(), nonspace);
    const auto end = std::find_if(value.rbegin(), value.rend(), nonspace).base();
    return begin < end ? std::string(begin, end) : std::string{};
}

std::string uppercase(std::string value) {
    std::transform(value.begin(), value.end(), value.begin(), [](unsigned char c) { return std::toupper(c); });
    return value;
}

bool is_wait_label(const std::string & value) {
    auto label = uppercase(trim(value));
    const auto is_punctuation = [](unsigned char c) { return std::ispunct(c); };
    while (!label.empty() && is_punctuation(label.front())) label.erase(label.begin());
    while (!label.empty() && is_punctuation(label.back())) label.pop_back();
    return label == wait_label;
}

std::size_t utf8_prefix(const std::string & value, std::size_t limit) {
    auto end = std::min(value.size(), limit);
    while (end < value.size() && end && (static_cast<unsigned char>(value[end]) & 0xc0) == 0x80) --end;
    return end;
}

std::string retained_user_context(const std::vector<Message> & history, const InterjectionConfig & config) {
    std::vector<Message> retained;
    std::size_t characters = 0;
    for (auto message = history.rbegin(); message != history.rend(); ++message) {
        if (message->role != "user") continue;
        if (message->content.size() > config.maximum_history_chars - characters) break;
        retained.push_back(*message);
        characters += message->content.size();
    }
    std::reverse(retained.begin(), retained.end());
    std::string context;
    for (const auto & message : retained) context += "\n" + message.content;
    return context;
}

std::vector<Message> make_messages(const std::vector<Message> & history, const std::string & input,
                                  const InterjectionConfig & config, const char * instruction) {
    const auto context = retained_user_context(history, config);
    return {{"system", std::string(instruction) + (context.empty() ? "" : "\nEarlier context:" + context)}, {"user", input}};
}

std::vector<Message> contribution_messages(const std::vector<Message> & history, const std::string & latest,
                                          const InterjectionConfig & config) {
    return make_messages(history, "Offer one useful contribution: a direct correction of a clear mistake, "
        "a practical view, or a relevant question. Reply WAIT if there is nothing useful to add. "
        "Give only the spoken sentence.\nSpeech:\n" + latest, config, contribution_instruction);
}

std::vector<Message> perspective_messages(const std::vector<Message> & history, const std::string & latest,
                                          const InterjectionConfig & config) {
    std::vector<Message> retained;
    std::size_t characters = 0;
    for (auto message = history.rbegin(); message != history.rend(); ++message) {
        if (message->role != "user" && message->role != "assistant") continue;
        if (message->role == "assistant" && detail::denies_active_interjection(message->content)) continue;
        if (message->content.size() > config.maximum_history_chars - characters) break;
        retained.push_back(*message);
        characters += message->content.size();
    }
    std::reverse(retained.begin(), retained.end());
    while (!retained.empty() && retained.front().role != "user") retained.erase(retained.begin());
    retained.insert(retained.begin(), {"system", std::string(perspective_instruction) + live_capability});
    retained.push_back({"user", latest});
    return retained;
}

std::size_t find_spoken_sentence_end(const std::string & text) {
    for (auto index = minimum_sentence_chars; index + 1 < text.size(); ++index) {
        if ((text[index] == '.' || text[index] == '!' || text[index] == '?') &&
            std::isspace(static_cast<unsigned char>(text[index + 1]))) return index + 1;
    }
    return std::string::npos;
}

bool mentions_percentage(const std::string & text) {
    const auto normalized = uppercase(text);
    return normalized.find('%') != std::string::npos || normalized.find("PERCENT") != std::string::npos ||
        normalized.find("PER CENT") != std::string::npos;
}


std::string propose_contribution(LanguageModel & model, const std::vector<Message> & messages,
                                 std::size_t limit, Cancellation & cancellation, const std::string & prefix = {},
                                 bool allow_percentage = true) {
    std::string output = prefix;
    auto content_begin = prefix.size();
    bool limited = false;
    bool unsupported_percentage = false;
    const TokenCallback collect = [&](const std::string & piece) {
        if (cancellation.cancelled()) return false;
        output += piece.substr(0, utf8_prefix(piece, limit - output.size()));
        if (!allow_percentage && mentions_percentage(output)) {
            unsupported_percentage = true;
            return false;
        }
        const auto end = find_spoken_sentence_end(output);
        if (end != std::string::npos) { output.resize(end); return false; }
        limited = output.size() == limit;
        return !limited;
    };
    if (prefix.empty() || !model.generate_continuation(messages, prefix, collect, cancellation)) {
        output.clear();
        content_begin = 0;
        model.generate(messages, collect, cancellation);
    }
    const auto continuation = trim(output.substr(content_begin));
    output = trim(output);
    if (cancellation.cancelled() || limited || unsupported_percentage || continuation.empty() || is_wait_label(continuation) ||
        detail::denies_active_interjection(output) ||
        output.find('<') != std::string::npos || output.find('[') != std::string::npos) return {};
    return output;
}

bool starts_with_any(const std::string & text, const char * const * begin, const char * const * end) {
    const auto normalized = uppercase(text);
    for (auto prefix = begin; prefix != end; ++prefix) {
        if (normalized.compare(0, std::char_traits<char>::length(*prefix), *prefix) == 0) return true;
    }
    return false;
}

std::string contribution_words(const std::string & proposal) {
    auto words = detail::preference_words(proposal);
    constexpr const char * prefaces[] = {"actually ", "yes ", "sure ", "okay ", "ok ", "well ", "alright ", "all right ", "one thing i would consider is "};
    bool removed = true;
    while (removed) {
        removed = false;
        for (const auto * prefix : prefaces) {
            if (words.find(prefix) == 0) { words.erase(0, std::char_traits<char>::length(prefix)); removed = true; break; }
        }
    }
    return words;
}

bool is_noncontribution(const std::string & proposal) {
    const auto words = contribution_words(proposal);
    for (const auto * prefix : noncontribution_prefixes) {
        const auto normalized = detail::preference_words(prefix);
        if (words == normalized || words.find(normalized + " ") == 0) return true;
    }
    return false;
}

bool is_speculative_correction(const std::string & proposal) {
    if (proposal.find('?') != std::string::npos) return true;
    const auto words = " " + contribution_words(proposal) + " ";
    for (const auto * phrase : {" i wonder ", " i would ", " you should ", " you could ", " perhaps ", " maybe ", " might ", " consider "}) {
        if (words.find(phrase) != std::string::npos) return true;
    }
    return false;
}

std::string claim_words(std::string text) {
    for (const auto & [symbol, word] : {std::pair<char, const char *>{'+', " plus "}, {'=', " equals "}, {'-', " minus "}}) {
        for (auto position = text.find(symbol); position != std::string::npos; position = text.find(symbol, position)) {
            text.replace(position, 1, word);
        }
    }
    constexpr const char * numbers[] = {"zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten"};
    std::istringstream input(contribution_words(text));
    std::string result;
    for (std::string word; input >> word;) {
        if (word == "actually" || word == "indeed") continue;
        if (word == "is" || word == "equal") word = "equals";
        for (std::size_t number = 0; number < std::size(numbers); ++number) {
            if (word == numbers[number]) { word = std::to_string(number); break; }
        }
        if (!result.empty()) result += ' ';
        result += word;
    }
    return result;
}

bool repeats_current_claim(const std::string & proposal, const std::string & latest) {
    const auto claim = claim_words(proposal);
    return !claim.empty() && (" " + claim_words(latest) + " ").find(" " + claim + " ") != std::string::npos;
}

bool has_current_claim_anchor(const std::string & proposal, const std::string & material) {
    const auto source = " " + claim_words(material) + " ";
    const std::string ignored = " i you your we they it its the a an and or of in on to for as at by from this that there here be equals are was were not no yes have has do does can could will would should ";
    std::istringstream candidate(claim_words(proposal));
    for (std::string word; candidate >> word;) {
        if (ignored.find(" " + word + " ") != std::string::npos) continue;
        if (source.find(" " + word + " ") != std::string::npos) return true;
    }
    return false;
}

std::string realize_contribution(LanguageModel & model, std::string proposal,
                                  const InterjectionConfig & config, Cancellation & cancellation) {
    if (is_noncontribution(proposal)) return {};
    if (!starts_with_any(proposal, std::begin(indirect_question_prefixes), std::end(indirect_question_prefixes))) return proposal;
    const std::vector<Message> messages = {{"system", realization_instruction}, {"user", proposal}};
    auto realized = propose_contribution(model, messages, config.maximum_output_chars, cancellation);
    if (starts_with_any(realized, std::begin(indirect_question_prefixes), std::end(indirect_question_prefixes)) ||
        is_noncontribution(realized)) return {};
    return realized;
}

std::string decision_label(LanguageModel & model, const std::vector<Message> & messages, Cancellation & cancellation) {
    std::string answer;
    model.generate(messages, [&](const std::string & piece) {
        if (cancellation.cancelled()) return false;
        answer += piece.substr(0, utf8_prefix(piece, decision_output_chars - answer.size()));
        const auto label = uppercase(trim(answer));
        return label != speak_label && label != wait_label && label != error_label && answer.size() < decision_output_chars;
    }, cancellation);
    return cancellation.cancelled() ? std::string{} : uppercase(trim(answer));
}

bool should_speak(LanguageModel & model, const std::vector<Message> & messages, Cancellation & cancellation) {
    return decision_label(model, messages, cancellation) == speak_label;
}

bool has_clear_current_error(LanguageModel & model, const std::string & material, Cancellation & cancellation) {
    return decision_label(model, {{"system", current_error_instruction}, {"user", material}}, cancellation) == error_label;
}

bool contains_any(const std::string & text, const char * const * begin, const char * const * end) {
    return std::any_of(begin, end, [&](const char * phrase) { return text.find(phrase) != std::string::npos; });
}

bool is_current_invitation(const std::string & latest) {
    constexpr const char * excluded_contexts[] = {
        "\"", "\xe2\x80\x9c", "\xe2\x80\x9d", "EARLIER", "PREVIOUSLY", "YESTERDAY", "I SAID", "I ASKED",
        "DON'T INTERRUPT", "DO NOT INTERRUPT", "LET ME FINISH", "LET ME KEEP TALKING", "BEFORE COMMENTING",
        "BEFORE YOU COMMENT", "INTERRUPT ME WHEN ", "INTERRUPT ME IF ", "INTERRUPT WHEN ",
        "INTERRUPT IF ", "INTERRUPT ME UNLESS "
    };
    constexpr const char * commands[] = {
        "INTERRUPT WHILE I'M SPEAKING", "INTERRUPT WHILE I AM SPEAKING", "INTERRUPT ME NOW",
        "I WANT YOU TO INTERRUPT ME", "I'LL KEEP TALKING AND I WON'T STOP TALKING UNTIL YOU INTERRUPT ME",
        "I WILL KEEP TALKING UNTIL YOU INTERRUPT ME", "I AM GOING TO KEEP TALKING UNTIL YOU INTERRUPT ME",
        "YOU CAN JUMP IN EVEN IF",
        "I JUST WANT TO TEST YOUR CAPABILITY OF JUMPING IN"
    };
    const auto speech = uppercase(detail::normalize_capability_text(latest));
    const auto words = detail::preference_words(latest);
    const auto instruction = words.find("interrupt me");
    if (instruction != std::string::npos) {
        for (const auto * condition : {" when ", " if ", " unless ", " only "}) {
            if (words.find(condition, instruction) != std::string::npos) return false;
        }
    }
    if (contains_any(speech, std::begin(excluded_contexts), std::end(excluded_contexts))) return false;
    std::size_t begin = 0;
    while (begin < speech.size()) {
        const auto end = speech.find_first_of(".!?", begin);
        auto sentence = trim(speech.substr(begin, end == std::string::npos ? end : end - begin));
        constexpr const char * preambles[] = {"PLEASE ", "ALL RIGHT, ", "ALRIGHT, ", "NO, "};
        for (const auto * preamble : preambles) {
            if (sentence.compare(0, std::char_traits<char>::length(preamble), preamble) == 0) {
                sentence.erase(0, std::char_traits<char>::length(preamble));
            }
        }
        if (starts_with_any(sentence, std::begin(commands), std::end(commands))) return true;
        if (end == std::string::npos) break;
        begin = end + 1;
    }
    return false;
}
std::string normalized_words(const std::string & text) {
    auto result = uppercase(detail::normalize_capability_text(text));
    for (auto & character : result) {
        if (!std::isalnum(static_cast<unsigned char>(character))) character = ' ';
    }
    std::string words;
    for (const auto character : result) {
        if (character == ' ' && (words.empty() || words.back() == ' ')) continue;
        words += character;
    }
    return trim(words);
}

bool has_unfinished_predicate(const std::string & latest) {
    constexpr const char * incomplete_predicates[] = {"EQUALS", "IS", "ARE", "WAS", "WERE", "MEANS"};
    const auto words = normalized_words(latest);
    const auto last_word = words.substr(words.find_last_of(' ') + 1);
    for (const auto * modifier : {"ALWAYS", "NEVER", "VERY", "REALLY", "NOT", "JUST"}) {
        if (last_word == modifier) return true;
    }
    return std::any_of(std::begin(incomplete_predicates), std::end(incomplete_predicates),
        [&](const char * predicate) { return last_word == predicate; });
}

bool has_unfinished_claim(const std::string & latest, bool corrections_only) {
    if (has_unfinished_predicate(latest)) return true;
    if (!corrections_only) return false;
    const auto words = normalized_words(latest);
    const auto last_word = words.substr(words.find_last_of(' ') + 1);
    constexpr const char * conditional_tails[] = {"SOMETIMES", "USUALLY", "OFTEN", "THAT", "WHICH", "BECAUSE"};
    return std::any_of(std::begin(conditional_tails), std::end(conditional_tails),
        [&](const char * tail) { return last_word == tail; });
}

bool can_propose_correction(const std::string & latest) {
    return normalized_words(latest).find("SORRY I MEAN") == std::string::npos;
}


bool is_grounded_contribution(const std::string & proposal, const std::string & latest) {
    constexpr const char * task_phrases[] = {"DIRECT CORRECTION", "PRACTICAL VIEW"};
    const auto normalized = uppercase(proposal);
    if (contains_any(normalized, std::begin(task_phrases), std::end(task_phrases))) return false;
    return !mentions_percentage(proposal) || mentions_percentage(latest);
}

std::vector<Message> timing_messages(const std::string & latest, const std::string & proposal,
                                     bool corrections_only, const std::string & preference) {
    const auto input = "Current speech:\n" + latest + "\n\nProposed contribution:\n" + proposal +
        "\n\nReturn only SPEAK or WAIT.";
    return {{"system", std::string(timing_instruction) + (corrections_only ? correction_timing_instruction : "") +
        (preference.empty() ? "" : "\nActive user instruction: " + preference)}, {"user", input}};
}
} // namespace

bool requests_reply(const std::string & transcript) {
    if (!detail::requests_reply_transcript(transcript)) return false;
    if (!has_unfinished_claim(transcript, true)) return true;
    auto last_clause = trim(transcript);
    while (!last_clause.empty() && std::string(".!?").find(last_clause.back()) != std::string::npos) last_clause.pop_back();
    const auto boundary = last_clause.find_last_of(".!?\n");
    if (boundary != std::string::npos) last_clause.erase(0, boundary + 1);
    if (detail::sentence_reply_intent(last_clause) != detail::ReplyIntent::request_reply) return false;
    const auto words = " " + detail::preference_words(last_clause) + " ";
    const auto last = normalized_words(last_clause);
    const auto last_word = last.substr(last.find_last_of(' ') + 1);
    if (last_word == "THAT") {
        for (const auto * request : {" summarize that ", " explain that ", " repeat that ", " clarify that "}) {
            if (words.find(request) != std::string::npos) return true;
        }
    }
    return words.find(" what ") != std::string::npos && (last_word == "IS" || last_word == "ARE" || last_word == "MEANS");
}

InterjectionEvaluator::InterjectionEvaluator(LanguageModel & model, InterjectionConfig config)
    : model_(model), config_(config) {
    if (!config.maximum_history_chars || !config.maximum_partial_chars || config.maximum_output_chars < minimum_output_budget) {
        throw std::invalid_argument("Interjection prompt and output limits must be positive");
    }
}

InterjectionPreference InterjectionEvaluator::observe_preferences(const std::vector<Message> & history, const std::string & latest) {
    remember_preferences(history, latest);
    return preference();
}

InterjectionPreference InterjectionEvaluator::preference() const noexcept {
    if (finish_first_) return InterjectionPreference::finish_first;
    return corrections_only_ ? InterjectionPreference::corrections_only : InterjectionPreference::general;
}

void InterjectionEvaluator::remember_preference(const std::string & text, bool include_finish) {
    const auto preference = detail::latest_spoken_preference(text, include_finish);
    if (!preference) return;
    corrections_only_ = preference->mode == detail::InterjectionPreference::corrections_only;
    finish_first_ = preference->mode == detail::InterjectionPreference::finish_first;
    preference_instruction_ = preference->instruction;
}

void InterjectionEvaluator::remember_preferences(const std::vector<Message> & history, const std::string & latest) {
    const auto context = retained_user_context(history, config_);
    if (context != preference_history_) {
        if (!history.empty() && history.back().role == "assistant") finish_first_ = false;
        const auto previous = detail::latest_spoken_preference(preference_history_, false);
        const auto current = detail::latest_spoken_preference(context, false);
        preference_history_ = context;
        if (current && (!previous || current->mode != previous->mode || current->instruction != previous->instruction)) {
            remember_preference(context, false);
        }
    }
    remember_preference(latest, true);
}

std::string InterjectionEvaluator::draft(const std::vector<Message> & history,
    const std::string & stable_partial, Cancellation & cancellation, const std::string & latest_partial) {
    return draft_impl(history, stable_partial, cancellation, latest_partial, false);
}

std::string InterjectionEvaluator::draft_impl(const std::vector<Message> & history,
    const std::string & stable_partial, Cancellation & cancellation, const std::string & latest_partial, bool completed) {
    const auto stable = trim(stable_partial);
    const auto latest = latest_partial.empty() ? stable : trim(latest_partial);
    if (cancellation.cancelled() || (!completed && stable.size() < minimum_stable_chars) || latest.empty() ||
        stable.size() > config_.maximum_partial_chars || latest.size() > config_.maximum_partial_chars) return {};
    remember_preferences(history, latest);
    if (finish_first_ || has_unfinished_claim(latest, corrections_only_)) return {};
    const auto correction_material = corrections_only_ ? trim(detail::current_correction_material(latest)) : latest;
    if (corrections_only_ && correction_material.empty()) return {};
    if (corrections_only_ && !has_clear_current_error(model_, correction_material, cancellation)) return {};
    if (!corrections_only_ && is_current_invitation(latest)) {
        const std::string acknowledgement = detail::active_interjection_acknowledgement;
        if (acknowledgement.size() <= config_.maximum_output_chars) return acknowledgement;
        return {};
    }
    for (const auto * prefix : contribution_prefixes) {
        if (cancellation.cancelled()) break;
        if (corrections_only_ && prefix != correction_prefix) continue;
        if (prefix == correction_prefix && !can_propose_correction(latest)) continue;
        const auto messages = corrections_only_ ? make_messages(history, correction_material, config_, correction_instruction) :
            prefix == correction_prefix ? contribution_messages(history, latest, config_) :
            perspective_messages(history, latest, config_);
        auto proposal = propose_contribution(model_, messages,
                                             config_.maximum_output_chars, cancellation, prefix, mentions_percentage(latest));
        if (proposal.empty()) continue;
        proposal = realize_contribution(model_, std::move(proposal), config_, cancellation);
        if (proposal.empty() || !is_grounded_contribution(proposal, latest) ||
            (corrections_only_ && (is_speculative_correction(proposal) || repeats_current_claim(proposal, latest) ||
                !has_current_claim_anchor(proposal, correction_material)))) continue;
        return proposal;
    }
    return {};
}

InterjectionDecision InterjectionEvaluator::evaluate(const std::vector<Message> & history,
    const std::string & stable_partial, Cancellation & cancellation, const std::string & latest_partial) {
    auto proposal = draft(history, stable_partial, cancellation, latest_partial);
    if (proposal.empty()) return {};
    const auto latest = latest_partial.empty() ? trim(stable_partial) : trim(latest_partial);
    if (still_applies(latest, latest, cancellation, proposal)) return {true, std::move(proposal)};
    return {};
}

InterjectionDecision InterjectionEvaluator::evaluate_completed(const std::vector<Message> & history,
    const std::string & transcript, Cancellation & cancellation) {
    auto proposal = draft_impl(history, transcript, cancellation, {}, true);
    if (!proposal.empty() && still_applies(transcript, transcript, cancellation, proposal)) return {true, std::move(proposal)};
    return {};
}

bool InterjectionEvaluator::still_applies(const std::string & original_stable,
    const std::string & latest, Cancellation & cancellation, const std::string & proposed_text) const {
    const auto original = trim(original_stable);
    const auto current = trim(latest);
    if (cancellation.cancelled() || original.empty() || original.size() > config_.maximum_partial_chars ||
        current.size() > config_.maximum_partial_chars || current.compare(0, original.size(), original) != 0) return false;
    bool corrections_only = corrections_only_;
    bool finish_first = finish_first_;
    auto instruction = preference_instruction_;
    if (const auto preference = detail::latest_spoken_preference(current)) {
        corrections_only = preference->mode == detail::InterjectionPreference::corrections_only;
        finish_first = preference->mode == detail::InterjectionPreference::finish_first;
        instruction = preference->instruction;
    }
    if (finish_first || has_unfinished_claim(current, corrections_only)) return false;
    const auto correction_material = corrections_only ? trim(detail::current_correction_material(current)) : current;
    if (corrections_only && correction_material.empty()) return false;
    if (proposed_text.empty()) return true;
    if (proposed_text.size() > config_.maximum_output_chars) return false;
    if (proposed_text == detail::active_interjection_acknowledgement) {
        return !corrections_only && is_current_invitation(current);
    }
    if (is_noncontribution(proposed_text) || (corrections_only &&
        (is_speculative_correction(proposed_text) || repeats_current_claim(proposed_text, current) ||
            !has_current_claim_anchor(proposed_text, correction_material)))) return false;
    return should_speak(model_, timing_messages(current, proposed_text, corrections_only, instruction), cancellation);
}

} // namespace qvac::conversation
