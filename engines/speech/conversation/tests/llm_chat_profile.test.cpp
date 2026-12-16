#include "llm_chat_profile.h"

#include <iostream>
#include <stdexcept>

using namespace qvac::conversation::detail;

namespace {
void require(bool condition, const char * message) {
    if (!condition) throw std::runtime_error(message);
}

void test_nonthinking_chat_template() {
    // Qwen3 Instruct 2507 uses ChatML without a thinking branch.
    const std::string instruct_template =
        "{% for message in messages %}{{ '<|im_start|>' + message['role'] + '\\n' + message['content'] + '<|im_end|>\\n' }}"
        "{% endfor %}{% if add_generation_prompt %}{{ '<|im_start|>assistant\\n' }}{% endif %}";
    require(!supports_reasoning(instruct_template), "Nonthinking ChatML was classified as a reasoning model");
    require(fast_assistant_prefill(instruct_template).empty(), "Nonthinking Qwen received synthetic thinking tokens");
    require(fast_assistant_prefill("chatml").empty(), "An ordinary template received thinking tokens");
    // Relevant historical-assistant and generation branches from the downloaded
    // Qwen3-4B-Instruct-2507 GGUF tokenizer.chat_template.
    const std::string history_cleanup_template = R"jinja(
{%- for message in messages %}
    {%- set content = message.content %}
    {%- if '</think>' in content %}
        {%- set reasoning_content = ((content.split('</think>')|first).rstrip('\n').split('<think>')|last).lstrip('\n') %}
        {%- set content = (content.split('</think>')|last).lstrip('\n') %}
    {%- endif %}
    {%- if loop.last or (not loop.last and reasoning_content) %}
        {{- '<|im_start|>' + message.role + '\n<think>\n' + reasoning_content.strip('\n') + '\n</think>\n\n' + content.lstrip('\n') }}
    {%- else %}
        {{- '<|im_start|>' + message.role + '\n' + content }}
    {%- endif %}
{%- endfor %}
{%- if add_generation_prompt %}
    {{- '<|im_start|>assistant\n' }}
{%- endif %}
)jinja";
    require(fast_assistant_prefill(history_cleanup_template).empty(),
            "Historical reasoning cleanup enabled reasoning for a nonthinking model");
    const auto historical_thinking_template = "{{ '<think>' + content + '</think>' }}" + history_cleanup_template;
    require(fast_assistant_prefill(historical_thinking_template).empty(),
            "A historical thinking span was mistaken for a generation prefix");
    require(!supports_reasoning("{# enable_thinking applies to historical cleanup #}" + history_cleanup_template),
            "Historical thinking settings incorrectly enabled private generation");
    bool rejected = false;
    try { validate_reasoning_capability(true, instruct_template); }
    catch (const std::invalid_argument &) { rejected = true; }
    require(rejected, "A nonthinking GGUF silently accepted private reasoning");
    validate_reasoning_capability(false, instruct_template);
}

void test_thinking_chat_template() {
    const auto expected = "<think>\n\n</think>\n\n";
    require(fast_assistant_prefill("{% if add_generation_prompt %}{% if enable_thinking is defined %}...{% endif %}{% endif %}") == expected,
            "A hybrid thinking template lost its immediate-answer prefill");
    require(fast_assistant_prefill("{% if add_generation_prompt %}{{ '<|im_start|>assistant\\n<think>\\n' }}{% endif %}") == expected,
            "BotPsy thinking template lost its immediate-answer prefill");
    // Generation branch from the Qwen3.5-2B Q4_K_M GGUF: nonthinking is the
    // model's default, and reasoning requires an explicit template option.
    const std::string qwen35_template = R"jinja(
{%- if add_generation_prompt %}
    {{- '<|im_start|>assistant\n' }}
    {%- if enable_thinking is defined and enable_thinking is true %}
        {{- '<think>\n' }}
    {%- else %}
        {{- '<think>\n\n</think>\n\n' }}
    {%- endif %}
{%- endif %}
)jinja";
    require(fast_assistant_prefill(qwen35_template) == expected,
            "Qwen3.5 hybrid template lost its nonthinking answer prefill");
    validate_reasoning_capability(true, qwen35_template);
}

void test_qwen4_chat_template() {
    const std::string model_template = R"jinja(
{%- set reasoning_effort = reasoning_effort | default(none) -%}
{%- set preserve_thinking = preserve_thinking | default(true) -%}
{%- if add_generation_prompt -%}
    {{- '<|im_start|>assistant\n' -}}
    {{- '<think>' -}}
    {%- if effort == 'off' -%}
        {{- '</think>' -}}
    {%- endif -%}
{%- endif -%}
)jinja";
    validate_reasoning_capability(true, model_template);
    require(fast_assistant_prefill(model_template) == "<think></think>", "Qwen4 immediate-answer prefill has extra whitespace");
    require(std::string(open_reasoning_prefill(true)) == "<think>" &&
            std::string(close_reasoning_prefill(true)) == "</think>", "Qwen4 private reasoning has extra whitespace");
    require(qwen4_assistant_content("  Hello.\n") == "<think></think>Hello.", "Qwen4 history lost its empty reasoning span");
    require(qwen4_assistant_content(" \r\n") == "<think></think>", "Qwen4 history did not trim an empty reply");
}

void test_private_and_answer_budgets() {
    constexpr int answer_tokens = 128;
    constexpr int private_tokens = 64;
    const GenerationBudget independent{answer_tokens, private_tokens};
    require(independent.reserved_tokens() == answer_tokens + private_tokens &&
            independent.remaining_answer_tokens(private_tokens) == answer_tokens &&
            independent.remaining_answer_tokens(1) == answer_tokens,
            "Private reasoning consumed the final-answer budget");
    const GenerationBudget judgment{192, private_tokens, true};
    require(judgment.reserved_tokens() == 192 && judgment.remaining_answer_tokens(private_tokens) == 128 &&
            judgment.remaining_answer_tokens(1) == 191,
            "Existing private judgments lost their shared total-token limit");
}
} // namespace

int main() {
    try {
        test_nonthinking_chat_template();
        test_thinking_chat_template();
        test_qwen4_chat_template();
        test_private_and_answer_budgets();
        std::cout << "Language model chat-profile tests passed\n";
    } catch (const std::exception & error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
