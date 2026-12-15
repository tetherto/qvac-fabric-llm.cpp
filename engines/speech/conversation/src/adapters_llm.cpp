#include "conversation/adapters.h"
#include "system_tool_chat.h"
#include "speech_outcome.h"

#include "ggml-backend.h"
#include "llama-cpp.h"
#include "sampling.h"
#include "response_filter.h"
#include "llm_chat_profile.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <mutex>
#include <set>
#include <stdexcept>

namespace qvac::conversation {
namespace {
constexpr int minimum_context_tokens = 128;
constexpr std::size_t initial_piece_capacity = 128;
constexpr std::size_t maximum_assistant_prefix_bytes = 128;
constexpr std::size_t maximum_prompt_bytes = 1024 * 1024;
constexpr float minimum_repeat_penalty = 1.0f;
constexpr float maximum_repeat_penalty = 2.0f;
constexpr int maximum_repeat_history = 4096;
constexpr uint32_t reasoning_token_budget = 192;
constexpr int reasoning_phase_tokens = 64;
void validate_language_model_config(const LanguageModelConfig & config) {
    if (config.model_path.empty() || config.threads <= 0 || config.gpu_layers < -1 ||
        config.context_tokens < minimum_context_tokens || config.batch_tokens <= 0 ||
        config.max_tokens <= 0 || config.max_tokens >= config.context_tokens || config.tool_max_tokens <= 0 ||
        !std::isfinite(config.temperature) || config.temperature < 0 ||
        !std::isfinite(config.top_p) || config.top_p <= 0 || config.top_p > 1 || config.top_k <= 0 ||
        !std::isfinite(config.repeat_penalty) || config.repeat_penalty < minimum_repeat_penalty ||
        config.repeat_penalty > maximum_repeat_penalty || config.repeat_last_n < 0 ||
        config.repeat_last_n > maximum_repeat_history || config.reasoning_tokens < 1 ||
        config.reasoning_tokens > maximum_reasoning_tokens ||
        (config.reasoning && static_cast<std::int64_t>(config.max_tokens) + config.reasoning_tokens +
            reasoning_context_reserve >= config.context_tokens)) {
        throw std::invalid_argument("Invalid LLM model path, thread count, context, token limit, or sampling settings");
    }
}

void initialize_llama(const std::string & backends_dir) {
    static std::once_flag backend_initialized;
    std::call_once(backend_initialized, [] { llama_backend_init(); });
    if (backends_dir.empty()) ggml_backend_load_all();
    else ggml_backend_load_all_from_path(backends_dir.c_str());
}

std::string format_prompt(const std::vector<Message> & messages, const char * chat_template, bool qwen4) {
    std::vector<llama_chat_message> chat;
    std::vector<std::string> formatted_content;
    if (qwen4) formatted_content.reserve(messages.size());
    std::size_t characters = 0;
    for (const auto & message : messages) {
        if (message.role != "system" && message.role != "user" && message.role != "assistant") {
            throw std::invalid_argument("Chat roles must be system, user, or assistant");
        }
        characters += message.content.size();
        if (characters > maximum_prompt_bytes) throw std::invalid_argument("Chat prompt exceeds the byte limit");
        const char * content = message.content.c_str();
        if (qwen4 && message.role == "assistant") {
            formatted_content.push_back(detail::qwen4_assistant_content(message.content));
            content = formatted_content.back().c_str();
        }
        chat.push_back({message.role.c_str(), content});
    }
    std::vector<char> formatted(std::max<std::size_t>(initial_piece_capacity, characters * 2));
    int size = llama_chat_apply_template(chat_template, chat.data(), chat.size(), true,
                                         formatted.data(), static_cast<int32_t>(formatted.size()));
    if (size < 0) throw std::runtime_error("Unsupported model chat template; supply a supported chat template explicitly");
    if (size > static_cast<int>(formatted.size())) {
        formatted.resize(static_cast<std::size_t>(size));
        size = llama_chat_apply_template(chat_template, chat.data(), chat.size(), true,
                                        formatted.data(), static_cast<int32_t>(formatted.size()));
        if (size < 0 || size > static_cast<int>(formatted.size())) {
            throw std::runtime_error("Failed to format the model chat template");
        }
    }
    return {formatted.data(), static_cast<std::size_t>(size)};
}

std::vector<llama_token> tokenize_prompt(const llama_vocab * vocab, const std::string & prompt, bool add_special = true) {
    const int count = llama_tokenize(vocab, prompt.data(), static_cast<int32_t>(prompt.size()), nullptr, 0, add_special, true);
    if (count == std::numeric_limits<int>::min()) throw std::runtime_error("Prompt tokenization overflow");
    if (count >= 0) throw std::runtime_error("The chat template produced an empty prompt");
    std::vector<llama_token> tokens(static_cast<std::size_t>(-count));
    const int actual = llama_tokenize(vocab, prompt.data(), static_cast<int32_t>(prompt.size()),
        tokens.data(), static_cast<int32_t>(tokens.size()), add_special, true);
    if (actual <= 0) throw std::runtime_error("Failed to tokenize the chat prompt");
    tokens.resize(static_cast<std::size_t>(actual));
    return tokens;
}

std::vector<llama_token> fit_prompt(const llama_vocab * vocab, const std::vector<Message> & messages,
                                   const char * chat_template, bool qwen4, const std::string & assistant_prefill,
                                   std::size_t token_limit) {
    if (messages.empty()) throw std::invalid_argument("LLM requires a conversation");
    auto bounded = messages;
    const auto system_prompt = detail::speech_system_prompt(bounded);
    while (true) {
        detail::refresh_speech_outcome_context(bounded, system_prompt);
        auto tokens = tokenize_prompt(vocab, format_prompt(bounded, chat_template, qwen4) + assistant_prefill);
        if (tokens.size() <= token_limit) return tokens;
        const std::size_t first_history = bounded.front().role == "system" ? 1 : 0;
        if (bounded.size() <= first_history + 1) {
            throw std::invalid_argument("System prompt and current user turn exceed the LLM context budget");
        }
        // Remove complete oldest user/assistant turns, always preserving the system and latest user input.
        auto end = bounded.begin() + static_cast<std::ptrdiff_t>(first_history + 1);
        if (end != bounded.end() - 1 && end->role == "assistant") ++end;
        bounded.erase(bounded.begin() + static_cast<std::ptrdiff_t>(first_history), end);
    }
}

bool trim_chat_history(std::vector<Message> & messages) {
    const auto first = messages.begin() + (messages.front().role == "system" ? 1 : 0);
    if (first == messages.end()) return false;
    const auto next_user = std::find_if(first + 1, messages.end(), [](const Message & message) {
        return message.role == "user";
    });
    if (next_user == messages.end()) return false;
    messages.erase(first, next_user);
    return true;
}

struct ChatPrompt {
    std::vector<llama_token> tokens;
    common_chat_session chat;
};

std::vector<llama_token> tokenize_chat_prompt(const llama_vocab * vocab, const common_chat_prompt & prompt) {
    std::vector<llama_token> tokens;
    std::size_t bytes = 0;
    for (const auto & part : prompt.parts) {
        if (part.text.size() > maximum_prompt_bytes - bytes) return {};
        bytes += part.text.size();
        if (part.text.empty()) continue;
        // Jinja marks message and tool data so only template syntax becomes special tokens.
        auto piece = common_tokenize(vocab, part.text, tokens.empty(), !part.is_input());
        tokens.insert(tokens.end(), piece.begin(), piece.end());
    }
    return tokens;
}

} // namespace

namespace detail {

common_chat_templates_inputs make_chat_inputs(const std::vector<Message> & messages,
        const std::vector<common_chat_msg> & history, const std::vector<common_chat_tool> & definitions,
        std::string_view recovery, bool reasoning, const std::string & assistant_prefix) {
    constexpr std::string_view user_turn_separator = "\n\n";
    common_chat_templates_inputs inputs;
    std::size_t bytes = 0;
    for (const auto & message : messages) {
        if (message.content.size() > maximum_prompt_bytes - bytes) {
            throw std::invalid_argument("Chat prompt exceeds the byte limit");
        }
        bytes += message.content.size();
        if (message.role != "system" && message.role != "user" && message.role != "assistant") {
            throw std::invalid_argument("Chat roles must be system, user, or assistant");
        }
        // Listening-only turns can leave consecutive user messages in history.
        if (message.role == "user" && !inputs.messages.empty() && inputs.messages.back().role == "user") {
            if (user_turn_separator.size() > maximum_prompt_bytes - bytes) {
                throw std::invalid_argument("Chat prompt exceeds the byte limit");
            }
            bytes += user_turn_separator.size();
            inputs.messages.back().content.append(user_turn_separator).append(message.content);
        } else {
            common_chat_msg chat;
            chat.role = message.role;
            chat.content = message.content;
            inputs.messages.push_back(std::move(chat));
        }
    }
    if (!recovery.empty()) {
        if (inputs.messages.front().role != "system") {
            common_chat_msg system;
            system.role = "system";
            inputs.messages.insert(inputs.messages.begin(), std::move(system));
        }
        inputs.messages.front().content += "\n" + std::string(recovery);
        if (definitions.empty()) {
            inputs.messages.front().content += " Reply to the user without calling tools. Use any earlier tool results and continue any reply already started.";
        }
    }
    inputs.messages.insert(inputs.messages.end(), history.begin(), history.end());
    if (!assistant_prefix.empty()) {
        common_chat_msg assistant;
        assistant.role = "assistant";
        assistant.content = assistant_prefix;
        inputs.messages.push_back(std::move(assistant));
        inputs.continue_final_message = COMMON_CHAT_CONTINUATION_CONTENT;
    }
    inputs.tools = definitions;
    inputs.tool_choice = definitions.empty() ? COMMON_CHAT_TOOL_CHOICE_NONE : COMMON_CHAT_TOOL_CHOICE_AUTO;
    inputs.enable_thinking = reasoning;
    inputs.reasoning_format = COMMON_REASONING_FORMAT_AUTO;
    return inputs;
}

} // namespace detail

namespace {

ChatPrompt fit_chat_prompt(const llama_vocab * vocab, const common_chat_templates * templates,
                          std::vector<Message> messages, const std::vector<common_chat_msg> & history,
                          const std::vector<common_chat_tool> & definitions, std::string_view recovery,
                          std::size_t token_limit, Cancellation & cancellation, bool reasoning,
                          const std::string & assistant_prefix) {
    if (messages.empty()) throw std::invalid_argument("LLM requires a conversation");
    const auto system_prompt = detail::speech_system_prompt(messages);
    do {
        if (cancellation.cancelled()) return {};
        detail::refresh_speech_outcome_context(messages, system_prompt);
        common_chat_session_params params;
        params.require_complete_tool_calls = true;
        params.track_content_source = true;
        common_chat_session chat(templates, vocab,
            detail::make_chat_inputs(messages, history, definitions, recovery, reasoning, assistant_prefix), params);
        auto tokens = tokenize_chat_prompt(vocab, chat.prompt());
        if (!tokens.empty() && tokens.size() <= token_limit) return {std::move(tokens), std::move(chat)};
    } while (trim_chat_history(messages));
    return {};
}

class AbortScope {
public:
    AbortScope(llama_context * context, Cancellation & cancellation) : context_(context) {
        llama_set_abort_callback(context_, [](void * data) {
            return static_cast<Cancellation *>(data)->cancelled();
        }, &cancellation);
    }
    ~AbortScope() { llama_set_abort_callback(context_, nullptr, nullptr); }
private:
    llama_context * context_;
};

void fill_batch(llama_batch_ext * batch, const llama_token * tokens, int count, llama_pos offset) {
    llama_batch_ext_clear(batch);
    for (int i = 0; i < count; ++i) {
        const int index = llama_batch_ext_add_token(batch, 0, tokens[i]);
        const llama_pos position = offset + i;
        if (index < 0 || !llama_batch_ext_set_pos(batch, index, &position)) {
            throw std::runtime_error("Failed to prepare an LLM token batch");
        }
    }
    if (!llama_batch_ext_set_output_logits(batch, count - 1, true)) {
        throw std::runtime_error("Failed to request LLM output logits");
    }
}

std::string token_piece(const llama_vocab * vocab, llama_token token) {
    std::vector<char> piece(initial_piece_capacity);
    int size = llama_token_to_piece(vocab, token, piece.data(), static_cast<int>(piece.size()), 0, true);
    if (size < 0) {
        piece.resize(static_cast<std::size_t>(-size));
        size = llama_token_to_piece(vocab, token, piece.data(), static_cast<int>(piece.size()), 0, true);
    }
    if (size < 0) throw std::runtime_error("Failed to decode an LLM output token");
    std::string text(piece.data(), static_cast<std::size_t>(size));
    const bool filter_tag = text == "<think>" || text == "</think>" ||
                            text == "<tool_call>" || text == "</tool_call>";
    if (!filter_tag && (llama_vocab_is_control(vocab, token) || text.compare(0, 2, "<|") == 0)) return {};
    return text;
}

llama_sampler_ptr create_sampler(const LanguageModelConfig & config, const llama_vocab * vocab) {
    llama_sampler_ptr sampler(llama_sampler_chain_init(llama_sampler_chain_default_params()));
    if (!sampler) throw std::runtime_error("Failed to create an LLM sampler");
    if (config.repeat_last_n > 0 && config.repeat_penalty > minimum_repeat_penalty) {
        llama_sampler_chain_add(sampler.get(), llama_sampler_init_penalties(
            llama_vocab_n_tokens(vocab), config.repeat_last_n, config.repeat_penalty, 0.0f, 0.0f));
    }
    if (config.temperature == 0) {
        llama_sampler_chain_add(sampler.get(), llama_sampler_init_greedy());
    } else {
        llama_sampler_chain_add(sampler.get(), llama_sampler_init_top_k(config.top_k));
        llama_sampler_chain_add(sampler.get(), llama_sampler_init_top_p(config.top_p, 1));
        llama_sampler_chain_add(sampler.get(), llama_sampler_init_temp(config.temperature));
        llama_sampler_chain_add(sampler.get(), llama_sampler_init_dist(config.seed));
    }
    return sampler;
}

class LlamaLanguageModel final : public LanguageModel {
public:
    explicit LlamaLanguageModel(const LanguageModelConfig & config) : config_(config), tools_(config.tools) {
        initialize_llama(config.backends_dir);
        auto model_options = llama_model_default_params();
        model_options.n_gpu_layers = config.gpu_layers;
        model_.reset(llama_model_load_from_file(config.model_path.c_str(), model_options));
        if (!model_) throw std::runtime_error("Failed to load language model: " + config.model_path);
        if (llama_model_has_encoder(model_.get())) throw std::invalid_argument("Conversation requires a decoder-only language model");
        auto context_options = llama_context_default_params();
        context_options.n_ctx = static_cast<uint32_t>(config.context_tokens);
        context_options.n_batch = static_cast<uint32_t>(std::min(config.batch_tokens, config.context_tokens));
        context_options.n_threads = config.threads;
        context_options.n_threads_batch = config.threads;
        context_.reset(llama_init_from_model(model_.get(), context_options));
        if (!context_) throw std::runtime_error("Failed to initialize the language model context");
        if (llama_n_ctx(context_.get()) <= static_cast<uint32_t>(config.max_tokens)) {
            throw std::invalid_argument("The model context is smaller than the reserved reply budget");
        }
        batch_.reset(llama_batch_ext_init(context_.get()));
        if (!batch_) throw std::runtime_error("Failed to create the language model input batch");
        initialize_chat_templates();
    }

    void generate_turn(const std::vector<Message> & messages, const TokenCallback & callback,
                       Cancellation & cancellation) override {
        if (tools_.empty()) {
            generate(messages, callback, cancellation);
            return;
        }
        int remaining_visible = config_.max_tokens;
        tools_.run_turn(callback, cancellation,
            [&](const auto & history, const auto & definitions, const TokenCallback & reply, std::string_view recovery) {
                return generate_tool_reply(messages, history, definitions, reply, cancellation, recovery, remaining_visible);
            }, [&](const std::string & fallback) {
                if (remaining_visible == 0 || cancellation.cancelled()) return false;
                const auto * vocab = llama_model_get_vocab(model_.get());
                const auto tokens = common_tokenize(vocab, fallback, false, false);
                std::string bounded;
                for (std::size_t i = 0; i < tokens.size() && remaining_visible > 0; ++i, --remaining_visible) {
                    bounded += token_piece(vocab, tokens[i]);
                }
                return bounded.empty() || callback(bounded);
            });
    }

    void generate(const std::vector<Message> & messages, const TokenCallback & callback,
                  Cancellation & cancellation) override {
        const auto private_tokens = config_.reasoning ? config_.reasoning_tokens : 0;
        if (templates_) {
            generate_chat(messages, callback, cancellation, {config_.max_tokens, private_tokens});
        } else {
            generate_with_budget(messages, callback, cancellation,
                config_.reasoning ? detail::open_reasoning_prefill(qwen4_reasoning_) : assistant_prefill_,
                {config_.max_tokens, private_tokens});
        }
    }

    void generate_reasoned(const std::vector<Message> & messages, const TokenCallback & callback,
                           Cancellation & cancellation) override {
        const auto budget = std::min(reasoning_token_budget, llama_n_ctx(context_.get()) / 2);
        if (templates_) {
            generate_chat(messages, callback, cancellation,
                {static_cast<int>(budget), std::min(reasoning_phase_tokens, static_cast<int>(budget) / 2), true});
            return;
        }
        const bool open_reasoning = !assistant_prefill_.empty();
        const auto private_tokens = open_reasoning ? std::min(reasoning_phase_tokens, static_cast<int>(budget) / 2) : 0;
        generate_with_budget(messages, callback, cancellation,
            open_reasoning ? detail::open_reasoning_prefill(qwen4_reasoning_) : assistant_prefill_,
            {static_cast<int>(budget), private_tokens, true});
    }

    bool generate_continuation(const std::vector<Message> & messages, const std::string & assistant_prefix,
                               const TokenCallback & callback, Cancellation & cancellation) override {
        if (assistant_prefix.size() > maximum_assistant_prefix_bytes) {
            throw std::invalid_argument("The assistant prefix exceeds its byte limit");
        }
        if (templates_) {
            generate_chat(messages, callback, cancellation, {config_.max_tokens}, assistant_prefix);
        } else {
            generate_with_budget(messages, callback, cancellation, assistant_prefill_ + assistant_prefix,
                                 {config_.max_tokens});
        }
        return true;
    }

private:
    void initialize_chat_templates() {
        const auto & override = config_.chat_template;
        const bool named_override = !override.empty() && override.find('{') == std::string::npos;
        if (named_override) {
            chat_template_ = override;
            const auto * model_template = llama_model_chat_template(model_.get(), nullptr);
            const std::string capability = model_template ? model_template : "";
            detail::validate_reasoning_capability(config_.reasoning && tools_.empty(), capability);
            assistant_prefill_ = detail::fast_assistant_prefill(capability);
            qwen4_reasoning_ = detail::uses_qwen4_chat(capability);
            qwen4_history_ = qwen4_reasoning_ && override == "chatml";
        } else {
            templates_ = common_chat_templates_init(model_.get(), override);
        }

        if (!tools_.empty()) {
            if (named_override && override != "chatml") {
                throw std::invalid_argument("Registered tools require an embedded or explicit Jinja chat template");
            }
            if (!templates_) {
                tool_templates_ = common_chat_templates_init(model_.get(), "");
            }
            const auto * templates = tool_templates_ ? tool_templates_.get() : templates_.get();
            detail::require_tool_support(templates);
            // Use the same tool template when recovering with tool choice disabled.
            const auto alternate = common_chat_templates_source(templates, "tool_use");
            if (!alternate.empty()) {
                tool_templates_ = common_chat_templates_init(model_.get(), alternate);
            }
        }

        if (config_.reasoning && (templates_ || tool_templates_)) {
            const auto * templates = tool_templates_ ? tool_templates_.get() : templates_.get();
            const auto inputs = detail::make_chat_inputs({{"user", "Hello"}}, {}, tools_.definitions(), {}, true);
            const common_chat_session chat(templates, nullptr, inputs);
            if (chat.thinking_start_tag().empty() || chat.thinking_end_tags().empty()) {
                throw std::invalid_argument("Private reasoning requires a thinking-capable chat template with a bounded reasoning span");
            }
        }
    }

    common_params_sampling chat_sampling(const llama_vocab * vocab, const common_chat_session & chat, int private_tokens) const {
        common_params_sampling sampling;
        sampling.seed = config_.seed;
        sampling.temp = config_.temperature;
        sampling.top_k = config_.top_k;
        sampling.top_p = config_.top_p;
        sampling.penalty_repeat = config_.repeat_penalty;
        sampling.penalty_last_n = config_.repeat_last_n;
        sampling.samplers = {COMMON_SAMPLER_TYPE_PENALTIES, COMMON_SAMPLER_TYPE_TOP_K,
                             COMMON_SAMPLER_TYPE_TOP_P, COMMON_SAMPLER_TYPE_TEMPERATURE};
        chat.apply_sampling(sampling);
        if (!chat.thinking_start_tag().empty() && !chat.thinking_end_tags().empty()) {
            sampling.reasoning_budget_tokens = private_tokens;
            sampling.reasoning_budget_start = common_tokenize(vocab, chat.thinking_start_tag(), false, true);
            for (const auto & end : chat.thinking_end_tags()) {
                sampling.reasoning_budget_end.push_back(common_tokenize(vocab, end, false, true));
            }
            sampling.reasoning_budget_forced = sampling.reasoning_budget_end.front();
        }
        return sampling;
    }

    ToolReply generate_tool_reply(const std::vector<Message> & messages, const std::vector<common_chat_msg> & history,
                                  const std::vector<common_chat_tool> & definitions, const TokenCallback & callback,
                                  Cancellation & cancellation, std::string_view recovery, int & remaining_visible) {
        const auto * templates = tool_templates_ ? tool_templates_.get() : templates_.get();
        const auto tool_budget = definitions.empty() ? 0 : std::min<int>(config_.tool_max_tokens, llama_n_ctx(context_.get()) / 4);
        const int private_tokens = config_.reasoning ? config_.reasoning_tokens : 0;
        return run_chat(templates, messages, history, definitions, callback, cancellation, recovery, {},
                        remaining_visible, {remaining_visible, private_tokens}, tool_budget);
    }

    void generate_chat(const std::vector<Message> & messages, const TokenCallback & callback,
                       Cancellation & cancellation, detail::GenerationBudget budget, const std::string & assistant_prefix = {}) {
        const auto reply = run_chat(templates_.get(), messages, {}, {}, callback, cancellation, {}, assistant_prefix,
                                    budget.answer_tokens, budget, 0);
        if (reply.status == ToolReplyStatus::context_limit) {
            throw std::invalid_argument("System prompt and current user turn exceed the LLM context budget");
        }
    }

    ToolReply run_chat(const common_chat_templates * templates, const std::vector<Message> & messages,
                       const std::vector<common_chat_msg> & history, const std::vector<common_chat_tool> & definitions,
                       const TokenCallback & callback, Cancellation & cancellation, std::string_view recovery,
                       const std::string & assistant_prefix, int & remaining_visible, detail::GenerationBudget budget, int tool_budget) {
        if (remaining_visible <= 0 || cancellation.cancelled()) return {{}, ToolReplyStatus::stopped, {}};
        const auto * vocab = llama_model_get_vocab(model_.get());
        const auto context_tokens = llama_n_ctx(context_.get());
        const auto reserve = reply_token_reserve(budget) + tool_budget;
        ChatPrompt prompt;
        if (reserve < context_tokens) {
            prompt = fit_chat_prompt(vocab, templates, messages, history, definitions, recovery,
                context_tokens - reserve, cancellation, budget.private_tokens > 0, assistant_prefix);
        }
        if (cancellation.cancelled()) return {{}, ToolReplyStatus::stopped, {}};
        if (prompt.tokens.empty()) return {{}, ToolReplyStatus::context_limit, "The chat prompt exceeded the model context."};

        llama_memory_clear(llama_get_memory(context_.get()), true);
        AbortScope abort(context_.get(), cancellation);
        if (!prefill(prompt.tokens, cancellation)) return {{}, ToolReplyStatus::stopped, {}};
        auto sampling = chat_sampling(vocab, prompt.chat, budget.private_tokens);
        common_sampler_ptr sampler(common_sampler_init(model_.get(), sampling));
        for (const auto token : prompt.tokens) common_sampler_accept(sampler.get(), token, false);
        detail::ChatOutput output(prompt.chat, callback, !definitions.empty(), remaining_visible, !recovery.empty());
        const auto completed = sample_chat(vocab, static_cast<llama_pos>(prompt.tokens.size()), sampler.get(),
            sampling.preserved_tokens, output, cancellation,
            budget.shared_total ? budget.reserved_tokens() : reserve, remaining_visible);
        if (cancellation.cancelled()) return {{}, ToolReplyStatus::stopped, {}};
        auto reply = output.finish(completed);
        remaining_visible = std::max(0, remaining_visible - output.visible_tokens());
        return reply;
    }

    bool sample_chat(const llama_vocab * vocab, llama_pos position, common_sampler * sampler,
                     const std::set<llama_token> & preserved_tokens, detail::ChatOutput & output,
                     Cancellation & cancellation, std::size_t reserve, int visible_limit) {
        for (std::size_t n = 0; n < reserve && output.visible_tokens() < visible_limit && !cancellation.cancelled(); ++n) {
            const auto token = common_sampler_sample(sampler, context_.get(), -1);
            if (llama_vocab_is_eog(vocab, token)) return true;
            common_sampler_accept(sampler, token, true);
            const bool preserve = preserved_tokens.count(token) != 0;
            if (!output.consume(common_token_to_piece(vocab, token, preserve), token)) return output.accepting() && !output.full();
            fill_batch(batch_.get(), &token, 1, position++);
            if (!decode(cancellation)) return false;
        }
        return false;
    }

    static std::size_t reply_token_reserve(detail::GenerationBudget budget) {
        return static_cast<std::size_t>(budget.reserved_tokens()) +
            (budget.private_tokens > 0 ? reasoning_context_reserve : 0);
    }

    std::vector<llama_token> prepare_prompt(const llama_vocab * vocab, const std::vector<Message> & messages,
                                          const std::string & assistant_prefill, std::size_t reserved_tokens) {
        if (reserved_tokens >= llama_n_ctx(context_.get())) {
            throw std::invalid_argument("The model context cannot fit the reserved reply tokens");
        }
        auto prompt = fit_prompt(vocab, messages, chat_template_.c_str(), qwen4_history_, assistant_prefill,
            llama_n_ctx(context_.get()) - reserved_tokens);
        llama_memory_clear(llama_get_memory(context_.get()), true);
        return prompt;
    }

    void generate_with_budget(const std::vector<Message> & messages, const TokenCallback & callback,
                               Cancellation & cancellation, const std::string & assistant_prefill,
                               detail::GenerationBudget budget) {
        if (cancellation.cancelled()) return;
        const auto * vocab = llama_model_get_vocab(model_.get());
        const auto prompt = prepare_prompt(vocab, messages, assistant_prefill, reply_token_reserve(budget));
        AbortScope abort(context_.get(), cancellation);
        auto sampler = create_sampler(config_, vocab);
        if (!prefill(prompt, cancellation)) return;
        // Prefill updates model memory, but not the sampler's repetition history.
        for (const auto token : prompt) llama_sampler_accept(sampler.get(), token);
        sample_reply(vocab, static_cast<llama_pos>(prompt.size()), sampler.get(), callback, cancellation, budget);
    }

    void sample_reply(const llama_vocab * vocab, llama_pos position, llama_sampler * sampler,
                      const TokenCallback & callback, Cancellation & cancellation, detail::GenerationBudget budget) {
        detail::ResponseFilter response(callback);
        int used_private = 0;
        if (!sample_private_reasoning(vocab, position, sampler, response, cancellation, budget.private_tokens, used_private)) return;
        int used_answer = 0;
        sample_output(vocab, position, sampler, response, cancellation,
            budget.remaining_answer_tokens(used_private), false, used_answer);
        response.finish();
    }

    bool sample_private_reasoning(const llama_vocab * vocab, llama_pos & position, llama_sampler * sampler,
                                  detail::ResponseFilter & response, Cancellation & cancellation,
                                  int token_limit, int & used_tokens) {
        if (token_limit == 0) return true;
        if (!response.consume("<think>") ||
            !sample_output(vocab, position, sampler, response, cancellation, token_limit, true, used_tokens)) return false;
        return !response.reasoning_pending() || close_reasoning(vocab, position, sampler, response, cancellation);
    }

    bool sample_output(const llama_vocab * vocab, llama_pos & position, llama_sampler * sampler,
                       detail::ResponseFilter & response, Cancellation & cancellation,
                       int token_limit, bool private_phase, int & used_tokens) {
        for (; used_tokens < token_limit && !cancellation.cancelled(); ++used_tokens) {
            if (private_phase && !response.reasoning_pending()) break;
            const auto token = llama_sampler_sample(sampler, context_.get(), -1);
            if (llama_vocab_is_eog(vocab, token)) {
                break;
            }
            const auto piece = token_piece(vocab, token);
            if (!response.consume(piece)) return false;
            if (cancellation.cancelled()) return false;
            fill_batch(batch_.get(), &token, 1, position++);
            if (!decode(cancellation)) return false;
        }
        return !cancellation.cancelled();
    }

    bool close_reasoning(const llama_vocab * vocab, llama_pos & position, llama_sampler * sampler,
                          detail::ResponseFilter & response, Cancellation & cancellation) {
        // Reserve a bounded private phase, then explicitly request the final answer
        // in the same context. The injected delimiter is never sent to the caller.
        const auto closing = tokenize_prompt(vocab, detail::close_reasoning_prefill(qwen4_reasoning_), false);
        for (const auto token : closing) {
            fill_batch(batch_.get(), &token, 1, position++);
            if (!decode(cancellation)) return false;
            llama_sampler_accept(sampler, token);
        }
        return response.consume("</think>");
    }

    bool decode(Cancellation & cancellation) {
        const int status = llama_process(context_.get(), LLAMA_PROCESS_TYPE_DECODE, batch_.get());
        if (cancellation.cancelled()) return false;
        if (status != 0) throw std::runtime_error("Language model decoding failed with status " + std::to_string(status));
        return true;
    }

    bool prefill(const std::vector<llama_token> & prompt, Cancellation & cancellation, llama_pos start = 0) {
        const auto batch_size = static_cast<std::size_t>(llama_n_batch(context_.get()));
        for (std::size_t offset = 0; offset < prompt.size(); offset += batch_size) {
            if (cancellation.cancelled()) return false;
            const int count = static_cast<int>(std::min(batch_size, prompt.size() - offset));
            fill_batch(batch_.get(), prompt.data() + offset, count, start + static_cast<llama_pos>(offset));
            if (!decode(cancellation)) return false;
        }
        return true;
    }

    LanguageModelConfig config_;
    ToolRegistry tools_;
    llama_model_ptr model_;
    common_chat_templates_ptr templates_;
    common_chat_templates_ptr tool_templates_;
    llama_context_ptr context_;
    llama_batch_ext_ptr batch_;
    std::string chat_template_;
    std::string assistant_prefill_;
    bool qwen4_reasoning_ = false;
    bool qwen4_history_ = false;
};
} // namespace

std::unique_ptr<LanguageModel> make_language_model(const LanguageModelConfig & config) {
    validate_language_model_config(config);
    return std::make_unique<LlamaLanguageModel>(config);
}
} // namespace qvac::conversation
