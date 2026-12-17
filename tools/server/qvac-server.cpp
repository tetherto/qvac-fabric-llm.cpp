#include "qvac-server.h"

#include "arg.h"
#include "common.h"
#include "fit.h"
#include "gguf.h"
#include "qvac-cache-files.h"
#include "qvac-compat/handlers/LlmParsers.hpp"
#include "qvac-compat/model-interface/LlamaFinetuner.hpp"
#include "qvac-compat/model-interface/LoadFitNormalization.hpp"
#include "qvac-compat/model-interface/qvac-training-host.h"
#include "qvac-compat/model-interface/SpeculativeConfig.hpp"
#include "qvac-compat/utils/ParseUnsigned.hpp"
#include "server-context.h"
#include "server-slot-sched.h"
#include "speculative.h"

#include <sys/stat.h>

#include <charconv>
#include <condition_variable>
#include <filesystem>
#include <fstream>
#include <limits>
#include <list>
#include <shared_mutex>
#ifdef _WIN32
#    ifndef NOMINMAX
#        define NOMINMAX
#    endif
#    include <io.h>
#    include <windows.h>
#else
#    include <fcntl.h>
#    include <unistd.h>
#endif
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <stdexcept>
#include <thread>
#include <type_traits>

struct qvac_service_slot {
    uint64_t    last_used = 0;
    bool        busy      = false;
    bool        dirty     = false;
    bool        ephemeral = false;
    std::string key;
};

struct qvac_ram_entry {
    qvac_service_slot                                slot;
    std::shared_ptr<const server_prompt_cache_state> state;
};

namespace {
struct cooperative_cache_request;
}

struct qvac_fabric_server {
    struct cooperative_request {
        std::unique_ptr<server_response_reader> reader;
        std::shared_ptr<bool> slot_admitted;
        std::string reasoning_prefix;
        std::string id;
        std::string output;
        int64_t enqueued_at_us = 0;
        qvac_fabric_server_stats stats{};
        std::shared_ptr<cooperative_cache_request> cache;
    };
    struct cooperative_job {
        std::vector<cooperative_request> requests;
        std::string error;
        bool batch = false;
        bool cancel_requested = false;
    };
    common_params                                          params;
    std::unique_ptr<server_context>                        context = std::make_unique<server_context>();
    std::shared_mutex                                      engine_mutex;
    json                                                   configuration;
    LlamaFinetuner *                                       active_training = nullptr;
    uint64_t                                               training_id     = 0;
    std::unique_ptr<server_routes>                         routes;
    std::thread                                            worker;
    std::mutex                                             mutex;
    std::map<uint64_t, std::shared_ptr<std::atomic<bool>>> jobs;
    std::map<uint64_t, bool>                               pause_options;
    std::map<uint64_t, std::shared_ptr<server_task_admission>> admissions;
    int                                                    backend_device   = 0;
    uint64_t                                               max_image_pixels = 50000000;
    std::mutex                                             cache_mutex;
    std::condition_variable                                cache_ready;
    std::vector<qvac_service_slot>                         slots;
    std::set<std::string>                                  saved_keys;
    qvac_cache::file_index                               donor_files;
    bool                                                   share_cache = true;
    uint64_t                                                   ram_limit   = 0;
    uint64_t                                                   cooperative_ram_reserved = 0;
    uint64_t                                                   cache_clock = 0;
    std::list<qvac_ram_entry>                                  ram;
    uint64_t                                                   checkpoint_bytes = 0;
    std::string                                                checkpoint_directory;
    bool cooperative = false;
    std::map<uint64_t, cooperative_job> cooperative_jobs;
    struct cooperative_cache_operation {
        std::string key;
        std::string error;
        bool discard = false;
        bool done = false;
        int status = 0;
    };
    std::map<uint64_t, cooperative_cache_operation> cooperative_cache_operations;

    ~qvac_fabric_server();
};

namespace {
bool diagnostics_enabled() {
    const char * value = std::getenv("QVAC_SERVER_DIAGNOSTICS");
    return value && std::strcmp(value, "1") == 0;
}

void diagnostic(const char * event, json fields) noexcept {
    if (!diagnostics_enabled()) {
        return;
    }
    try {
        fields["event"] = event;
        common_log_add(common_log_main(), GGML_LOG_LEVEL_WARN, "QVAC_SERVER_DIAG %s\n", fields.dump().c_str());
    } catch (...) {
    }
}

std::filesystem::path utf8_path(const std::string & path) {
    return std::filesystem::path(std::u8string(path.begin(), path.end()));
}

void set_error(char * error, size_t size, const char * message) {
    if (error && size) {
        const size_t n = std::min(size - 1, std::strlen(message));
        std::memcpy(error, message, n);
        error[n] = '\0';
    }
}

struct cooperative_model_load_error : std::runtime_error {
    using std::runtime_error::runtime_error;
};

struct generation_parameter_error : std::invalid_argument {
    using std::invalid_argument::invalid_argument;
};

struct context_overflow_error : std::runtime_error {
    using std::runtime_error::runtime_error;
};

constexpr int max_top_logprobs = 50;

std::string expected_property_type(const std::string & key, const char * type) {
    return "Expected property " + key + " to be of type " + type;
}

template <typename F> int guarded(char * error, size_t size, F && fn) noexcept {
    set_error(error, size, "");
    try {
        fn();
        return 0;
    } catch (const cooperative_model_load_error & e) {
        set_error(error, size, e.what());
        return QVAC_FABRIC_SERVER_MODEL_LOAD_FAILED;
    } catch (const generation_parameter_error & e) {
        set_error(error, size, e.what());
        return QVAC_FABRIC_SERVER_GENERATION_PARAMS_INVALID;
    } catch (const context_overflow_error & e) {
        set_error(error, size, e.what());
        return QVAC_FABRIC_SERVER_CONTEXT_OVERFLOW;
    } catch (const std::invalid_argument & e) {
        diagnostic("invalid_argument", {
                                           { "message", e.what() }
        });
        set_error(error, size, e.what());
        return -2;
    } catch (const common_json_error & e) {
        diagnostic("json_error", {
                                     { "message", e.what() }
        });
        set_error(error, size, e.what());
        return -2;
    } catch (const std::exception & e) {
        set_error(error, size, e.what());
    } catch (...) {
        set_error(error, size, "unknown Fabric server error");
    }
    return -1;
}

json parse(const char * input, size_t size) {
    if (!input) {
        throw std::invalid_argument("null JSON input");
    }
    return json::parse(std::string(input, size));
}

std::string scalar(const json & value) {
    return value.is_string() ? value.get<std::string>() : value.dump();
}

int integer(const std::string & value, int low, int high) {
    size_t    end = 0;
    const int n   = std::stoi(value, &end);
    if (end != value.size() || n < low || n > high) {
        throw std::invalid_argument("integer out of range: " + value);
    }
    return n;
}

uint64_t parse_image_max_pixels(const std::string & value) {
    constexpr uint64_t pixels_per_megapixel = 1000000;
    uint64_t megapixels = 0;
    const auto parsed = std::from_chars(value.data(), value.data() + value.size(), megapixels);
    if (parsed.ec != std::errc() || parsed.ptr != value.data() + value.size() || !megapixels ||
        megapixels > UINT64_MAX / pixels_per_megapixel) {
        throw std::invalid_argument("image-max-megapixels must be a positive integer, got: " + value);
    }
    return megapixels * pixels_per_megapixel;
}

load_fit_normalization::NormalizedLoad normalize_load(const std::string & path, load_fit_normalization::ConfigMap config,
                                                      llama_example example = LLAMA_EXAMPLE_SERVER) {
    ModelMetaData metadata;
    metadata.parse(path, "llm-llamacpp");
    return load_fit_normalization::normalizeLoadForFit(
        path, std::move(config), metadata, {},
        load_fit_normalization::productionDependencies([](ggml_log_level level, const char * text, void *) {
            common_log_add(common_log_main(), level, "%s", text);
        }), example);
}

void configure(qvac_fabric_server & server, const json & config, bool assess_fit = false) {
    const auto path = config.at("path").get<std::string>();
    if (path.empty() || !std::filesystem::is_regular_file(utf8_path(path))) {
        throw std::invalid_argument("Failed to read GGUF metadata from disk: " + path);
    }
    const auto options = config.at("config");
    if (!options.is_object()) {
        throw std::invalid_argument("config must be an object");
    }
    load_fit_normalization::ConfigMap  policy;
    std::map<std::string, std::string> special;
    for (const auto & item : options.items()) {
        auto key = item.key();
        std::replace(key.begin(), key.end(), '_', '-');
        if (key == "kv-unified") {
            throw std::invalid_argument("invalid argument: --kv-unified");
        }
        const auto value = scalar(item.value());
        if (key == "backendsDir") {
            // Legacy model option. Fabric owns backend discovery.
            continue;
        }
        if (key == "openclCacheDir") {
#ifdef __ANDROID__
            static std::mutex           backend_options;
            std::lock_guard<std::mutex> lock(backend_options);
            if (!value.empty()) {
                const auto cache = (utf8_path(value) / "opencl-cache").string();
                setenv("GGML_OPENCL_CACHE_DIR", cache.c_str(), 1);
            }
#endif
            continue;
        }
        if (key == "image-max-megapixels" || key == "cache-share-across-keys" || key == "verbosity" ||
            key.rfind("spec-", 0) == 0 || key == "cache-ram-mib" || key == "cache-checkpoints" ||
            key == "cache-checkpoints-max-bytes" || key == "cache-checkpoint-storage" ||
            key == "cache-checkpoint-dir") {
            if (!special.emplace(key, value).second) {
                throw std::invalid_argument("duplicate option aliases: " + key);
            }
        } else {
            policy.emplace(item.key(), value);
        }
    }
    if (special.count("image-max-megapixels")) {
        server.max_image_pixels = parse_image_max_pixels(special.at("image-max-megapixels"));
    }
    if (special.count("cache-share-across-keys")) {
        const auto & value = special.at("cache-share-across-keys");
        if (!common_arg_utils::is_truthy(value) && !common_arg_utils::is_falsey(value)) {
            throw std::invalid_argument("invalid cache-share-across-keys");
        }
        server.share_cache = common_arg_utils::is_truthy(value);
    }
    const auto unsigned_option = [&](const char * key, uint64_t fallback, uint64_t high) {
        const auto it = special.find(key);
        return it == special.end() ? fallback : qvac_service_compat::parseUnsigned64InRange(it->second, 0, high, key);
    };
    const auto checkpoint_count = unsigned_option("cache-checkpoints", 1, 1024);
    server.checkpoint_bytes     = unsigned_option("cache-checkpoints-max-bytes", 0, UINT64_MAX);
    server.ram_limit            = unsigned_option("cache-ram-mib", 0, 1ULL << 20) * 1024ULL * 1024ULL;
    const auto storage = special.count("cache-checkpoint-storage") ? special.at("cache-checkpoint-storage") : "memory";
    if (storage != "memory" && storage != "disk") {
        throw std::invalid_argument("cache_checkpoint_storage must be \"disk\" or \"memory\"");
    }
    if (special.count("cache-checkpoint-dir")) {
        server.checkpoint_directory = special.at("cache-checkpoint-dir");
        if (storage != "disk" || server.checkpoint_directory.empty()) {
            throw std::invalid_argument("cache_checkpoint_dir needs cache_checkpoint_storage \"disk\"");
        }
    }
    if (storage == "disk" && server.checkpoint_directory.empty()) {
        throw std::invalid_argument("cache_checkpoint_storage \"disk\" needs cache_checkpoint_dir");
    }
    policy.try_emplace("device", "gpu");
    policy.try_emplace("parallel", "1");
    auto normalized = normalize_load(path, std::move(policy));
    server.params         = std::move(normalized.params);
    server.backend_device = int(normalized.runtimeBackendDevice);
    auto & p              = server.params;
    p.reasoning_format    = COMMON_REASONING_FORMAT_NONE;
    // The addon option sets reasoning_budget; server chat reads the sampling cap.
    if (options.contains("reasoning-budget") || options.contains("reasoning_budget")) {
        p.sampling.reasoning_budget_tokens = p.reasoning_budget > 0 ? p.reasoning_budget : -1;
    }
    if (p.reasoning_budget == 0) {
        p.enable_reasoning = 0;
    }
    p.sleep_idle_seconds  = -1;
    p.ctx_shift           = false;
    // A trailing assistant message stays closed unless the request sets
    // generationParams.continue_final_message, as in the legacy engine.
    p.prefill_assistant   = false;
    p.n_ctx_checkpoints   = int32_t(checkpoint_count);
    p.checkpoint_min_step = 8192;
    // Conversation identity and eviction are owned by the embedded service.
    p.cache_ram_mib       = 0;
    if (p.n_parallel < 2) {
        server.ram_limit = 0;
    }
    if (p.kv_unified && p.n_ctx > 0) {
        p.kv_unified_per_slot = p.n_ctx / p.n_parallel;
    }
    p.mmproj.path = config.value("projectionPath", p.mmproj.path);
    if (special.count("verbosity")) {
        p.verbosity = integer(special.at("verbosity"), 0, 5);
    }
    load_fit_normalization::ConfigMap speculative_options;
    for (const auto & [key, value] : special) {
        if (key.rfind("spec-", 0) == 0) {
            speculative_options.emplace(key, value);
        }
    }
    const auto speculative = qvac_service_compat::speculative::parseSpeculativeConfig(speculative_options);
    if (!speculative_options.empty()) {
        throw std::invalid_argument("unknown speculative option: " + speculative_options.begin()->first);
    }
    qvac_service_compat::speculative::requireDraftModelFile(speculative);
    qvac_service_compat::speculative::applySpeculativeConfig(speculative, p);
    if (const auto mismatch = assess_fit ? std::string{} : common_speculative_draft_mismatch(p, path);
        !mismatch.empty()) {
        const auto detail = "[Speculative] the draft model '" + p.speculative.draft.mparams.path +
                            "' does not match the model: " + mismatch;
        if (server.cooperative) {
            throw cooperative_model_load_error(detail);
        }
        throw std::invalid_argument(detail);
    }
    if (!p.mmproj.path.empty() && p.image_max_tokens <= 0) {
        gguf_init_params init{};
        init.no_alloc = true;
        std::unique_ptr<gguf_context, decltype(&gguf_free)> projector(gguf_init_from_file(p.mmproj.path.c_str(), init),
                                                                      gguf_free);
        if (projector) {
            std::string type;
            for (const auto key : { "clip.projector_type", "clip.vision.projector_type" }) {
                const auto id = gguf_find_key(projector.get(), key);
                if (id >= 0 && gguf_get_kv_type(projector.get(), id) == GGUF_TYPE_STRING) {
                    type = gguf_get_val_str(projector.get(), id);
                }
                if (!type.empty()) {
                    break;
                }
            }
            const bool qwen = type.rfind("qwen", 0) == 0 && type.find("vl") != std::string::npos;
            const int  cap  = qwen || type == "qwen2.5o" ? 2048 : type == "gemma4v" || type == "gemma4uv" ? 280 : 0;
            if (cap > 0 && p.image_min_tokens < cap) {
                p.image_max_tokens = cap;
            }
        }
    }
    if (p.n_parallel < 1 || p.n_parallel > 256 || (p.n_ctx && p.n_ctx < p.n_parallel)) {
        throw std::invalid_argument("invalid context or parallel capacity");
    }
    postprocess_cpu_params(p.cpuparams, nullptr);
    postprocess_cpu_params(p.cpuparams_batch, &p.cpuparams);
}

raw_buffer read_media(const std::string & name) {
    const auto path = utf8_path(name);
#ifdef _WIN32
    std::unique_ptr<FILE, decltype(&std::fclose)> file(_wfopen(path.c_str(), L"rb"), std::fclose);
    if (!file) {
        throw std::invalid_argument("cannot open media: " + name);
    }
    struct _stat64 info{};
    const bool     regular = _fstat64(_fileno(file.get()), &info) == 0 && (info.st_mode & _S_IFMT) == _S_IFREG;
#else
    const int fd = open(path.c_str(), O_RDONLY | O_NONBLOCK | O_CLOEXEC);
    if (fd < 0) {
        throw std::invalid_argument("cannot open media: " + name);
    }
    std::unique_ptr<FILE, decltype(&std::fclose)> file(fdopen(fd, "rb"), std::fclose);
    if (!file) {
        close(fd);
        throw std::invalid_argument("cannot open media: " + name);
    }
    struct stat info{};
    const bool  regular = fstat(fd, &info) == 0 && S_ISREG(info.st_mode);
#endif
    if (!regular || info.st_size <= 0 || uintmax_t(info.st_size) > std::numeric_limits<size_t>::max()) {
        throw std::invalid_argument("media must be a nonempty regular file: " + name);
    }
    raw_buffer bytes(static_cast<size_t>(info.st_size));
    if (fread(bytes.data(), 1, bytes.size(), file.get()) != bytes.size()) {
        throw std::runtime_error("cannot read media: " + name);
    }
    return bytes;
}

struct prepared_request {
    json                    body;
    std::vector<raw_buffer> files;
};

prepared_request chat_body(const json &                     input,
                           const qvac_fabric_server_media * media       = nullptr,
                           size_t                           media_count = 0,
                           bool                             staged_media = false) {
    if (!input.is_array()) {
        throw std::invalid_argument("expected an array of input envelopes");
    }
    const json * text    = nullptr;
    size_t       buffers = 0;
    for (const auto & part : input) {
        const auto type = part.at("type").get<std::string>();
        if (type == "text" && !text) {
            text = &part;
        } else if (type == "media") {
            ++buffers;
        } else {
            throw std::invalid_argument("expected one text envelope and media buffers");
        }
    }
    if (!text || buffers != (staged_media ? 0 : media_count) || (media_count && !media)) {
        throw std::invalid_argument("missing text or mismatched media buffers");
    }
    json history = json::parse(text->at("input").get<std::string>());
    if (!history.is_array() || history.empty()) {
        throw std::invalid_argument("history must be a nonempty array");
    }
    prepared_request      prepared;
    json                  messages = json::array();
    json                  tools    = json::array();
    std::set<std::string> tool_names;
    size_t                next_media    = 0;
    json                  pending_media = json::array();
    auto                  media_part    = [&](const json & part) {
        raw_buffer file;
        const auto path = json_value(part, "content", std::string());
        if (path.empty()) {
            if (next_media >= media_count) {
                throw std::invalid_argument("media marker has no buffer");
            }
            const auto & buffer = media[next_media++];
            if (!buffer.data || !buffer.size) {
                throw std::invalid_argument("empty media buffer");
            }
            file.assign(buffer.data, buffer.data + buffer.size);
        } else {
            file = read_media(path);
        }
        prepared.files.push_back(std::move(file));
        return json{
            { "type", "media_marker"     },
            { "text", get_media_marker() }
        };
    };
    for (auto message : history) {
        if (json_value(message, "type", std::string()) == "function") {
            const auto name = message.at("name").get<std::string>();
            if (!tool_names.insert(name).second) {
                throw std::invalid_argument("duplicate tool: " + name);
            }
            message.erase("type");
            tools.push_back({
                { "type",     "function" },
                { "function", message    }
            });
            continue;
        }
        const auto role = message.at("role").get<std::string>();
        if (role.empty()) {
            throw std::invalid_argument("missing message role");
        }
        if (json_value(message, "type", std::string()) == "media") {
            if (role != "user") {
                throw std::invalid_argument("media requires a user role");
            }
            pending_media.push_back(media_part(message));
            continue;
        }
        if (message.contains("content") && message.at("content").is_array()) {
            if (role != "user") {
                throw std::invalid_argument("ordered media parts require a user role");
            }
            for (auto & part : message["content"]) {
                const auto type = part.at("type").get<std::string>();
                if (type == "media") {
                    part = media_part(part);
                } else if (type == "text") {
                    part = {
                        { "type", "text"          },
                        { "text", part.at("text") }
                    };
                } else {
                    throw std::invalid_argument("invalid content part");
                }
            }
        }
        if (message.contains("tool_calls")) {
            for (auto & call : message["tool_calls"]) {
                json arguments = call.value("arguments", json::object());
                call           = {
                    { "type", "function" },
                    { "id", json_value(call, "id", std::string()) },
                    { "function",
                     { { "name", call.at("name") },
                        { "arguments", arguments.is_string() ? arguments.get<std::string>() : arguments.dump() } } }
                };
            }
        }
        message.erase("type");
        if (!pending_media.empty()) {
            if (role != "user") {
                throw std::invalid_argument("must append a user question after loading media");
            }
            auto content  = std::move(pending_media);
            pending_media = json::array();
            if (message.at("content").is_string()) {
                content.push_back({
                    { "type", "text"                },
                    { "text", message.at("content") }
                });
            } else {
                for (auto & part : message["content"]) {
                    content.push_back(std::move(part));
                }
            }
            message["content"] = std::move(content);
        }
        messages.push_back(std::move(message));
    }
    if (!pending_media.empty()) {
        throw std::invalid_argument("must append a user question after loading media");
    }
    if (messages.empty()) {
        throw std::invalid_argument("history must contain a message, not only tools");
    }
    if (next_media != media_count) {
        throw std::invalid_argument("unused media buffers");
    }
    const auto last_role = messages.back().at("role").get<std::string>();
    prepared.body        = {
        { "messages",              messages                                   },
        { "tools",                 tools                                      },
        { "stream",                true                                       },
        { "reasoning_format",      "none"                                     },
        { "add_generation_prompt", last_role == "user" || last_role == "tool" }
    };
    for (const auto key : { "cacheKey", "baseCacheKey", "ephemeral", "prefill" }) {
        if (text->contains(key)) {
            prepared.body[std::string("qvac_") + key] = text->at(key);
        }
    }
    auto & body = prepared.body;
    if (text->contains("generationParams") && !text->at("generationParams").is_null()) {
        const auto & generation = text->at("generationParams");
        if (!generation.is_object()) {
            throw generation_parameter_error(expected_property_type("generationParams", "object"));
        }
        for (const auto & item : generation.items()) {
            const std::string key = item.key();
            const auto & value = item.value();
            if (value.is_null()) {
                continue;
            }
            if (key == "grammar" || key == "json_schema" || key == "tool_choice" || key == "reasoning_effort") {
                if (key == "json_schema" && !staged_media && value.is_object()) {
                    body[key] = value;
                    continue;
                }
                if (!value.is_string()) {
                    throw generation_parameter_error(expected_property_type(key, "string"));
                }
                if (value.get<std::string>().empty()) {
                    continue;
                }
            }
            if ((key == "predict" || key == "temp" || key == "top_k" || key == "top_p" || key == "seed" ||
                 key == "frequency_penalty" || key == "presence_penalty" || key == "repeat_penalty" ||
                 key == "reasoning_budget") && !value.is_number()) {
                throw generation_parameter_error(expected_property_type(key, "number"));
            }
            if ((key == "parallel_tool_calls" || key == "continue_final_message") && !value.is_boolean()) {
                throw generation_parameter_error(expected_property_type(key, "boolean"));
            }
            if (key == "top_logprobs") {
                if (!value.is_number() || value.get<double>() != std::floor(value.get<double>()) ||
                    value.get<double>() < 1 || value.get<double>() > max_top_logprobs) {
                    throw generation_parameter_error("generationParams.top_logprobs must be an integer from 1 to " +
                                                     std::to_string(max_top_logprobs));
                }
                // n_probs rather than OpenAI logprobs, which llama-server refuses with streamed tools.
                body["n_probs"]       = int(value.get<double>());
                body["qvac_logprobs"] = true;
                continue;
            }
            if (key == "continue_final_message") {
                if (value.get<bool>()) {
                    // Only the content is continued, as by the legacy engine.
                    body["continue_final_message"] = "content";
                    body["qvac_continue"]          = true;
                }
                continue;
            }
            if (key == "predict") {
                body["max_tokens"] = value;
            } else if (key == "temp") {
                body["temperature"] = value;
            } else if (key == "reasoning_budget") {
                try {
                    const auto budget = qvac_service_compat::parsers::validateReasoningBudgetOverride(value.get<double>());
                    body["reasoning_budget_tokens"]                 = budget;
                    body["chat_template_kwargs"]["enable_thinking"] = budget != 0;
                } catch (const std::invalid_argument & e) {
                    throw generation_parameter_error(e.what());
                }
            } else {
                body[key] = value;
            }
        }
        if (body.contains("grammar") && body.contains("json_schema")) {
            throw generation_parameter_error(
                "generationParams.grammar and generationParams.json_schema are mutually exclusive");
        }
        const auto choice = json_value(body, "tool_choice", std::string());
        if (!choice.empty() && choice != "auto" && choice != "none" && choice != "required") {
            json selected = json::array();
            for (const auto & tool : tools) {
                if (tool.at("function").at("name") == choice) {
                    selected.push_back(tool);
                }
            }
            if (selected.empty()) {
                throw server_generation_constraint_error("generationParams.tool_choice names an undeclared function: " +
                                                         choice);
            }
            body["tools"] = std::move(selected);
            body["tool_choice"] = "required";
        }
        if (body.contains("json_schema") && body.at("json_schema").is_string()) {
            try {
                body["json_schema"] = json::parse(body.at("json_schema").get<std::string>());
            } catch (const common_json_error & e) {
                throw server_generation_constraint_error(std::string("invalid generationParams.json_schema: ") + e.what());
            }
        }
    }
    if (json_value(*text, "prefill", false)) {
        body["max_tokens"] = 0;
    }
    return prepared;
}

bool speculative_enabled(const qvac_fabric_server & server) {
    return !server.params.speculative.types.empty() &&
           server.params.speculative.types.front() != COMMON_SPECULATIVE_TYPE_NONE;
}

// Refusals the legacy engine makes before it touches the cache or KV state.
void reject_unsupported_generation(const qvac_fabric_server & server, const json & body, bool streams_logprobs) {
    if (!json_value(body, "qvac_logprobs", false)) {
        return;
    }
    if (!streams_logprobs) {
        throw generation_parameter_error(
            "generationParams.top_logprobs is not supported in a batch run() or without a logprobs callback");
    }
    if (server.context && server.context->qvac_speculative_active()) {
        throw generation_parameter_error("generationParams.top_logprobs is not supported with speculative decoding");
    }
    // A backend sampler keeps only its own candidates, not the raw logits.
    if (server.params.sampling.backend_sampling) {
        throw generation_parameter_error("generationParams.top_logprobs is not supported with backend sampling");
    }
}

server_http_req request(const json & body, const std::function<bool()> & stop) {
    server_http_req req{ {}, {}, "", "", body.dump(), {}, stop };
    return req;
}

// A context overflow keeps only the engine's detail; the binding names it.
void throw_if_context_overflow(const json & error) {
    if (error.is_object() && json_value(error, "type", std::string()) == "exceed_context_size_error") {
        throw context_overflow_error(json_value(error, "message", std::string("context overflow")));
    }
}

void check_response(const server_http_res & response) {
    if (response.status == 400) {
        json body;
        try {
            body = json::parse(response.data);
        } catch (const std::exception &) {
            // Not a llama-server error body; reported as is below.
        }
        if (body.is_object() && body.contains("error")) {
            throw_if_context_overflow(body.at("error"));
        }
    }
    if (response.status == 400 || response.status == 422) {
        throw std::invalid_argument(response.data);
    }
    if (response.status != 200) {
        throw std::runtime_error(response.data);
    }
}

server_task_result_ptr cache_task(qvac_fabric_server & server, server_task task) {
    auto reader = server.context->get_response_reader();
    task.id     = reader.get_new_id();
    server_task_result_ptr result;
    if (server.cooperative) {
        reader.run_cooperative_task(std::move(task));
        result = reader.try_next();
    } else {
        reader.post_task(std::move(task));
        result = reader.next([] { return false; });
    }
    if (!result || result->is_error()) {
        throw std::runtime_error(result ? result->to_json().dump() : "cache operation terminated");
    }
    return result;
}

std::shared_ptr<const server_prompt_cache_state> snapshot(qvac_fabric_server & server,
                                                          int                  slot,
                                                          bool                 force_ram = false) {
    server_task task(SERVER_TASK_TYPE_QVAC_CACHE);
    task.id_slot = slot;
    task.qvac_disk_snapshot = !force_ram && !server.checkpoint_directory.empty();
    auto result  = cache_task(server, std::move(task));
    return dynamic_cast<server_task_result_qvac_cache &>(*result).state;
}

void restore(qvac_fabric_server & server, int slot, std::shared_ptr<const server_prompt_cache_state> state) {
    server_task task(SERVER_TASK_TYPE_QVAC_CACHE);
    task.id_slot      = slot;
    task.qvac_restore = true;
    task.qvac_state   = std::move(state);
    cache_task(server, std::move(task));
}

void cache_file(qvac_fabric_server &                 server,
                int                                  slot,
                server_task_type                     type,
                const std::string &                  path,
                std::shared_ptr<const server_tokens> reference = {},
                std::shared_ptr<const llama_tokens>  expected = {}) {
    if (type == SERVER_TASK_TYPE_SLOT_RESTORE && !std::filesystem::is_regular_file(utf8_path(path))) {
        throw std::invalid_argument("cache file is not a regular file: " + path);
    }
    server_task task(type);
    task.params.qvac_contract = true;
    task.qvac_reference       = std::move(reference);
    task.qvac_cache_words     = std::move(expected);
    task.slot_action          = { slot, path, path };
    cache_task(server, std::move(task));
}

template <typename Writer>
bool save_cache_file(qvac_fabric_server & server, qvac_service_slot & slot, int index, bool explicit_save,
                     const Writer & write) {
    if (slot.key.empty() || !slot.dirty || (!explicit_save && slot.ephemeral)) {
        return true;
    }
    if (!explicit_save && server.saved_keys.count(slot.key) && !std::filesystem::exists(utf8_path(slot.key))) {
        return true;
    }
    const auto temporary =
        slot.key + ".qvac-tmp-" + std::to_string(reinterpret_cast<uintptr_t>(&server)) + "-" + std::to_string(index);
    try {
        if (!write(temporary)) {
            return false;
        }
        const auto from = utf8_path(temporary);
        const auto to   = utf8_path(slot.key);
#ifdef _WIN32
        if (!MoveFileExW(from.c_str(), to.c_str(), MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH)) {
            throw std::runtime_error("failed to promote tmp file");
        }
#else
        std::filesystem::rename(from, to);
#endif
    } catch (const std::exception & e) {
        std::error_code ignored;
        std::filesystem::remove(utf8_path(temporary), ignored);
        throw std::runtime_error("failed to save session file: " + slot.key + ": " + e.what());
    }
    server.saved_keys.insert(slot.key);
    if (server.cooperative && server.share_cache) {
        server.donor_files.record_write(slot.key);
    }
    slot.dirty = false;
    return true;
}

void save_slot(qvac_fabric_server & server, int index, bool explicit_save = false) {
    save_cache_file(server, server.slots.at(index), index, explicit_save, [&](const auto & temporary) {
        cache_file(server, index, SERVER_TASK_TYPE_SLOT_SAVE, temporary);
        return true;
    });
}

bool save_ram(qvac_fabric_server & server, int index, qvac_ram_entry & entry, bool explicit_save = false) {
    if (server.cooperative) {
        const auto write_snapshot = [&](const std::string & temporary) {
            return server.context->qvac_save_cache_snapshot(*entry.state, temporary);
        };
        if (save_cache_file(server, entry.slot, -1, explicit_save, write_snapshot)) {
            return true;
        }
    }
    if (index < 0) {
        return false;
    }
    auto &     slot     = server.slots.at(index);
    const auto previous = slot;
    auto       before   = snapshot(server, index);
    try {
        restore(server, index, entry.state);
        slot = entry.slot;
        save_slot(server, index, explicit_save);
        entry.slot.dirty = slot.dirty;
        restore(server, index, before);
        slot = previous;
    } catch (...) {
        restore(server, index, std::move(before));
        slot = previous;
        throw;
    }
    return true;
}

void evict_slot(qvac_fabric_server & server, int index) {
    auto & slot = server.slots.at(index);
    if (!server.ram_limit || slot.key.empty()) {
        save_slot(server, index);
        return;
    }
    for (auto it = server.ram.begin(); it != server.ram.end();) {
        if (it->slot.key == slot.key) {
            it = server.ram.erase(it);
        } else {
            ++it;
        }
    }
    auto state = snapshot(server, index, true);
    if (!state || state->size() > server.ram_limit) {
        save_slot(server, index);
        return;
    }
    auto bytes = [&] {
        uint64_t n = state->size() + server.cooperative_ram_reserved;
        for (const auto & entry : server.ram) {
            n += entry.state->size();
        }
        return n;
    };
    while (!server.ram.empty() && bytes() > server.ram_limit) {
        save_ram(server, index, server.ram.front());
        server.ram.pop_front();
    }
    if (bytes() > server.ram_limit) {
        save_slot(server, index);
        return;
    }
    server.ram.push_back({ slot, std::move(state) });
}

void flush_caches(qvac_fabric_server & server) {
    for (size_t i = 0; i < server.slots.size(); ++i) {
        save_slot(server, int(i));
    }
    for (auto & entry : server.ram) {
        save_ram(server, 0, entry);
    }
    server.ram.clear();
}

int find_cache_slot(const qvac_fabric_server & server, const std::string & key) {
    for (size_t i = 0; i < server.slots.size(); ++i) {
        if (server.slots[i].key == key) {
            return int(i);
        }
    }
    return -1;
}

// Called with the cache mutex held. False means that the current owner must
// finish before the operation can run.
bool try_cache_operation(qvac_fabric_server & server, const std::string & key, bool discard) {
    if (!discard && server.cooperative && server.share_cache) {
        server.donor_files.note(key);
    }
    int index = find_cache_slot(server, key);
    if (index >= 0) {
        if (server.slots[index].busy) {
            return false;
        }
        if (discard) {
            restore(server, index, {});
            server.slots[index] = {};
            if (server.cooperative) {
                server.ram.remove_if([&](const auto & entry) { return entry.slot.key == key; });
            }
            server.saved_keys.erase(key);
        } else {
            save_slot(server, index, true);
        }
        return true;
    }
    auto ram = std::find_if(server.ram.begin(), server.ram.end(), [&](const auto & entry) { return entry.slot.key == key; });
    if (ram != server.ram.end()) {
        if (discard) {
            server.ram.erase(ram);
            server.saved_keys.erase(key);
            return true;
        }
        if (save_ram(server, -1, *ram, true)) {
            return true;
        }
        for (size_t i = 0; i < server.slots.size(); ++i) {
            if (!server.slots[i].busy && (!server.cooperative || server.context->cooperative_slot_idle(int(i)))) {
                save_ram(server, int(i), *ram, true);
                return true;
            }
        }
        return false;
    }
    const auto path = utf8_path(key);
    if (!discard && !(server.saved_keys.count(key) && std::filesystem::exists(path))) {
        // The web host may have hydrated a cache file before the first run on this model.
        std::error_code error;
        if (!server.cooperative || !std::filesystem::is_regular_file(path, error) || std::filesystem::file_size(path, error) == 0 || error) {
            throw std::invalid_argument("saveCache: no conversation is cached under '" + key + "'");
        }
    }
    return true;
}

struct batch_item {
    std::string id;
    const json * messages;
    size_t offset;
    size_t media_count;
};

std::vector<batch_item> parse_batch(const json & input, size_t media_count) {
    if (!input.is_array()) {
        throw std::invalid_argument("Batch input must be a non-empty array");
    }
    std::vector<batch_item> items;
    items.reserve(input.size());
    std::set<std::string> names;
    size_t                offset = 0;
    for (const auto & value : input) {
        const auto name = value.at("id").get<std::string>();
        if (name.empty() || !names.insert(name).second) {
            throw std::invalid_argument("duplicate or empty batch id");
        }
        const auto & media_count_json = value.at("mediaCount");
        if (!media_count_json.is_number_integer()) {
            throw std::invalid_argument("invalid batch media count");
        }
        const auto count = media_count_json.get<int64_t>();
        if (count < 0 || uint64_t(count) > media_count - offset) {
            throw std::invalid_argument("invalid batch media count");
        }
        items.push_back({ name, &value.at("messages"), offset, size_t(count) });
        offset += size_t(count);
    }
    if (items.empty() || offset != media_count) {
        throw std::invalid_argument("empty batch or unused media buffers");
    }
    return items;
}

void run_group(qvac_fabric_server &                       server,
               const json &                               input,
               const qvac_fabric_server_media *           media,
               size_t                                     media_count,
               const std::shared_ptr<std::atomic<bool>> & cancelled,
               qvac_fabric_server_token_cb                token,
               void *                                     user,
               qvac_fabric_server_stats &                 aggregate) {
    if (server.params.n_parallel < 2) {
        throw std::invalid_argument("Batch run() requires parallel >= 2");
    }
    const auto items       = parse_batch(input, media_count);
    const auto wave        = std::min(items.size(), size_t(server.params.n_parallel));
    bool       independent = true;
    for (size_t i = 0; i < wave; ++i) {
        for (const auto & envelope : *items[i].messages) {
            if (envelope.contains("cacheKey") || envelope.contains("baseCacheKey")) {
                independent = false;
            }
        }
    }
    auto admission = independent ? std::make_shared<server_task_admission>(wave) : nullptr;
    std::vector<std::string>              outputs(items.size());
    std::vector<qvac_fabric_server_stats> stats(items.size());
    std::atomic<size_t>                   next{ 0 };
    std::mutex                            output_mutex;
    std::exception_ptr                    failure;
    static std::atomic<uint64_t>          next_id{ uint64_t(1) << 63 };
    auto                                  work = [&] {
        try {
            for (;;) {
                const auto index = next.fetch_add(1);
                if (index >= items.size() || cancelled->load()) {
                    break;
                }
                const auto & item = items[index];
                const auto   id   = next_id.fetch_add(1);
                {
                    std::lock_guard<std::mutex> lock(server.mutex);
                    server.jobs.emplace(id, cancelled);
                    if (admission && index < wave) {
                        server.admissions.emplace(id, admission);
                    }
                }
                struct delivery {
                    const std::string &         id;
                    std::string &               output;
                    std::mutex &                mutex;
                    qvac_fabric_server_token_cb callback;
                    void *                      user;
                    std::exception_ptr          failure;
                } out{ item.id, outputs[index], output_mutex, token, user, {} };
                stats[index].struct_size = sizeof(qvac_fabric_server_stats);
                char       error[2048]{};
                const auto payload = item.messages->dump();
                const auto status = qvac_fabric_server_run(
                    &server, id, payload.data(), payload.size(),
                    item.media_count ? media + item.offset : nullptr, item.media_count,
                    [](const char * data, size_t size, void * ptr) noexcept {
                        auto & out = *static_cast<delivery *>(ptr);
                        try {
                            if (!size) {
                                return;
                            }
                            std::lock_guard<std::mutex> lock(out.mutex);
                            out.output.append(data, size);
                            const auto encoded = json({
                                                          { "type", "batch_output" },
                                                          { "id", out.id },
                                                          { "output", std::string(data, size) }
                            })
                                                     .dump();
                            out.callback(encoded.data(), encoded.size(), out.user);
                        } catch (...) {
                            out.failure = std::current_exception();
                        }
                    },
                    &out, &stats[index], error, sizeof(error));
                if (out.failure) {
                    std::rethrow_exception(out.failure);
                }
                if (status == QVAC_FABRIC_SERVER_GENERATION_PARAMS_INVALID) {
                    throw generation_parameter_error(error);
                }
                if (status == -2) {
                    throw std::invalid_argument(error);
                }
                if (status == QVAC_FABRIC_SERVER_CONTEXT_OVERFLOW) {
                    throw context_overflow_error(error);
                }
                if (status != 0) {
                    throw std::runtime_error(error);
                }
            }
        } catch (...) {
            std::lock_guard<std::mutex> lock(output_mutex);
            if (!failure) {
                failure = std::current_exception();
            }
            cancelled->store(true);
        }
    };
    std::vector<std::thread> workers;
    try {
        for (size_t i = 0; i < std::min(items.size(), size_t(server.params.n_parallel)); ++i) {
            workers.emplace_back(work);
        }
    } catch (...) {
        cancelled->store(true);
        for (auto & worker : workers) {
            worker.join();
        }
        throw;
    }
    for (auto & worker : workers) {
        worker.join();
    }
    if (failure) {
        std::rethrow_exception(failure);
    }
    double weight = 0;
    for (const auto & stat : stats) {
        aggregate.prompt_tokens += stat.prompt_tokens;
        aggregate.generated_tokens += stat.generated_tokens;
        aggregate.cached_tokens += stat.cached_tokens;
        aggregate.ttft_ms += stat.ttft_ms / items.size();
        aggregate.tokens_per_second += stat.tokens_per_second / items.size();
        aggregate.prompt_tokens_per_second += stat.prompt_tokens_per_second / items.size();
        aggregate.prompt_work_ms += stat.prompt_work_ms;
        aggregate.decode_work_ms += stat.decode_work_ms;
        aggregate.draft_tokens += stat.draft_tokens;
        aggregate.draft_accepted_tokens += stat.draft_accepted_tokens;
        aggregate.speculative |= stat.speculative;
        aggregate.tool_definitions_dropped += stat.tool_definitions_dropped;
        const auto count = stat.prompt_tokens + stat.generated_tokens;
        aggregate.avg_concurrent_seq += count * stat.avg_concurrent_seq;
        weight += count;
    }
    aggregate.avg_concurrent_seq = weight > 0 ? aggregate.avg_concurrent_seq / weight : 1;
    // Work time is apportioned once across all sequences of a shared decode.
    // Summing per-sequence TPS would count overlapping batch time repeatedly.
    aggregate.tokens_per_second =
        aggregate.decode_work_ms > 0 ? 1000.0 * aggregate.generated_tokens / aggregate.decode_work_ms : 0;
    aggregate.prompt_tokens_per_second =
        aggregate.prompt_work_ms > 0 ? 1000.0 * aggregate.prompt_tokens / aggregate.prompt_work_ms : 0;
    json result = json::array();
    for (const auto & output : outputs) {
        result.push_back(output);
    }
    const auto encoded = result.dump();
    token(encoded.data(), encoded.size(), user);
}

struct cache_lease {
    std::shared_ptr<server_tokens>                   reference;
    qvac_fabric_server &                             server;
    int                                              index = -1;
    std::shared_ptr<const server_prompt_cache_state> before;
    std::shared_ptr<const server_prompt_cache_state> anchor;
    std::list<qvac_ram_entry>                       borrowed_ram;
    qvac_service_slot                                previous;
    bool                                             rollback              = false;
    bool                                             committed             = false;
    bool                                             restored_conversation = false;
    bool                                             own_conversation = false;
    bool                                             donor_adopted = false;
    bool                                             anchor_taken = false;

    void anchor_reconciled_state() {
        if (rollback && own_conversation && !donor_adopted) {
            const auto retained = !borrowed_ram.empty() ? borrowed_ram.front().state :
                                  previous.key == server.slots[index].key ? before : nullptr;
            anchor = server.context->cooperative_cache_anchor(index, retained);
            anchor_taken = true;
        }
    }

    void offer_cooperative_donors(const std::string & key, const server_tokens & tokens, bool prefill) {
        const size_t current = server.context->cooperative_cache_prefix(index, tokens, prefill);
        const bool trimmable = server.context->cooperative_cache_trimmable();
        auto ledger = tokens.qvac_ledger();
        if (!trimmable && !prefill) {
            while (!ledger.entries.empty() && ledger.entries.back().kind != qvac_cache::EntryKind::Token) {
                ledger.entries.pop_back();
            }
            if (!ledger.entries.empty()) {
                ledger.entries.pop_back();
            }
        }
        size_t serve_limit = 0;
        for (const auto & entry : ledger.entries) {
            serve_limit += entry.cacheTokens;
        }
        if (current >= serve_limit) {
            return;
        }

        int resident = -1;
        size_t best = current;
        for (size_t i = 0; i < server.slots.size(); ++i) {
            const auto & donor_key = server.slots[i].key;
            if (int(i) == index || donor_key == key || !server.context->cooperative_slot_idle(int(i)) ||
                (server.saved_keys.count(donor_key) && !std::filesystem::exists(utf8_path(donor_key)))) {
                continue;
            }
            const auto prefix = server.context->cooperative_cache_prefix(int(i), tokens, prefill);
            if (prefix > best) {
                resident = int(i);
                best = prefix;
            }
        }
        std::shared_ptr<const server_prompt_cache_state> ram_donor;
        for (const auto & entry : server.ram) {
            if (entry.slot.key == key ||
                (server.saved_keys.count(entry.slot.key) && !std::filesystem::exists(utf8_path(entry.slot.key)))) {
                continue;
            }
            const auto & prompt = entry.state->prompt;
            const auto shared = std::min(prompt.tokens.get_common_prefix(tokens), serve_limit);
            size_t prefix = shared;
            if (!trimmable && shared < prompt.tokens.size()) {
                prefix = 0;
                for (const auto & checkpoint : prompt.checkpoints) {
                    if (checkpoint->n_tokens >= 0 && size_t(checkpoint->n_tokens) <= shared) {
                        prefix = std::max(prefix, size_t(checkpoint->n_tokens));
                    }
                }
            }
            if (prefix > best) {
                ram_donor = entry.state;
                best = prefix;
            }
        }
        const auto file = server.donor_files.longest_prefix(ledger, key, trimmable, best);
        if (file.words) {
            auto fallback = snapshot(server, index);
            try {
                auto reference = std::make_shared<server_tokens>(tokens.clone());
                cache_file(server, index, SERVER_TASK_TYPE_SLOT_RESTORE, file.path, std::move(reference), file.words);
                if (server.context->cooperative_cache_prefix(index, tokens, prefill) > best) {
                    restored_conversation = true;
                    donor_adopted = true;
                    server.saved_keys.insert(file.path);
                    return;
                }
            } catch (const std::exception & e) {
                server.donor_files.mark_unusable(file.path);
                LOG_DBG("unable to use cache donor '%s': %s\n", file.path.c_str(), e.what());
            }
            restore(server, index, std::move(fallback));
        }
        auto donor = ram_donor ? std::move(ram_donor) : resident >= 0 ? snapshot(server, resident) : nullptr;
        if (donor) {
            auto fallback = snapshot(server, index);
            try {
                restore(server, index, std::move(donor));
                if (server.context->cooperative_cache_prefix(index, tokens, prefill) > current) {
                    restored_conversation = true;
                    donor_adopted = true;
                    return;
                }
            } catch (const std::exception & e) {
                LOG_DBG("unable to restore a resident cache donor: %s\n", e.what());
            }
            restore(server, index, std::move(fallback));
        }
    }

    cache_lease(qvac_fabric_server & engine, const prepared_request & prepared, const std::function<bool()> & stop,
                int selected_slot = -1, const server_tokens * tokens = nullptr) :
        server(engine) {
        const auto &                 body = prepared.body;
        const auto                   key  = json_value(body, "qvac_cacheKey", std::string());
        const auto requested_base = json_value(body, "qvac_baseCacheKey", std::string());
        const auto base = server.cooperative ? std::string() : requested_base;
        std::unique_lock<std::mutex> lock(server.cache_mutex);
        index = selected_slot;
        while (index < 0) {
            if (stop()) {
                return;
            }
            int match = -1, available = -1;
            for (size_t i = 0; i < server.slots.size(); ++i) {
                if (!key.empty() && server.slots[i].key == key) {
                    match = int(i);
                }
                const bool anonymous_reuse = key.empty() && server.share_cache;
                if (!server.slots[i].busy &&
                    (available < 0 ||
                     (anonymous_reuse ? server.slots[i].last_used > server.slots[available].last_used :
                                        server.slots[i].last_used < server.slots[available].last_used))) {
                    available = int(i);
                }
            }
            index = match >= 0 ? (server.slots[match].busy ? -1 : match) : available;
            if (index >= 0) {
                break;
            }
            server.cache_ready.wait_for(lock, std::chrono::milliseconds(10));
        }
        auto & slot           = server.slots[index];
        previous              = slot;
        restored_conversation = !key.empty() && slot.key == key;
        slot.busy             = true;
        bool snapshot_taken = false;
        try {
            rollback = json_value(body, "qvac_prefill", false) ||
                       (server.cooperative && (!key.empty() || (server.share_cache && !requested_base.empty())));
            if (rollback) {
                before = snapshot(server, index);
                snapshot_taken = true;
            }
            const bool deleted =
                !key.empty() && server.saved_keys.count(key) && !std::filesystem::exists(utf8_path(key));
            if (deleted) {
                for (auto it = server.ram.begin(); it != server.ram.end();) {
                    if (it->slot.key == key) {
                        it = server.ram.erase(it);
                    } else {
                        ++it;
                    }
                }
                if (slot.key == key) {
                    restore(server, index, {});
                    slot.dirty            = false;
                    restored_conversation = false;
                }
            }
            std::shared_ptr<const server_prompt_cache_state> parent;
            bool                                             parent_resident = false;
            if (!base.empty()) {
                for (size_t i = 0; i < server.slots.size(); ++i) {
                    if (server.slots[i].key != base) {
                        continue;
                    }
                    if (server.slots[i].busy && int(i) != index) {
                        throw std::invalid_argument("baseCacheKey is busy");
                    }
                    parent          = snapshot(server, int(i));
                    parent_resident = true;
                    break;
                }
            }
            if (slot.key != key || !base.empty() || (key.empty() && !server.share_cache)) {
                if (server.cooperative && !key.empty() && base.empty()) {
                    auto own = std::find_if(server.ram.begin(), server.ram.end(),
                                            [&](const auto & entry) { return entry.slot.key == key; });
                    if (own != server.ram.end()) {
                        server.cooperative_ram_reserved += own->state->size();
                        borrowed_ram.splice(borrowed_ram.end(), server.ram, own);
                    }
                }
                evict_slot(server, index);
                const auto source    = base.empty() ? key : base;
                bool       ram_dirty = false;
                auto       ram       = std::find_if(server.ram.begin(), server.ram.end(), [&](const auto & entry) {
                    return !source.empty() && entry.slot.key == source;
                });
                if (!borrowed_ram.empty()) {
                    parent = borrowed_ram.front().state;
                    ram_dirty = borrowed_ram.front().slot.dirty;
                    parent_resident = true;
                } else if (!parent_resident && ram != server.ram.end()) {
                    parent          = ram->state;
                    ram_dirty       = ram->slot.dirty;
                    parent_resident = true;
                    if (base.empty()) {
                        server.ram.erase(ram);
                    }
                }
                if (parent_resident) {
                    restore(server, index, std::move(parent));
                    restored_conversation = true;
                } else if (!base.empty() || (!key.empty() && std::filesystem::exists(utf8_path(key)))) {
                    const auto source = base.empty() ? key : base;
                    reference = std::make_shared<server_tokens>(
                        tokens ? tokens->clone() : server.routes->qvac_tokenize(request(body, stop), prepared.files));
                    cache_file(server, index, SERVER_TASK_TYPE_SLOT_RESTORE, source, reference);
                    restored_conversation = true;
                    server.saved_keys.insert(source);
                } else if (!server.share_cache || deleted) {
                    restore(server, index, {});
                }
                slot.key   = key;
                slot.dirty = ram_dirty;
            }
            own_conversation = !key.empty() && restored_conversation;
            if (server.cooperative && tokens && server.share_cache) {
                server.donor_files.note(key);
                server.donor_files.note(requested_base);
                offer_cooperative_donors(key, *tokens, json_value(body, "qvac_prefill", false));
            }
            slot.ephemeral = json_value(body, "qvac_ephemeral", false);
        } catch (...) {
            slot      = previous;
            if (server.cooperative && snapshot_taken) {
                try {
                    restore(server, index, std::move(before));
                } catch (const std::exception & e) {
                    LOG_ERR("cache rollback failed: %s\n", e.what());
                    slot = {};
                }
            }
            if (server.cooperative) {
                if (snapshot_taken && !slot.key.empty()) {
                    server.ram.remove_if([&](const auto & entry) { return entry.slot.key == slot.key; });
                }
                if (!borrowed_ram.empty()) {
                    server.cooperative_ram_reserved -= borrowed_ram.front().state->size();
                    server.ram.splice(server.ram.end(), borrowed_ram);
                }
            }
            slot.busy = false;
            server.cache_ready.notify_all();
            index = -1;
            throw;
        }
    }

    ~cache_lease() {
        if (index < 0) {
            return;
        }
        std::lock_guard<std::mutex> lock(server.cache_mutex);
        auto &                      slot = server.slots[index];
        if (!borrowed_ram.empty()) {
            server.cooperative_ram_reserved -= borrowed_ram.front().state->size();
        }
        if (rollback && !committed) {
            try {
                if (anchor_taken) {
                    restore(server, index, anchor);
                    if (!anchor) {
                        slot = {};
                    }
                } else {
                    // A different evicted key may already have moved to another slot.
                    const bool keep_previous = !server.cooperative || previous.key.empty() || previous.key == slot.key;
                    restore(server, index, keep_previous ? std::move(before) : nullptr);
                    slot = keep_previous ? previous : qvac_service_slot{};
                }
            } catch (const std::exception & e) {
                LOG_ERR("cache rollback failed: %s\n", e.what());
                slot.key.clear();
                slot.dirty = false;
            }
            if (!anchor_taken) {
                server.ram.splice(server.ram.end(), borrowed_ram);
            }
        } else if (committed || !rollback) {
            slot.dirty = true;
        }
        slot.last_used = ++server.cache_clock;
        slot.busy = false;
        server.cache_ready.notify_all();
    }
};

struct cooperative_cache_request {
    prepared_request options;
    std::unique_ptr<cache_lease> lease;
    std::optional<int64_t> rollback_tokens;
    struct prefill_work {
        int64_t tokens;
        double work_ms;
        double concurrency;
    };
    std::optional<prefill_work> cancelled_prefill;
    int64_t draft_tokens = 0;
    int64_t draft_accepted_tokens = 0;
    bool named = false;
    bool cancelled = false;
    bool prefill = false;
};
}  // namespace

uint32_t qvac_fabric_server_abi(void) {
    return 2;
}

void qvac_fabric_server_set_logger(qvac_fabric_server_log_cb callback, void * user) try {
    if (!callback) {
        return;
    }
    static std::once_flag            once;
    static qvac_fabric_server_log_cb logger;
    static void *                    logger_user;
    std::call_once(once, [&] {
        logger             = callback;
        logger_user        = user;
        const auto forward = [](ggml_log_level level, const char * text, void *) {
            // Keep opt-in crash diagnostics visible with addon verbosity=0,
            // and flush before a possible native abort bypasses the JS queue.
            if (diagnostics_enabled() &&
                (std::strstr(text, "QVAC_MEM_DIAG") || std::strstr(text, "QVAC_SERVER_DIAG"))) {
                std::fputs(text, stderr);
                std::fflush(stderr);
                // Embedded mobile hosts collect the addon log queue rather
                // than stderr. Relay diagnostics through its unfiltered level.
                logger(0, text, logger_user);
                return;
            }
            const int priority = level == GGML_LOG_LEVEL_ERROR ? 0 :
                                 level == GGML_LOG_LEVEL_WARN  ? 1 :
                                 level == GGML_LOG_LEVEL_INFO  ? 2 :
                                                                 3;
            logger(priority, text, logger_user);
        };
        common_log_set_callback(common_log_main(), forward, nullptr);
        llama_log_set(forward, nullptr);
        ggml_log_set(forward, nullptr);
        common_log_set_verbosity_thold(LOG_LEVEL_DEBUG);
    });
} catch (...) {
}

static void start_service_inference(qvac_fabric_server & server) {
    server.context->qvac_set_checkpoint_policy(server.checkpoint_bytes, server.checkpoint_directory);
    server.slots.resize(server.params.n_parallel);
    server.context->qvac_set_media_limits(server.max_image_pixels, 0);
    server.routes->update_meta(*server.context);
    if (server.cooperative) {
        server.context->start_cooperative();
    } else {
        auto * engine = &server;
        server.worker = std::thread([engine] { engine->context->start_loop(); });
    }
}

static qvac_fabric_server * create_service(const char * config, size_t size, bool cooperative,
                                          int * status_code, char * error, size_t error_size) {
    std::unique_ptr<qvac_fabric_server> result;
    const int                           status = guarded(error, error_size, [&] {
        result                = std::make_unique<qvac_fabric_server>();
        result->configuration = parse(config, size);
        result->cooperative   = cooperative;
        configure(*result, result->configuration);
        static std::once_flag init;
        std::call_once(init, [] { llama_backend_init(); });
        result->routes = std::make_unique<server_routes>(result->params, *result->context);
        if (diagnostics_enabled()) {
            const auto & p = result->params;
            diagnostic("load_begin", {
                                         { "ctx",       p.n_ctx                },
                                         { "parallel",  p.n_parallel           },
                                         { "batch",     p.n_batch              },
                                         { "ubatch",    p.n_ubatch             },
                                         { "projector", !p.mmproj.path.empty() },
                                         { "backend",   result->backend_device }
            });
        }
        if (!result->context->qvac_load_model(result->params, cooperative)) {
            bool context_initialization_failed = false;
            const auto detail = result->context->qvac_last_load_error(&context_initialization_failed);
            if (result->context->qvac_last_load_error_is_invalid_argument()) {
                throw std::invalid_argument(detail);
            }
            if (context_initialization_failed) {
                throw cooperative_model_load_error(detail);
            }
            throw std::runtime_error(detail.empty() ? "server model load failed" : detail);
        }
        result->context->qvac_limit_slots();
        if (diagnostics_enabled()) {
            diagnostic("load_end", {
                                       { "parallel", result->params.n_parallel }
            });
        }
        start_service_inference(*result);
    });
    if (status != 0) {
        result.reset();
    }
    if (status_code) {
        *status_code = status;
    }
    return result.release();
}

qvac_fabric_server * qvac_fabric_server_create_ex(const char * config, size_t size, int * status_code,
                                                  char * error, size_t error_size) {
    return create_service(config, size, false, status_code, error, error_size);
}

qvac_fabric_server * qvac_fabric_server_create_cooperative(const char * config, size_t size,
                                                          char * error, size_t error_size) {
    return qvac_fabric_server_create_cooperative_ex(config, size, nullptr, error, error_size);
}

qvac_fabric_server * qvac_fabric_server_create_cooperative_ex(const char * config, size_t size, int * status,
                                                             char * error, size_t error_size) {
    return create_service(config, size, true, status, error, error_size);
}

int qvac_fabric_server_submit_cooperative(qvac_fabric_server * server, uint64_t id, const char * payload,
                                         size_t size, char * error, size_t error_size) {
    return qvac_fabric_server_submit_cooperative_media(server, id, payload, size, nullptr, 0, error, error_size);
}

namespace {

void service_cache_operations(qvac_fabric_server & server);

qvac_fabric_server::cooperative_request submit_cooperative_request(
    qvac_fabric_server & server, const json & input, const qvac_fabric_server_media * media, size_t media_count,
    std::string id = {}, server_task_admission * admission = nullptr) {
    auto prepared = chat_body(input, media, media_count, true);
    auto & body = prepared.body;
    reject_unsupported_generation(server, body, admission == nullptr);
    const auto key = json_value(body, "qvac_cacheKey", std::string());
    const auto base = server.share_cache ? json_value(body, "qvac_baseCacheKey", std::string()) : std::string();
    const bool prefill = json_value(body, "qvac_prefill", false);
    if (prefill && key.empty() && server.params.n_parallel > 1) {
        throw std::invalid_argument("prefill without a cacheKey cannot run on a parallel model: use a cacheKey or parallel: 1");
    }
    body["cache_prompt"] = server.share_cache || !key.empty();
    qvac_fabric_server::cooperative_request item;
    item.id = std::move(id);
    if (admission) {
        item.slot_admitted = std::make_shared<bool>(false);
    }
    auto cache = std::make_shared<cooperative_cache_request>();
    cache->options.body = {{"qvac_cacheKey", key}, {"qvac_baseCacheKey", base}, {"qvac_prefill", prefill},
                           {"qvac_ephemeral", json_value(body, "qvac_ephemeral", false)}};
    cache->named = !key.empty();
    cache->prefill = prefill;
    item.cache = cache;
    auto hooks = std::make_shared<server_task_cache_hooks>();
    hooks->named = cache->named || !base.empty();
    hooks->prefill = prefill;
    hooks->select_slot = [&server, key, base] {
        const int existing = key.empty() ? -1 : find_cache_slot(server, key);
        if (existing >= 0) {
            return existing;
        }
        for (size_t i = 0; i < server.slots.size(); ++i) {
            if (server.slots[i].key.empty() && server.context->cooperative_slot_empty(int(i))) {
                return int(i);
            }
        }
        if (!key.empty()) {
            for (size_t i = 0; i < server.slots.size(); ++i) {
                if (server.slots[i].key.empty() && server.context->cooperative_slot_idle(int(i))) {
                    return int(i);
                }
            }
        }
        const int donor = base.empty() ? -1 : find_cache_slot(server, base);
        if (donor >= 0) {
            for (size_t i = 0; i < server.slots.size(); ++i) {
                if (int(i) != donor && server.context->cooperative_slot_idle(int(i))) {
                    return int(i);
                }
            }
        }
        return -1;
    };
    hooks->prepare_slot = [&server, cache, has_base = !base.empty()](server_task & task, int index) {
        if (cache->named || has_base || !server.slots[index].key.empty() ||
            (server.share_cache && (!server.donor_files.empty() || !server.ram.empty()))) {
            cache->lease = std::make_unique<cache_lease>(server, cache->options, [] { return false; }, index, &task.tokens);
            task.params.qvac_restored_conversation = cache->lease->restored_conversation;
        }
    };
    hooks->anchor_slot = [cache] {
        if (cache->lease) {
            cache->lease->anchor_reconciled_state();
        }
    };
    hooks->report_cancelled_prefill = [&server, cache] { return cache->cancelled && server.params.n_parallel > 1; };
    hooks->release_slot = [&server, cache](bool completed, bool prefill_completed,
                                           const server_slot_stats * stats, bool report_prefill) {
        if (stats) {
            cache->draft_tokens = stats->n_draft_tokens;
            cache->draft_accepted_tokens = stats->n_draft_accepted;
        }
        if (report_prefill) {
            cache->cancelled_prefill = cooperative_cache_request::prefill_work {
                int64_t(stats->n_prompt_processed),
                stats->qvac_prompt_ms > 0 ? stats->qvac_prompt_ms : stats->t_prompt_ms(),
                stats->qvac_token_weight ? double(stats->qvac_concurrency_weight) / stats->qvac_token_weight : 1.0,
            };
        }
        if (cache->lease) {
            auto & lease = *cache->lease;
            lease.committed = completed || (cache->cancelled && prefill_completed && !cache->prefill);
            if (lease.rollback && !lease.committed) {
                const auto key = json_value(cache->options.body, "qvac_cacheKey", std::string());
                if (lease.anchor_taken) {
                    cache->rollback_tokens = lease.anchor ? lease.anchor->prompt.n_tokens() : 0;
                } else if (!lease.borrowed_ram.empty()) {
                    cache->rollback_tokens = lease.borrowed_ram.front().state->prompt.n_tokens();
                } else {
                    cache->rollback_tokens = lease.before && lease.previous.key == key ? lease.before->prompt.n_tokens() : 0;
                }
            }
            cache->lease.reset();
        }
        service_cache_operations(server);
    };
    bool tool_definitions_dropped = false;
    item.reader = server.routes->qvac_submit_chat(request(body, [] { return false; }), std::move(prepared.files),
                                                 item.reasoning_prefix, tool_definitions_dropped, admission,
                                                 item.slot_admitted, hooks);
    item.stats.backend_device = server.backend_device;
    item.stats.tool_definitions_dropped = tool_definitions_dropped;
    return item;
}

void validate_cooperative_job(const qvac_fabric_server * server, uint64_t id) {
    if (!server || !server->cooperative || server->cooperative_jobs.count(id)) {
        throw std::invalid_argument("invalid cooperative completion job");
    }
}

// The engine reports what kind of failure it is; each addon's binding turns
// the category into its own error code.
std::string cooperative_error(const std::string & message, const char * category) {
    return json{{"error", message}, {"category", category}}.dump();
}

void cancel_cooperative_job(qvac_fabric_server::cooperative_job & job) {
    if (job.cancel_requested) {
        return;
    }
    const bool cancelled_by_host = job.error.empty();
    // A multi-item browser batch cannot return a successful partial result if any item never got a slot.
    if (cancelled_by_host && job.requests.size() > 1 &&
        std::any_of(job.requests.begin(), job.requests.end(), [](const auto & item) { return !*item.slot_admitted; })) {
        job.error = cooperative_error("ContinuousBatchScheduler: request cancelled before it could run "
                                      "(queued behind the parallel limit when its group was cancelled)",
                                      "cancelled");
    }
    for (auto & item : job.requests) {
        item.cache->cancelled = cancelled_by_host;
        item.reader->stop();
    }
    job.cancel_requested = true;
}

qvac_fabric_server_stats cooperative_request_stats(const qvac_fabric_server::cooperative_request & item) {
    auto stats = item.stats;
    stats.draft_tokens = item.cache->draft_tokens;
    stats.draft_accepted_tokens = item.cache->draft_accepted_tokens;
    if (const auto & prefill = item.cache->cancelled_prefill) {
        stats.prompt_tokens = prefill->tokens;
        stats.prompt_work_ms = prefill->work_ms;
        stats.prompt_tokens_per_second = prefill->work_ms > 0 ? 1000.0 * prefill->tokens / prefill->work_ms : 0;
        stats.avg_concurrent_seq = prefill->concurrency;
        stats.ttft_ms = 0;
        stats.tokens_per_second = 0;
        stats.generated_tokens = 0;
    }
    return stats;
}

json cooperative_stats(const qvac_fabric_server & server, const qvac_fabric_server::cooperative_job & job) {
    auto stats = cooperative_request_stats(job.requests.front());
    const auto & front_cache = *job.requests.front().cache;
    stats.cached_tokens = front_cache.rollback_tokens.value_or(stats.cached_tokens);
    if (server.params.n_parallel == 1 && front_cache.prefill) {
        stats.ttft_ms = 0;
        stats.prompt_tokens = 0;
    }
    bool has_stop_reason = true;
    if (job.batch) {
        stats = {};
        stats.backend_device = server.backend_device;
        stats.stop_reason = job.requests.front().stats.stop_reason;
        has_stop_reason = *job.requests.front().slot_admitted;
        size_t ttft_count = 0;
        size_t tps_count = 0;
        double weighted_concurrency = 0;
        for (const auto & item : job.requests) {
            const auto part = cooperative_request_stats(item);
            stats.prompt_tokens += part.prompt_tokens;
            stats.generated_tokens += part.generated_tokens;
            stats.cached_tokens += item.cache->rollback_tokens.value_or(part.cached_tokens);
            stats.tool_definitions_dropped += part.tool_definitions_dropped;
            stats.draft_tokens += part.draft_tokens;
            stats.draft_accepted_tokens += part.draft_accepted_tokens;
            stats.prompt_work_ms += part.prompt_work_ms;
            weighted_concurrency += (part.prompt_tokens + part.generated_tokens) * part.avg_concurrent_seq;
            if (part.ttft_ms > 0) {
                stats.ttft_ms += part.ttft_ms;
                ++ttft_count;
            }
            if (part.tokens_per_second > 0) {
                stats.tokens_per_second += part.tokens_per_second;
                ++tps_count;
            }
            has_stop_reason &= part.stop_reason == stats.stop_reason;
        }
        stats.ttft_ms /= std::max(ttft_count, size_t(1));
        stats.tokens_per_second /= std::max(tps_count, size_t(1));
        const auto tokens = stats.prompt_tokens + stats.generated_tokens;
        stats.avg_concurrent_seq = tokens > 0 ? weighted_concurrency / tokens : 1;
        stats.prompt_tokens_per_second = stats.prompt_work_ms > 0 ? 1000.0 * stats.prompt_tokens / stats.prompt_work_ms : 0;
    }
    json result{
        {"TTFT", stats.ttft_ms}, {"TPS", stats.tokens_per_second}, {"ppTPS", stats.prompt_tokens_per_second},
        {"CacheTokens", (job.batch || front_cache.named || server.share_cache) ? stats.cached_tokens : 0},
        {"promptTokens", stats.prompt_tokens},
        {"generatedTokens", stats.generated_tokens}, {"avgConcurrentSeq", stats.avg_concurrent_seq},
        {"toolDefinitionsDropped", stats.tool_definitions_dropped}, {"backendDevice", stats.backend_device},
    };
    if (!job.batch && server.params.n_parallel == 1) {
        result["visionEncodeMs"] = stats.vision_encode_ms;
        result["visionEncodeTiles"] = stats.vision_encode_tiles;
    }
    if (has_stop_reason) {
        result["stopReason"] = stats.stop_reason;
    }
    if (server.context->qvac_speculative_active()) {
        result["draftTokens"] = stats.draft_tokens;
        result["draftAcceptedTokens"] = stats.draft_accepted_tokens;
    }
    return result;
}

template <typename Emit>
bool drain_cooperative_request(qvac_fabric_server::cooperative_request & item, bool batch, std::string & error,
                               const Emit & emit) {
    const auto output = [&](const std::string & text) {
        if (text.empty()) {
            return true;
        }
        if (!batch) {
            return !emit("Output", text);
        }
        item.output += text;
        return !emit("BatchOutput", json{{"type", "batch_output"}, {"id", item.id}, {"output", text}}.dump());
    };

    auto & stats = item.stats;
    while (const auto result = item.reader->try_next()) {
        const auto data = result->to_json();
        if (result->is_error()) {
            const auto type = json_value(data, "type", std::string());
            const auto category = type == "invalid_request_error"     ? "invalid_argument" :
                                  type == "exceed_context_size_error" ? "context_length_exceeded" : "internal";
            error = cooperative_error(json_value(data, "message", std::string("Generation failed")), category);
            return false;
        }
        stats.generated_tokens = json_value(data, "tokens_predicted", int64_t(0));
        stats.cached_tokens = json_value(data, "tokens_cached", stats.cached_tokens);
        if (data.contains("tokens_evaluated")) {
            stats.prompt_tokens = json_value(data, "tokens_evaluated", int64_t(0)) -
                                  json_value(data, "prompt_tokens_cached", int64_t(0));
        }
        if (data.contains("timings")) {
            const auto & timing = data.at("timings");
            stats.prompt_tokens = json_value(timing, "prompt_n", stats.prompt_tokens);
            stats.prompt_work_ms = json_value(timing, "qvac_prompt_ms", 0.0);
            if (!batch) {
                stats.ttft_ms = stats.prompt_work_ms;
            }
            stats.tokens_per_second = json_value(timing, "predicted_per_second", 0.0);
            stats.avg_concurrent_seq = json_value(timing, "avg_concurrent_seq", 1.0);
            stats.vision_encode_ms = json_value(timing, "vision_encode_ms", 0.0);
            stats.vision_encode_tiles = json_value(timing, "vision_encode_tiles", int64_t(0));
            stats.prompt_tokens_per_second = stats.prompt_work_ms > 0
                ? 1000.0 * stats.prompt_tokens / stats.prompt_work_ms
                : json_value(timing, "prompt_per_second", 0.0);
        }
        if (batch && stats.generated_tokens > 0 && stats.ttft_ms == 0) {
            // A cancelled request may never get a final result with sampling timestamps.
            stats.ttft_ms = (ggml_time_us() - item.enqueued_at_us) / 1000.0;
        }
        if (batch && result->is_stop() && stats.generated_tokens > 0) {
            const auto & timing = static_cast<const server_task_result_cmpl_final &>(*result).stats;
            stats.ttft_ms = (timing.t_prompt_last - item.enqueued_at_us) / 1000.0;
        }
        if (stats.generated_tokens > 0 && !item.reasoning_prefix.empty() &&
            !output(std::exchange(item.reasoning_prefix, {}))) {
            return false;
        }
        if (!batch && data.contains("qvac_logprobs")) {
            for (auto entry : data.at("qvac_logprobs")) {
                entry["type"] = "token_logprobs";
                if (emit("Logprobs", entry.dump_safe())) {
                    return false;
                }
            }
        }
        if (!result->is_stop()) {
            if (!output(json_value(data, "content", std::string()))) {
                return false;
            }
            continue;
        }
        const auto reason = json_value(data, "stop_type", std::string());
        stats.stop_reason = json_value(data, "truncated", false) ? 5 :
                            reason == "eos" ? 1 : reason == "word" ? 2 : reason == "limit" ? 3 : 0;
        if (item.cache->prefill && stats.generated_tokens == 0) {
            stats.stop_reason = 0;
        }
        if (reason == "eos" && stats.generated_tokens > 0) {
            const auto sampled = stats.generated_tokens--;
            stats.tokens_per_second *= double(stats.generated_tokens) / sampled;
        }
        if (reason == "word" && !output(json_value(data, "stopping_word", std::string()))) {
            return false;
        }
    }
    return true;
}

template <typename Emit>
bool drain_cooperative_job(qvac_fabric_server::cooperative_job & job, const Emit & emit) {
    for (auto & item : job.requests) {
        if (!drain_cooperative_request(item, job.batch, job.error, emit)) {
            cancel_cooperative_job(job);
            return false;
        }
    }
    return true;
}

void service_cache_operations(qvac_fabric_server & server) {
    for (auto & [id, operation] : server.cooperative_cache_operations) {
        if (operation.done) {
            continue;
        }
        char error[2048]{};
        operation.status = guarded(error, sizeof(error), [&] {
            std::lock_guard<std::mutex> lock(server.cache_mutex);
            operation.done = try_cache_operation(server, operation.key, operation.discard);
        });
        if (operation.status != 0) {
            operation.error = error;
            operation.done = true;
        }
    }
}

} // namespace

int qvac_fabric_server_submit_cooperative_media(qvac_fabric_server * server, uint64_t id,
                                               const char * payload, size_t size,
                                               const qvac_fabric_server_media * media, size_t media_count,
                                               char * error, size_t error_size) {
    return guarded(error, error_size, [&] {
        validate_cooperative_job(server, id);
        qvac_fabric_server::cooperative_job job;
        try {
            job.requests.push_back(submit_cooperative_request(*server, parse(payload, size), media, media_count));
        } catch (const server_reasoning_effort_error & e) {
            job.error = cooperative_error(e.what(), "invalid_argument");
        } catch (const server_generation_constraint_error & e) {
            job.error = cooperative_error(e.what(), "invalid_argument");
        } catch (const server_image_preflight_error & e) {
            job.error = cooperative_error(e.what(), "invalid_argument");
        }
        server->cooperative_jobs.emplace(id, std::move(job));
    });
}

int qvac_fabric_server_submit_cooperative_batch(qvac_fabric_server * server, uint64_t id,
                                               const char * payload, size_t size,
                                               const qvac_fabric_server_media * media, size_t media_count,
                                               char * error, size_t error_size) {
    return guarded(error, error_size, [&] {
        validate_cooperative_job(server, id);
        if (server->params.n_parallel < 2) {
            throw std::invalid_argument("Batch run() requires the model loaded with parallel >= 2");
        }
        if (media_count && !media) {
            throw std::invalid_argument("missing batch media buffers");
        }
        const auto input = parse(payload, size);
        auto items = parse_batch(input, media_count);
        server_task_admission admission(items.size());
        qvac_fabric_server::cooperative_job job;
        job.batch = true;
        job.requests.reserve(items.size());
        try {
            for (auto & item : items) {
                const auto * buffers = item.media_count ? media + item.offset : nullptr;
                job.requests.push_back(submit_cooperative_request(*server, *item.messages, buffers, item.media_count,
                                                                 std::move(item.id), &admission));
            }
        } catch (const server_image_preflight_error &) {
            throw;
        } catch (const generation_parameter_error &) {
            throw;
        } catch (const server_reasoning_effort_error & e) {
            job.requests.clear();
            job.error = cooperative_error(e.what(), "invalid_argument");
        } catch (const std::invalid_argument & e) {
            // A prepared sibling has no scheduled inference until all prompts reach the admission gate.
            job.requests.clear();
            job.error = cooperative_error(e.what(), "invalid_argument");
        }
        const auto enqueued_at_us = ggml_time_us();
        for (auto & item : job.requests) {
            item.enqueued_at_us = enqueued_at_us;
        }
        server->cooperative_jobs.emplace(id, std::move(job));
    });
}

int qvac_fabric_server_cancel_cooperative(qvac_fabric_server * server, uint64_t id, char * error, size_t error_size) {
    return guarded(error, error_size, [&] {
        if (!server || !server->cooperative) {
            throw std::invalid_argument("invalid cooperative server");
        }
        const auto job = server->cooperative_jobs.find(id);
        if (job != server->cooperative_jobs.end()) {
            cancel_cooperative_job(job->second);
        }
    });
}

size_t qvac_fabric_server_pending_cooperative(const qvac_fabric_server * server) {
    size_t pending = 0;
    if (server) {
        for (const auto & [id, job] : server->cooperative_jobs) {
            pending += std::count_if(job.requests.begin(), job.requests.end(),
                                     [](const auto & item) { return item.reader->has_next(); });
        }
    }
    return pending;
}

int qvac_fabric_server_request_cache_cooperative(qvac_fabric_server * server, uint64_t id,
                                                const char * key, size_t key_size, int discard,
                                                char * error, size_t error_size) {
    return guarded(error, error_size, [&] {
        if (!server || !server->cooperative || !key || !key_size || server->cooperative_cache_operations.count(id)) {
            throw std::invalid_argument("invalid cooperative cache operation");
        }
        qvac_fabric_server::cooperative_cache_operation operation;
        operation.key = std::string(key, key_size);
        operation.discard = discard != 0;
        server->cooperative_cache_operations.emplace(id, std::move(operation));
    });
}

int qvac_fabric_server_poll_cache_cooperative(qvac_fabric_server * server, uint64_t id, char * error, size_t error_size) {
    int result = 1;
    const int status = guarded(error, error_size, [&] {
        if (!server || !server->cooperative) {
            throw std::invalid_argument("invalid cooperative server");
        }
        auto operation = server->cooperative_cache_operations.find(id);
        if (operation == server->cooperative_cache_operations.end()) {
            throw std::invalid_argument("unknown cooperative cache operation");
        }
        if (operation->second.done) {
            result = operation->second.status;
            set_error(error, error_size, operation->second.error.c_str());
            server->cooperative_cache_operations.erase(operation);
        }
    });
    return status == 0 ? result : status;
}

int qvac_fabric_server_flush_caches_cooperative(qvac_fabric_server * server, char * error, size_t error_size) {
    return guarded(error, error_size, [&] {
        if (!server || !server->cooperative || !server->cooperative_jobs.empty()) {
            throw std::invalid_argument("cooperative cache flush requires an idle model");
        }
        flush_caches(*server);
    });
}

int qvac_fabric_server_step_cooperative(qvac_fabric_server * server, qvac_fabric_server_event_cb callback,
                                       void * user, char * error, size_t error_size) {
    return guarded(error, error_size, [&] {
        if (!server || !server->cooperative || !callback) {
            throw std::invalid_argument("invalid cooperative server step");
        }
        service_cache_operations(*server);
        const auto emit = [&](uint64_t id, const char * event, const std::string & data) {
            return callback(id, event, data.data(), data.size(), user) != 0;
        };
        const auto drain = [&](uint64_t id, qvac_fabric_server::cooperative_job & job) {
            return drain_cooperative_job(job, [&](const char * event, const std::string & data) {
                return emit(id, event, data);
            });
        };
        server->context->step_cooperative([&] {
            // Reject a failed admission wave before generating output from its siblings.
            bool cancelled = false;
            for (auto & [id, job] : server->cooperative_jobs) {
                if (!job.cancel_requested && !drain(id, job)) {
                    cancelled = true;
                }
            }
            return cancelled;
        });
        for (auto it = server->cooperative_jobs.begin(); it != server->cooperative_jobs.end();) {
            const auto id = it->first;
            auto & job = it->second;
            if (!job.cancel_requested) {
                // Let the next step process queued slot releases before delivering the terminal.
                if (!drain(id, job) || std::any_of(job.requests.begin(), job.requests.end(),
                                                  [](const auto & item) { return item.reader->has_next(); })) {
                    ++it;
                    continue;
                }
            }
            if (!job.error.empty()) {
                emit(id, "Error", job.error);
            } else {
                if (job.batch) {
                    json result = json::array();
                    for (const auto & item : job.requests) {
                        result.push_back(item.output);
                    }
                    emit(id, "BatchResult", result.dump());
                }
                emit(id, "JobEnded", cooperative_stats(*server, job).dump());
            }
            it = server->cooperative_jobs.erase(it);
        }
    });
}

qvac_fabric_server * qvac_fabric_server_create(const char * config, size_t size, char * error, size_t error_size) {
    return qvac_fabric_server_create_ex(config, size, nullptr, error, error_size);
}

qvac_fabric_server::~qvac_fabric_server() {
    if (cooperative && !cooperative_jobs.empty()) {
        try {
            for (auto & [id, job] : cooperative_jobs) {
                cancel_cooperative_job(job);
            }
            context->step_cooperative([] { return false; });
        } catch (const std::exception & e) {
            LOG_ERR("cooperative cache cleanup failed: %s\n", e.what());
            for (auto & [id, job] : cooperative_jobs) {
                for (auto & item : job.requests) {
                    if (item.cache->lease) {
                        item.cache->lease->index = -1;
                        item.cache->lease.reset();
                    }
                }
            }
        }
    }
    cooperative_jobs.clear();
    if (worker.joinable()) {
        for (size_t i = 0; i < slots.size(); ++i) {
            try {
                save_slot(*this, int(i));
            } catch (const std::exception & e) {
                LOG_ERR("cache flush failed: %s\n", e.what());
            }
        }
        for (auto & entry : ram) {
            try {
                save_ram(*this, 0, entry);
            } catch (const std::exception & e) {
                LOG_ERR("RAM cache flush failed: %s\n", e.what());
            }
        }
        ram.clear();
    }
    if (context) {
        context->terminate();
    }
    if (worker.joinable()) {
        worker.join();
    }
}

void qvac_fabric_server_destroy(qvac_fabric_server * server) {
    delete server;
}

int qvac_fabric_server_job_begin(qvac_fabric_server * server, uint64_t id, char * error, size_t error_size) {
    return guarded(error, error_size, [&] {
        if (!server) {
            throw std::invalid_argument("null server");
        }
        std::lock_guard<std::mutex> lock(server->mutex);
        if (!server->jobs.emplace(id, std::make_shared<std::atomic<bool>>(false)).second) {
            throw std::invalid_argument("job ID is already live");
        }
    });
}

void qvac_fabric_server_job_set_pause_checkpoint(qvac_fabric_server * server, uint64_t id, int save) try {
    if (!server) {
        return;
    }
    std::lock_guard<std::mutex> lock(server->mutex);
    if (server->jobs.count(id)) {
        server->pause_options[id] = save != 0;
    }
} catch (...) {
}

void qvac_fabric_server_job_cancel(qvac_fabric_server * server, uint64_t id) {
    if (!server) {
        return;
    }
    std::lock_guard<std::mutex> lock(server->mutex);
    const auto                  found = server->jobs.find(id);
    if (found != server->jobs.end()) {
        found->second->store(true);
        if (server->active_training && server->training_id == id) {
            server->active_training->requestPause(server->pause_options.count(id) ? server->pause_options.at(id) :
                                                                                    false);
        }
    }
}

void qvac_fabric_server_cancel_all(qvac_fabric_server * server) {
    if (!server) {
        return;
    }
    std::lock_guard<std::mutex> lock(server->mutex);
    for (const auto & job : server->jobs) {
        job.second->store(true);
    }
    if (server->active_training) {
        server->active_training->requestPause(false);
    }
}

int qvac_fabric_server_run(qvac_fabric_server *             server,
                           uint64_t                         id,
                           const char *                     payload,
                           size_t                           size,
                           const qvac_fabric_server_media * media,
                           size_t                           media_count,
                           qvac_fabric_server_token_cb      token,
                           void *                           user,
                           qvac_fabric_server_stats *       caller_stats,
                           char *                           error,
                           size_t                           error_size) {
    return qvac_fabric_server_run_ex(server, id, payload, size, media, media_count, token, nullptr, user, caller_stats,
                                     error, error_size);
}

int qvac_fabric_server_run_ex(qvac_fabric_server *             server,
                              uint64_t                         id,
                              const char *                     payload,
                              size_t                           size,
                              const qvac_fabric_server_media * media,
                              size_t                           media_count,
                              qvac_fabric_server_token_cb      token,
                              qvac_fabric_server_token_cb      logprobs,
                              void *                           user,
                              qvac_fabric_server_stats *       caller_stats,
                              char *                           error,
                              size_t                           error_size) {
    constexpr size_t stats_v2_size = offsetof(qvac_fabric_server_stats, tool_definitions_dropped);
    size_t caller_stats_size = 0;
    qvac_fabric_server_stats result{};
    auto * stats = &result;
    const int status = guarded(error, error_size, [&] {
        if (!server || !token || !caller_stats ||
            (caller_stats->struct_size != stats_v2_size && caller_stats->struct_size != sizeof(*stats)) ||
            (media_count && !media)) {
            throw std::invalid_argument("invalid run arguments or stats ABI");
        }
        std::shared_ptr<std::atomic<bool>> cancelled;
        std::shared_ptr<server_task_admission> admission;
        {
            std::lock_guard<std::mutex> lock(server->mutex);
            cancelled = server->jobs.at(id);
            if (const auto it = server->admissions.find(id); it != server->admissions.end()) {
                admission = it->second;
            }
        }
        caller_stats_size                 = caller_stats->struct_size;
        stats->struct_size                = caller_stats->struct_size;
        stats->backend_device             = server->backend_device;
        stats->speculative                = speculative_enabled(*server);
        const auto                  start = std::chrono::steady_clock::now();
        bool                        first = true;
        const std::function<bool()> stop  = [cancelled] {
            return cancelled->load();
        };
        if (stop()) {
            return;
        }
        const auto input = parse(payload, size);
        if (input.is_array() && !input.empty() && input.at(0).contains("messages")) {
            run_group(*server, input, media, media_count, cancelled, token, user, *stats);
            return;
        }
        std::shared_lock<std::shared_mutex> engine_lock(server->engine_mutex);
        if (!server->context || !server->routes) {
            throw std::runtime_error("server is not loaded");
        }
        auto        prepared = chat_body(input, media, media_count);
        reject_unsupported_generation(*server, prepared.body, logprobs != nullptr);
        if (json_value(prepared.body, "qvac_continue", false)) {
            // Continuation refusals happen while rendering; render before the
            // lease evicts, restores or dirties any slot.
            server->routes->qvac_check_chat(request(prepared.body, stop), prepared.files);
        }
        cache_lease lease(*server, prepared, stop);
        if (lease.index < 0) {
            return;
        }
        prepared.body["id_slot"]                    = lease.index;
        prepared.body["qvac_restored_conversation"] = lease.restored_conversation;
        const bool cache_prompt =
            server->share_cache || !json_value(prepared.body, "qvac_cacheKey", std::string()).empty();
        prepared.body["cache_prompt"] = cache_prompt;
        const auto req                = request(prepared.body, stop);
        std::string reasoning_prefix;
        bool tool_definitions_dropped = false;
        auto        response = server->routes->qvac_chat(req, std::move(prepared.files), lease.reference.get(),
                                                         admission.get(), reasoning_prefix, tool_definitions_dropped);
        check_response(*response);
        stats->tool_definitions_dropped = tool_definitions_dropped;
        auto emit = [&](const std::string & text) {
            if (text.empty()) {
                return;
            }
            if (first) {
                if (diagnostics_enabled()) {
                    diagnostic("first_content",
                               {
                                   { "starts_think", text.starts_with("<think>") },
                                   { "bytes",        text.size()                 }
                    });
                }
                stats->ttft_ms =
                    std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
                first = false;
            }
            token(text.data(), text.size(), user);
        };
        auto consume = [&](const std::string & chunk) {
            size_t pos = 0;
            while (pos < chunk.size()) {
                const size_t      end  = chunk.find('\n', pos);
                const std::string line = chunk.substr(pos, end == std::string::npos ? end : end - pos);
                pos                    = end == std::string::npos ? chunk.size() : end + 1;
                if (line.compare(0, 6, "data: ") != 0 || line == "data: [DONE]") {
                    continue;
                }
                const json event = json::parse(line.substr(6));
                if (event.contains("error")) {
                    throw_if_context_overflow(event.at("error"));
                    throw std::runtime_error(event.at("error").dump());
                }
                if (event.contains("tokens_predicted")) {
                    stats->generated_tokens = event.at("tokens_predicted").get<int64_t>();
                    if (stats->generated_tokens > 0 && !reasoning_prefix.empty()) {
                        emit(reasoning_prefix);
                        reasoning_prefix.clear();
                    }
                }
                // After a forced-open reasoning opener and before any text the
                // token adds, as in the legacy engine.
                if (logprobs && event.contains("qvac_logprobs")) {
                    for (auto entry : event.at("qvac_logprobs")) {
                        entry["type"]      = "token_logprobs";
                        const auto encoded = entry.dump_safe();
                        logprobs(encoded.data(), encoded.size(), user);
                    }
                }
                if (event.contains("tokens_cached")) {
                    stats->cached_tokens = event.at("tokens_cached").get<int64_t>();
                }
                if (event.contains("prompt_tokens_cached")) {
                    stats->prompt_tokens =
                        event.at("tokens_evaluated").get<int64_t>() - event.at("prompt_tokens_cached").get<int64_t>();
                }
                if (event.contains("timings")) {
                    const auto & timing             = event.at("timings");
                    stats->tokens_per_second        = json_value(timing, "predicted_per_second", 0.0);
                    stats->prompt_tokens_per_second = json_value(timing, "prompt_per_second", 0.0);
                    stats->prompt_tokens            = json_value(timing, "prompt_n", int64_t(0));
                    stats->avg_concurrent_seq       = json_value(timing, "avg_concurrent_seq", 1.0);
                    stats->vision_encode_ms         = json_value(timing, "vision_encode_ms", 0.0);
                    stats->vision_encode_tiles      = json_value(timing, "vision_encode_tiles", int64_t(0));
                    stats->prompt_work_ms           = json_value(timing, "qvac_prompt_ms", 0.0);
                    stats->decode_work_ms           = json_value(timing, "qvac_decode_ms", 0.0);
                    stats->draft_tokens             = json_value(timing, "draft_n", int64_t(0));
                    stats->draft_accepted_tokens    = json_value(timing, "draft_n_accepted", int64_t(0));
                }
                if (json_value(event, "stop", false)) {
                    stats->generated_tokens = json_value(event, "tokens_predicted", int64_t(0));
                    stats->cached_tokens    = json_value(event, "tokens_cached", int64_t(0));
                    const auto reason       = json_value(event, "stop_type", std::string());
                    stats->stop_reason      = reason == "eos" ? 1 : reason == "word" ? 2 : reason == "limit" ? 3 : 0;
                    if (json_value(event, "truncated", false)) {
                        stats->stop_reason = 5;
                    }
                    // QVAC counts decoded generation tokens, excluding the sampled stop token.
                    if (reason == "eos" && stats->generated_tokens > 0) {
                        const auto sampled = stats->generated_tokens--;
                        stats->tokens_per_second *= double(stats->generated_tokens) / sampled;
                    }
                    if (reason == "word") {
                        emit(json_value(event, "stopping_word", std::string()));
                    }
                    continue;  // Final native content is the accumulated output, not a delta.
                }
                emit(json_value(event, "content", std::string()));
            }
        };
        if (response->is_stream()) {
            std::string chunk;
            bool        more;
            do {
                chunk.clear();
                more = response->next(chunk);
                consume(chunk);
            } while (more && !stop());
        } else if (!stop()) {
            throw std::runtime_error("server did not return a completion stream: " + response->data);
        }
        response->on_complete();
        // The existing JS counters time prefill work, excluding sampler setup
        // and dispatch. The context loop also attributes checkpoint work here.
        if (stats->prompt_work_ms > 0) {
            stats->prompt_tokens_per_second = 1000.0 * stats->prompt_tokens / stats->prompt_work_ms;
            if (!lease.rollback && stats->generated_tokens > 0) {
                stats->ttft_ms = stats->prompt_work_ms;
            }
        }
        if (lease.rollback) {
            stats->prompt_tokens = 0;
        }
        if (stop() && lease.rollback) {
            stats->prompt_tokens = 0;
            stats->cached_tokens =
                lease.before && lease.previous.key == json_value(prepared.body, "qvac_cacheKey", std::string()) ?
                    lease.before->prompt.n_tokens() :
                    0;
        }
        if (!stop()) {
            // Legacy single-slot generation reports the state kept after the request.
            if (server->params.n_parallel == 1 && !lease.rollback && !cache_prompt &&
                json_value(prepared.body, "qvac_baseCacheKey", std::string()).empty()) {
                stats->cached_tokens = 0;
            }
            lease.committed = true;
        }
        token("", 0, user);  // Existing single-response API includes one empty terminal chunk.
    });
    if (caller_stats_size) {
        // ABI 2 callers may still provide the original, shorter statistics buffer.
        std::memcpy(caller_stats, stats, caller_stats_size);
    }
    if (server) {
        std::lock_guard<std::mutex> lock(server->mutex);
        server->jobs.erase(id);
        server->admissions.erase(id);
        server->pause_options.erase(id);
    }
    return status;
}

int qvac_fabric_server_count_tokens(qvac_fabric_server * server,
                                    const char *         payload,
                                    size_t               size,
                                    int64_t *            count,
                                    char *               error,
                                    size_t               error_size) {
    return guarded(error, error_size, [&] {
        if (!server || !count) {
            throw std::invalid_argument("invalid token count arguments");
        }
        std::shared_lock<std::shared_mutex> engine_lock(server->engine_mutex);
        if (!server->routes) {
            throw std::invalid_argument("the model is not loaded");
        }
        const json input = parse(payload, size);
        if (!input.is_object()) {
            throw std::invalid_argument(expected_property_type("params", "object"));
        }
        const auto supplied = [&](const char * key) {
            return input.contains(key) && !input.at(key).is_null();
        };
        const bool has_text = supplied("text");
        const bool has_history = supplied("history");
        const bool has_tools = supplied("tools");
        if (!has_text && !has_history && !has_tools) {
            throw std::invalid_argument("pass text, history or tools");
        }
        const auto stop = [] { return false; };
        if (has_history || has_tools) {
            json messages = has_history ? json::parse(input.at("history").get<std::string>()) : json::array();
            if (!messages.is_array()) {
                throw std::invalid_argument("history must be an array of messages");
            }
            bool has_message = has_text;
            const auto reject_media = [&] {
                throw std::invalid_argument(server->params.mmproj.path.empty()
                    ? "history: Media not supported by text-only models"
                    : "media messages cannot be counted");
            };
            for (const auto & message : messages) {
                if (!message.is_object()) {
                    throw std::invalid_argument("history must hold only message or function definition objects");
                }
                const auto type = json_value(message, "type", std::string());
                if (type == "function") {
                    continue;
                }
                if (type == "media") {
                    reject_media();
                }
                if (message.contains("content") && message.at("content").is_array()) {
                    for (const auto & part : message.at("content")) {
                        if (json_value(part, "type", std::string()) == "media") {
                            reject_media();
                        }
                    }
                }
                has_message = true;
            }
            if (has_tools) {
                const auto tools = json::parse(input.at("tools").get<std::string>());
                if (!tools.is_array()) {
                    throw std::invalid_argument("tools must hold only function definitions");
                }
                for (const auto & tool : tools) {
                    if (json_value(tool, "type", std::string()) != "function") {
                        throw std::invalid_argument("tools must hold only function definitions");
                    }
                    messages.push_back(tool);
                }
            }
            if (!has_message) {
                throw std::invalid_argument("history and text hold no message to count");
            }
            if (has_text) {
                messages.push_back({
                    { "role",    "user"           },
                    { "content", input.at("text") }
                });
            }
            const json body = chat_body(json::array({
                                            { { "type", "text" }, { "input", messages.dump() } }
            }))
                                  .body;
            auto       req  = request(body, stop);
            *count          = server->routes->qvac_tokenize(req, {}).size();
            return;
        }

        const auto req = request({ {"content", input.at("text")}, {"add_special", false} }, stop);
        const auto response = server->routes->post_tokenize(req);
        check_response(*response);
        *count = int64_t(json::parse(response->data).at("tokens").size());
    });
}

namespace {

common_params normalize_browser_fit(const std::string & path, const json & options) {
    if (!options.is_object()) {
        throw std::invalid_argument("Model config must be an object");
    }
    load_fit_normalization::ConfigMap config;
    for (const auto & option : options.items()) {
        if (!option.value().is_string()) {
            throw std::invalid_argument("Expected property " + option.key() + " to be of type string");
        }
        config.emplace(option.key(), option.value().get<std::string>());
    }
    const auto dashed = config.find("image-max-megapixels");
    const auto underscored = config.find("image_max_megapixels");
    if (dashed != config.end() && underscored != config.end()) {
        throw std::invalid_argument("Set only one of image-max-megapixels and image_max_megapixels");
    }
    if (const auto image = dashed != config.end() ? dashed : underscored; image != config.end()) {
        parse_image_max_pixels(image->second);
        config.erase(image);
    }

    const auto speculative = qvac_service_compat::speculative::parseSpeculativeConfig(config);
    qvac_service_compat::speculative::requireDraftModelFile(speculative);
    auto params = normalize_load(path, std::move(config), LLAMA_EXAMPLE_COMMON).params;
    qvac_service_compat::speculative::applySpeculativeConfig(speculative, params);
    if (const auto & draft = params.speculative.draft.mparams.path; !draft.empty()) {
        std::error_code error;
        if (!std::filesystem::is_regular_file(utf8_path(draft), error) || !std::ifstream(utf8_path(draft), std::ios::binary)) {
            throw std::invalid_argument("cannot open the draft model file");
        }
    }
    return params;
}

const char * browser_fit_reason(const common_params & params, const std::string & path,
                                bool has_min_ctx, double min_ctx, bool has_margin, double margin) {
    if (!params.lora_adapters.empty()) {
        return "lora-adapter";
    }
    if (!params.mmproj.path.empty()) {
        return "projector";
    }
    if (has_min_ctx && (!std::isfinite(min_ctx) || min_ctx < 0)) {
        throw std::invalid_argument("minCtxSize must be a non-negative count");
    }
    if (has_margin && (!std::isfinite(margin) || margin < 0)) {
        throw std::invalid_argument("marginBytes must be a non-negative byte count");
    }
    if (params.tensor_buft_overrides.size() > llama_max_tensor_buft_overrides()) {
        throw std::invalid_argument("the load sets more tensor buffer overrides than llama accepts");
    }
    if (!params.fit_params) {
        return "fit-disabled";
    }
    if (const auto mismatch = common_speculative_draft_mismatch(params, path); !mismatch.empty()) {
        throw std::invalid_argument("the draft model does not match the model: " + mismatch);
    }
    // WebGPU exposes buffer limits, not available device memory.
    return "measurement-failed";
}

} // namespace

int qvac_fabric_server_validate_browser_fit(const char * path, const char * config, size_t config_size,
                                           int has_min_ctx, double min_ctx, int has_margin, double margin,
                                           qvac_fabric_server_token_cb callback, void * user,
                                           char * error, size_t error_size) {
    return guarded(error, error_size, [&] {
        if (!path || !callback) {
            throw std::invalid_argument("invalid browser fit arguments");
        }
        const auto params = normalize_browser_fit(path, parse(config, config_size));
        const auto reason = browser_fit_reason(params, path, has_min_ctx != 0, min_ctx, has_margin != 0, margin);
        const auto payload = json{{"reason", reason}}.dump();
        callback(payload.data(), payload.size(), user);
    });
}

int qvac_fabric_server_assess_fit(const char *                payload,
                                  size_t                      size,
                                  qvac_fabric_server_token_cb callback,
                                  void *                      user,
                                  char *                      error,
                                  size_t                      error_size) {
    return guarded(error, error_size, [&] {
        if (!callback) {
            throw std::invalid_argument("missing fit result callback");
        }
        // ggml no-allocation probes temporarily register buffers process-wide.
        static std::mutex           fit_mutex;
        std::lock_guard<std::mutex> fit_lock(fit_mutex);
        const json                  request = parse(payload, size);
        const std::string           path    = request.at("modelPath").get<std::string>();
        if (!std::filesystem::is_regular_file(utf8_path(path))) {
            throw std::invalid_argument("assessFit: cannot open the model file");
        }
        qvac_fabric_server instance;
        if (diagnostics_enabled()) {
            diagnostic("fit_begin", json::object());
        }
        configure(instance,
                  {
                      { "path", path },
                      { "config", request.value("config", json::object()) }
        },
                  true);
        auto &     params  = instance.params;
        const auto min_ctx = request.value("minCtxSize", double(uint32_t(params.fit_params_min_ctx)));
        const auto margin  = request.value("marginBytes", 0.0);
        if (!std::isfinite(min_ctx) || min_ctx < 0 || min_ctx > UINT32_MAX || !std::isfinite(margin) || margin < 0 ||
            margin >= double(SIZE_MAX)) {
            throw std::invalid_argument("assessFit: invalid minimum context or memory margin");
        }
        json result = {
            { "status",  "unknown"      },
            { "devices", json::array()  },
            { "stats",   json::object() }
        };
        auto unknown = [&](const char * reason) {
            result["reason"] = reason;
        };
        if (request.value("config", json::object()).value("device", std::string()) == "cpu") {
            unknown("cpu-load");
        } else if (!params.lora_adapters.empty()) {
            unknown("lora-adapter");
        } else if (!params.mmproj.path.empty()) {
            unknown("projector");
        } else if (!params.fit_params) {
            unknown("fit-disabled");
        } else {
            if (const auto mismatch = common_speculative_draft_mismatch(params, path); !mismatch.empty()) {
                throw std::invalid_argument("assessFit: the draft model does not match the model: " + mismatch);
            }
            auto       mparams       = common_model_params_to_llama(params);
            auto       cparams       = common_context_params_to_llama(params);
            const bool mtp           = std::find(params.speculative.types.begin(), params.speculative.types.end(),
                                                 COMMON_SPECULATIVE_TYPE_DRAFT_MTP) != params.speculative.types.end();
            const bool has_draft     = params.speculative.has_dft();
            auto       draft_params  = common_base_params_to_speculative(params);
            auto       draft_model   = common_model_params_to_llama(draft_params);
            auto       draft_context = common_context_params_to_llama(draft_params);
            draft_context.n_rs_seq   = 0;
            if (mtp) {
                draft_context.ctx_type = LLAMA_CONTEXT_TYPE_MTP;
            }
            const common_fit_extra_model extra{ draft_params.model.get_paths(), &draft_model, &draft_context,
                                                !has_draft };
            std::vector<float>           split(params.tensor_split, params.tensor_split + llama_max_devices());
            std::vector<llama_model_tensor_buft_override> overrides(llama_max_tensor_buft_overrides());
            if (params.tensor_buft_overrides.size() > overrides.size()) {
                throw std::invalid_argument("too many tensor buffer overrides");
            }
            std::copy(params.tensor_buft_overrides.begin(), params.tensor_buft_overrides.end(), overrides.begin());
            auto margins = params.fit_params_target;
            for (auto & value : margins) {
                value = std::max(value, static_cast<size_t>(margin));
            }
            const auto status =
                common_fit_params({ path }, &mparams, &cparams, split.data(), overrides.data(), margins.data(),
                                  static_cast<uint32_t>(min_ctx), mtp || has_draft ? &extra : nullptr, false,
                                  GGML_LOG_LEVEL_INFO, params.moe_cache_auto_explicit);
            if (status == COMMON_PARAMS_FIT_STATUS_ERROR) {
                throw std::invalid_argument("assessFit: the model cannot be read");
            }
            std::vector<ggml_backend_dev_t> devices;
            uint32_t                        layers = 0, skipped = 0, train_ctx = 0, experts = 0;
            common_device_memory_data_vec   breakdown;
            try {
                breakdown = common_get_device_memory_data({ path }, &mparams, &cparams, devices, layers, skipped,
                                                          train_ctx, experts, GGML_LOG_LEVEL_INFO);
            } catch (const std::exception &) {
                unknown("measurement-failed");
            }
            if (!result.contains("reason") && (mtp || has_draft)) {
                auto target_context = cparams;
                if (!target_context.n_ctx) {
                    target_context.n_ctx = train_ctx;
                }
                std::vector<ggml_backend_dev_t> draft_devices;
                common_device_memory_data_vec   measured;
                uint32_t                        draft_layers = 0, draft_skipped = 0, draft_train = 0, draft_experts = 0;
                try {
                    measured = common_get_extra_device_memory_data(&extra, { path }, &mparams, &target_context,
                                                                   draft_devices, draft_layers, draft_skipped,
                                                                   draft_train, draft_experts, GGML_LOG_LEVEL_INFO);
                } catch (const std::exception &) {
                }
                if (measured.size() != draft_devices.size() + 1 || breakdown.size() != devices.size() + 1) {
                    if (mtp) {
                        throw std::invalid_argument("assessFit: the MTP draft cannot be measured");
                    }
                } else {
                    auto add = [has_draft](auto & into, const auto & from) {
                        if (has_draft) {
                            into.model += from.model;
                        }
                        into.context += from.context;
                        into.compute += from.compute;
                    };
                    add(breakdown.back(), measured.back());
                    for (size_t i = 0; i < draft_devices.size(); ++i) {
                        const auto target = std::find(devices.begin(), devices.end(), draft_devices[i]);
                        if (target != devices.end()) {
                            add(breakdown[size_t(target - devices.begin())], measured[i]);
                        }
                    }
                }
            }
            const auto host = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
            if (!result.contains("reason") && (!host || breakdown.size() <= devices.size())) {
                unknown("host-device-unavailable");
            }
            if (!result.contains("reason")) {
                result["status"] = status == COMMON_PARAMS_FIT_STATUS_SUCCESS ? "fits" : "does-not-fit";
                for (size_t i = 0; i < breakdown.size(); ++i) {
                    const bool             host_row = i >= devices.size();
                    auto                   device   = host_row ? host : devices[i];
                    ggml_backend_dev_props props{};
                    ggml_backend_dev_get_props(device, &props);
                    const auto & row  = breakdown[i];
                    size_t       free = row.free, total = row.total;
                    if (total == 0) {
                        ggml_backend_dev_memory(host, &free, &total);
                    }
                    const bool   unified = props.memory_unified || props.type == GGML_BACKEND_DEVICE_TYPE_CPU ||
                                           props.type == GGML_BACKEND_DEVICE_TYPE_IGPU || row.total == 0;
                    const size_t model   = host_row && mparams.load_mode == LLAMA_LOAD_MODE_MMAP ? 0 : row.model;
                    result["devices"].push_back({
                        { "id",         props.device_id ? props.device_id : props.name },
                        { "name",       props.name                                     },
                        { "unified",    unified                                        },
                        { "usedBytes",  model + row.context + row.compute              },
                        { "freeBytes",  free                                           },
                        { "totalBytes", total                                          }
                    });
                }
                result["stats"] = {
                    { "ctxSize",   cparams.n_ctx ? cparams.n_ctx : train_ctx                                     },
                    { "gpuLayers", mparams.n_gpu_layers >= 0 ? mparams.n_gpu_layers :
                                   devices.empty()           ? 0 :
                                                               int(layers + 1) }
                };
            }
        }
        const auto encoded = result.dump();
        callback(encoded.data(), encoded.size(), user);
    });
}

int qvac_fabric_server_cache(qvac_fabric_server * server,
                             const char *         key_data,
                             size_t               key_size,
                             int                  discard,
                             char *               error,
                             size_t               error_size) {
    return guarded(error, error_size, [&] {
        if (!server || !key_data || !key_size || server->cooperative) {
            throw std::invalid_argument("cacheKey must be a non-empty string");
        }
        std::shared_lock<std::shared_mutex> engine_lock(server->engine_mutex);
        const std::string                   key(key_data, key_size);
        std::unique_lock<std::mutex>        lock(server->cache_mutex);
        while (!try_cache_operation(*server, key, discard != 0)) {
            server->cache_ready.wait(lock);
        }
    });
}

namespace {
class training_host final : public qvac_training_host {
    qvac_fabric_server &              server;
    ModelMetaData                     metadata_;
    load_fit_normalization::ConfigMap config_;
    common_init_result_ptr            training;
    int64_t                           backend_;
  public:
    explicit training_host(qvac_fabric_server & engine) : server(engine), backend_(engine.backend_device) {
        metadata_.parse(server.params.model.path, "llm-llamacpp");
        for (const auto & item : server.configuration.at("config").items()) {
            config_[item.key()] = scalar(item.value());
        }
        config_.try_emplace("device", "gpu");
        config_.try_emplace("parallel", "1");
        // These configure the service's cache and bounded media reader, not model placement.
        for (auto it = config_.begin(); it != config_.end();) {
            auto key = it->first;
            std::replace(key.begin(), key.end(), '_', '-');
            if ((key.rfind("cache-", 0) == 0 && key != "cache-type-k" && key != "cache-type-v") ||
                key.rfind("spec-", 0) == 0 || key == "verbosity" || key == "image-max-megapixels" ||
                key == "openclCacheDir" || key == "backendsDir") {
                it = config_.erase(it);
            } else {
                ++it;
            }
        }
    }

    ~training_host() override {
        if (!server.context) {
            try {
                reload({});
            } catch (const std::exception & e) {
                LOG_ERR("server recovery after training failed: %s\n", e.what());
            }
        }
    }

    void prepareTraining() override { flush_caches(server); }

    void reload(const FinetuneConfigOverrides & overrides) override {
        if (server.context) {
            server.context->terminate();
        }
        if (server.worker.joinable()) {
            server.worker.join();
        }
        server.routes.reset();
        server.context.reset();
        training.reset();
        server.slots.assign(server.slots.size(), {});
        if (overrides.active) {
            auto normalized = load_fit_normalization::normalizeLoadForFit(
                server.params.model.path, config_, metadata_, overrides,
                load_fit_normalization::productionDependencies([](ggml_log_level level, const char * text, void *) {
                    common_log_add(common_log_main(), level, "%s", text);
                }));
            training = common_init_from_params(normalized.params);
            if (!training || !training->context()) {
                throw std::runtime_error("training model load failed");
            }
        } else {
            if (server.cooperative) {
                configure(server, server.configuration);
            }
            auto context = std::make_unique<server_context>();
            auto routes  = std::make_unique<server_routes>(server.params, *context);
            if (!context->qvac_load_model(server.params, server.cooperative)) {
                const auto detail = context->qvac_last_load_error();
                throw std::runtime_error(detail.empty() ? "server reload after training failed" : detail);
            }
            context->qvac_limit_slots();
            server.context = std::move(context);
            server.routes  = std::move(routes);
            start_service_inference(server);
        }
    }

    llama_context * getContext() override { return training ? training->context() : nullptr; }

    llama_model * getModel() override { return training ? training->model() : nullptr; }

    void closeFinetuneCancellationWindow() override {}

    const ModelMetaData & metadata() const override { return metadata_; }

    int64_t runtimeBackendDevice() const override { return backend_; }

    const load_fit_normalization::ConfigMap & config() const override { return config_; }
};

[[noreturn]] void invalid_finetune_type(const char * key, const char * type) {
    throw std::invalid_argument(expected_property_type(key, type));
}

template <typename T>
T read_finetune_param(const json & input, bool browser, const char * key, T fallback, bool required = false) {
    if (!browser) {
        return required ? input.at(key).get<T>() : input.value(key, fallback);
    }
    const json * item = input.contains(key) ? &input.at(key) : nullptr;
    if (!required && (item == nullptr || item->is_null())) {
        return fallback;
    }
    if constexpr (std::is_same_v<T, std::string>) {
        if (item == nullptr || !item->is_string()) {
            invalid_finetune_type(key, "string");
        }
    } else if constexpr (std::is_same_v<T, bool>) {
        if (item == nullptr || !item->is_boolean()) {
            invalid_finetune_type(key, "boolean");
        }
    } else {
        if (item == nullptr || !item->is_number()) {
            invalid_finetune_type(key, "number");
        }
        if constexpr (std::is_integral_v<T>) {
            const double number = item->get<double>();
            if (number >= double(std::numeric_limits<int64_t>::max())) {
                return static_cast<T>(std::numeric_limits<int64_t>::max());
            }
            if (number <= double(std::numeric_limits<int64_t>::min())) {
                return static_cast<T>(std::numeric_limits<int64_t>::min());
            }
            return static_cast<T>(static_cast<int64_t>(number));
        }
    }
    return item->get<T>();
}
}  // namespace

static int finetune_service(qvac_fabric_server * server, uint64_t id, const char * payload, size_t size,
                           qvac_fabric_server_event_cb callback, void * user, bool browser,
                           char * error, size_t error_size) {
    const auto status = guarded(error, error_size, [&] {
        if (!server || !callback) {
            throw std::invalid_argument("invalid finetune arguments");
        }
        if (server->cooperative && (id == 0 || !server->context || server->active_training ||
                                    !server->cooperative_jobs.empty() || !server->cooperative_cache_operations.empty())) {
            throw std::invalid_argument("Finetuning requires an idle model and a positive job id");
        }
        std::unique_lock<std::shared_mutex>        exclusive(server->engine_mutex);
        const auto                                 input = parse(payload, size);
        if (browser && !input.is_object()) {
            invalid_finetune_type("params", "object");
        }
        const auto read = [&](const char * key, auto fallback, bool required = false) {
            return read_finetune_param(input, browser, key, fallback, required);
        };
        qvac_service_compat::LlamaFinetuningParams params;
        params.outputParametersDir = read("outputParametersDir", params.outputParametersDir, true);
        params.trainDatasetDir     = read("trainDatasetDir", params.trainDatasetDir, true);
        params.numberOfEpochs      = read("numberOfEpochs", params.numberOfEpochs);
        params.learningRate        = read("learningRate", params.learningRate);
        params.evalDatasetPath     = read("evalDatasetPath", params.evalDatasetPath);
        params.contextLength       = read("contextLength", params.contextLength);
        params.microBatchSize      = read("microBatchSize", params.microBatchSize);
        params.assistantLossOnly   = read("assistantLossOnly", params.assistantLossOnly);
        params.checkpointSaveDir   = read("checkpointSaveDir", params.checkpointSaveDir);
        params.loraModules         = read("loraModules", params.loraModules);
        if (browser) {
            constexpr double int32_range = 4294967296.0;
            const auto rank = std::fmod(std::trunc(read("loraRank", double(params.loraRank))), int32_range);
            params.loraRank = static_cast<int32_t>(static_cast<uint32_t>(rank < 0 ? rank + int32_range : rank));
        } else {
            params.loraRank = read("loraRank", params.loraRank);
        }
        params.loraAlpha           = read("loraAlpha", params.loraAlpha);
        params.loraInitStd         = read("loraInitStd", params.loraInitStd);
        params.loraSeed            = read("loraSeed", params.loraSeed);
        params.chatTemplatePath    = read("chatTemplatePath", params.chatTemplatePath);
        params.checkpointSaveSteps = read("checkpointSaveSteps", params.checkpointSaveSteps);
        params.lrMin               = read("lrMin", params.lrMin);
        params.lrScheduler         = read("lrScheduler", params.lrScheduler);
        params.warmupRatio         = read("warmupRatio", params.warmupRatio);
        params.batchSize           = read("batchSize", params.batchSize);
        params.weightDecay         = read("weightDecay", params.weightDecay);
        params.warmupStepsSet      = read("warmupStepsSet", params.warmupStepsSet);
        params.warmupSteps         = read("warmupSteps", params.warmupSteps);
        params.warmupRatioSet      = read("warmupRatioSet", params.warmupRatioSet);
        params.validationSplit     = read("validationSplit", params.validationSplit);
        params.useEvalDatasetForValidation =
            read("useEvalDatasetForValidation", params.useEvalDatasetForValidation);
        if (!browser) {
            params.flashAttn = read("flashAttn", params.flashAttn);
        }

        const auto emit = [&](const char * event, std::string_view data) {
            return callback(id, event, data.data(), data.size(), user);
        };
        if (browser && emit("FinetuneControl", {}) != 0) {
            emit("JobEnded", R"({"op":"finetune","status":"PAUSED"})");
            return;
        }
        training_host  host(*server);
        LlamaFinetuner finetuner(host);
        {
            std::lock_guard<std::mutex> lock(server->mutex);
            const auto                  cancelled = server->jobs.at(id);
            server->active_training               = &finetuner;
            server->training_id                   = id;
            if (cancelled->load()) {
                finetuner.requestPause(server->pause_options.count(id) ? server->pause_options.at(id) : false);
            }
        }
        struct publication {
            qvac_fabric_server & server;
            ~publication() {
                std::lock_guard<std::mutex> lock(server.mutex);
                server.active_training = nullptr;
            }
        } registration{ *server };
        const auto request_stop = [&](int mode) {
            if (mode != 0) {
                finetuner.requestPause(mode == 2);
            }
        };
        LlamaFinetuner::ControlCallback control;
        LlamaFinetuner::CheckpointCallback checkpoint;
        if (browser) {
            control = [&] { request_stop(emit("FinetuneControl", {})); };
            checkpoint = [&](const std::filesystem::path & directory) {
                if (emit("FinetuneCheckpoint", directory.string()) != 0) {
                    throw std::runtime_error("Unable to persist finetuning checkpoint to browser storage");
                }
            };
        }
        FinetuneTerminalResult::Stats stats;
        const auto                    result   = finetuner.finetune(params, &stats, [&](const auto & progress) {
            const auto event = json({
                                        { "type",  "finetune_progress"     },
                                        { "stats",
                                         { { "is_train", progress.isTrain },
                                            { "loss", progress.loss },
                                            { "loss_uncertainty", progress.lossUncertainty },
                                            { "accuracy", progress.accuracy },
                                            { "accuracy_uncertainty", progress.accuracyUncertainty },
                                            { "global_steps", progress.globalSteps },
                                            { "current_epoch", progress.currentEpoch },
                                            { "current_batch", progress.currentBatch },
                                            { "total_batches", progress.totalBatches },
                                            { "elapsed_ms", progress.elapsedMs },
                                            { "eta_ms", progress.etaMs } } }
            })
                                   .dump();
            if (diagnostics_enabled()) {
                const auto wire = json::parse(event).at("stats");
                diagnostic("training_progress",
                           {
                               { "step",                       progress.globalSteps                    },
                               { "loss_uncertainty_finite",    std::isfinite(progress.lossUncertainty) },
                               { "loss_uncertainty_nan",       std::isnan(progress.lossUncertainty)    },
                               { "loss_uncertainty_wire_null", wire.at("loss_uncertainty").is_null()   }
                });
            }
            request_stop(emit("FinetuneProgress", event));
        }, std::move(control), std::move(checkpoint));
        json                          terminal = {
            { "op",     "finetune"                              },
            { "status", result                                  },
            { "stats",
             { { "train_loss", stats.trainLoss },
                { "train_loss_uncertainty", stats.trainLossUncertainty },
                { "val_loss", stats.valLoss },
                { "val_loss_uncertainty", stats.valLossUncertainty },
                { "train_accuracy", stats.trainAccuracy },
                { "train_accuracy_uncertainty", stats.trainAccuracyUncertainty },
                { "val_accuracy", stats.valAccuracy },
                { "val_accuracy_uncertainty", stats.valAccuracyUncertainty },
                { "learning_rate", stats.learningRate },
                { "global_steps", stats.globalSteps },
                { "epochs_completed", stats.epochsCompleted } } }
        };
        if (browser && stats.globalSteps == 0 && stats.epochsCompleted == 0) {
            terminal.erase("stats");
        }
        emit("JobEnded", terminal.dump());
    });
    if (server) {
        std::lock_guard<std::mutex> lock(server->mutex);
        server->jobs.erase(id);
        server->admissions.erase(id);
        server->pause_options.erase(id);
    }
    return status;
}

int qvac_fabric_server_finetune_ex(qvac_fabric_server * server, uint64_t id, const char * payload, size_t size,
                                   qvac_fabric_server_token_cb progress, qvac_fabric_server_token_cb terminal,
                                   void * user, char * error, size_t error_size) {
    struct native_callbacks {
        qvac_fabric_server_token_cb progress;
        qvac_fabric_server_token_cb terminal;
        void * user;
    } callbacks{ progress, terminal, user };
    const auto emit = [](uint64_t, const char * event, const char * data, size_t size, void * user) {
        const auto & callbacks = *static_cast<native_callbacks *>(user);
        const auto callback = std::strcmp(event, "JobEnded") == 0 ? callbacks.terminal : callbacks.progress;
        callback(data, size, callbacks.user);
        return 0;
    };
    return finetune_service(server, id, payload, size, progress && terminal ? +emit : nullptr,
                            &callbacks, false, error, error_size);
}

int qvac_fabric_server_finetune_cooperative(qvac_fabric_server * server, uint64_t id, const char * payload, size_t size,
                                            qvac_fabric_server_event_cb callback, void * user,
                                            char * error, size_t error_size) {
    if (!server || !server->cooperative || !callback || id == 0) {
        set_error(error, error_size, "Finetuning requires an idle model and a positive job id");
        return -2;
    }
    const int status = qvac_fabric_server_job_begin(server, id, error, error_size);
    if (status != 0) {
        return status;
    }
    return finetune_service(server, id, payload, size, callback, user, true, error, error_size);
}

int qvac_fabric_server_finetune(qvac_fabric_server *        server,
                                uint64_t                    id,
                                const char *                payload,
                                size_t                      size,
                                qvac_fabric_server_token_cb callback,
                                void *                      user,
                                char *                      error,
                                size_t                      error_size) {
    return qvac_fabric_server_finetune_ex(server, id, payload, size, callback, callback, user, error, error_size);
}
