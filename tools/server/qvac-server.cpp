#include "qvac-server.h"
#include "server-context.h"
#include "common.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstring>
#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <thread>

struct qvac_fabric_server {
    common_params params;
    server_context context;
    std::unique_ptr<server_routes> routes;
    std::thread worker;
    std::mutex mutex;
    std::map<uint64_t, std::shared_ptr<std::atomic<bool>>> jobs;
    int backend_device = 0;

    ~qvac_fabric_server() {
        context.terminate();
        if (worker.joinable()) worker.join();
    }
};

namespace {
void set_error(char * error, size_t size, const char * message) {
    if (error && size) {
        const size_t n = std::min(size - 1, std::strlen(message));
        std::memcpy(error, message, n);
        error[n] = '\0';
    }
}

template<typename F> int guarded(char * error, size_t size, F && fn) noexcept {
    set_error(error, size, "");
    try { fn(); return 0; }
    catch (const std::exception & e) { set_error(error, size, e.what()); }
    catch (...) { set_error(error, size, "unknown Fabric server error"); }
    return -1;
}

json parse(const char * input, size_t size) {
    if (!input) throw std::invalid_argument("null JSON input");
    return json::parse(std::string(input, size));
}

std::string scalar(const json & value) {
    return value.is_string() ? value.get<std::string>() : value.dump();
}

int integer(const std::string & value, int low, int high) {
    size_t end = 0;
    const int n = std::stoi(value, &end);
    if (end != value.size() || n < low || n > high) throw std::invalid_argument("integer out of range: " + value);
    return n;
}

float number(const std::string & value) {
    size_t end = 0;
    const float n = std::stof(value, &end);
    if (end != value.size() || !std::isfinite(n)) throw std::invalid_argument("invalid number: " + value);
    return n;
}

void configure(qvac_fabric_server & server, const json & config) {
    auto & p = server.params;
    p.model.path = config.at("path").get<std::string>();
    if (p.model.path.empty()) throw std::invalid_argument("model path is empty");
    if (config.contains("projectionPath") && scalar(config.at("projectionPath")) != "") {
        throw std::invalid_argument("server PoC: multimodal inference is not implemented");
    }
    p.n_ctx = 4096;
    p.n_predict = 128;
    p.fit_params = false;
    p.reasoning_format = COMMON_REASONING_FORMAT_NONE;
    p.sleep_idle_seconds = -1;
    const json options = config.at("config");
    if (!options.is_object()) throw std::invalid_argument("config must be an object");
    for (const auto & item : options.items()) {
        std::string key = item.key();
        std::replace(key.begin(), key.end(), '_', '-');
        const std::string value = scalar(item.value());
        if (key == "ctx-size") p.n_ctx = integer(value, 1, INT32_MAX);
        else if (key == "predict") p.n_predict = integer(value, -1, INT32_MAX);
        else if (key == "parallel") p.n_parallel = integer(value, 1, 256);
        else if (key == "batch-size") p.n_batch = integer(value, 1, INT32_MAX);
        else if (key == "ubatch-size") p.n_ubatch = integer(value, 1, INT32_MAX);
        else if (key == "threads") p.cpuparams.n_threads = integer(value, 1, 1024);
        else if (key == "threads-batch") p.cpuparams_batch.n_threads = integer(value, 1, 1024);
        else if (key == "gpu-layers") p.n_gpu_layers = integer(value, -2, INT32_MAX);
        else if (key == "temp") p.sampling.temp = number(value);
        else if (key == "top-p") p.sampling.top_p = number(value);
        else if (key == "top-k") p.sampling.top_k = integer(value, 0, INT32_MAX);
        else if (key == "seed") p.sampling.seed = static_cast<uint32_t>(integer(value, 0, INT32_MAX));
        else if (key == "verbosity") p.verbosity = integer(value, 0, 5);
        else if (key == "device") {
            if (value == "cpu") { p.devices = { nullptr }; p.n_gpu_layers = 0; }
            else if (value != "gpu" && value != "auto") throw std::invalid_argument("server PoC: unsupported device");
        } else if (key == "backend" && value == "auto") {
        } else if (key == "chat-template") p.chat_template = value;
        else throw std::invalid_argument("server PoC: unsupported load option: " + item.key());
    }
    if (p.n_ctx < p.n_parallel) throw std::invalid_argument("ctx_size must provide at least one token per slot");
    if (p.devices.size() == 1 && p.devices[0] == nullptr) p.n_gpu_layers = 0;
    postprocess_cpu_params(p.cpuparams, nullptr);
    postprocess_cpu_params(p.cpuparams_batch, &p.cpuparams);
}

json chat_body(const json & input) {
    if (!input.is_array() || input.size() != 1 || input.at(0).at("type").get<std::string>() != "text") {
        throw std::invalid_argument("server PoC: expected one text input; batch and media are not implemented");
    }
    const json & text = input.at(0);
    for (const char * key : {"cacheKey", "baseCacheKey"}) {
        if (text.contains(key)) throw std::invalid_argument(std::string("server PoC: ") + key + " is not implemented");
    }
    if (json_value(text, "prefill", false) || json_value(text, "ephemeral", false)) {
        throw std::invalid_argument("server PoC: prefill and persistent sessions are not implemented");
    }
    json messages = json::parse(text.at("input").get<std::string>());
    if (!messages.is_array() || messages.empty()) throw std::invalid_argument("history must be a nonempty array");
    for (const auto & message : messages) {
        const auto role = message.at("role").get<std::string>();
        if ((role != "system" && role != "user" && role != "assistant") || !message.at("content").is_string()) {
            throw std::invalid_argument("server PoC: only system/user/assistant text messages are implemented");
        }
        for (const auto & field : message.items()) {
            if (field.key() != "role" && field.key() != "content") throw std::invalid_argument("server PoC: unsupported message field: " + field.key());
        }
    }
    json body = {{"messages", messages}, {"stream", true}, {"reasoning_format", "none"}, {"stream_options", {{"include_usage", true}}}};
    if (text.contains("generationParams")) {
        for (const auto & item : text.at("generationParams").items()) {
            const std::string key = item.key();
            if (key == "predict") body["max_tokens"] = item.value();
            else if (key == "temp") body["temperature"] = item.value();
            else if (key == "seed" || key == "top_p" || key == "top_k" || key == "frequency_penalty" || key == "presence_penalty" || key == "repeat_penalty") body[key] = item.value();
            else throw std::invalid_argument("server PoC: unsupported generation option: " + key);
        }
    }
    return body;
}

server_http_req request(const json & body, const std::function<bool()> & stop) {
    server_http_req req{{}, {}, "", "", body.dump(), {}, stop};
    return req;
}

void check_response(const server_http_res & response) {
    if (response.status != 200) throw std::runtime_error(response.data);
}
}

uint32_t qvac_fabric_server_abi(void) { return 1; }

qvac_fabric_server * qvac_fabric_server_create(const char * config, size_t size, char * error, size_t error_size) {
    std::unique_ptr<qvac_fabric_server> result;
    const int status = guarded(error, error_size, [&] {
        result = std::make_unique<qvac_fabric_server>();
        configure(*result, parse(config, size));
        static std::once_flag init;
        std::call_once(init, [] { llama_backend_init(); });
        result->routes = std::make_unique<server_routes>(result->params, result->context);
        if (!result->context.load_model(result->params)) throw std::runtime_error("server model load failed");
        result->routes->update_meta(result->context);
        result->backend_device = result->params.n_gpu_layers != 0 && llama_supports_gpu_offload() ? 1 : 0;
        auto * engine = result.get();
        result->worker = std::thread([engine] { engine->context.start_loop(); });
    });
    if (status != 0) result.reset();
    return result.release();
}

void qvac_fabric_server_destroy(qvac_fabric_server * server) { delete server; }

int qvac_fabric_server_job_begin(qvac_fabric_server * server, uint64_t id, char * error, size_t error_size) {
    return guarded(error, error_size, [&] {
        if (!server) throw std::invalid_argument("null server");
        std::lock_guard<std::mutex> lock(server->mutex);
        if (!server->jobs.emplace(id, std::make_shared<std::atomic<bool>>(false)).second) throw std::invalid_argument("job ID is already live");
    });
}

void qvac_fabric_server_job_cancel(qvac_fabric_server * server, uint64_t id) {
    if (!server) return;
    std::lock_guard<std::mutex> lock(server->mutex);
    const auto found = server->jobs.find(id);
    if (found != server->jobs.end()) found->second->store(true);
}

void qvac_fabric_server_cancel_all(qvac_fabric_server * server) {
    if (!server) return;
    std::lock_guard<std::mutex> lock(server->mutex);
    for (const auto & job : server->jobs) job.second->store(true);
}

int qvac_fabric_server_run(qvac_fabric_server * server, uint64_t id, const char * payload, size_t size,
        qvac_fabric_server_token_cb token, void * user, qvac_fabric_server_stats * stats, char * error, size_t error_size) {
    const int status = guarded(error, error_size, [&] {
        if (!server || !token || !stats || stats->struct_size != sizeof(*stats)) throw std::invalid_argument("invalid run arguments or stats ABI");
        std::shared_ptr<std::atomic<bool>> cancelled;
        { std::lock_guard<std::mutex> lock(server->mutex); cancelled = server->jobs.at(id); }
        *stats = {};
        stats->struct_size = sizeof(*stats);
        stats->backend_device = server->backend_device;
        const auto start = std::chrono::steady_clock::now();
        bool first = true;
        const std::function<bool()> stop = [cancelled] { return cancelled->load(); };
        if (stop()) return;
        const auto req = request(chat_body(parse(payload, size)), stop);
        auto response = server->routes->post_chat_completions(req);
        check_response(*response);
        auto consume = [&](const std::string & chunk) {
            size_t pos = 0;
            while (pos < chunk.size()) {
                const size_t end = chunk.find('\n', pos);
                const std::string line = chunk.substr(pos, end == std::string::npos ? end : end - pos);
                pos = end == std::string::npos ? chunk.size() : end + 1;
                if (line.compare(0, 6, "data: ") != 0 || line == "data: [DONE]") continue;
                const json event = json::parse(line.substr(6));
                if (event.contains("error")) throw std::runtime_error(event.at("error").dump());
                if (event.contains("usage")) {
                    const json & usage = event.at("usage");
                    stats->prompt_tokens = json_value(usage, "prompt_tokens", int64_t(0));
                    stats->generated_tokens = json_value(usage, "completion_tokens", int64_t(0));
                    if (usage.contains("prompt_tokens_details")) stats->cached_tokens = json_value(usage.at("prompt_tokens_details"), "cached_tokens", int64_t(0));
                }
                if (event.contains("timings")) {
                    stats->tokens_per_second = json_value(event.at("timings"), "predicted_per_second", 0.0);
                    stats->prompt_tokens_per_second = json_value(event.at("timings"), "prompt_per_second", 0.0);
                }
                if (!event.contains("choices")) continue;
                for (const auto & choice : event.at("choices")) {
                    if (!choice.contains("delta")) continue;
                    const json & delta = choice.at("delta");
                    if (!delta.contains("content") || !delta.at("content").is_string()) continue;
                    const auto text = delta.at("content").get<std::string>();
                    if (text.empty()) continue;
                    if (first) {
                        stats->ttft_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
                        first = false;
                    }
                    token(text.data(), text.size(), user);
                }
            }
        };
        if (response->is_stream()) {
            std::string chunk;
            bool more;
            do { chunk.clear(); more = response->next(chunk); consume(chunk); } while (more && !stop());
        } else if (!stop()) {
            throw std::runtime_error("server did not return a completion stream: " + response->data);
        }
        response->on_complete();
    });
    if (server) { std::lock_guard<std::mutex> lock(server->mutex); server->jobs.erase(id); }
    return status;
}

int qvac_fabric_server_count_tokens(qvac_fabric_server * server, const char * payload, size_t size, int64_t * count, char * error, size_t error_size) {
    return guarded(error, error_size, [&] {
        if (!server || !count) throw std::invalid_argument("invalid token count arguments");
        const json input = parse(payload, size);
        const std::function<bool()> stop = [] { return false; };
        if (input.contains("tools") && !json::parse(input.at("tools").get<std::string>()).empty()) {
            throw std::invalid_argument("server PoC: tool token counting is not implemented");
        }
        server_http_res_ptr response;
        if (input.contains("history")) {
            json messages = json::parse(input.at("history").get<std::string>());
            if (input.contains("text")) messages.push_back({{"role", "user"}, {"content", input.at("text")}});
            const json body = chat_body(json::array({{{"type", "text"}, {"input", messages.dump()}}}));
            auto req = request(body, stop);
            response = server->routes->post_chat_completions_tok(req);
        } else {
            auto req = request({{"content", input.at("text")}, {"add_special", false}}, stop);
            response = server->routes->post_tokenize(req);
        }
        check_response(*response);
        const json result = json::parse(response->data);
        *count = input.contains("history") ? result.at("input_tokens").get<int64_t>() : int64_t(result.at("tokens").size());
    });
}
