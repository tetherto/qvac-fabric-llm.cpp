#include "ggml-backend.h"
#include "json.h"
#include "qvac-server.h"

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

using json = common_json;

static void require(bool condition, const char * message) {
    if (!condition) throw std::runtime_error(message);
}

struct result {
    qvac_fabric_server * server;
    uint64_t id;
    bool cancel;
    std::string text;
    qvac_fabric_server_stats stats{};
    int status = -1;
    char error[2048]{};
    result(qvac_fabric_server * engine, uint64_t job, bool stop) : server(engine), id(job), cancel(stop) {}
};

static void run(result & out, int predict, const std::string & key = "") {
    json payload = json::array({
        { { "type", "text" },
         { "input",
            json::array({ { { "role", "user" }, { "content", "Write a long story about a dragon." } } }).dump() },
         { "generationParams", { { "predict", predict }, { "seed", 123 }, { "temp", 0 } } } }
    });
    if (!key.empty()) {
        payload[0]["cacheKey"] = key;
    }
    const auto input = payload.dump();
    out.stats.struct_size = sizeof(out.stats);
    out.status = qvac_fabric_server_run(out.server, out.id, input.data(), input.size(), nullptr, 0,
        [](const char * data, size_t size, void * user) {
            auto & value = *static_cast<result *>(user);
            value.text.append(data, size);
            if (value.cancel) qvac_fabric_server_job_cancel(value.server, value.id);
        }, &out, &out.stats, out.error, sizeof(out.error));
}

struct streamed {
    std::string        text;
    std::vector<json>  logprobs;
    std::vector<char>  order; // 't' for text, 'l' for a logprobs entry
    qvac_fabric_server_stats stats{};
    char               error[2048]{};
    int                status = -1;
};

static void run_ex(qvac_fabric_server * server, uint64_t id, const json & messages, const json & params,
                   streamed & out, bool with_logprobs = true) {
    const auto input = json::array({
        { { "type", "text" }, { "input", messages.dump() }, { "generationParams", params } }
    }).dump();
    out.stats.struct_size = sizeof(out.stats);
    const auto text = [](const char * data, size_t size, void * user) {
        auto & value = *static_cast<streamed *>(user);
        value.text.append(data, size);
        value.order.push_back('t');
    };
    const auto logprobs = [](const char * data, size_t size, void * user) {
        auto & value = *static_cast<streamed *>(user);
        value.logprobs.push_back(json::parse(std::string(data, size)));
        value.order.push_back('l');
    };
    out.status = with_logprobs ?
        qvac_fabric_server_run_ex(server, id, input.data(), input.size(), nullptr, 0, text, logprobs, &out,
                                  &out.stats, out.error, sizeof(out.error)) :
        qvac_fabric_server_run(server, id, input.data(), input.size(), nullptr, 0, text, &out, &out.stats,
                               out.error, sizeof(out.error));
}

int main(int argc, char ** argv) try {
    require(qvac_fabric_server_abi() == 2, "wrong service ABI");
    char error[2048]{};
    require(!qvac_fabric_server_create("{", 1, error, sizeof(error)), "malformed JSON accepted");
    require(error[0] != '\0', "missing error");
    require(argc == 3, "usage: test-qvac-server-service model.gguf backends-dir");
    ggml_backend_load_all_from_path(argv[2]);
    const auto config = json({
                                 { "path",   argv[1]                 },
                                 { "config",
                                  { { "device", "cpu" },
                                     { "ctx_size", "2048" },
                                     { "parallel", "2" },
                                     { "batch-size", "8" },
                                     { "threads", "2" },
                                     { "chat-template", "chatml" } } }
    })
                            .dump();
    std::unique_ptr<qvac_fabric_server, decltype(&qvac_fabric_server_destroy)> server(
        qvac_fabric_server_create(config.data(), config.size(), error, sizeof(error)), qvac_fabric_server_destroy);
    require(bool(server), error);
    int64_t tokens = 0;
    const std::string count = R"({"text":"Once upon a time"})";
    require(qvac_fabric_server_count_tokens(server.get(), count.data(), count.size(), &tokens, error, sizeof(error)) == 0, error);
    require(tokens > 0, "token count is zero");
    result first{server.get(), 1, false};
    require(qvac_fabric_server_job_begin(server.get(), first.id, error, sizeof(error)) == 0, error);
    require(qvac_fabric_server_job_begin(server.get(), first.id, error, sizeof(error)) != 0, "duplicate ID accepted");
    run(first, 24);
    require(first.status == 0, first.error);
    require(!first.text.empty() && first.stats.generated_tokens > 0, "empty generation or missing usage");
    require(first.stats.tokens_per_second > 0 && first.stats.prompt_tokens_per_second > 0, "missing server timing metrics");
    const double prefill_ms = 1000.0 * first.stats.prompt_tokens / first.stats.prompt_tokens_per_second;
    require(std::abs(first.stats.ttft_ms - prefill_ms) < 1e-6, "TTFT and prefill TPS use different work clocks");
    result repeat{server.get(), 2, false};
    require(qvac_fabric_server_job_begin(server.get(), repeat.id, error, sizeof(error)) == 0, error);
    run(repeat, 24);
    require(repeat.status == 0, repeat.error);
    require(first.text == repeat.text, "seeded generation differs");
    result prefill{server.get(), 6, false};
    require(qvac_fabric_server_job_begin(server.get(), prefill.id, error, sizeof(error)) == 0, error);
    run(prefill, 0);
    require(prefill.status == 0, prefill.error);
    require(prefill.text.empty() && prefill.stats.generated_tokens == 0, "prefill sampled a token");
    {
        const json question = json::array({ { { "role", "user" }, { "content", "Name three colors." } } });
        uint64_t   next_id  = 100;
        const auto start    = [&](streamed & out, const json & messages, const json & params, bool with_logprobs = true) {
            const auto id = next_id++;
            require(qvac_fabric_server_job_begin(server.get(), id, error, sizeof(error)) == 0, error);
            run_ex(server.get(), id, messages, params, out, with_logprobs);
        };
        streamed plain;
        start(plain, question, { { "predict", 6 }, { "seed", 123 }, { "temp", 0 } });
        require(plain.status == 0, plain.error);
        require(plain.logprobs.empty(), "logprobs without top_logprobs");
        streamed scored;
        start(scored, question, { { "predict", 6 }, { "seed", 123 }, { "temp", 0 }, { "top_logprobs", 5 } });
        require(scored.status == 0, scored.error);
        require(scored.text == plain.text, "top_logprobs changed the generated text");
        require(int64_t(scored.logprobs.size()) == scored.stats.generated_tokens,
                "one logprobs entry per generated token");
        require(!scored.order.empty() && scored.order.front() == 'l', "a token's entry precedes its text");
        std::string joined;
        for (const auto & entry : scored.logprobs) {
            require(entry.at("type").get<std::string>() == "token_logprobs", "entry type");
            const auto & top = entry.at("topLogprobs");
            require(top.size() == 5, "top_logprobs entries");
            require(top.at(0).at("id").get<int>() == entry.at("id").get<int>(), "temperature 0 picks the top token");
            require(top.at(0).at("logprob").get<double>() == entry.at("logprob").get<double>(), "sampled logprob");
            double total = 0;
            for (size_t i = 0; i < top.size(); ++i) {
                const double logprob = top.at(i).at("logprob").get<double>();
                require(logprob <= 0, "logprob above zero");
                require(i == 0 || logprob <= top.at(i - 1).at("logprob").get<double>(), "top entries are not sorted");
                total += std::exp(logprob);
            }
            require(total <= 1 + 1e-5, "top probabilities exceed one");
            joined += entry.at("text").get<std::string>();
        }
        require(joined.rfind(scored.text, 0) == 0, "entry texts hold the output");
        streamed refused;
        start(refused, question, { { "predict", 2 }, { "top_logprobs", 5 } }, false);
        require(refused.status != 0 && std::string(refused.error).find("top_logprobs") != std::string::npos,
                "top_logprobs accepted without a logprobs callback");
        streamed range;
        start(range, question, { { "predict", 2 }, { "top_logprobs", 51 } });
        require(range.status != 0 && std::string(range.error).find("from 1 to 50") != std::string::npos,
                "top_logprobs above 50 accepted");
        const json kept = json::array({
            { { "role", "user" },      { "content", "Count from one to ten in words." } },
            { { "role", "assistant" }, { "content", "one, two, three," } }
        });
        streamed continued;
        start(continued, kept, { { "predict", 4 }, { "seed", 123 }, { "temp", 0 }, { "continue_final_message", true } });
        require(continued.status == 0, continued.error);
        require(!continued.text.empty() && continued.text.find("one") == std::string::npos,
                "continuation repeated the kept text");
        streamed wrong_type;
        start(wrong_type, kept, { { "predict", 2 }, { "continue_final_message", "yes" } });
        require(wrong_type.status != 0, "non-boolean continue_final_message accepted");
    }
    result cancelled{server.get(), 3, true};
    result peer{server.get(), 4, false};
    require(qvac_fabric_server_job_begin(server.get(), cancelled.id, error, sizeof(error)) == 0, error);
    require(qvac_fabric_server_job_begin(server.get(), peer.id, error, sizeof(error)) == 0, error);
    std::thread a([&] { run(cancelled, 128); });
    std::thread b([&] { run(peer, 32); });
    a.join(); b.join();
    require(cancelled.status == 0, cancelled.error);
    require(peer.status == 0 && !peer.text.empty(), peer.error);
    require(peer.stats.generated_tokens > 0, "cancelling one job stopped its peer");
    result pre_cancel{server.get(), 5, false};
    require(qvac_fabric_server_job_begin(server.get(), pre_cancel.id, error, sizeof(error)) == 0, error);
    qvac_fabric_server_job_cancel(server.get(), pre_cancel.id);
    run(pre_cancel, 24);
    require(pre_cancel.status == 0 && pre_cancel.text.empty(), "cancel-before-run generated text");
    const auto cache_path =
        std::filesystem::temp_directory_path() /
        ("qvac-service-test-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()) + ".bin");

    struct cleanup {
        std::filesystem::path path;

        ~cleanup() {
            std::error_code ec;
            std::filesystem::remove(path, ec);
        }
    } remove_cache{ cache_path };

    const auto key = cache_path.string();
    result     cached{ server.get(), 7, false };
    require(qvac_fabric_server_job_begin(server.get(), cached.id, error, sizeof(error)) == 0, error);
    run(cached, 24, key);
    require(cached.status == 0, cached.error);
    require(qvac_fabric_server_cache(server.get(), key.data(), key.size(), 0, error, sizeof(error)) == 0, error);
    {
        std::ifstream file(cache_path, std::ios::binary);
        uint32_t      words[4]{};
        file.read(reinterpret_cast<char *>(words), sizeof(words));
        require(bool(file) && words[3] == 0x514c4447, "cacheKey did not retain the published QLDG manifest format");
    }
    require(qvac_fabric_server_cache(server.get(), key.data(), key.size(), 1, error, sizeof(error)) == 0, error);
    result restored{ server.get(), 8, false };
    require(qvac_fabric_server_job_begin(server.get(), restored.id, error, sizeof(error)) == 0, error);
    run(restored, 24, key);
    require(restored.status == 0, restored.error);
    require(restored.text == cached.text, "cache restore changed seeded generation");
    require(restored.stats.cached_tokens > restored.stats.prompt_tokens + restored.stats.generated_tokens,
            "saved cache prefix was not reused");
    require(qvac_fabric_server_cache(server.get(), key.data(), key.size(), 1, error, sizeof(error)) == 0, error);
    std::filesystem::resize_file(cache_path, std::filesystem::file_size(cache_path) / 2);
    result corrupt{ server.get(), 9, false };
    require(qvac_fabric_server_job_begin(server.get(), corrupt.id, error, sizeof(error)) == 0, error);
    run(corrupt, 24, key);
    require(corrupt.status != 0, "truncated cache was accepted");
    std::printf("PASS: token count, streaming, stats, seeded repeat, token logprobs, continuation, concurrent targeted cancel, cancel-before-run, cleanup\n");
    return 0;
} catch (const std::exception & e) {
    std::fprintf(stderr, "FAIL: %s\n", e.what());
    return 1;
}
