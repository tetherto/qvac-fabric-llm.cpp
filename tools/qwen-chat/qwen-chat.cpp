#include "qwen_chat_terminal.h"
#include "session.h"

#ifdef __APPLE__
#include <libproc.h>
#endif
#include <sys/resource.h>

#include <charconv>
#include <chrono>
#include <clocale>
#include <fstream>
#include <csignal>
#include <iomanip>

namespace qwen_chat {

namespace fs = std::filesystem;
constexpr uint64_t mib = 1024 * 1024;

using clock_type                       = std::chrono::steady_clock;
volatile std::sig_atomic_t interrupted = 0;

void interrupt(int) {
    interrupted = 1;
}

double seconds_since(clock_type::time_point start) {
    return std::chrono::duration<double>(clock_type::now() - start).count();
}

double process_seconds() {
    struct rusage usage{};
    require(getrusage(RUSAGE_SELF, &usage) == 0, "Read CPU time");
    return usage.ru_utime.tv_sec + usage.ru_stime.tv_sec + (usage.ru_utime.tv_usec + usage.ru_stime.tv_usec) / 1000000.0;
}

struct chat_options {
    fs::path                   model;
    fs::path                   metrics_path;
    std::optional<std::string> prompt;
    std::optional<int>         max_tokens;
    std::string                backend      = "stream";
    int                        cache_mib    = 8192;
    int                        context      = 4096;
    std::optional<int>         max_context;
    int                        threads      = 4;
    int                        metal_layers = 2;
    bool                       verbose      = false;
    bool                       help         = false;

    int gpu_layers() const {
        if (backend == "stream") {
            return -2;
        }
        return backend == "metal" ? metal_layers : 0;
    }
};

int option_int(std::string_view value) {
    int        number = 0;
    const auto parsed = std::from_chars(value.data(), value.data() + value.size(), number);
    require(parsed.ec == std::errc{} && parsed.ptr == value.data() + value.size(), "Expected a numeric option value");
    return number;
}

chat_options options(int argc, char ** argv) {
    chat_options opts;
    for (int i = 1; i < argc; ++i) {
        const std::string_view flag = argv[i];
        if (flag == "--help" || flag == "-h") {
            opts.help = true;
            return opts;
        }
        if (flag == "--verbose") {
            opts.verbose = true;
            continue;
        }
        require(++i < argc, "A command-line option is missing its value");
        const std::string_view value = argv[i];
        if (flag == "--prompt") {
            opts.prompt = value;
        } else if (flag == "--max-tokens") {
            opts.max_tokens = option_int(value);
        } else if (flag == "--context") {
            opts.context = option_int(value);
        } else if (flag == "--max-context") {
            opts.max_context = option_int(value);
        } else if (flag == "--cache-mib") {
            opts.cache_mib = option_int(value);
        } else if (flag == "--threads") {
            opts.threads = option_int(value);
        } else if (flag == "--metrics-jsonl") {
            opts.metrics_path = value;
        } else if (flag == "--model") {
            opts.model = value;
        } else if (flag == "--backend") {
            opts.backend = value;
        } else if (flag == "--metal-layers") {
            opts.metal_layers = option_int(value);
        } else {
            throw std::invalid_argument("Unknown option " + std::string(flag));
        }
    }
    require(!opts.model.empty(), "Choose a Qwen4 GGUF with --model");
    opts.model = fs::absolute(opts.model).lexically_normal();
    require(opts.backend == "stream" || opts.backend == "cpu" || opts.backend == "metal", "Choose stream, cpu or metal");
    require(opts.context >= 128 && opts.threads > 0 && opts.cache_mib >= 0 &&
                (!opts.max_tokens || *opts.max_tokens > 0),
            "Use positive threads and output limits, an initial context of at least 128, and a nonnegative cache budget");
    require(!opts.max_context || *opts.max_context >= opts.context, "--max-context must be at least --context");
    require(opts.backend != "stream" || opts.cache_mib > 0, "Native GPU streaming requires a positive --cache-mib");
    require(opts.metal_layers >= 1, "--metal-layers must be positive");
    return opts;
}

void print_help() {
    std::cout << "Native C++ Qwen4 terminal chat\n\n"
                 "  --model PATH         Path to the Qwen4 GGUF\n"
                 "  --backend MODE       Fabric streaming GPU, CPU mmap, or Metal (stream, cpu, metal)\n"
                 "  --metal-layers N     Layers to offload with --backend metal (default 2)\n"
                 "  --threads N          CPU inference threads (default 4)\n"
                 "  --context N          Initial context capacity (default 4096 tokens)\n"
                 "  --max-context N      Context growth limit (default at least 8192 tokens)\n"
                 "  --cache-mib N        Expert cache budget (default 8192 MiB)\n"
                 "  --max-tokens N       Optional per-response cap\n"
                 "  --verbose            Show Fabric diagnostics\n"
                 "  --prompt TEXT        Run one turn and exit\n"
                 "  --metrics-jsonl PATH Append per-turn metrics without chat text\n";
}

struct runtime_snapshot {
    llama_moe_cache_stats experts{};
    std::optional<uint64_t> rss;
    std::optional<uint64_t> footprint;
    std::optional<uint64_t> ssd;
};

void read_process_metrics(runtime_snapshot & snapshot) {
#ifdef __APPLE__
    rusage_info_v2 usage{};
    if (proc_pid_rusage(getpid(), RUSAGE_INFO_V2, reinterpret_cast<rusage_info_t *>(&usage)) == 0) {
        snapshot.rss = usage.ri_resident_size;
        snapshot.footprint = usage.ri_phys_footprint;
        snapshot.ssd = usage.ri_diskio_bytesread;
    }
#elif defined(__linux__)
    uint64_t size, resident;
    const long page_size = sysconf(_SC_PAGESIZE);
    if (page_size > 0 && std::ifstream("/proc/self/statm") >> size >> resident) {
        snapshot.rss = resident * static_cast<uint64_t>(page_size);
    }
    std::ifstream io("/proc/self/io");
    for (std::string key; io >> key >> size;) {
        if (key == "read_bytes:") {
            snapshot.ssd = size;
            break;
        }
    }
#else
    (void) snapshot;
#endif
}

class chat_engine {
  public:
    explicit chat_engine(const chat_options & opts)
        : context(opts.context), budget(opts.backend == "stream" ? uint64_t(opts.cache_mib) * mib : 0) {
        const auto start = clock_type::now();
        ggml_backend_dev_t device = nullptr;
        if (opts.backend == "metal") {
            device = ggml_backend_dev_by_name("MTL0");
            require(device != nullptr, "The runtime does not expose the MTL0 Metal device");
        } else if (opts.backend == "stream") {
            require(llama_supports_gpu_offload(), "Native streaming requires a Fabric GPU backend. Use --backend cpu for mmap inference.");
            require(budget <= SIZE_MAX, "Expert cache budget is too large for this platform");
        }
        session = std::make_unique<inference_session>(opts.model, context, opts.threads, opts.gpu_layers(), budget, device);
        const int trained_context = session->context_limit();
        max_context = std::min(opts.max_context.value_or(std::max(context, 8192)), trained_context);
        require(context <= max_context, "The initial context exceeds the model's context limit");
        load_seconds = seconds_since(start);
        threads = session->threads();
    }

    std::vector<int32_t> tokenize(const std::string & text, bool first = false, bool special = false) const {
        require(text.find('\0') == std::string::npos, "The chat input contains a NUL character");
        const auto required = session->tokenize(text, nullptr, 0, first, special);
        if (!required) {
            return {};
        }
        require(required < 0 && required != std::numeric_limits<int32_t>::min(), "Cannot measure chat input tokens");
        std::vector<int32_t> tokens(-required);
        const auto           count = session->tokenize(text, tokens.data(), static_cast<int>(tokens.size()), first, special);
        require(count >= 0, "Cannot tokenize chat input");
        tokens.resize(count);
        return tokens;
    }

    int32_t predict(std::span<const int32_t> tokens, int32_t position) {
        return session->predict(tokens, position);
    }

    std::string piece(int32_t token) const {
        std::string buffer(256, '\0');
        auto        size = session->piece(token, buffer.data(), static_cast<int32_t>(buffer.size()));
        if (size < 0) {
            buffer.resize(-size);
            size = session->piece(token, buffer.data(), static_cast<int32_t>(buffer.size()));
        }
        require(size >= 0, "Cannot read a generated token");
        buffer.resize(size);
        return buffer;
    }

    bool end(int32_t token) const {
        return session->is_eog(token);
    }

    void reset() {
        session->reset();
    }

    bool ensure_context(int required, int position) {
        if (required <= context) {
            return true;
        }
        if (required > max_context) {
            return false;
        }
        const auto doubled = std::min<int64_t>(int64_t(context) * 2, max_context);
        const auto target = std::max(required, static_cast<int>(doubled));
        try {
            if (!session->grow_context(target, position > 0)) {
                return false;
            }
        } catch (const std::bad_alloc &) {
            return false;
        }
        context = target;
        return true;
    }

    runtime_snapshot snapshot() const {
        runtime_snapshot result;
        result.experts = session->stats();
        read_process_metrics(result);
        return result;
    }

    int            context;
    int            max_context = 0;
    const uint64_t budget;
    double       load_seconds = 0;
    int          threads      = 0;

  private:
    std::unique_ptr<inference_session> session;
};

void sample(Metrics & metrics, const runtime_snapshot & before, const runtime_snapshot & now, clock_type::time_point start, double cpu_start, int position) {
    metrics.wall_seconds     = seconds_since(start);
    metrics.cpu_seconds      = process_seconds() - cpu_start;
    metrics.position         = position;
    metrics.rss = now.rss;
    metrics.footprint = now.footprint;
    if (now.footprint) {
        metrics.peak_footprint = std::max(metrics.peak_footprint.value_or(0), *now.footprint);
    }
    metrics.cache = now.experts.cache_bytes;
    if (before.ssd && now.ssd && *now.ssd >= *before.ssd) {
        metrics.ssd = *now.ssd - *before.ssd;
    }
    metrics.cache_fill = now.experts.cache_fill_bytes - before.experts.cache_fill_bytes;
    metrics.direct_read = now.experts.direct_read_bytes - before.experts.direct_read_bytes;
    metrics.direct_io = now.experts.direct_io;
    metrics.hits = now.experts.hits - before.experts.hits;
    metrics.misses = now.experts.misses - before.experts.misses;
}

struct chat_turn {
    std::string response;
    Metrics     metrics;
};

struct turn_progress {
    chat_engine &          engine;
    terminal_view &        terminal;
    runtime_snapshot       baseline;
    clock_type::time_point start;
    double                 cpu_start;

    void publish(chat_turn & turn, int position) const {
        turn.metrics.context = engine.context;
        sample(turn.metrics, baseline, engine.snapshot(), start, cpu_start, position);
        terminal.show(turn.response, turn.metrics);
    }
};

class conversation {
  public:
    conversation(chat_engine & engine, double preparation) : engine(engine), preparation(preparation) {}

    void reset() {
        engine.reset();
        position = 0;
        pending.reset();
    }

    chat_turn answer(const std::string & message, std::optional<int> maximum, terminal_view & terminal) {
        interrupted          = 0;
        const auto start     = clock_type::now();
        const auto cpu_start = process_seconds();
        const auto tokens    = encode_prompt(message);
        const turn_progress progress{ engine, terminal, engine.snapshot(), start, cpu_start };
        if (tokens.size() > static_cast<size_t>(engine.max_context - position) ||
            !engine.ensure_context(position + static_cast<int>(tokens.size()), position)) {
            throw std::invalid_argument("The prompt does not fit. Use /reset or a larger --max-context.");
        }
        chat_turn           turn;
        auto &              metrics = turn.metrics;
        metrics.context             = engine.context;
        metrics.threads             = engine.threads;
        metrics.budget              = engine.budget;
        metrics.setup_seconds       = preparation;
        metrics.model_load_seconds  = engine.load_seconds;
        progress.publish(turn, position);
        pending.reset();
        const auto prediction = prefill(tokens, turn, progress);
        if (!interrupted) {
            decode(prediction, maximum, turn, progress);
        }
        if (interrupted) {
            metrics.status = "Interrupted · context reset";
            reset();
        }
        metrics.context = engine.context;
        sample(metrics, progress.baseline, engine.snapshot(), start, cpu_start, position);
        return turn;
    }

  private:
    int32_t prefill(const std::vector<int32_t> & tokens, chat_turn & turn, const turn_progress & progress) {
        int32_t prediction = 0;
        for (auto remaining = std::span(tokens); !remaining.empty() && !interrupted;) {
            const auto count = std::min<size_t>(remaining.size(), inference_session::batch_size);
            const auto step = clock_type::now();
            prediction = engine.predict(remaining.first(count), position);
            position += count;
            remaining = remaining.subspan(count);
            turn.metrics.prefill_seconds += seconds_since(step);
            turn.metrics.prefill += count;
            progress.publish(turn, position);
        }
        return prediction;
    }

    void decode(int32_t prediction, std::optional<int> maximum, chat_turn & turn, const turn_progress & progress) {
        auto & metrics = turn.metrics;
        metrics.status = "Decoding";
        while (!interrupted) {
            if (engine.end(prediction)) {
                metrics.status = "End of response";
                break;
            }
            if (!metrics.first) {
                metrics.first = seconds_since(progress.start);
            }
            turn.response += engine.piece(prediction);
            ++metrics.output;
            pending = prediction;
            progress.publish(turn, position);
            if (maximum && metrics.output >= *maximum) {
                metrics.status = "Token limit";
                break;
            }
            if (interrupted) {
                break;
            }
            const auto step = clock_type::now();
            if (position == engine.max_context || !engine.ensure_context(position + 1, position)) {
                metrics.status = position == engine.max_context ? "Context limit · response incomplete" :
                    "Context growth failed · response incomplete";
                break;
            }
            prediction      = engine.predict(std::span(&prediction, 1), position++);
            pending.reset();
            ++metrics.decode_steps;
            const auto elapsed = seconds_since(step);
            metrics.decode_seconds += elapsed;
            if (!engine.end(prediction)) {
                metrics.visible_decode_seconds += elapsed;
            }
        }
    }

    std::vector<int32_t> encode_prompt(const std::string & message) const {
        const auto prefix = position == 0 ? "<|im_start|>user\n" : "<|im_end|>\n<|im_start|>user\n";
        const auto suffix = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";
        auto       input  = engine.tokenize(prefix, position == 0, true);
        if (pending) {
            input.insert(input.begin(), *pending);
        }
        const auto body = engine.tokenize(message);
        input.insert(input.end(), body.begin(), body.end());
        const auto end = engine.tokenize(suffix, false, true);
        input.insert(input.end(), end.begin(), end.end());
        return input;
    }

    chat_engine &          engine;
    double                 preparation;
    int32_t                position = 0;
    std::optional<int32_t> pending;
};

void json_string(std::ostream & output, std::string_view text) {
    output << '"';
    for (unsigned char ch : text) {
        if (ch == '"' || ch == '\\') {
            output << '\\' << ch;
        } else if (ch < 32) {
            output << formatted("\\u%04x", static_cast<unsigned>(ch));
        } else {
            output << ch;
        }
    }
    output << '"';
}

void save_metrics(std::ostream & out, const chat_options & opts, const Metrics & m) {
    out << std::setprecision(10) << "{\"model\":";
    json_string(out, opts.model.filename().string());
    out << ",\"backend\":";
    json_string(out, opts.backend);
    out << ",\"layout\":\"gguf\"";
    out << ",\"status\":";
    json_string(out, m.status);
    out << ",\"gpu_layers_requested\":" << opts.gpu_layers()
        << ",\"inference_threads\":" << m.threads << ",\"prefill_tokens\":" << m.prefill
        << ",\"output_tokens\":" << m.output << ",\"context_tokens\":" << m.position
        << ",\"context_capacity\":" << m.context << ",\"decode_steps\":" << m.decode_steps
        << ",\"total_seconds\":" << m.wall_seconds << ",\"cpu_seconds\":" << m.cpu_seconds
        << ",\"prefill_seconds\":" << m.prefill_seconds << ",\"decode_seconds\":" << m.decode_seconds
        << ",\"visible_decode_seconds\":" << m.visible_decode_seconds
        << ",\"setup_seconds\":" << m.setup_seconds << ",\"model_load_seconds\":" << m.model_load_seconds
        << ",\"rss_bytes\":";
    auto number_or_null = [&out](std::optional<uint64_t> number) {
        if (number) {
            out << *number;
        } else {
            out << "null";
        }
    };
    number_or_null(m.rss);
    out << ",\"footprint_bytes\":";
    number_or_null(m.footprint);
    out << ",\"sampled_peak_turn_footprint_bytes\":";
    number_or_null(m.peak_footprint);
    out << ",\"ssd_bytes\":";
    number_or_null(m.ssd);
    out << ",\"cache_bytes\":" << m.cache << ",\"cache_budget_bytes\":" << m.budget
        << ",\"expert_cache_fill_bytes\":" << m.cache_fill << ",\"expert_direct_read_bytes\":" << m.direct_read
        << ",\"direct_io_active\":" << (m.direct_io ? "true" : "false")
        << ",\"expert_hits\":" << m.hits << ",\"expert_misses\":" << m.misses << ",\"first_token_seconds\":";
    if (m.first) {
        out << *m.first;
    } else {
        out << "null";
    }
    out << ",\"decode_tokens_per_second\":";
    if (m.throughput()) {
        out << m.throughput();
    } else {
        out << "null";
    }
    out << ",\"cache_hit_rate\":";
    if (m.hits + m.misses) {
        out << double(m.hits) / (m.hits + m.misses);
    } else {
        out << "null";
    }
    out << "}\n"
        << std::flush;
    require(bool(out), "Cannot write turn metrics");
}

void run_turn(conversation & conversation, terminal_view & terminal, const chat_options & opts, const std::string & prompt, std::ofstream & metrics) {
    try {
        const auto turn = conversation.answer(prompt, opts.max_tokens, terminal);
        terminal.show(turn.response, turn.metrics, true);
        if (metrics.is_open()) {
            save_metrics(metrics, opts, turn.metrics);
        }
    } catch (...) {
        terminal.clear_preview();
        throw;
    }
}

void chat(chat_engine & engine, const chat_options & opts, double setup_seconds) {
    std::ofstream metrics;
    if (!opts.metrics_path.empty()) {
        metrics.open(opts.metrics_path, std::ios::app);
        require(bool(metrics), "Cannot open metrics JSONL file");
    }
    conversation  conversation(engine, setup_seconds);
    terminal_view terminal;
    std::cout << "Ready · Qwen4 loaded · " << engine.threads << " CPU threads\n"
              << std::flush;
    if (opts.prompt) {
        run_turn(conversation, terminal, opts, *opts.prompt, metrics);
        return;
    }
    std::cout << "Type a message. /reset starts a new conversation. /exit quits.\n";
    for (std::string message;;) {
        std::cout << "\nYou > " << std::flush;
        if (!std::getline(std::cin, message) || message == "/exit") {
            return;
        }
        if (message.find_first_not_of(" \t\r\n") == std::string::npos) {
            continue;
        }
        if (message == "/reset") {
            conversation.reset();
            std::cout << "Conversation reset.\n";
            continue;
        }
        try {
            run_turn(conversation, terminal, opts, message, metrics);
        } catch (const std::invalid_argument & error) {
            std::cout << error.what() << '\n';
        }
    }
}

void log_warnings(ggml_log_level level, const char * message, void *) {
    if (level == GGML_LOG_LEVEL_WARN || level == GGML_LOG_LEVEL_ERROR) {
        std::fputs(message, stderr);
    }
}

}  // namespace qwen_chat

int main(int argc, char ** argv) {
    using namespace qwen_chat;
    try {
        const auto opts = options(argc, argv);
        if (opts.help) {
            print_help();
            return 0;
        }
        require(set_utf8_locale(), "qwen-chat requires an installed UTF-8 locale");
        struct sigaction sig{};
        sig.sa_handler = interrupt;
        sigemptyset(&sig.sa_mask);
        require(sigaction(SIGINT, &sig, nullptr) == 0, "Set the interrupt handler");

        std::cout << "Preparing " << opts.model.filename().string() << " · Fabric " << opts.backend << " · GGUF\n"
                  << std::flush;
        const auto start = clock_type::now();
        if (!opts.verbose) {
            llama_log_set(log_warnings, nullptr);
        }
        ggml_backend_load_all();
        llama_backend_init();
        const auto setup_seconds = seconds_since(start);
        {
            chat_engine engine(opts);
            chat(engine, opts, setup_seconds);
        }
        llama_backend_free();
    } catch (const std::exception & error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
