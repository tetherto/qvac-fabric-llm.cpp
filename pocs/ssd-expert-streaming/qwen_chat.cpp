#include "session.h"
#include "qwen_chat_terminal.h"
#include "llama.h"

#include <clocale>
#include <csignal>
#include <iomanip>
#include <libproc.h>
#include <sys/resource.h>

namespace qwen_chat {

using Clock = std::chrono::steady_clock;
volatile std::sig_atomic_t interrupted = 0;

void interrupt(int) { interrupted = 1; }

double seconds_since(Clock::time_point start) { return std::chrono::duration<double>(Clock::now() - start).count(); }

double process_seconds() {
    struct rusage usage {};
    require_system(getrusage(RUSAGE_SELF, &usage) == 0, "Read CPU time");
    return usage.ru_utime.tv_sec + usage.ru_stime.tv_sec + (usage.ru_utime.tv_usec + usage.ru_stime.tv_usec) / 1000000.0;
}

struct Options {
    fs::path expert_pack;
    fs::path model;
    fs::path metrics_path;
    std::optional<std::string> prompt;
    std::optional<int> max_tokens;
    std::string layout = "gguf";
    std::string backend = "stream";
    int cache_mib = 8192;
    int context = 4096;
    int threads = 4;
    int metal_layers = 2;
    bool help = false;
};

int option_int(std::string_view value) {
    int number = 0;
    const auto parsed = std::from_chars(value.data(), value.data() + value.size(), number);
    require(parsed.ec == std::errc{} && parsed.ptr == value.data() + value.size(), "Expected a numeric option value");
    return number;
}

Options options(int argc, char **argv) {
    Options opts;
    for (int i = 1; i < argc; ++i) {
        const std::string_view flag = argv[i];
        if (flag == "--help" || flag == "-h") {
            opts.help = true;
            return opts;
        }
        require(++i < argc, "A command-line option is missing its value");
        const std::string_view value = argv[i];
        if (flag == "--prompt") opts.prompt = value;
        else if (flag == "--max-tokens") opts.max_tokens = option_int(value);
        else if (flag == "--context") opts.context = option_int(value);
        else if (flag == "--cache-mib") opts.cache_mib = option_int(value);
        else if (flag == "--threads") opts.threads = option_int(value);
        else if (flag == "--layout") opts.layout = value;
        else if (flag == "--expert-pack") opts.expert_pack = value;
        else if (flag == "--metrics-jsonl") opts.metrics_path = value;
        else if (flag == "--model") opts.model = value;
        else if (flag == "--backend") opts.backend = value;
        else if (flag == "--metal-layers") opts.metal_layers = option_int(value);
        else throw std::invalid_argument("Unknown option " + std::string(flag));
    }
    require(!opts.model.empty(), "Choose a Qwen4 GGUF with --model");
    opts.model = fs::absolute(opts.model).lexically_normal();
    require(opts.backend == "stream" || opts.backend == "cpu" || opts.backend == "metal", "Choose stream, cpu or metal");
    require((opts.layout == "gguf" && opts.expert_pack.empty()) ||
            (opts.layout == "packed" && opts.backend == "stream" && !opts.expert_pack.empty()),
            "Packed streaming requires --layout packed and --expert-pack PATH");
    require(opts.context >= 128 && opts.context <= 8192 && opts.threads > 0 && opts.cache_mib >= 0 &&
            (!opts.max_tokens || (*opts.max_tokens > 0 && *opts.max_tokens <= opts.context)),
            "Use positive threads and output limits, context 128–8192, and a nonnegative cache budget");
    require(opts.metal_layers >= 1 && opts.metal_layers <= 40, "Use 1–40 layers for partial Metal offload");
    return opts;
}

void print_help() {
    std::cout <<
        "Native C++ Qwen4 terminal chat\n\n"
        "  --model PATH         Path to the Qwen4 GGUF\n"
        "  --backend MODE       stream, cpu, or metal (default stream)\n"
        "  --metal-layers N     Layers to offload with --backend metal (default 2)\n"
        "  --threads N          CPU inference threads (default 4)\n"
        "  --context N          Conversation capacity (default 4096 tokens)\n"
        "  --cache-mib N        Expert cache budget (default 8192 MiB)\n"
        "  --layout MODE        packed or gguf (default gguf)\n"
        "  --expert-pack PATH   Expert pack to use with --layout packed\n"
        "  --max-tokens N       Optional per-response cap\n"
        "  --prompt TEXT        Run one turn and exit\n"
        "  --metrics-jsonl PATH Append per-turn metrics without chat text\n";
}

struct Snapshot {
    ExpertStreamStats experts{};
    rusage_info_v2 system{};
    size_t cache = 0;
};

class Engine {
public:
    Engine(const Options &opts, const Inventory &inventory, const fs::path &model, const fs::path &weights)
        : context(opts.context), streaming(opts.backend == "stream"),
          budget(streaming ? size_t(opts.cache_mib) * mib : 0) {
        const auto start = Clock::now();
        if (streaming) {
            const ExpertStreamConfig config{weights.c_str(), inventory.tensors.data(), inventory.tensors.size(),
                                            inventory.pack.empty() ? nullptr : inventory.pack.data(), inventory.layers,
                                            budget, 8, 64.0, 8.0, 1};
            session = std::make_unique<Session>(model, &config, context, opts.threads, 0);
        } else {
            const int layers = opts.backend == "metal" ? opts.metal_layers : 0;
            session = std::make_unique<Session>(model, nullptr, context, opts.threads, layers);
        }
        load_seconds = seconds_since(start);
        threads = session->threads();
    }

    std::vector<int32_t> tokenize(const std::string &text, bool first = false, bool special = false) const {
        require(text.find('\0') == std::string::npos, "The chat input contains a NUL character");
        const auto required = session->tokenize(text, nullptr, 0, first, special);
        if (!required) return {};
        require(required < 0 && required != std::numeric_limits<int32_t>::min(), "Cannot measure chat input tokens");
        std::vector<int32_t> tokens(-required);
        const auto count = session->tokenize(text, tokens.data(), static_cast<int>(tokens.size()), first, special);
        require(count >= 0, "Cannot tokenize chat input");
        tokens.resize(count);
        return tokens;
    }

    int32_t predict(int32_t token, int32_t position, bool decode) {
        return session->predict(token, position, decode);
    }

    std::string piece(int32_t token) const {
        std::string buffer(256, '\0');
        auto size = session->piece(token, buffer.data(), static_cast<int32_t>(buffer.size()));
        if (size < 0) {
            buffer.resize(-size);
            size = session->piece(token, buffer.data(), static_cast<int32_t>(buffer.size()));
        }
        require(size >= 0, "Cannot read a generated token");
        buffer.resize(size);
        return buffer;
    }

    bool end(int32_t token) const { return session->is_eog(token); }

    void reset() { session->reset(); }

    Snapshot snapshot() const {
        Snapshot result;
        require_system(proc_pid_rusage(getpid(), RUSAGE_INFO_V2,
                                       reinterpret_cast<rusage_info_t *>(&result.system)) == 0, "Read RAM and SSD metrics");
        if (streaming) {
            result.experts = session->stats();
            result.cache = session->cache_bytes();
        }
        return result;
    }

    const int context;
    const bool streaming;
    const size_t budget;
    double load_seconds = 0;
    int threads = 0;

private:
    std::unique_ptr<Session> session;
};

void sample(Metrics &metrics, const Snapshot &before, const Snapshot &now, Clock::time_point start,
            double cpu_start, int position) {
    metrics.wall_seconds = seconds_since(start);
    metrics.cpu_seconds = process_seconds() - cpu_start;
    metrics.position = position;
    metrics.rss = now.system.ri_resident_size;
    metrics.footprint = now.system.ri_phys_footprint;
    metrics.peak_footprint = std::max(metrics.peak_footprint, metrics.footprint);
    metrics.cache = now.cache;
    metrics.ssd = now.system.ri_diskio_bytesread - before.system.ri_diskio_bytesread;
    metrics.aligned_io = now.experts.aligned_bytes - before.experts.aligned_bytes;
    metrics.requests = now.experts.read_requests - before.experts.read_requests;
    metrics.hits = now.experts.hits - before.experts.hits;
    metrics.misses = now.experts.misses - before.experts.misses;
    metrics.provider_seconds = now.experts.provider_seconds - before.experts.provider_seconds;
}

struct Turn {
    std::string response;
    Metrics metrics;
};

class Conversation {
public:
    Conversation(Engine &engine, double preparation) : engine(engine), preparation(preparation) {}

    void reset() {
        engine.reset();
        position = 0;
        pending.reset();
    }

    Turn answer(const std::string &message, std::optional<int> maximum, Terminal &terminal) {
        interrupted = 0;
        const auto start = Clock::now();
        const auto cpu_start = process_seconds();
        const auto tokens = encode_prompt(message);
        const int available = engine.context - position - static_cast<int>(tokens.size()) + 1;
        if (available < 1) throw std::invalid_argument("The prompt does not fit. Use /reset or a larger --context.");
        const int limit = std::min(maximum.value_or(available), available);
        const auto before = engine.snapshot();
        Turn turn;
        auto &metrics = turn.metrics;
        metrics.context = engine.context;
        metrics.threads = engine.threads;
        metrics.budget = engine.budget;
        metrics.setup_seconds = preparation;
        metrics.model_load_seconds = engine.load_seconds;
        auto publish = [&] {
            sample(metrics, before, engine.snapshot(), start, cpu_start, position);
            terminal.show(turn.response, metrics);
        };
        publish();
        pending.reset();
        int32_t prediction = 0;
        for (auto token : tokens) {
            if (interrupted) break;
            const auto step = Clock::now();
            prediction = engine.predict(token, position++, false);
            metrics.prefill_seconds += seconds_since(step);
            ++metrics.prefill;
            publish();
        }
        if (!interrupted) {
            metrics.status = "Decoding";
            for (int index = 0; index < limit && !interrupted; ++index) {
                if (engine.end(prediction)) {
                    metrics.status = "End of response";
                    break;
                }
                if (!metrics.first) metrics.first = seconds_since(start);
                turn.response += engine.piece(prediction);
                ++metrics.output;
                pending = prediction;
                publish();
                if (index + 1 == limit) {
                    metrics.status = limit == available ? "Context full · use /reset or a larger --context" : "Token limit";
                    break;
                }
                if (interrupted) break;
                const auto step = Clock::now();
                prediction = engine.predict(*pending, position++, true);
                pending.reset();
                ++metrics.decode_steps;
                const auto elapsed = seconds_since(step);
                metrics.decode_seconds += elapsed;
                if (!engine.end(prediction)) metrics.visible_decode_seconds += elapsed;
            }
        }
        if (interrupted) {
            metrics.status = "Interrupted · context reset";
            reset();
        }
        sample(metrics, before, engine.snapshot(), start, cpu_start, position);
        return turn;
    }

private:
    std::vector<int32_t> encode_prompt(const std::string &message) const {
        const auto prefix = position == 0 ? "<|im_start|>user\n" : "<|im_end|>\n<|im_start|>user\n";
        const auto suffix = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";
        auto input = engine.tokenize(prefix, position == 0, true);
        if (pending) input.insert(input.begin(), *pending);
        const auto body = engine.tokenize(message);
        input.insert(input.end(), body.begin(), body.end());
        const auto end = engine.tokenize(suffix, false, true);
        input.insert(input.end(), end.begin(), end.end());
        return input;
    }

    Engine &engine;
    double preparation;
    int32_t position = 0;
    std::optional<int32_t> pending;
};

void json_string(std::ostream &output, std::string_view text) {
    output << '"';
    for (unsigned char ch : text) {
        if (ch == '"' || ch == '\\') output << '\\' << ch;
        else if (ch < 32) output << formatted("\\u%04x", static_cast<unsigned>(ch));
        else output << ch;
    }
    output << '"';
}

void save_metrics(std::ostream &out, const Options &opts, const Metrics &m) {
    out << std::setprecision(10) << "{\"model\":";
    json_string(out, opts.model.filename().string());
    out << ",\"backend\":";
    json_string(out, opts.backend);
    out << ",\"layout\":";
    json_string(out, opts.layout);
    out << ",\"status\":";
    json_string(out, m.status);
    out << ",\"metal_layers_requested\":" << (opts.backend == "metal" ? opts.metal_layers : 0)
        << ",\"inference_threads\":" << m.threads << ",\"prefill_tokens\":" << m.prefill
        << ",\"output_tokens\":" << m.output << ",\"context_tokens\":" << m.position
        << ",\"context_capacity\":" << m.context << ",\"decode_steps\":" << m.decode_steps
        << ",\"total_seconds\":" << m.wall_seconds << ",\"cpu_seconds\":" << m.cpu_seconds
        << ",\"prefill_seconds\":" << m.prefill_seconds << ",\"decode_seconds\":" << m.decode_seconds
        << ",\"visible_decode_seconds\":" << m.visible_decode_seconds
        << ",\"setup_seconds\":" << m.setup_seconds << ",\"model_load_seconds\":" << m.model_load_seconds
        << ",\"rss_bytes\":" << m.rss << ",\"footprint_bytes\":" << m.footprint
        << ",\"peak_turn_footprint_bytes\":" << m.peak_footprint << ",\"cache_bytes\":" << m.cache
        << ",\"cache_budget_bytes\":" << m.budget << ",\"ssd_bytes\":" << m.ssd
        << ",\"aligned_expert_io_bytes\":" << m.aligned_io << ",\"expert_read_requests\":" << m.requests
        << ",\"expert_hits\":" << m.hits << ",\"expert_misses\":" << m.misses
        << ",\"expert_provider_seconds\":" << m.provider_seconds << ",\"first_token_seconds\":";
    if (m.first) out << *m.first; else out << "null";
    out << ",\"decode_tokens_per_second\":";
    if (m.throughput()) out << m.throughput(); else out << "null";
    out << ",\"cache_hit_rate\":";
    if (m.hits + m.misses) out << double(m.hits) / (m.hits + m.misses); else out << "null";
    out << "}\n" << std::flush;
    require(bool(out), "Cannot write turn metrics");
}

void run_turn(Conversation &conversation, Terminal &terminal, const Options &opts, const std::string &prompt,
              std::ofstream &metrics) {
    try {
        const auto turn = conversation.answer(prompt, opts.max_tokens, terminal);
        terminal.show(turn.response, turn.metrics, true);
        if (metrics.is_open()) save_metrics(metrics, opts, turn.metrics);
    } catch (...) {
        terminal.clear_preview();
        throw;
    }
}

void chat(Engine &engine, const Options &opts, double setup_seconds) {
    std::ofstream metrics;
    if (!opts.metrics_path.empty()) {
        metrics.open(opts.metrics_path, std::ios::app);
        require(bool(metrics), "Cannot open metrics JSONL file");
    }
    Conversation conversation(engine, setup_seconds);
    Terminal terminal;
    std::cout << "Ready · Qwen4 loaded · " << engine.threads << " CPU threads\n" << std::flush;
    if (opts.prompt) {
        run_turn(conversation, terminal, opts, *opts.prompt, metrics);
        return;
    }
    std::cout << "Type a message. /reset starts a new conversation. /exit quits.\n";
    for (std::string message;;) {
        std::cout << "\nYou > " << std::flush;
        if (!std::getline(std::cin, message) || message == "/exit") return;
        if (message.find_first_not_of(" \t\r\n") == std::string::npos) continue;
        if (message == "/reset") {
            conversation.reset();
            std::cout << "Conversation reset.\n";
            continue;
        }
        try {
            run_turn(conversation, terminal, opts, message, metrics);
        } catch (const std::invalid_argument &error) {
            std::cout << error.what() << '\n';
        }
    }
}

void log_to_file(ggml_log_level, const char *message, void *data) {
    std::fputs(message, static_cast<FILE *>(data));
}

} // namespace qwen_chat

int main(int argc, char **argv) {
    using namespace qwen_chat;
    std::setlocale(LC_CTYPE, "en_US.UTF-8");
    std::string log_path;
    try {
        const auto opts = options(argc, argv);
        if (opts.help) {
            print_help();
            return 0;
        }
        struct sigaction sig {};
        sig.sa_handler = interrupt;
        sigemptyset(&sig.sa_mask);
        require_system(sigaction(SIGINT, &sig, nullptr) == 0, "Set the interrupt handler");
        const auto start = Clock::now();
        std::cout << "Preparing " << opts.model.filename().string() << " · " << opts.backend
                  << " · " << opts.layout << '\n' << std::flush;
        Inventory inventory(opts.model);
        auto model = opts.model;
        fs::path source;
        TemporaryDirectory scratch;
        if (opts.backend == "stream") {
            const auto weights = opts.layout == "packed" ? opts.expert_pack : opts.model;
            if (opts.layout == "packed") inventory.attach_pack(weights);
            scratch.create(opts.model.parent_path());
            model = scratch.path / "sparse.gguf";
            source = scratch.path / "expert-weights";
            create_sparse_shadow(inventory, model);
            require_system(clonefile(weights.c_str(), source.c_str(), 0) == 0, "Clone expert weights on APFS");
        }
        const double setup_seconds = seconds_since(start);
        std::cout << "Loading Qwen4 model…\n" << std::flush;
        log_path = (fs::temp_directory_path() / "qwen-chat-XXXXXXXX").string();
        const int fd = mkstemp(log_path.data());
        require_system(fd >= 0, "Create the native model log");
        std::unique_ptr<FILE, decltype(&fclose)> native_log(fdopen(fd, "w"), fclose);
        if (!native_log) close(fd);
        require_system(bool(native_log), "Open the native model log");
        llama_log_set(log_to_file, native_log.get());
        llama_backend_init();
        {
            Engine engine(opts, inventory, model, source);
            chat(engine, opts, setup_seconds);
        }
        llama_log_set(nullptr, nullptr);
        native_log.reset();
        std::error_code ignored;
        fs::remove(log_path, ignored);
    } catch (const std::exception &error) {
        llama_log_set(nullptr, nullptr);
        std::cerr << error.what() << '\n';
        if (!log_path.empty()) std::cerr << "Native log " << log_path << '\n';
        return 1;
    }
}
