#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml-cpp.h"
#include "ggml-hexagon.h"
#include "ggml-impl.h"
#include "ggml.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace {

constexpr size_t  GRAPH_NODES       = 32768;
constexpr size_t  SPLIT_INPUTS      = 30;
constexpr size_t  COPY_NODES        = 4;
constexpr int64_t WIDTH             = 128;
constexpr int64_t ROWS              = 64;
constexpr int64_t BATCH             = 32;
constexpr int     EXECUTION_THREADS = 4;
constexpr int     MANY_THREADS      = 1024;
constexpr size_t  SLOT_POINTERS     = 3;

void check(bool passed, const char * message) {
    if (!passed) {
        throw std::runtime_error(message);
    }
}

void set_threads(ggml_backend_t backend, int threads) {
    auto * reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(backend));
    auto   set = (ggml_backend_set_n_threads_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_set_n_threads");
    check(set != nullptr, "CPU thread setter unavailable");
    set(backend, threads);
}

struct Probe {
    ggml_context * ctx     = nullptr;
    ggml_cgraph *  graph   = nullptr;
    ggml_tensor *  weights = nullptr;
    ggml_tensor *  input   = nullptr;
    ggml_tensor *  product = nullptr;

    Probe() {
        ctx = ggml_init({ ggml_tensor_overhead() * 16 + ggml_graph_overhead_custom(16, false), nullptr, true });
        check(ctx != nullptr, "probe context allocation failed");
        // quantized weights: the CPU backend converts src1 to Q8_0 in a per-graph workspace, which grows with
        // the thread count (F16 weights read an F32 src1 directly since upstream #31854 and need none)
        weights = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, WIDTH, ROWS);
        input   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, WIDTH, BATCH);
        ggml_set_input(weights);
        ggml_set_input(input);
        product = ggml_mul_mat(ctx, weights, input);
        ggml_set_output(product);
        graph = ggml_new_graph_custom(ctx, 16, false);
        ggml_build_forward_expand(graph, product);
    }

    ~Probe() { ggml_free(ctx); }
};

size_t scheduler_minimum() {
    return GRAPH_NODES * SPLIT_INPUTS * COPY_NODES * sizeof(ggml_tensor) +
           (GRAPH_NODES + GRAPH_NODES * SPLIT_INPUTS * COPY_NODES) * sizeof(int) * COPY_NODES +
           ggml_graph_overhead_custom(GRAPH_NODES, false);
}

void check_host(ggml_backend_t cpu) {
    auto *     sched = ggml_backend_sched_new(&cpu, nullptr, 1, GRAPH_NODES, false, false);
    const auto empty = ggml_backend_sched_get_host_size(sched);
    check(empty >= scheduler_minimum(), "scheduler host query omits allocated descriptor storage");
    check(empty > (size_t(1) << 30), "scheduler host storage incorrectly fits within 1 GiB");
    check(ggml_backend_get_work_size(cpu) == 0, "host query allocated CPU scratch");
    Probe  probe;
    size_t sizes[1] = { 0 };
    check(ggml_backend_sched_reserve_size(sched, probe.graph, sizes), "size-only reservation failed");
    const auto measured = ggml_backend_sched_get_host_size(sched);
    check(measured > empty, "host query omits graph allocator metadata");
    check(ggml_backend_sched_get_buffer_size(sched, cpu) == 0, "size-only reservation allocated tensor buffers");
    ggml_backend_sched_reset(sched);
    check(ggml_backend_sched_get_host_size(sched) == measured, "reset lost retained host allocations");
    ggml_backend_sched_free(sched);
}

size_t reserved_host_size(ggml_backend_buffer_type_t * bufts, int count, Probe & probe) {
    auto * galloc = ggml_gallocr_new_n(bufts, count);
    check(ggml_gallocr_reserve(galloc, probe.graph), "graph allocator reservation failed");
    const size_t size = ggml_gallocr_get_host_size(galloc);
    ggml_gallocr_free(galloc);
    return size;
}

void check_shared_buffers(ggml_backend_t cpu, Probe & probe) {
    ggml_backend_buffer_type_t single[1]   = { ggml_backend_get_default_buffer_type(cpu) };
    ggml_backend_buffer_type_t repeated[2] = { single[0], single[0] };
    const size_t               one         = reserved_host_size(single, 1, probe);
    const size_t               two         = reserved_host_size(repeated, 2, probe);
    check(two == one + SLOT_POINTERS * sizeof(void *), "repeated buffer type counts its shared buffer twice");
}

void check_plan(ggml_backend_t cpu, Probe & probe) {
    auto * reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(cpu));
    auto plan = reinterpret_cast<decltype(&ggml_graph_plan)>(ggml_backend_reg_get_proc_address(reg, "ggml_graph_plan"));
    check(plan != nullptr, "CPU graph planner unavailable");
    set_threads(cpu, EXECUTION_THREADS);
    const size_t ordinary = ggml_backend_graph_get_work_size(cpu, probe.graph);
    check(ordinary == plan(probe.graph, EXECUTION_THREADS, nullptr).work_size,
          "graph workspace query differs from the CPU plan");
    set_threads(cpu, MANY_THREADS);
    const size_t many = ggml_backend_graph_get_work_size(cpu, probe.graph);
    check(many == plan(probe.graph, MANY_THREADS, nullptr).work_size,
          "graph workspace query ignores configured threads");
    check(many > ordinary, "probe does not exercise thread-dependent workspace");
    check(ggml_backend_get_work_size(cpu) == 0, "workspace query allocated scratch");
}

void check_execution(ggml_backend_t primary, ggml_backend_t cpu) {
    ggml_backend_t backends[2] = { primary, cpu };
    const int      count       = primary == cpu ? 1 : 2;
    auto *         sched       = ggml_backend_sched_new(backends, nullptr, count, 32, false, false);
    Probe          probe;
    set_threads(cpu, EXECUTION_THREADS);
    if (count == 2) {
        auto * output = ggml_scale(probe.ctx, probe.product, 1.0f);
        ggml_set_output(output);
        ggml_build_forward_expand(probe.graph, output);
        ggml_backend_sched_set_tensor_backend(sched, probe.product, cpu);
        ggml_backend_sched_set_tensor_backend(sched, output, primary);
    }
    size_t sizes[2] = { 0, 0 };
    check(ggml_backend_sched_reserve_size(sched, probe.graph, sizes), "split reservation failed");
    const size_t projected = ggml_backend_sched_get_work_size(sched, cpu);
    check(projected > 0, "CPU split workspace omitted");
    if (count == 2) {
        check(ggml_backend_sched_get_work_size(sched, primary) == 0, "unused backend charged workspace");
    }
    check(ggml_backend_sched_reserve(sched, probe.graph), "probe tensor buffer reservation failed");
    check(ggml_backend_sched_alloc_graph(sched, probe.graph), "probe graph allocation failed");
    const auto host = ggml_backend_sched_get_host_size(sched);
    ggml_backend_tensor_memset(probe.weights, 0, 0, ggml_nbytes(probe.weights));
    ggml_backend_tensor_memset(probe.input, 0, 0, ggml_nbytes(probe.input));
    check(ggml_backend_sched_graph_compute(sched, probe.graph) == GGML_STATUS_SUCCESS, "probe execution failed");
    check(ggml_backend_get_work_size(cpu) == projected, "allocated CPU scratch differs from split projection");
    check(ggml_backend_sched_get_host_size(sched) == host, "workspace counted twice in scheduler metadata");
    ggml_backend_sched_free(sched);
}

void check_gpu(ggml_backend_t cpu) {
    if (!std::getenv("GGML_MEMORY_TEST_GPU")) {
        return;
    }
    auto * gpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_GPU, nullptr);
    if (!gpu) {
        gpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_IGPU, nullptr);
    }
    check(gpu != nullptr, "GPU workspace test has no GPU backend");
    check_execution(gpu, cpu);
    ggml_backend_free(gpu);
}

void check_empty_tensor_allocation(ggml_backend_t cpu, bool reshape) {
    constexpr int capacity = 4;
    ggml_context_ptr ctx(ggml_init({ggml_tensor_overhead() * 3 + ggml_graph_overhead_custom(capacity, false),
                                  nullptr, true}));
    check(ctx != nullptr, "empty tensor fixture context allocation failed");
    auto * input = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, 0);
    auto * source = reshape ? ggml_reshape_1d(ctx.get(), input, 0) : input;
    auto * output = ggml_sqr(ctx.get(), source);
    auto * graph = ggml_new_graph_custom(ctx.get(), capacity, false);
    ggml_build_forward_expand(graph, output);

    // The same empty tensor is initialized as a graph leaf and as a node source.
    ggml_gallocr_ptr alloc(ggml_gallocr_new(ggml_backend_get_default_buffer_type(cpu)));
    check(ggml_gallocr_alloc_graph(alloc.get(), graph), "empty graph allocation failed");
    auto * buffer = input->buffer;
    check(buffer != nullptr && ggml_backend_buffer_get_size(buffer) == 0 && input->data == nullptr,
          "empty graph did not use a dummy buffer");
    check(source->buffer == buffer && source->data == nullptr, "empty source did not share the input buffer");
    check(ggml_gallocr_alloc_graph(alloc.get(), graph) && input->buffer == buffer &&
          source->buffer == buffer && source->data == nullptr,
          "allocating the same empty graph did not reuse its dummy buffer");
}

void check_empty_tensor_buffer_growth() {
    constexpr int capacity = 8;
    ggml_backend_ptr cpu(ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr));
    ggml_context_ptr ctx(ggml_init({ggml_tensor_overhead() * 4 + ggml_graph_overhead_custom(capacity, false),
                                  nullptr, true}));
    check(cpu && ctx, "buffer growth fixture initialization failed");
    auto * input = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, 0);
    auto * graph = ggml_new_graph_custom(ctx.get(), capacity, false);
    ggml_build_forward_expand(graph, ggml_sqr(ctx.get(), input));

    ggml_gallocr_ptr alloc(ggml_gallocr_new(ggml_backend_get_default_buffer_type(cpu.get())));
    check(ggml_gallocr_alloc_graph(alloc.get(), graph), "empty graph allocation failed");
    check(input->buffer != nullptr && input->data == nullptr && ggml_gallocr_get_buffer_size(alloc.get(), 0) == 0,
          "empty graph did not use a dummy buffer");

    // Grow the reservation while the graph still refers to the original empty tensors.
    auto * nonempty = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, 1024);
    ggml_build_forward_expand(graph, ggml_sqr(ctx.get(), nonempty));
    check(ggml_gallocr_reserve(alloc.get(), graph) && ggml_gallocr_get_buffer_size(alloc.get(), 0) > 0,
          "graph reservation did not replace the dummy buffer");

    // This runs in a separate test process. Only the expected diagnostic is a pass.
    const auto old_callback = ggml_set_abort_callback([](const char * message) {
        std::fprintf(stderr, "%s\n", message);
        const bool rejected = std::strstr(message, "empty tensor buffer does not match its planned zero-sized chunk");
        std::_Exit(rejected ? EXIT_SUCCESS : EXIT_FAILURE);
    });
    ggml_gallocr_alloc_graph(alloc.get(), graph);
    ggml_set_abort_callback(old_callback);
    check(false, "graph allocation did not reject the old empty tensor buffer");
}

void check_copy_prefix_cpu() {
    constexpr int capacity = 8;
    ggml_backend_ptr cpu(ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr));
    ggml_context_ptr ctx(ggml_init({ggml_tensor_overhead() * 3 + ggml_graph_overhead_custom(capacity, false),
                                  nullptr, true}));
    check(cpu && ctx, "copy prefix CPU fixture initialization failed");
    auto * input = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, 32);
    auto * first = ggml_scale(ctx.get(), input, 2.0f);
    auto * prefix = ggml_scale(ctx.get(), first, 3.0f);
    auto * graph = ggml_new_graph_custom(ctx.get(), capacity, false);
    ggml_build_forward_expand(graph, prefix);
    ggml_backend_t backends[] = {cpu.get()};
    ggml_backend_sched_ptr sched(ggml_backend_sched_new(backends, nullptr, 1, capacity, false, false));
    ggml_backend_sched_set_copy_callback(sched.get(), [](ggml_backend_t, const ggml_tensor *, ggml_tensor *,
                                                        ggml_cgraph *, void *) { return false; }, nullptr);

    size_t bytes[1];
    check(ggml_backend_sched_reserve_size(sched.get(), graph, bytes), "control CPU graph reservation failed");
    check(ggml_backend_sched_get_n_splits(sched.get()) == 1, "CPU control must use one split");
    prefix->flags |= GGML_TENSOR_FLAG_SPLIT_COPY_PREFIX;
    check(ggml_backend_sched_reserve_size(sched.get(), graph, bytes), "flagged CPU graph reservation failed");
    check(ggml_backend_sched_get_n_splits(sched.get()) == 2, "copy prefix must start a new split on the same backend");
    std::puts("Scheduler copy prefix split on CPU: PASS");
}

int check_copy_prefix_device() {
    constexpr int capacity = 8;
    static constexpr int width = 32;
    ggml_backend_ptr cpu(ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr));
    ggml_context_ptr ctx(ggml_init({ggml_tensor_overhead() * 5, nullptr, true}));
    check(cpu && ctx, "copy prefix device probe initialization failed");
    auto * input = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, width, 1);
    auto * weights = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, width, width);
    auto * first = ggml_scale(ctx.get(), input, 2.0f);
    auto * prefix = ggml_scale_inplace(ctx.get(), first, 3.0f);
    auto * product = ggml_mul_mat(ctx.get(), weights, prefix);
    const auto cpu_buft = ggml_backend_get_default_buffer_type(cpu.get());
    ggml_backend_ptr device;
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        auto * dev = ggml_backend_dev_get(i);
        if (ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_CPU || ggml_backend_dev_supports_buft(dev, cpu_buft) ||
                !ggml_backend_dev_supports_op(dev, first) || !ggml_backend_dev_supports_op(dev, prefix) ||
                !ggml_backend_dev_supports_op(dev, product)) {
            continue;
        }
        device.reset(ggml_backend_dev_init(dev, nullptr));
        if (device) {
            break;
        }
    }
    if (!device) {
        std::puts("No device supports the copy prefix fixture with a host weight copy");
        return 77;
    }

    struct callback_state {
        ggml_tensor * weights;
        ggml_tensor * prefix;
        ggml_tensor * product;
        int calls = 0;
    };
    auto run = [&](bool split_prefix) {
        ggml_context_ptr host_ctx(ggml_init({ggml_tensor_overhead(), nullptr, true}));
        ggml_context_ptr graph_ctx(ggml_init({ggml_tensor_overhead() * 4 + ggml_graph_overhead_custom(capacity, false),
                                            nullptr, true}));
        check(host_ctx && graph_ctx, "copy prefix contexts failed to allocate");
        auto * host_weights = ggml_new_tensor_2d(host_ctx.get(), GGML_TYPE_F32, width, width);
        auto * activation = ggml_new_tensor_2d(graph_ctx.get(), GGML_TYPE_F32, width, 1);
        ggml_set_input(activation);
        auto * scaled = ggml_scale(graph_ctx.get(), activation, 2.0f);
        // An in-place prefix makes an accidental second execution visible in the output.
        auto * scaled_again = ggml_scale_inplace(graph_ctx.get(), scaled, 3.0f);
        auto * output = ggml_mul_mat(graph_ctx.get(), host_weights, scaled_again);
        ggml_set_output(output);
        auto * graph = ggml_new_graph_custom(graph_ctx.get(), capacity, false);
        ggml_build_forward_expand(graph, output);

        ggml_backend_buffer_ptr host_buffer(ggml_backend_alloc_ctx_tensors(host_ctx.get(), cpu.get()));
        check(host_buffer != nullptr, "copy prefix host buffer allocation failed");
        ggml_backend_buffer_set_usage(host_buffer.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        std::array<float, width * width> identity{};
        for (int i = 0; i < width; ++i) {
            identity[i * width + i] = 1.0f;
        }
        ggml_backend_tensor_set(host_weights, identity.data(), 0, ggml_nbytes(host_weights));

        callback_state state{host_weights, scaled_again, output};
        ggml_backend_t backends[] = {device.get(), cpu.get()};
        ggml_backend_sched_ptr sched(ggml_backend_sched_new(backends, nullptr, 2, capacity, false, false));
        if (split_prefix) {
            scaled_again->flags |= GGML_TENSOR_FLAG_SPLIT_COPY_PREFIX;
            output->flags |= GGML_TENSOR_FLAG_DEFER_WEIGHT_COPY;
            ggml_backend_sched_set_copy_callback(sched.get(), [](ggml_backend_t backend, const ggml_tensor * src,
                                                                ggml_tensor * dst, ggml_cgraph * graph, void * data) {
                auto & state = *static_cast<callback_state *>(data);
                check(src == state.weights && dst == state.product->src[0], "callback received the wrong weight copy");
                const int n_nodes = ggml_graph_n_nodes(graph);
                check(n_nodes == 2 && ggml_graph_node(graph, 0) == state.prefix && ggml_graph_node(graph, 1) == state.product,
                      "copy callback missed the split prefix or the deferred product");
                auto prefix = ggml_graph_view(graph, 0, 1);
                check(ggml_backend_graph_compute(backend, &prefix) == GGML_STATUS_SUCCESS, "copy prefix compute failed");
                ggml_backend_tensor_copy(src, dst);
                *graph = ggml_graph_view(graph, 1, n_nodes);
                ++state.calls;
                return true;
            }, &state);
        }
        for (auto * node : {scaled, scaled_again, output}) {
            ggml_backend_sched_set_tensor_backend(sched.get(), node, device.get());
        }
        check(ggml_backend_sched_alloc_graph(sched.get(), graph), "copy prefix device graph allocation failed");
        check(ggml_backend_sched_get_n_splits(sched.get()) == 2, "copy prefix fixture must use two device splits");

        std::array<std::array<float, width>, 2> results;
        for (size_t step = 0; step < results.size(); ++step) {
            std::array<float, width> values;
            for (size_t i = 0; i < values.size(); ++i) {
                values[i] = float(i + step + 1) / 32.0f;
            }
            ggml_backend_tensor_set(activation, values.data(), 0, ggml_nbytes(activation));
            check(ggml_backend_sched_graph_compute(sched.get(), graph) == GGML_STATUS_SUCCESS, "copy prefix device compute failed");
            ggml_backend_tensor_get(output, results[step].data(), 0, ggml_nbytes(output));
            for (size_t i = 0; i < values.size(); ++i) {
                check(results[step][i] == values[i] * 6.0f, "copy prefix result differs from reference");
            }
        }
        check(state.calls == (split_prefix ? 2 : 0), "copy prefix callback count changed on repeated compute");
        return results;
    };
    const auto control = run(false);
    check(run(true) == control, "copy prefix hand-off changed the output");
    std::printf("Scheduler copy prefix and suffix on %s: PASS\n", ggml_backend_name(device.get()));
    return 0;
}

void check_repack_matmul(ggml_backend_t backend, ggml_tensor * weights,
                         const std::vector<uint8_t> & expected, const char * name, int & checks) {
    const int64_t width = weights->ne[0];
    const int64_t rows = weights->ne[1];
    auto * ctx = ggml_init({ggml_tensor_overhead() * 4 + ggml_graph_overhead_custom(8, false), nullptr, true});
    check(ctx != nullptr, "REPACK matmul context allocation failed");
    auto * input = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, width, 1);
    auto * output = ggml_mul_mat(ctx, weights, input);
    check(ggml_backend_supports_op(backend, output), "REPACK matmul unsupported");
    auto * graph = ggml_new_graph_custom(ctx, 8, false);
    ggml_build_forward_expand(graph, output);
    auto * buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
    check(buffer != nullptr, "REPACK matmul buffer allocation failed");

    std::vector<float> activation(width), canonical(width * rows), actual(rows);
    for (int64_t i = 0; i < width; ++i) {
        activation[i] = float(int((i * 13) % 71) - 35) / 37.0f;
    }
    const auto * traits = ggml_get_type_traits(weights->type);
    check(traits->to_float != nullptr, "REPACK reference dequantizer unavailable");
    traits->to_float(expected.data(), canonical.data(), width * rows);
    ggml_backend_tensor_set(input, activation.data(), 0, activation.size() * sizeof(float));
    const auto status = ggml_backend_graph_compute(backend, graph);
    ggml_backend_synchronize(backend);
    check(status == GGML_STATUS_SUCCESS, "REPACK matmul execution failed");
    ggml_backend_tensor_get(output, actual.data(), 0, actual.size() * sizeof(float));

    double squared_error = 0.0;
    double squared_reference = 0.0;
    bool finite = true;
    for (int64_t row = 0; row < rows; ++row) {
        double reference = 0.0;
        for (int64_t col = 0; col < width; ++col) {
            reference += double(canonical[row * width + col]) * activation[col];
        }
        finite = finite && std::isfinite(reference) && std::isfinite(actual[row]);
        const double difference = reference - actual[row];
        squared_error += difference * difference;
        squared_reference += reference * reference;
    }
    const double nmse = squared_reference > 0.0 ? squared_error / squared_reference : INFINITY;
    const bool passed = finite && std::isfinite(nmse) && nmse <= 5e-4;
    std::printf("%s %s matmul: %s (NMSE %.12g, limit 0.0005)\n",
                ggml_type_name(weights->type), name, passed ? "PASS" : "FAIL", nmse);
    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
    check(passed, "REPACK matmul differs from canonical reference");
    ++checks;
}

void check_foreign_set_rows(ggml_backend_t backend, int & checks) {
    auto * cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    check(cpu != nullptr, "foreign-buffer CPU backend unavailable");
    auto * ctx = ggml_init({ggml_tensor_overhead() * 8, nullptr, true});
    check(ctx != nullptr, "foreign-buffer context allocation failed");
    auto * destination = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, 256, 32);
    auto * alias = ggml_view_tensor(ctx, destination);
    auto * values = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 256, 1);
    auto * indices = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, 1);
    auto * write = ggml_set_rows(ctx, destination, values, indices);
    auto * alias_write = ggml_set_rows(ctx, alias, values, indices);
    auto * matmul      = ggml_mul_mat(ctx, destination, values);
    auto * buffer = ggml_backend_alloc_ctx_tensors(ctx, cpu);
    check(buffer != nullptr, "foreign-buffer allocation failed");
    check(ggml_backend_supports_op(backend, write), "SET_ROWS rejected a canonical CPU destination");
    const bool matmul_supported = ggml_backend_supports_op(backend, matmul);
    ++checks;

    // A foreign backend's opaque metadata must not affect Hexagon layout detection.
    std::vector<uint8_t> foreign_extra(ggml_nbytes(destination), 0xff);
    void * original_extra = destination->extra;
    destination->extra = foreign_extra.data();
    const bool direct_supported = ggml_backend_supports_op(backend, write);
    const bool alias_supported = ggml_backend_supports_op(backend, alias_write);
    const bool foreign_matmul_supported = ggml_backend_supports_op(backend, matmul);
    destination->extra = original_extra;
    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
    ggml_backend_free(cpu);
    check(direct_supported, "SET_ROWS inspected foreign CPU metadata");
    check(alias_supported, "SET_ROWS inspected foreign CPU alias metadata");
    check(foreign_matmul_supported == matmul_supported, "MUL_MAT inspected foreign CPU metadata");
    checks += 3;
    std::puts("foreign CPU support queries: 4 PASS");
}

void check_runtime_repack(ggml_backend_t backend, ggml_type type,
                          const std::vector<uint8_t> & a, const std::vector<uint8_t> & b, int & checks) {
    auto * ctx = ggml_init({ggml_tensor_overhead() * 4, nullptr, true});
    check(ctx != nullptr, "runtime REPACK context allocation failed");
    auto * weights = ggml_new_tensor_2d(ctx, type, 256, 32);
    auto * alias = ggml_view_tensor(ctx, weights);
    auto * buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
    check(buffer != nullptr, "runtime REPACK buffer allocation failed");
    // Keep the default buffer usage so Hexagon tiles these weights during compute.
    ggml_backend_tensor_set(weights, a.data(), 0, a.size());
    check_repack_matmul(backend, weights, a, "runtime-full", checks);
    std::vector<uint8_t> actual(a.size());
    ggml_backend_tensor_get(alias, actual.data(), 0, actual.size());
    check(actual == a, "runtime REPACK lost canonical bytes");
    ++checks;

    const size_t half = a.size() / 2;
    std::vector<uint8_t> expected = a;
    std::copy(b.begin() + half, b.end(), expected.begin() + half);
    ggml_backend_tensor_set(alias, b.data() + half, half, half);
    // Hexagon rejects quantized views as matmul inputs; compute through their canonical owner.
    check_repack_matmul(backend, weights, expected, "runtime-alias-partial", checks);
    ggml_backend_tensor_get(weights, actual.data(), 0, actual.size());
    check(actual == expected, "runtime REPACK partial update lost untouched bytes");
    ++checks;
    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
}

void check_computed_float_repack(ggml_backend_t backend, int & checks) {
    constexpr int     graph_capacity = 5;  // three inputs and two computed tensors
    constexpr int64_t tile_size      = 32;
    // Keep the computed matmul source eligible for Hexagon tiling.
    static_assert(WIDTH % tile_size == 0 && ROWS % tile_size == 0);
    const size_t context_size =
        ggml_tensor_overhead() * graph_capacity + ggml_graph_overhead_custom(graph_capacity, false);
    auto * ctx = ggml_init({ context_size, nullptr, true });
    check(ctx != nullptr, "computed REPACK context allocation failed");
    auto * lhs      = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, WIDTH, ROWS);
    auto * rhs      = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, WIDTH, ROWS);
    auto * computed = ggml_add(ctx, lhs, rhs);
    auto * input    = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, WIDTH, 1);
    auto * output   = ggml_mul_mat(ctx, computed, input);
    check(ggml_backend_supports_op(backend, computed), "computed REPACK add unsupported");
    check(ggml_backend_supports_op(backend, output), "computed REPACK matmul unsupported");
    auto * graph = ggml_new_graph_custom(ctx, graph_capacity, false);
    ggml_build_forward_expand(graph, output);
    auto * buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
    check(buffer != nullptr, "computed REPACK buffer allocation failed");

    std::vector<float> a(WIDTH * ROWS), b(WIDTH * ROWS), x(WIDTH), actual(ROWS);
    for (size_t i = 0; i < a.size(); ++i) {
        a[i] = float(i % WIDTH) / float(WIDTH);
        b[i] = float(i / WIDTH) / float(ROWS);
    }
    for (size_t i = 0; i < x.size(); ++i) {
        x[i] = 1.0f + float(i) / float(WIDTH);
    }
    ggml_backend_tensor_set(lhs, a.data(), 0, a.size() * sizeof(float));
    ggml_backend_tensor_set(rhs, b.data(), 0, b.size() * sizeof(float));
    ggml_backend_tensor_set(input, x.data(), 0, x.size() * sizeof(float));
    check(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS, "computed REPACK graph failed");
    ggml_backend_synchronize(backend);
    ggml_backend_tensor_get(output, actual.data(), 0, actual.size() * sizeof(float));

    double squared_error     = 0.0;
    double squared_reference = 0.0;
    for (size_t row = 0; row < actual.size(); ++row) {
        double reference = 0.0;
        for (size_t col = 0; col < x.size(); ++col) {
            reference += double(a[row * x.size() + col] + b[row * x.size() + col]) * x[col];
        }
        const double difference = reference - actual[row];
        squared_error += difference * difference;
        squared_reference += reference * reference;
    }
    std::vector<float> canonical(a.size()), readback(a.size());
    for (size_t i = 0; i < canonical.size(); ++i) {
        canonical[i] = a[i] + b[i];
    }
    ggml_backend_buffer_set_usage(buffer, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    ggml_backend_tensor_set(computed, canonical.data(), 0, canonical.size() * sizeof(float));
    ggml_backend_tensor_get(computed, readback.data(), 0, readback.size() * sizeof(float));
    check(readback == canonical, "computed REPACK weight-buffer upload changed F32 data");
    ++checks;
    canonical[0] += 1.0f;
    ggml_backend_tensor_set_2d(computed, canonical.data(), 0, WIDTH * sizeof(float), 1, WIDTH * sizeof(float),
                               WIDTH * sizeof(float));
    ggml_backend_tensor_get(computed, readback.data(), 0, readback.size() * sizeof(float));
    check(readback == canonical, "computed REPACK weight-buffer row update changed F32 data");
    ++checks;
    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
    check(squared_reference > 0.0 && squared_error / squared_reference <= 5e-4,
          "computed REPACK matmul differs from canonical reference");
    ++checks;
    std::puts("computed F32 graph and uploads: 3 PASS");
}

void check_expert_slice_update(ggml_backend_t backend, ggml_type type, const std::vector<uint8_t> & a,
                               const std::vector<uint8_t> & b, int & checks) {
    auto * weights_ctx = ggml_init({ggml_tensor_overhead(), nullptr, true});
    check(weights_ctx != nullptr, "expert weights context allocation failed");
    auto * weights = ggml_new_tensor_3d(weights_ctx, type, 256, 32, 4);
    auto * weights_buffer = ggml_backend_alloc_ctx_tensors(weights_ctx, backend);
    check(weights_buffer != nullptr, "expert weights buffer allocation failed");
    ggml_backend_buffer_set_usage(weights_buffer, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

    auto * ctx = ggml_init({ggml_tensor_overhead() * 3 + ggml_graph_overhead(), nullptr, true});
    check(ctx != nullptr, "expert slice context allocation failed");
    auto * input = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 256, 1, 1);
    auto * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 2, 1);
    auto * output = ggml_mul_mat_id(ctx, weights, input, ids);
    auto * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, output);
    auto * buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
    check(buffer != nullptr, "expert slice buffer allocation failed");

    std::vector<uint8_t> expected;
    expected.reserve(ggml_nbytes(weights));
    for (int expert = 0; expert < 4; ++expert) {
        expected.insert(expected.end(), a.begin(), a.end());
    }
    check(expected.size() == ggml_nbytes(weights), "expert slice fixture size mismatch");
    const std::vector<float> activations(256, 0.125f);
    const int32_t routes[] = {1, 3};
    ggml_backend_tensor_set(weights, expected.data(), 0, expected.size());
    ggml_backend_tensor_set(input, activations.data(), 0, ggml_nbytes(input));
    ggml_backend_tensor_set(ids, routes, 0, sizeof(routes));
    check(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS, "initial expert matmul failed");
    std::vector<float> before(ggml_nelements(output)), after(before.size());
    ggml_backend_tensor_get(output, before.data(), 0, ggml_nbytes(output));

    std::vector<uint8_t> update(b);
    update.insert(update.end(), b.begin(), b.end());
    const size_t offset = weights->nb[2];
    ggml_backend_tensor_set(weights, update.data(), offset, update.size());
    std::copy(update.begin(), update.end(), expected.begin() + offset);
    std::vector<uint8_t> actual(expected.size());
    ggml_backend_tensor_get(weights, actual.data(), 0, actual.size());
    check(actual == expected, "an expert slice update changed canonical bytes");
    ++checks;

    check(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS, "updated expert matmul failed");
    ggml_backend_tensor_get(output, after.data(), 0, ggml_nbytes(output));
    check(!std::equal(before.begin(), before.begin() + output->ne[0], after.begin()) &&
           std::equal(before.begin() + output->ne[0], before.end(), after.begin() + output->ne[0]),
          "an expert slice update affected the wrong matmul output");
    ++checks;
    std::printf("%s expert slice update: 2 PASS\n", ggml_type_name(type));

    auto reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(backend));
    auto upload_experts = reg ? reinterpret_cast<ggml_backend_hexagon_upload_experts_v1_t>(
        ggml_backend_reg_get_proc_address(reg, "ggml_backend_hexagon_upload_experts_v1")) : nullptr;
    if (upload_experts) {
        const ggml_backend_hexagon_expert_upload_v1 updates[] = {
            {weights, a.data(), offset, a.size()},
            {weights, b.data(), 3 * offset, b.size()},
        };
        const ggml_backend_hexagon_expert_upload_v1 overlapping[] = {updates[0], updates[0]};
        check(!upload_experts(backend, overlapping, 2), "overlapping expert uploads were accepted");
        ggml_backend_tensor_get(weights, actual.data(), 0, actual.size());
        check(actual == expected, "a rejected expert upload changed the tensor");
        ++checks;

        const char * workers = std::getenv("GGML_HEXAGON_EXPERT_UPLOAD_THREADS");
        const bool serial = workers && std::strcmp(workers, "1") == 0;
        check(upload_experts(backend, updates, 2) != serial, "unexpected batched expert upload result");
        if (serial) {
            ggml_backend_tensor_get(weights, actual.data(), 0, actual.size());
            check(actual == expected, "a declined batched expert upload changed the tensor");
            for (const auto & upload : updates) {
                ggml_backend_tensor_set(upload.tensor, upload.data, upload.offset, upload.size);
            }
        }
        std::copy(a.begin(), a.end(), expected.begin() + offset);
        std::copy(b.begin(), b.end(), expected.begin() + 3 * offset);
        ggml_backend_tensor_get(weights, actual.data(), 0, actual.size());
        check(actual == expected, "expert uploads changed the canonical bytes");
        ++checks;
        std::puts(serial ? "serial expert upload fallback: 2 PASS" : "parallel expert upload: 2 PASS");
    }
    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
    ggml_backend_buffer_free(weights_buffer);
    ggml_free(weights_ctx);
}

void check_stream_overlap(const char * device) {
    ggml_backend_ptr backend(ggml_backend_init_by_name(device, nullptr));
    ggml_backend_ptr cpu(ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr));
    check(backend && cpu, "stream overlap requires Hexagon and CPU backends");
    auto * reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(backend.get()));
    check(reg && ggml_backend_reg_get_proc_address(reg, "ggml_backend_hexagon_stream_pack_v1"),
          "set GGML_HEXAGON_STREAM_OVERLAP=1 and GGML_HEXAGON_STREAM_EXPERTS_MIN_TOKENS=16");

    constexpr int width = 256;
    constexpr int rows = 32;
    constexpr int experts = 4;
    static constexpr int tokens = 16;
    static constexpr int splits = 3;
    constexpr int graph_capacity = 32;
    auto run = [&](bool overlap, bool reserve_only, size_t & device_bytes) {
        ggml_context_ptr ctx_weights(ggml_init({ggml_tensor_overhead() * splits, nullptr, true}));
        ggml_context_ptr ctx_inputs(ggml_init({ggml_tensor_overhead() * 2, nullptr, true}));
        ggml_context_ptr ctx_graph(ggml_init({ggml_tensor_overhead() * splits +
                                             ggml_graph_overhead_custom(graph_capacity, false), nullptr, true}));
        check(ctx_weights && ctx_inputs && ctx_graph, "stream overlap context allocation failed");
        auto * input = ggml_new_tensor_3d(ctx_inputs.get(), GGML_TYPE_F32, width, 1, tokens);
        auto * ids = ggml_new_tensor_2d(ctx_inputs.get(), GGML_TYPE_I32, 2, tokens);
        auto * graph = ggml_new_graph_custom(ctx_graph.get(), graph_capacity, false);
        std::array<ggml_tensor *, splits> weights, outputs;
        for (int i = 0; i < splits; ++i) {
            weights[i] = ggml_new_tensor_3d(ctx_weights.get(), GGML_TYPE_Q2_K, width, rows, experts);
            outputs[i] = ggml_mul_mat_id(ctx_graph.get(), weights[i], input, ids);
            ggml_set_output(outputs[i]);
            ggml_build_forward_expand(graph, outputs[i]);
        }
        ggml_backend_buffer_ptr buf_weights(reserve_only
            ? ggml_backend_buft_alloc_buffer(ggml_backend_get_default_buffer_type(cpu.get()), 0)
            : ggml_backend_alloc_ctx_tensors(ctx_weights.get(), cpu.get()));
        ggml_backend_buffer_ptr buf_inputs(ggml_backend_alloc_ctx_tensors(ctx_inputs.get(), backend.get()));
        check(buf_weights && buf_inputs, "stream overlap buffer allocation failed");
        ggml_backend_buffer_set_usage(buf_weights.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        if (reserve_only) {
            // Match the dummy buffer used for model weights in the fit pass.
            for (auto * weight : weights) {
                weight->buffer = buf_weights.get();
                check(weight->data == nullptr, "stream overlap fit fixture allocated host weight data");
            }
        }

        std::vector<float> values(width * rows * experts), activations(width * tokens, 0.125f);
        std::vector<uint8_t> quantized(ggml_nbytes(weights[0]));
        std::array<int32_t, 2 * tokens> routes;
        for (int i = 0; i < tokens; ++i) {
            routes[2 * i] = i % experts;
            routes[2 * i + 1] = (i + 2) % experts;
        }
        ggml_backend_tensor_set(input, activations.data(), 0, ggml_nbytes(input));
        ggml_backend_tensor_set(ids, routes.data(), 0, ggml_nbytes(ids));
        ggml_backend_t devices[] = {backend.get(), cpu.get()};
        ggml_backend_sched_ptr sched(ggml_backend_sched_new(devices, nullptr, 2, graph_capacity, false, true));
        ggml_backend_sched_set_stream_pack(sched.get(), overlap);
        for (int i = 0; i < splits; ++i) {
            check(ggml_backend_supports_op(backend.get(), outputs[i]), "Hexagon cannot stream the fixture weights");
            ggml_backend_sched_set_tensor_backend(sched.get(), outputs[i], backend.get());
        }
        if (reserve_only) {
            size_t sizes[2];
            check(ggml_backend_sched_reserve_size(sched.get(), graph, sizes), "stream overlap fit reservation failed");
            device_bytes = sizes[0];
            return std::vector<float>{};
        }
        for (int i = 0; i < splits; ++i) {
            for (size_t j = 0; j < values.size(); ++j) {
                values[j] = float(1 + i + int(j % 31)) / 32.0f;
            }
            check(ggml_quantize_chunk(GGML_TYPE_Q2_K, values.data(), quantized.data(), 0, rows * experts, width,
                                      nullptr) == quantized.size(), "stream overlap quantization failed");
            ggml_backend_tensor_set(weights[i], quantized.data(), 0, quantized.size());
        }
        check(ggml_backend_sched_alloc_graph(sched.get(), graph), "stream overlap graph allocation failed");
        device_bytes = ggml_backend_sched_get_buffer_size(sched.get(), backend.get());
        check(ggml_backend_sched_get_n_splits(sched.get()) == splits, "expected three consecutive Hexagon splits");
        int packed = 0;
        ggml_log_callback previous;
        void * previous_data;
        ggml_log_get(&previous, &previous_data);
        ggml_log_set([](ggml_log_level, const char * message, void * data) {
            int count = 0;
            char end = 0;
            if (std::sscanf(message, "ggml_backend_sched_compute_splits: %d streamed weights packed ahead%c",
                            &count, &end) == 2 && end == '\n') {
                *static_cast<int *>(data) += count;
            }
        }, &packed);
        const auto status = ggml_backend_sched_graph_compute(sched.get(), graph);
        ggml_log_set(previous, previous_data);
        check(status == GGML_STATUS_SUCCESS, "stream overlap graph compute failed");
        check(packed == (overlap ? splits - 1 : 0), "unexpected number of streamed weights packed ahead");

        std::vector<float> result;
        for (const auto * output : outputs) {
            const size_t offset = result.size();
            result.resize(offset + ggml_nelements(output));
            ggml_backend_tensor_get(output, result.data() + offset, 0, ggml_nbytes(output));
        }
        return result;
    };
    size_t serial_bytes = 0;
    size_t overlap_bytes = 0;
    size_t fit_bytes = 0;
    const auto serial = run(false, false, serial_bytes);
    check(std::all_of(serial.begin(), serial.end(), [](float value) { return std::isfinite(value) && value > 0; }),
          "serial streamed expert output is invalid");
    check(run(true, false, overlap_bytes) == serial, "packing streamed weights ahead changed the outputs");
    run(true, true, fit_bytes);
    std::printf("Stream staging bytes: serial = %zu, overlap = %zu, size only = %zu\n", serial_bytes, overlap_bytes, fit_bytes);
    check(overlap_bytes > serial_bytes && fit_bytes == overlap_bytes,
          "size-only reservation must include the overlap staging buffer");
    std::puts("Hexagon scheduler stream overlap: PASS");
}

void check_repack_type(ggml_backend_t backend, ggml_type type, int & checks) {
    auto * ctx = ggml_init({ggml_tensor_overhead() * 16, nullptr, true});
    check(ctx != nullptr, "REPACK context allocation failed");
    auto * overwrite = ggml_new_tensor_2d(ctx, type, 256, 32);
    auto * streamed = ggml_new_tensor_2d(ctx, type, 256, 32);
    auto * strided = ggml_new_tensor_2d(ctx, type, 256, 32);
    auto * copied = ggml_new_tensor_2d(ctx, type, 256, 32);
    auto * alias = ggml_view_tensor(ctx, overwrite);
    auto * buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
    check(buffer != nullptr, "REPACK buffer allocation failed");
    ggml_backend_buffer_set_usage(buffer, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

    const size_t bytes = ggml_nbytes(overwrite);
    const size_t half = bytes / 2;
    const size_t row = ggml_row_size(type, 256);
    if (std::strncmp(ggml_backend_name(backend), "HTP", 3) == 0) {
        const size_t allocated = ggml_backend_buft_get_alloc_size(ggml_backend_buffer_get_type(buffer), overwrite);
        const bool needs_canonical = type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K || type == GGML_TYPE_Q6_K;
        check(needs_canonical ? allocated >= 2 * bytes : allocated < 2 * bytes,
              "REPACK canonical storage is missing from the buffer allocation or duplicated for a reversible type");
        ++checks;
    }
    std::vector<float> values(256 * 32);
    const std::vector<float> importance(256, 1.0f);
    const float * imatrix = ggml_quantize_requires_imatrix(type) ? importance.data() : nullptr;
    std::vector<uint8_t> a(bytes), b(bytes), actual(bytes), expected(bytes);
    for (size_t i = 0; i < values.size(); ++i) {
        values[i] = float(int(i % 97) - 48) / 31.0f;
    }
    check(ggml_quantize_chunk(type, values.data(), a.data(), 0, 32, 256, imatrix) == bytes, "REPACK quantization failed");
    for (size_t i = 0; i < values.size(); ++i) {
        values[i] = float(int(i % 67) - 33) / 19.0f;
    }
    check(ggml_quantize_chunk(type, values.data(), b.data(), 0, 32, 256, imatrix) == bytes, "REPACK quantization failed");
    check_runtime_repack(backend, type, a, b, checks);
    if (type == GGML_TYPE_Q2_K || type == GGML_TYPE_IQ2_XXS) {
        check_expert_slice_update(backend, type, a, b, checks);
    }
    auto verify = [&](ggml_tensor * tensor, const char * name, bool compute = false) {
        ggml_backend_tensor_get(tensor, actual.data(), 0, bytes);
        const bool passed = actual == expected;
        std::printf("%s %s: %s\n", ggml_type_name(type), name, passed ? "PASS" : "FAIL");
        check(passed, "REPACK canonical bytes changed");
        ++checks;
        if (compute) {
            check_repack_matmul(backend, tensor, expected, name, checks);
        }
    };

    expected = a;
    ggml_backend_tensor_set(overwrite, a.data(), 0, bytes);
    verify(overwrite, "full");
    std::vector<uint8_t> slice(row + 3);
    ggml_backend_tensor_get(overwrite, slice.data(), row / 2 + 1, slice.size());
    check(std::equal(slice.begin(), slice.end(), a.begin() + row / 2 + 1), "REPACK partial byte readback changed");
    ++checks;
    std::copy(b.begin() + half, b.end(), expected.begin() + half);
    for (int repeat = 0; repeat < 2; ++repeat) {
        ggml_backend_tensor_set(overwrite, b.data() + half, half, half);
        verify(overwrite, repeat == 0 ? "partial" : "repeat", repeat == 1);
    }

    ggml_backend_tensor_set(streamed, a.data(), 0, half);
    ggml_backend_tensor_set(streamed, a.data(), 0, half);
    ggml_backend_tensor_set(streamed, b.data() + half, half, half);
    verify(streamed, "streamed-overlap", true);

    ggml_backend_tensor_set(strided, a.data(), 0, bytes);
    for (int repeat = 0; repeat < 2; ++repeat) {
        ggml_backend_tensor_set_2d(strided, b.data() + half, half, row, 16, row, row);
        std::vector<uint8_t> upper(half);
        ggml_backend_tensor_get_2d(strided, upper.data(), half, row, 16, row, row);
        check(std::equal(upper.begin(), upper.end(), b.begin() + half), "REPACK strided readback changed");
        verify(strided, repeat == 0 ? "strided" : "strided-repeat", repeat == 1);
    }
    std::vector<uint8_t> unaligned(11, 0xff);
    ggml_backend_tensor_get_2d(strided, unaligned.data(), row - 2, 5, 2, row + 1, 6);
    check(std::equal(unaligned.begin(), unaligned.begin() + 5, a.begin() + row - 2) &&
          unaligned[5] == 0xff && std::equal(unaligned.begin() + 6, unaligned.end(), a.begin() + 2 * row - 1),
          "REPACK unaligned strided readback changed");
    ++checks;

    ggml_backend_tensor_copy_async(backend, backend, overwrite, copied);
    ggml_backend_synchronize(backend);
    verify(copied, "copy");
    std::copy(b.begin(), b.begin() + row, expected.begin());
    ggml_backend_tensor_set(copied, b.data(), 0, row);
    verify(copied, "copy-partial", true);

    ggml_backend_buffer_clear(buffer, 0);
    ggml_backend_tensor_get(overwrite, expected.data(), 0, bytes);
    std::copy(b.begin() + half, b.end(), expected.begin() + half);
    ggml_backend_tensor_set(overwrite, b.data() + half, half, half);
    verify(overwrite, "clear-partial");
    expected = a;
    ggml_backend_tensor_set(overwrite, a.data(), 0, bytes);
    verify(overwrite, "replace-full");
    verify(alias, "alias-read");
    expected = b;
    ggml_backend_tensor_set(alias, b.data(), 0, bytes);
    verify(overwrite, "alias-full-write");
    ggml_backend_tensor_set(overwrite, a.data(), 0, bytes);
    expected = a;
    std::copy(b.begin() + half, b.end(), expected.begin() + half);
    ggml_backend_tensor_set(alias, b.data() + half, half, half);
    verify(overwrite, "alias-partial-write", true);
    expected = b;
    ggml_backend_tensor_set(overwrite, b.data(), 0, half);
    verify(alias, "alias-base-update");
    check_repack_matmul(backend, overwrite, expected, "alias-base-update", checks);
    ggml_backend_buffer_clear(buffer, 0);
    ggml_backend_tensor_get(overwrite, expected.data(), 0, bytes);
    verify(alias, "alias-clear");

    if (type == GGML_TYPE_Q8_0 && std::strncmp(ggml_backend_name(backend), "HTP", 3) == 0) {
        auto * values = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 256, 1);
        auto * indices = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, 1);
        auto * write = ggml_set_rows(ctx, alias, values, indices);
        check(!ggml_backend_supports_op(backend, write), "SET_ROWS accepted a packed destination");
        std::puts("q8_0 packed SET_ROWS rejection: PASS");
        ++checks;
    }
    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
}

void check_repack(const char * name) {
    auto * dev = ggml_backend_dev_by_name(name);
    check(dev != nullptr, "REPACK backend unavailable");
    auto * backend = ggml_backend_dev_init(dev, nullptr);
    check(backend != nullptr, "REPACK backend initialization failed");
    int checks = 0;
    for (ggml_type type : {GGML_TYPE_Q4_0, GGML_TYPE_Q4_1, GGML_TYPE_Q8_0, GGML_TYPE_IQ4_NL,
                          GGML_TYPE_MXFP4, GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K}) {
        check_repack_type(backend, type, checks);
    }
    if (std::strncmp(ggml_backend_name(backend), "HTP", 3) == 0) {
        check_repack_type(backend, GGML_TYPE_Q2_K, checks);
        check_repack_type(backend, GGML_TYPE_IQ2_XXS, checks);
        Probe probe;
        auto * buft = ggml_backend_dev_buffer_type(dev);
        check(ggml_backend_buft_get_alloc_size(buft, probe.product) == ggml_nbytes(probe.product),
              "REPACK expanded a computed F32 tensor");
        ++checks;
        check_computed_float_repack(backend, checks);
        check_foreign_set_rows(backend, checks);
    }
    ggml_backend_free(backend);
    std::printf("REPACK checks: %d passed, 0 failed, 0 unsupported, 0 skipped\n", checks);
}

}  // namespace

int main(int argc, char ** argv) try {
    ggml_backend_load_all();
    if (argc == 2 && std::strcmp(argv[1], "--empty-tensor-buffer-growth") == 0) {
        check_empty_tensor_buffer_growth();
        return 0;
    }
    if (argc == 2 && std::strcmp(argv[1], "--copy-prefix-cpu") == 0) {
        check_copy_prefix_cpu();
        return 0;
    }
    if (argc == 2 && std::strcmp(argv[1], "--copy-prefix-device") == 0) {
        return check_copy_prefix_device();
    }
    if (argc == 3 && std::strcmp(argv[1], "--repack") == 0) {
        check_repack(argv[2]);
        return 0;
    }
    if (argc == 3 && std::strcmp(argv[1], "--stream-overlap") == 0) {
        check_stream_overlap(argv[2]);
        return 0;
    }
    auto * cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    check(cpu != nullptr, "CPU backend unavailable");
    check_empty_tensor_allocation(cpu, false);
    check_empty_tensor_allocation(cpu, true);
    check_host(cpu);
    Probe probe;
    check_shared_buffers(cpu, probe);
    check_plan(cpu, probe);
    check_execution(cpu, cpu);
    ggml_backend_free(cpu);
    cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    check_gpu(cpu);
    ggml_backend_free(cpu);
    std::puts("test-backend-memory: all checks passed");
    return 0;
} catch (const std::exception & error) {
    std::fprintf(stderr, "%s\n", error.what());
    return 1;
}
