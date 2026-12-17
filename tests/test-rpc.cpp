#include "ggml-backend.h"
#include "ggml-cpp.h"
#include "ggml.h"
#include "../ggml/src/ggml-impl.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

static bool check_values(const std::vector<float> & values, float expected) {
    for (float value : values) {
        if (std::fabs(value - expected) > 1e-5f) {
            fprintf(stderr, "unexpected value: %.6f, expected %.6f\n", value, expected);
            return false;
        }
    }
    return true;
}

using prefetch_connection_fn = bool (*)(const char *);

static prefetch_connection_fn get_prefetch_connection() {
    ggml_backend_reg_t rpc_reg = ggml_backend_reg_by_name("RPC");
    if (rpc_reg == nullptr) {
        return nullptr;
    }
    return (prefetch_connection_fn) ggml_backend_reg_get_proc_address(rpc_reg, "ggml_backend_rpc_prefetch_connection");
}

static std::vector<std::string> split_endpoints(const std::string & endpoints) {
    std::vector<std::string> result;
    size_t start = 0;
    while (true) {
        size_t separator = endpoints.find(',', start);
        result.push_back(endpoints.substr(start, separator - start));
        if (separator == std::string::npos) {
            break;
        }
        start = separator + 1;
    }
    return result;
}

static int64_t now_ms() {
    return std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
}

static bool check_concurrent_prefetch(prefetch_connection_fn prefetch_connection, const std::string & endpoint) {
    static constexpr size_t n_threads = 8;
    std::vector<uint8_t> ok(n_threads, false);
    std::vector<std::thread> threads;
    threads.reserve(n_threads);
    for (size_t i = 0; i < n_threads; i++) {
        threads.emplace_back([&, i]() {
            ok[i] = prefetch_connection(endpoint.c_str());
        });
    }
    for (auto & thread : threads) {
        thread.join();
    }
    for (uint8_t result : ok) {
        if (!result) {
            fprintf(stderr, "concurrent RPC prefetch failed for %s\n", endpoint.c_str());
            return false;
        }
    }
    return true;
}

static bool check_unreachable_prefetch_timing(prefetch_connection_fn prefetch_connection, const std::string & endpoints) {
    std::vector<std::string> rpc_servers = split_endpoints(endpoints);
    if (rpc_servers.size() < 2) {
        fprintf(stderr, "GGML_RPC_TEST_UNREACHABLE_ENDPOINTS must contain at least two comma-separated endpoints\n");
        return false;
    }

    int64_t start = now_ms();
    if (prefetch_connection(rpc_servers[0].c_str())) {
        fprintf(stderr, "expected unreachable RPC endpoint: %s\n", rpc_servers[0].c_str());
        return false;
    }
    int64_t single_ms = now_ms() - start;

    std::vector<uint8_t> ok(rpc_servers.size(), false);
    std::vector<std::thread> threads;
    threads.reserve(rpc_servers.size());
    start = now_ms();
    for (size_t i = 0; i < rpc_servers.size(); i++) {
        threads.emplace_back([&, i]() {
            ok[i] = prefetch_connection(rpc_servers[i].c_str());
        });
    }
    for (auto & thread : threads) {
        thread.join();
    }
    int64_t parallel_ms = now_ms() - start;

    for (size_t i = 0; i < ok.size(); i++) {
        if (ok[i]) {
            fprintf(stderr, "expected unreachable RPC endpoint: %s\n", rpc_servers[i].c_str());
            return false;
        }
    }
    if (parallel_ms > single_ms * 3 / 2 + 1000) {
        fprintf(stderr, "parallel unreachable RPC prefetch took too long: single=%lld ms parallel=%lld ms\n",
                (long long) single_ms, (long long) parallel_ms);
        return false;
    }
    printf("unreachable RPC prefetch timing: single=%lld ms parallel=%lld ms\n",
           (long long) single_ms, (long long) parallel_ms);
    return true;
}

static bool any_op_offered(ggml_backend_dev_t device, const std::vector<ggml_tensor *> & ops) {
    for (ggml_tensor * op : ops) {
        if (ggml_backend_dev_supports_op(device, op)) {
            fprintf(stderr, "RPC device offers %s, which the remote backend may not implement\n", ggml_op_desc(op));
            return true;
        }
    }
    return false;
}

static bool check_partial_backend_ops_not_offered(ggml_backend_dev_t device) {
    constexpr int64_t group_size = 256;
    constexpr int64_t rows       = 4;
    constexpr int64_t columns    = 2;
    constexpr int64_t d_head     = 8;
    constexpr int64_t n_head     = 2;
    constexpr int64_t length     = 4;

    ggml_init_params params = {
        /* .mem_size   = */ 1024 * 1024,
        /* .mem_buffer = */ nullptr,
        /* .no_alloc   = */ true,
    };
    ggml_context_ptr ctx{ ggml_init(params) };
    if (ctx == nullptr) {
        return false;
    }
    ggml_tensor * activations = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, group_size, columns);
    ggml_tensor * weights     = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_I8, group_size, rows);
    ggml_tensor * scales      = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, rows, 1);
    ggml_tensor * rope_input  = ggml_new_tensor_4d(ctx.get(), GGML_TYPE_F32, d_head, n_head, length, 1);
    ggml_tensor * rope_pe     = ggml_new_tensor_4d(ctx.get(), GGML_TYPE_F32, 2, 2, d_head/2, length);

    // ops with no CUDA, HIP or SYCL kernel; sequences are [L, C]
    constexpr int64_t seq_len  = 8;
    constexpr int64_t channels = 4;
    constexpr int64_t hidden   = 4;
    auto f32 = [&](int64_t ne0, int64_t ne1 = 1, int64_t ne2 = 1, int64_t ne3 = 1) {
        return ggml_new_tensor_4d(ctx.get(), GGML_TYPE_F32, ne0, ne1, ne2, ne3);
    };
    auto i32 = [&](int64_t ne0) {
        return ggml_new_tensor_1d(ctx.get(), GGML_TYPE_I32, ne0);
    };
    ggml_tensor * seq = f32(seq_len, channels);

    const std::vector<ggml_tensor *> ops = {
        ggml_mul_mat_convrot(ctx.get(), activations, weights, scales, group_size),
        ggml_convrot(ctx.get(), activations, group_size),
        ggml_rope_flux(ctx.get(), rope_input, rope_pe),
        ggml_affine_prelu(ctx.get(), f32(channels, seq_len, channels), f32(channels, channels),
                          f32(channels, channels), f32(channels)),
        ggml_bias_gelu(ctx.get(), seq, f32(channels)),
        ggml_channel_shuffle(ctx.get(), f32(seq_len, 2, channels), 2),
        ggml_conv_1d_dw_direct(ctx.get(), seq, f32(3, 1, channels), f32(channels), 1),
        ggml_gru(ctx.get(), f32(hidden, 3*hidden), f32(3*hidden, 1, 2), f32(3*hidden), false),
        ggml_lstm_cell(ctx.get(), f32(4*hidden, 1), f32(hidden, 1)),
        ggml_norm_channel(ctx.get(), seq, f32(channels), f32(channels), 1e-5f),
        ggml_pad_replicate_1d(ctx.get(), seq, 1, 1),
        ggml_scale_residual(ctx.get(), seq, f32(channels), f32(channels), f32(seq_len, channels)),
        ggml_snake(ctx.get(), seq, f32(1, channels), f32(1, channels)),
        ggml_tdt_step(ctx.get(), i32(1), i32(1), i32(GGML_TDT_STEP_N_INS), i32(5), i32(GGML_TDT_STEP_N_OUTS),
                      /*blank_id =*/ 0, /*max_symbols_per_step =*/ 1, /*rnnt =*/ 0),
        ggml_zero_upsample(ctx.get(), f32(seq_len, channels), 2),
    };
    return !any_op_offered(device, ops);
}

static ggml_backend_ptr init_backend(const std::string & endpoint, ggml_backend_dev_t & device) {
    ggml_backend_reg_t rpc_reg = ggml_backend_reg_by_name("RPC");
    if (rpc_reg == nullptr) {
        return ggml_backend_ptr(nullptr);
    }
    using add_rpc_server_fn = ggml_backend_reg_t (*)(const char *);
    auto add_server = (add_rpc_server_fn) ggml_backend_reg_get_proc_address(rpc_reg, "ggml_backend_rpc_add_server");
    if (add_server == nullptr) {
        return ggml_backend_ptr(nullptr);
    }
    ggml_backend_reg_t reg = add_server(endpoint.c_str());
    if (reg == nullptr || ggml_backend_reg_dev_count(reg) == 0) {
        return ggml_backend_ptr(nullptr);
    }
    device = ggml_backend_reg_dev_get(reg, 0);
    return ggml_backend_ptr(ggml_backend_dev_init(device, nullptr));
}

int main() {
    ggml_backend_load_all();

    auto prefetch_connection = get_prefetch_connection();
    if (prefetch_connection == nullptr) {
        fprintf(stderr, "RPC prefetch connection function is unavailable\n");
        return 1;
    }

    const char * unreachable_endpoints_env = std::getenv("GGML_RPC_TEST_UNREACHABLE_ENDPOINTS");
    bool ran_unreachable_test = unreachable_endpoints_env != nullptr;
    if (ran_unreachable_test) {
        if (!check_unreachable_prefetch_timing(prefetch_connection, unreachable_endpoints_env)) {
            return 1;
        }
    }

    const char * endpoints_env = std::getenv("GGML_RPC_TEST_ENDPOINTS");
    if (endpoints_env == nullptr) {
        printf("GGML_RPC_TEST_ENDPOINTS is not set, skipping live RPC integration test\n");
        return ran_unreachable_test ? 0 : 77;
    }

    std::string endpoints(endpoints_env);
    size_t      separator = endpoints.find(',');
    if (separator == std::string::npos) {
        fprintf(stderr, "GGML_RPC_TEST_ENDPOINTS must contain two comma-separated endpoints\n");
        return 1;
    }
    std::string endpoint_a = endpoints.substr(0, separator);
    std::string endpoint_b = endpoints.substr(separator + 1);

    if (!check_concurrent_prefetch(prefetch_connection, endpoint_a)) {
        return 1;
    }

    ggml_backend_dev_t device_a  = nullptr;
    ggml_backend_dev_t device_b  = nullptr;
    ggml_backend_ptr   backend_a = init_backend(endpoint_a, device_a);
    ggml_backend_ptr   backend_b = init_backend(endpoint_b, device_b);
    if (backend_a == nullptr || backend_b == nullptr) {
        fprintf(stderr, "failed to initialize RPC test backends\n");
        return 1;
    }

    if (!check_partial_backend_ops_not_offered(device_a)) {
        return 1;
    }

    ggml_init_params params = {
        /* .mem_size   = */ 1024 * 1024,
        /* .mem_buffer = */ nullptr,
        /* .no_alloc   = */ true,
    };
    ggml_context_ptr ctx_a{ ggml_init(params) };
    ggml_context_ptr ctx_b{ ggml_init(params) };
    if (ctx_a == nullptr || ctx_b == nullptr) {
        return 1;
    }

    ggml_tensor * tensor_a = ggml_new_tensor_2d(ctx_a.get(), GGML_TYPE_F32, 8, 4);
    ggml_tensor * result_a = ggml_scale(ctx_a.get(), tensor_a, 2.0f);
    ggml_cgraph * graph    = ggml_new_graph_custom(ctx_a.get(), 16, false);
    ggml_build_forward_expand(graph, result_a);
    graph->uid = ggml_graph_next_uid();
    ggml_cgraph * foreign_graph = ggml_new_graph_custom(ctx_a.get(), 1, false);
    ggml_graph_add_node(foreign_graph, tensor_a);

    ggml_tensor *           tensor_b = ggml_new_tensor_2d(ctx_b.get(), GGML_TYPE_F32, 8, 4);
    ggml_backend_buffer_ptr buffer_a(ggml_backend_alloc_ctx_tensors(ctx_a.get(), backend_a.get()));
    ggml_backend_buffer_ptr buffer_b(ggml_backend_alloc_ctx_tensors(ctx_b.get(), backend_b.get()));
    if (buffer_a == nullptr || buffer_b == nullptr) {
        fprintf(stderr, "failed to allocate RPC test buffers\n");
        return 1;
    }

    if (ggml_backend_graph_compute(backend_b.get(), foreign_graph) != GGML_STATUS_SUCCESS) {
        fprintf(stderr, "cross-server graph serialization failed\n");
        return 1;
    }

    const size_t         row_size      = tensor_a->nb[1];
    const size_t         rows          = tensor_a->ne[1];
    const size_t         input_stride  = row_size + 2 * sizeof(float);
    const size_t         output_stride = row_size + 3 * sizeof(float);
    std::vector<uint8_t> input_2d(input_stride * rows, 0);
    std::vector<uint8_t> output_2d(output_stride * rows, 0);
    for (size_t row = 0; row < rows; row++) {
        for (size_t col = 0; col < 8; col++) {
            float value = (float) (row * 8 + col);
            memcpy(input_2d.data() + row * input_stride + col * sizeof(value), &value, sizeof(value));
        }
    }
    ggml_backend_tensor_set_2d_async(backend_a.get(), tensor_a, input_2d.data(), 0, row_size, rows, tensor_a->nb[1],
                                     input_stride);
    ggml_backend_tensor_get_2d_async(backend_a.get(), tensor_a, output_2d.data(), 0, row_size, rows, tensor_a->nb[1],
                                     output_stride);
    ggml_backend_synchronize(backend_a.get());
    for (size_t row = 0; row < rows; row++) {
        if (memcmp(input_2d.data() + row * input_stride, output_2d.data() + row * output_stride, row_size) != 0) {
            fprintf(stderr, "2D RPC transfer mismatch\n");
            return 1;
        }
    }

    {
        ggml_context_ptr ctx_cached{ ggml_init(params) };
        if (ctx_cached == nullptr) {
            return 1;
        }
        ggml_tensor * tensor_cached = ggml_new_tensor_2d(ctx_cached.get(), GGML_TYPE_F32, 1024 * 1024, 3);
        ggml_backend_buffer_ptr buffer_cached(ggml_backend_alloc_ctx_tensors(ctx_cached.get(), backend_a.get()));
        if (buffer_cached == nullptr) {
            return 1;
        }

        const size_t cached_row_size = tensor_cached->nb[1];
        const size_t cached_rows = tensor_cached->ne[1];
        const size_t cached_input_stride = cached_row_size + 2 * sizeof(float);
        const size_t cached_output_stride = cached_row_size + 3 * sizeof(float);
        std::vector<uint8_t> cached_input(cached_input_stride * cached_rows);
        std::vector<uint8_t> cached_output(cached_output_stride * cached_rows, 0);
        for (bool weights : { false, true }) {
            ggml_backend_buffer_set_usage(buffer_cached.get(),
                weights ? GGML_BACKEND_BUFFER_USAGE_WEIGHTS : GGML_BACKEND_BUFFER_USAGE_COMPUTE);
            ggml_set_name(tensor_cached, weights ? "rpc_weight_2d" : "rpc_activation_2d");
            for (size_t row = 0; row < cached_rows; row++) {
                for (size_t i = 0; i < cached_row_size; i++) {
                    cached_input[row * cached_input_stride + i] = (uint8_t) (row + i);
                }
            }

            ggml_backend_tensor_set_2d_async(backend_a.get(), tensor_cached, cached_input.data(), 0, cached_row_size,
                                             cached_rows, tensor_cached->nb[1], cached_input_stride);
            ggml_backend_synchronize(backend_a.get());
            ggml_backend_tensor_memset(tensor_cached, 0, 0, ggml_nbytes(tensor_cached));
            ggml_backend_tensor_set_2d_async(backend_a.get(), tensor_cached, cached_input.data(), 0, cached_row_size,
                                             cached_rows, tensor_cached->nb[1], cached_input_stride);
            ggml_backend_tensor_get_2d_async(backend_a.get(), tensor_cached, cached_output.data(), 0, cached_row_size,
                                             cached_rows, tensor_cached->nb[1], cached_output_stride);
            ggml_backend_synchronize(backend_a.get());
            for (size_t row = 0; row < cached_rows; row++) {
                if (memcmp(cached_input.data() + row * cached_input_stride,
                           cached_output.data() + row * cached_output_stride, cached_row_size) != 0) {
                    fprintf(stderr, "cached 2D RPC transfer mismatch\n");
                    return 1;
                }
            }
        }
    }

    ggml_backend_event_t events[4] = {
        ggml_backend_event_new(device_a),
        ggml_backend_event_new(device_a),
        ggml_backend_event_new(device_a),
        ggml_backend_event_new(device_a),
    };
    for (ggml_backend_event_t event : events) {
        if (event == nullptr) {
            fprintf(stderr, "failed to create RPC event\n");
            return 1;
        }
    }

    std::vector<float> input(ggml_nelements(tensor_a));
    std::vector<std::vector<float>> queued_results(8, std::vector<float>(ggml_nelements(result_a)));
    for (int iteration = 0; iteration < 8; iteration++) {
        if (iteration == 4) {
            ggml_backend_buffer_ptr unrelated(ggml_backend_alloc_buffer(backend_a.get(), 4096));
            if (unrelated == nullptr) {
                fprintf(stderr, "failed to allocate unrelated RPC buffer\n");
                return 1;
            }
        }
        ggml_backend_event_t event = events[iteration % 4];
        ggml_backend_event_synchronize(event);
        std::fill(input.begin(), input.end(), (float) iteration);
        ggml_backend_tensor_set_async(backend_a.get(), tensor_a, input.data(), 0, ggml_nbytes(tensor_a));
        if (ggml_backend_graph_compute_async(backend_a.get(), graph) != GGML_STATUS_SUCCESS) {
            return 1;
        }
        ggml_backend_tensor_get_async(backend_a.get(), result_a, queued_results[iteration].data(), 0,
                                      ggml_nbytes(result_a));
        ggml_backend_event_record(event, backend_a.get());
    }
    ggml_backend_synchronize(backend_a.get());

    for (size_t iteration = 0; iteration < queued_results.size(); iteration++) {
        if (!check_values(queued_results[iteration], 2.0f*iteration)) {
            fprintf(stderr, "queued RPC graph/readback ordering failed at iteration %zu\n", iteration);
            return 1;
        }
    }

    std::vector<float> result(ggml_nelements(result_a));
    ggml_backend_tensor_get(result_a, result.data(), 0, ggml_nbytes(result_a));
    if (!check_values(result, 14.0f)) {
        return 1;
    }

    std::fill(input.begin(), input.end(), 9.0f);
    ggml_backend_tensor_set_async(backend_a.get(), tensor_a, input.data(), 0, ggml_nbytes(tensor_a));
    if (ggml_backend_graph_compute_async(backend_a.get(), graph) != GGML_STATUS_SUCCESS) {
        return 1;
    }
    ggml_backend_tensor_copy_async(backend_a.get(), backend_b.get(), result_a, tensor_b);
    ggml_backend_synchronize(backend_b.get());
    std::vector<float> copied(ggml_nelements(tensor_b));
    ggml_backend_tensor_get(tensor_b, copied.data(), 0, ggml_nbytes(tensor_b));
    if (!check_values(copied, 18.0f)) {
        return 1;
    }

    ggml_backend_tensor_memset(tensor_a, 0, 0, ggml_nbytes(tensor_a));
    std::vector<float> cleared(ggml_nelements(tensor_a), 1.0f);
    ggml_backend_tensor_get(tensor_a, cleared.data(), 0, ggml_nbytes(tensor_a));
    if (!check_values(cleared, 0.0f)) {
        return 1;
    }

    ggml_backend_reg_t rpc_reg = ggml_backend_dev_backend_reg(device_a);
    auto comm_init = (ggml_backend_comm_init_t) ggml_backend_reg_get_proc_address(rpc_reg, "ggml_backend_comm_init");
    auto comm_free = (ggml_backend_comm_free_t) ggml_backend_reg_get_proc_address(rpc_reg, "ggml_backend_comm_free");
    auto comm_allreduce = (ggml_backend_comm_allreduce_tensor_t) ggml_backend_reg_get_proc_address(
        rpc_reg, "ggml_backend_comm_allreduce_tensor");
    if (comm_init == nullptr || comm_free == nullptr || comm_allreduce == nullptr) {
        fprintf(stderr, "RPC communicator functions are unavailable\n");
        return 1;
    }

    std::vector<float> ones(ggml_nelements(tensor_a), 1.0f);
    std::vector<float> twos(ggml_nelements(tensor_b), 2.0f);
    ggml_backend_tensor_set(tensor_a, ones.data(), 0, ggml_nbytes(tensor_a));
    ggml_backend_tensor_set(tensor_b, twos.data(), 0, ggml_nbytes(tensor_b));
    tensor_a->flags |= GGML_TENSOR_FLAG_COMPUTE;
    tensor_b->flags |= GGML_TENSOR_FLAG_COMPUTE;
    ggml_backend_t comm_backends[2] = { backend_a.get(), backend_b.get() };
    void *         comm             = comm_init(comm_backends, 2);
    if (comm == nullptr) {
        fprintf(stderr, "failed to initialize RPC communicator\n");
        return 1;
    }
    void * comm_reused = comm_init(comm_backends, 2);
    if (comm_reused == nullptr) {
        fprintf(stderr, "failed to reuse RPC communicator\n");
        return 1;
    }
    ggml_tensor * comm_tensors[2] = { tensor_a, tensor_b };
    if (!comm_allreduce(comm, comm_tensors)) {
        return 1;
    }
    ggml_backend_synchronize(backend_a.get());
    ggml_backend_synchronize(backend_b.get());
    ggml_backend_tensor_get(tensor_a, ones.data(), 0, ggml_nbytes(tensor_a));
    ggml_backend_tensor_get(tensor_b, twos.data(), 0, ggml_nbytes(tensor_b));
    if (!check_values(ones, 3.0f) || !check_values(twos, 3.0f)) {
        return 1;
    }

    std::fill(ones.begin(), ones.end(), 4.0f);
    std::fill(twos.begin(), twos.end(), 5.0f);
    ggml_backend_tensor_set(tensor_a, ones.data(), 0, ggml_nbytes(tensor_a));
    ggml_backend_tensor_set(tensor_b, twos.data(), 0, ggml_nbytes(tensor_b));
    if (!comm_allreduce(comm_reused, comm_tensors)) {
        return 1;
    }
    ggml_backend_synchronize(backend_a.get());
    ggml_backend_synchronize(backend_b.get());
    ggml_backend_tensor_get(tensor_a, ones.data(), 0, ggml_nbytes(tensor_a));
    ggml_backend_tensor_get(tensor_b, twos.data(), 0, ggml_nbytes(tensor_b));
    if (!check_values(ones, 9.0f) || !check_values(twos, 9.0f)) {
        return 1;
    }

    {
        ggml_context_ptr        ctx_large_a{ ggml_init(params) };
        ggml_context_ptr        ctx_large_b{ ggml_init(params) };
        ggml_tensor *           large_a = ggml_new_tensor_1d(ctx_large_a.get(), GGML_TYPE_F32, 32768);
        ggml_tensor *           large_b = ggml_new_tensor_1d(ctx_large_b.get(), GGML_TYPE_F32, 32768);
        ggml_backend_buffer_ptr buffer_large_a(ggml_backend_alloc_ctx_tensors(ctx_large_a.get(), backend_a.get()));
        ggml_backend_buffer_ptr buffer_large_b(ggml_backend_alloc_ctx_tensors(ctx_large_b.get(), backend_b.get()));
        if (buffer_large_a == nullptr || buffer_large_b == nullptr) {
            return 1;
        }
        std::vector<float> large_ones(32768, 1.0f);
        std::vector<float> large_twos(32768, 2.0f);
        ggml_backend_tensor_set(large_a, large_ones.data(), 0, ggml_nbytes(large_a));
        ggml_backend_tensor_set(large_b, large_twos.data(), 0, ggml_nbytes(large_b));
        large_a->flags |= GGML_TENSOR_FLAG_COMPUTE;
        large_b->flags |= GGML_TENSOR_FLAG_COMPUTE;
        ggml_tensor * large_tensors[2] = { large_a, large_b };
        if (!comm_allreduce(comm, large_tensors)) {
            return 1;
        }
        ggml_backend_synchronize(backend_a.get());
        ggml_backend_synchronize(backend_b.get());
        ggml_backend_tensor_get(large_a, large_ones.data(), 0, ggml_nbytes(large_a));
        ggml_backend_tensor_get(large_b, large_twos.data(), 0, ggml_nbytes(large_b));
        if (!check_values(large_ones, 3.0f) || !check_values(large_twos, 3.0f)) {
            return 1;
        }
    }

    comm_free(comm);

    std::fill(ones.begin(), ones.end(), 6.0f);
    std::fill(twos.begin(), twos.end(), 7.0f);
    ggml_backend_tensor_set(tensor_a, ones.data(), 0, ggml_nbytes(tensor_a));
    ggml_backend_tensor_set(tensor_b, twos.data(), 0, ggml_nbytes(tensor_b));
    if (!comm_allreduce(comm_reused, comm_tensors)) {
        fprintf(stderr, "reused RPC communicator stopped after releasing first handle\n");
        return 1;
    }
    ggml_backend_synchronize(backend_a.get());
    ggml_backend_synchronize(backend_b.get());
    ggml_backend_tensor_get(tensor_a, ones.data(), 0, ggml_nbytes(tensor_a));
    ggml_backend_tensor_get(tensor_b, twos.data(), 0, ggml_nbytes(tensor_b));
    if (!check_values(ones, 13.0f) || !check_values(twos, 13.0f)) {
        return 1;
    }

    comm_free(comm_reused);

    void * comm_reinitialized = comm_init(comm_backends, 2);
    if (comm_reinitialized == nullptr) {
        fprintf(stderr, "failed to reinitialize RPC communicator\n");
        return 1;
    }
    std::fill(ones.begin(), ones.end(), 8.0f);
    std::fill(twos.begin(), twos.end(), 9.0f);
    ggml_backend_tensor_set(tensor_a, ones.data(), 0, ggml_nbytes(tensor_a));
    ggml_backend_tensor_set(tensor_b, twos.data(), 0, ggml_nbytes(tensor_b));
    if (!comm_allreduce(comm_reinitialized, comm_tensors)) {
        return 1;
    }
    ggml_backend_synchronize(backend_a.get());
    ggml_backend_synchronize(backend_b.get());
    ggml_backend_tensor_get(tensor_a, ones.data(), 0, ggml_nbytes(tensor_a));
    ggml_backend_tensor_get(tensor_b, twos.data(), 0, ggml_nbytes(tensor_b));
    if (!check_values(ones, 17.0f) || !check_values(twos, 17.0f)) {
        return 1;
    }
    comm_free(comm_reinitialized);

    ggml_backend_synchronize(backend_a.get());
    ggml_backend_synchronize(backend_b.get());

    for (ggml_backend_event_t event : events) {
        ggml_backend_event_free(event);
    }

    printf("RPC integration test passed\n");
    return 0;
}
