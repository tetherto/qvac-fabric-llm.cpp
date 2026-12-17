#include <cmath>
#include <iostream>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include "core/ggml_extend.hpp"
#include "core/measurement_cache.h"

namespace measurement_reuse_test {
    constexpr int GRAPH_NODES            = 32;
    constexpr int THREADS                = 1;
    constexpr float GAIN                 = 2.f;
    constexpr float TOLERANCE            = 1e-6f;
    constexpr size_t OWN_CONTEXT_TENSORS = 1;
    constexpr size_t SMALL_GRAPH_BYTES   = 1024;
    constexpr size_t LARGE_GRAPH_BYTES   = 4096;
    constexpr sd::GraphSignature SMALL_GRAPH = 1;
    constexpr sd::GraphSignature LARGE_GRAPH = 2;
    const std::vector<float> INPUT_VALUES    = {1.f, -2.f, 3.5f, 4.f, -5.25f};

    void expect(bool condition, const std::string& message) {
        if (!condition) {
            throw std::runtime_error(message);
        }
    }

    int64_t input_size() {
        return static_cast<int64_t>(INPUT_VALUES.size());
    }

    struct PreallocatedInput {
        ggml_context* ctx = ggml_init({OWN_CONTEXT_TENSORS * ggml_tensor_overhead(), nullptr, true});
        ggml_tensor* tensor;
        ggml_backend_buffer_t buffer;

        explicit PreallocatedInput(ggml_backend_t backend) {
            tensor = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, input_size());
            ggml_set_input(tensor);
            buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
            expect(buffer != nullptr && tensor->data != nullptr, "the input must be allocated ahead of the graph");
            ggml_backend_tensor_set(tensor, INPUT_VALUES.data(), 0, ggml_nbytes(tensor));
        }
        ~PreallocatedInput() {
            ggml_backend_buffer_free(buffer);
            ggml_free(ctx);
        }
    };

    struct InputRunner : public GGMLRunner {
        PreallocatedInput preallocated;

        explicit InputRunner(ggml_backend_t backend)
            : GGMLRunner(backend), preallocated(backend) {}

        std::string get_desc() override {
            return "measurement reuse test";
        }

        std::optional<sd::Tensor<float>> run(bool with_preallocated_input) {
            const sd::Tensor<float> workspace_input({input_size()}, INPUT_VALUES);
            auto get_graph = [&]() {
                ggml_cgraph* graph = new_graph_custom(GRAPH_NODES);
                ggml_tensor* input = with_preallocated_input ? preallocated.tensor : make_input(workspace_input);
                ggml_build_forward_expand(graph, ggml_scale(compute_ctx, input, GAIN));
                return graph;
            };
            return compute(get_graph, THREADS, false);
        }
    };

    bool values_are_scaled(const float* output) {
        for (size_t i = 0; i < INPUT_VALUES.size(); ++i) {
            if (std::fabs(output[i] - GAIN * INPUT_VALUES[i]) > TOLERANCE) {
                return false;
            }
        }
        return true;
    }

    void expect_scaled_input(const std::optional<sd::Tensor<float>>& output) {
        expect(output.has_value() && output->numel() == input_size(), "the run must return one value per input value");
        expect(values_are_scaled(output->data()), "the output must be the scaled input");
    }

    void expect_run(InputRunner& runner, bool with_preallocated_input, size_t expected_measurements, const std::string& message) {
        expect_scaled_input(runner.run(with_preallocated_input));
        expect(runner.full_graph_measurement_count() == expected_measurements, message);
    }

    void test_measurement_follows_the_input_allocation(ggml_backend_t backend) {
        InputRunner runner(backend);
        expect_run(runner, false, 1, "the first run must measure its graph");
        expect_run(runner, false, 1, "an unchanged graph must reuse its measurement");
        expect_run(runner, true, 2, "a preallocated input must be measured again");
        expect_run(runner, true, 2, "an unchanged preallocated input must reuse its measurement");
        expect_run(runner, false, 3, "an input that needs the workspace again must be measured again");
    }

    sd::MeasurementCache::Measure measures(ggml_backend_t backend, size_t bytes) {
        return [=]() { return sd::ComputeWorkspace::Measurement{{{backend, bytes}}}; };
    }

    sd::ComputeWorkspace::Measurement fails_to_measure() {
        return {};
    }

    void test_failed_measurement_is_not_cached(ggml_backend_t backend) {
        sd::MeasurementCache cache;
        cache.measure(SMALL_GRAPH, backend, measures(backend, SMALL_GRAPH_BYTES));
        expect(cache.measure(LARGE_GRAPH, backend, fails_to_measure).buffers.empty(), "a failed measurement must be reported");
        const auto retried = cache.measure(LARGE_GRAPH, backend, measures(backend, LARGE_GRAPH_BYTES));
        expect(retried.buffers.size() == 1 && retried.buffers[0].bytes == LARGE_GRAPH_BYTES,
               "the retry after a failed measurement must measure the new graph");
        expect(cache.measured_graphs() == 3, "the failed measurement and its retry must both be counted");
    }

    void test_failed_measurement_keeps_the_previous_graph(ggml_backend_t backend) {
        sd::MeasurementCache cache;
        cache.measure(SMALL_GRAPH, backend, measures(backend, SMALL_GRAPH_BYTES));
        cache.measure(LARGE_GRAPH, backend, fails_to_measure);
        const auto kept = cache.measure(SMALL_GRAPH, backend, fails_to_measure);
        expect(kept.buffers.size() == 1 && kept.buffers[0].bytes == SMALL_GRAPH_BYTES,
               "the previous graph must keep its own measurement");
    }

    void run_tests() {
        ggml_backend_t backend = sd_backend_cpu_init();
        expect(backend != nullptr, "the CPU backend must initialize");
        test_measurement_follows_the_input_allocation(backend);
        test_failed_measurement_is_not_cached(backend);
        test_failed_measurement_keeps_the_previous_graph(backend);
        ggml_backend_free(backend);
    }
}

int main() {
    try {
        measurement_reuse_test::run_tests();
    } catch (const std::exception& error) {
        std::cerr << error.what() << std::endl;
        return 1;
    }
    std::cout << "test-measurement-reuse: ok" << std::endl;
    return 0;
}
