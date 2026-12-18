// Two backends of one device that order their work with events (ggml_backend_event_record / _wait), as the scheduler's
// split backends do: a producer writes a tensor with a long graph, a consumer reads it after a wait, directly or through
// an asynchronous copy, and the producer waits for the consumer before it overwrites the tensor. The events are recorded
// again on every round, and the results are read after synchronizing the consumer or its event. A wait that does not
// order the consumer after the producer shows up as values of the previous round (Metal: the backends of a device share
// one command queue, and a wait for an event signaled on it encodes nothing).
// Every device that supports events and async is tested; the others are skipped.

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"

#include <algorithm>
#include <cstdio>
#include <vector>

// the producer's graph: N_ADDS adds of a one-element tensor broadcast over n floats, long enough to still run when the
// consumer's work is committed
static constexpr int64_t N_ELEM   = 4*1024*1024;
static constexpr int     N_ADDS   = 48;
static constexpr int     N_ROUNDS = 12;

struct graph_ctx {
    ggml_context * ctx   = nullptr;
    ggml_cgraph  * gf    = nullptr;
    ggml_gallocr_t alloc = nullptr;

    ~graph_ctx() {
        ggml_gallocr_free(alloc);
        ggml_free(ctx);
    }
};

static ggml_context * new_ctx(size_t n_tensors) {
    ggml_init_params params = {
        /*.mem_size   =*/ ggml_tensor_overhead()*n_tensors + ggml_graph_overhead(),
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    return ggml_init(params);
}

static bool check(const std::vector<float> & got, float want, const char * what, int round) {
    for (size_t i = 0; i < got.size(); i += 4099) {
        if (got[i] != want) {
            fprintf(stderr, "  round %d: %s[%zu] = %g, want %g\n", round, what, i, got[i], want);
            return false;
        }
    }
    if (got.back() != want) {
        fprintf(stderr, "  round %d: %s[last] = %g, want %g\n", round, what, got.back(), want);
        return false;
    }
    return true;
}

static bool test_device(ggml_backend_dev_t dev) {
    ggml_backend_t prod = ggml_backend_dev_init(dev, nullptr);
    ggml_backend_t cons = ggml_backend_dev_init(dev, nullptr);
    if (!prod || !cons) {
        fprintf(stderr, "  failed to init two backends\n");
        ggml_backend_free(prod);
        ggml_backend_free(cons);
        return false;
    }

    ggml_backend_buffer_type_t buft = ggml_backend_dev_buffer_type(dev);

    // the tensors both backends use: the producer's input a, its output x, the consumer's copy xb of it, and its outputs
    ggml_context * ctx_t = new_ctx(8);
    ggml_tensor * a   = ggml_new_tensor_1d(ctx_t, GGML_TYPE_F32, N_ELEM);
    ggml_tensor * one = ggml_new_tensor_1d(ctx_t, GGML_TYPE_F32, 1);
    ggml_tensor * x   = ggml_new_tensor_1d(ctx_t, GGML_TYPE_F32, N_ELEM);
    ggml_tensor * xb  = ggml_new_tensor_1d(ctx_t, GGML_TYPE_F32, N_ELEM);
    ggml_tensor * y   = ggml_new_tensor_1d(ctx_t, GGML_TYPE_F32, N_ELEM);
    ggml_tensor * yb  = ggml_new_tensor_1d(ctx_t, GGML_TYPE_F32, N_ELEM);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx_t, buft);
    if (!buf) {
        fprintf(stderr, "  failed to allocate the tensors\n");
        ggml_free(ctx_t);
        ggml_backend_free(prod);
        ggml_backend_free(cons);
        return false;
    }
    const float one_v = 1.0f;
    ggml_backend_tensor_set(one, &one_v, 0, sizeof(float));

    // producer: x = a + N_ADDS
    graph_ctx gp;
    gp.ctx = new_ctx(N_ADDS + 8);
    gp.gf  = ggml_new_graph(gp.ctx);
    {
        ggml_tensor * t = a;
        for (int i = 0; i < N_ADDS; ++i) {
            t = ggml_add(gp.ctx, t, one);
        }
        ggml_build_forward_expand(gp.gf, ggml_cpy(gp.ctx, t, x));
    }

    // consumer: y = 2*x and yb = 3*xb
    graph_ctx gc;
    gc.ctx = new_ctx(16);
    gc.gf  = ggml_new_graph(gc.ctx);
    ggml_build_forward_expand(gc.gf, ggml_cpy(gc.ctx, ggml_scale(gc.ctx, x,  2.0f), y));
    ggml_build_forward_expand(gc.gf, ggml_cpy(gc.ctx, ggml_scale(gc.ctx, xb, 3.0f), yb));

    gp.alloc = ggml_gallocr_new(buft);
    gc.alloc = ggml_gallocr_new(buft);
    bool ok = ggml_gallocr_alloc_graph(gp.alloc, gp.gf) && ggml_gallocr_alloc_graph(gc.alloc, gc.gf);
    if (!ok) {
        fprintf(stderr, "  failed to allocate the graphs\n");
    }

    ggml_backend_event_t ev_prod = ggml_backend_event_new(dev);
    ggml_backend_event_t ev_cons = ggml_backend_event_new(dev);
    ok = ok && ev_prod && ev_cons;

    std::vector<std::vector<float>> inputs(N_ROUNDS, std::vector<float>(N_ELEM));
    std::vector<float> out(N_ELEM);

    for (int r = 0; ok && r < N_ROUNDS; ++r) {
        const float v = (float) (r + 1);
        std::fill(inputs[r].begin(), inputs[r].end(), v);

        // the producer overwrites a and x, which the consumer's previous round read
        if (r > 0) {
            ggml_backend_event_wait(prod, ev_cons);
        }
        ggml_backend_tensor_set_async(prod, a, inputs[r].data(), 0, ggml_nbytes(a));
        ok = ok && ggml_backend_graph_compute_async(prod, gp.gf) == GGML_STATUS_SUCCESS;
        ggml_backend_event_record(ev_prod, prod);

        // the consumer reads x after the producer's signal, and a copy of it made after the signal
        ggml_backend_event_wait(cons, ev_prod);
        ggml_backend_tensor_copy_async(prod, cons, x, xb);
        ok = ok && ggml_backend_graph_compute_async(cons, gc.gf) == GGML_STATUS_SUCCESS;
        ggml_backend_event_record(ev_cons, cons);

        // the consumer's results: after a synchronize of the consumer, or of its event on odd rounds
        if (r % 2 == 0) {
            ggml_backend_synchronize(cons);
        } else {
            ggml_backend_event_synchronize(ev_cons);
        }
        const float x_v = v + N_ADDS;
        ggml_backend_tensor_get(y, out.data(), 0, ggml_nbytes(y));
        ok = ok && check(out, 2.0f*x_v, "y = 2*x", r);
        ggml_backend_tensor_get(yb, out.data(), 0, ggml_nbytes(yb));
        ok = ok && check(out, 3.0f*x_v, "yb = 3*copy(x)", r);
    }

    ggml_backend_synchronize(prod);
    ggml_backend_synchronize(cons);

    if (ev_prod) {
        ggml_backend_event_free(ev_prod);
    }
    if (ev_cons) {
        ggml_backend_event_free(ev_cons);
    }
    ggml_backend_buffer_free(buf);
    ggml_free(ctx_t);
    ggml_backend_free(prod);
    ggml_backend_free(cons);

    return ok;
}

int main() {
    ggml_backend_load_all();

    int n_tested = 0;
    int n_failed = 0;
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);

        ggml_backend_dev_props props;
        ggml_backend_dev_get_props(dev, &props);
        if (!props.caps.events || !props.caps.async) {
            printf("%s: skipped (no events or async)\n", ggml_backend_dev_name(dev));
            continue;
        }

        const bool ok = test_device(dev);
        printf("%s: %s\n", ggml_backend_dev_name(dev), ok ? "OK" : "FAIL");
        n_tested++;
        n_failed += ok ? 0 : 1;
    }

    printf("%d devices tested, %d failed\n", n_tested, n_failed);

    return n_failed == 0 ? 0 : 1;
}
