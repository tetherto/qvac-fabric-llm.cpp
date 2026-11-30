#include "llama-coreml-moe.h"
#include "llama-model.h"
#include "llama-impl.h"
#include "ggml-metal.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"

#import <CoreML/CoreML.h>
#import <Metal/Metal.h>

#include <atomic>
#include <cmath>
#include <chrono>
#include <cstring>
#include <deque>
#include <map>
#include <fstream>
#include <memory>
#include <mutex>
#include <sstream>
#include <stdexcept>

namespace {
std::mutex registry_mutex;
size_t registered_runtimes = 0;

void require(bool condition, const std::string & message) {
    if (!condition) { throw std::runtime_error(message); }
}

std::string failure_message(NSError * failure, const char * fallback) {
    return failure ? failure.localizedDescription.UTF8String : fallback;
}

void moe_op_cpu(ggml_tensor *, int, int, void *) {
    GGML_ABORT("Core ML MoE custom operations require Metal");
}

MLMultiArray * bind_f16(void * data, NSArray<NSNumber *> * shape, NSError ** failure) {
    NSMutableArray<NSNumber *> * strides = [NSMutableArray arrayWithCapacity:shape.count];
    long stride = 1;
    for (NSInteger i = (NSInteger) shape.count - 1; i >= 0; --i) {
        [strides insertObject:@(stride) atIndex:0];
        stride *= shape[i].longValue;
    }
    return [[MLMultiArray alloc] initWithDataPointer:data shape:shape dataType:MLMultiArrayDataTypeFloat16
        strides:strides deallocator:nil error:failure];
}

// the first row of a call in part, in the last bytes of the plan op's parameters
constexpr size_t row0_offset = GGML_MAX_OP_PARAMS - sizeof(int64_t);
static_assert(row0_offset >= 3 * sizeof(void *), "the custom op parameters overlap the row offset");

using clock_type = std::chrono::steady_clock;
double ms_between(clock_type::time_point a, clock_type::time_point b) {
    return std::chrono::duration<double, std::milli>(b - a).count();
}

bool execute(ggml_backend_t backend, ggml_tensor * dst, void * userdata);
} // namespace

// one capacity slot taken by a (token, expert) pair
struct moe_slot {
    int32_t token;  // in the call's rows
    int32_t row;    // expert slot * capacity + position
    float   weight;
};

// one call of the sidecar: the rows [row0, row0 + n_tokens) of a batch at one layer slot
struct moe_job {
    uint64_t value = 0;
    int layer = 0;
    int buf = 0;
    int64_t n_tokens = 0;
    int64_t row0 = 0;
    const float   * x = nullptr;
    const int32_t * ids = nullptr;
    const float   * weights = nullptr;
    int32_t * gpu_ids = nullptr;
    std::vector<moe_slot> slots;
    clock_type::time_point t_start, t_planned, t_gathered, t_predicted, t_done;
};

struct moe_layer {
    std::vector<MLModel *> halves;       // the experts [h*G/halves, (h+1)*G/halves) of the layer's set
    std::vector<int> slot_of;            // expert -> slot in the set, -1 if not resident
};

// the Neural Engine's inputs and outputs of a call, [n_set, capacity, n_embd] / [n_set, capacity] F16
struct moe_buffers {
    std::vector<uint16_t> x_in, w_in, y_out;
};

namespace {
struct moe_call {
    llama_coreml_moe * owner;
    int il;
    bool join;
};
} // namespace

struct llama_coreml_moe {
    int n_embd = 0, n_ff = 0, n_expert = 0, n_set = 0, capacity = 0, n_halves = 1, min_tokens = 256;
    std::vector<int> layer_phys;
    std::vector<moe_layer> layers;                    // by physical layer
    std::vector<std::unique_ptr<moe_call>> plans, joins;
    // two calls in flight at most (the halves of a pipelined layer): call v uses buffers v % 2
    moe_buffers bufs[2];
    // GPU -> worker: the routing of call v is written; worker -> GPU: its ids are planned, its rows are added
    id<MTLSharedEvent> ready = nil, planned = nil, done = nil;
    // the Neural Engine's rows added to their tokens, [n_embd, n_ubatch] F32 in shared Metal memory, a call's rows at
    // its row0; the worker fills them while the GPU runs its experts, the join adds them once done
    ggml_context * part_ctx = nullptr;
    ggml_backend_buffer_t part_buf = nullptr;
    ggml_tensor * part = nullptr;
    std::vector<uint8_t> dirty;                       // rows of part written since they were last zeroed
    dispatch_queue_t plan_queue = nil;                // planning and gathering, never behind a prediction
    dispatch_queue_t ane_queue = nil;                 // predictions and scatters, in call order
    uint64_t sequence = 0;
    std::deque<std::shared_ptr<moe_job>> pending;     // planned, join not encoded yet
    // the inputs of each graph's plans by (layer slot, row0): their joins read them too, so that the allocator keeps
    // them until the worker, which gathers the input after it released the GPU, is done
    std::map<std::pair<int, int64_t>, ggml_tensor *> plan_inputs;
    std::atomic<bool> failed{false};
    bool registered = false;
    std::mutex error_mutex;
    std::string error;
    uint64_t checked = 0;

    // LLAMA_COREML_MOE_TRACE: per-stage times summed over calls, logged by check()
    bool trace = getenv("LLAMA_COREML_MOE_TRACE") != nullptr;
    std::mutex trace_mutex;
    double t_wait = 0, t_plan = 0, t_gather = 0, t_predict = 0, t_scatter = 0;
    uint64_t n_calls = 0, n_slotted = 0, n_pairs = 0;

    ~llama_coreml_moe() {
        if (plan_queue) { dispatch_sync(plan_queue, ^{}); }
        if (ane_queue) { dispatch_sync(ane_queue, ^{}); }
        if (part_buf) { ggml_backend_buffer_free(part_buf); }
        if (part_ctx) { ggml_free(part_ctx); }
        if (registered) {
            std::lock_guard<std::mutex> lock(registry_mutex);
            if (--registered_runtimes == 0) { ggml_backend_metal_set_custom_serial(moe_op_cpu, nullptr); }
        }
    }

    void fail(const std::string & message) {
        std::lock_guard<std::mutex> lock(error_mutex);
        if (error.empty()) { error = message; }
        failed.store(true);
    }

    int set_per_half() const { return n_set / n_halves; }

    void predict(int layer, int half, moe_buffers & b) {
        @autoreleasepool {
            const int G = set_per_half(), C = capacity, K = n_embd;
            const size_t rows = (size_t) half * G * C;
            NSError * failure = nil;
            MLMultiArray * x = bind_f16(b.x_in.data() + rows * K, @[@(G), @(C), @(K)], &failure);
            MLMultiArray * w = x ? bind_f16(b.w_in.data() + rows, @[@(G), @(C), @1], &failure) : nil;
            MLMultiArray * y = w ? bind_f16(b.y_out.data() + rows * K, @[@(G), @(C), @(K)], &failure) : nil;
            require(x && w && y, failure_message(failure, "Core ML MoE binding failed"));
            MLDictionaryFeatureProvider * features = [[MLDictionaryFeatureProvider alloc] initWithDictionary:@{@"x": x, @"w": w} error:&failure];
            require(features, failure_message(failure, "Core ML MoE input provider failed"));
            MLPredictionOptions * options = [[MLPredictionOptions alloc] init];
            options.outputBackings = @{@"y": y};
            id<MLFeatureProvider> result = [layers[layer].halves[half] predictionFromFeatures:features options:options error:&failure];
            require(result, failure_message(failure, "Core ML MoE prediction failed"));
            MLMultiArray * out = [result featureValueForName:@"y"].multiArrayValue;
            require(out && out.dataType == MLMultiArrayDataTypeFloat16 && out.count == (NSInteger) G * C * K, "invalid Core ML MoE output");
            if (out.dataPointer != b.y_out.data() + rows * K) {
                memcpy(b.y_out.data() + rows * K, out.dataPointer, (size_t) G * C * K * sizeof(uint16_t));
            }
        }
    }

    // plan queue: the slots in token order, the rest stays on the GPU; releases the GPU's experts
    void plan(moe_job & job) {
        const int C = capacity, S = n_set, n_used = 8;
        require([ready waitUntilSignaledValue:job.value timeoutMS:60000], "Core ML MoE plan wait timed out");
        job.t_planned = clock_type::now();
        const auto & slot_of = layers[job.layer].slot_of;
        std::vector<int> count(S, 0);
        job.slots.clear();
        job.slots.reserve((size_t) S * C);
        for (int64_t t = 0; t < job.n_tokens; ++t) {
            for (int j = 0; j < n_used; ++j) {
                const int32_t e = job.ids[t * n_used + j];
                const int s = e >= 0 && e < n_expert ? slot_of[e] : -1;
                if (s >= 0 && count[s] < C) {
                    job.slots.push_back({(int32_t) t, s * C + count[s]++, job.weights[t * n_used + j]});
                    job.gpu_ids[t * n_used + j] = -1;
                } else {
                    job.gpu_ids[t * n_used + j] = e;
                }
            }
        }
        planned.signaledValue = job.value;
    }

    // plan queue: the slotted rows in F16 into the call's buffers, once the call two before has used them
    void gather(moe_job & job) {
        const int K = n_embd;
        if (job.value > 2) {
            require([done waitUntilSignaledValue:job.value - 2 timeoutMS:60000], "Core ML MoE buffer wait timed out");
        }
        moe_buffers & b = bufs[job.buf];
        const int C = capacity, S = n_set;
        const size_t n_slots = job.slots.size();
        const moe_slot * sl = job.slots.data();
        const float * x = job.x;
        __fp16 * xi = reinterpret_cast<__fp16 *>(b.x_in.data());
        __fp16 * wi = reinterpret_cast<__fp16 *>(b.w_in.data());
        // only the empty slots are zeroed: the filled ones are written below
        std::vector<uint8_t> used((size_t) S * C, 0);
        for (size_t i = 0; i < n_slots; ++i) { used[sl[i].row] = 1; }
        const uint8_t * u = used.data();
        dispatch_apply(16, DISPATCH_APPLY_AUTO, ^(size_t chunk) {
            for (size_t r = chunk; r < (size_t) S * C; r += 16) {
                if (!u[r]) { memset(xi + r * K, 0, (size_t) K * sizeof(__fp16)); wi[r] = 0; }
            }
            for (size_t i = chunk; i < n_slots; i += 16) {
                const float * src = x + (size_t) sl[i].token * K;
                __fp16 * dst = xi + (size_t) sl[i].row * K;
                for (int k = 0; k < K; ++k) { dst[k] = (__fp16) src[k]; }
                wi[sl[i].row] = (__fp16) sl[i].weight;
            }
        });
        job.t_gathered = clock_type::now();
    }

    // ANE queue: the halves at once (one per Neural Engine on chips with two), then the rows added to their tokens
    void run(moe_job & job) {
        moe_buffers & b = bufs[job.buf];
        if (n_halves == 1) {
            predict(job.layer, 0, b);
        } else {
            __block std::string second;
            const int layer = job.layer;
            moe_buffers * pb = &b;
            dispatch_group_t group = dispatch_group_create();
            for (int h = 1; h < n_halves; ++h) {
                dispatch_group_async(group, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), ^{
                    try { predict(layer, h, *pb); } catch (const std::exception & e) { second = e.what(); }
                });
            }
            std::string first;
            try { predict(layer, 0, b); } catch (const std::exception & e) { first = e.what(); }
            dispatch_group_wait(group, DISPATCH_TIME_FOREVER);
            require(first.empty(), first);
            require(second.empty(), second);
        }
        job.t_predicted = clock_type::now();

        // the GPU added this region's last rows before it reached this call's plan. The slots are in token order: a
        // token's first slot writes its row and the others add to it; dirty rows without slots this time are zeroed
        const int K = n_embd;
        float * out = static_cast<float *>(part->data) + (size_t) job.row0 * K;
        uint8_t * dr = dirty.data() + job.row0;
        const size_t n_slots = job.slots.size();
        const moe_slot * sl = job.slots.data();
        std::vector<uint8_t> has((size_t) job.n_tokens, 0);
        for (size_t i = 0; i < n_slots; ++i) { has[sl[i].token] = 1; }
        for (int64_t t = 0; t < job.n_tokens; ++t) {
            if (dr[t] && !has[t]) { memset(out + (size_t) t * K, 0, (size_t) K * sizeof(float)); }
            dr[t] = has[t];
        }
        const __fp16 * yo = reinterpret_cast<const __fp16 *>(b.y_out.data());
        // 64-channel chunks keep each thread's rows in its own cache lines and vectorize
        const int n_chunks = (K + 63) / 64;
        dispatch_apply(n_chunks, DISPATCH_APPLY_AUTO, ^(size_t chunk) {
            const int k0 = (int) chunk * 64, k1 = std::min(K, k0 + 64);
            for (size_t i = 0; i < n_slots; ++i) {
                float * dst = out + (size_t) sl[i].token * K;
                const __fp16 * src = yo + (size_t) sl[i].row * K;
                if (i == 0 || sl[i - 1].token != sl[i].token) {
                    for (int k = k0; k < k1; ++k) { dst[k] = (float) src[k]; }
                } else {
                    for (int k = k0; k < k1; ++k) { dst[k] += (float) src[k]; }
                }
            }
        });
        job.t_done = clock_type::now();
        if (trace) {
            std::lock_guard<std::mutex> lock(trace_mutex);
            t_wait += ms_between(job.t_start, job.t_planned); t_plan += ms_between(job.t_planned, job.t_gathered);
            t_predict += ms_between(job.t_gathered, job.t_predicted); t_scatter += ms_between(job.t_predicted, job.t_done);
            n_calls++; n_slotted += n_slots; n_pairs += (uint64_t) job.n_tokens * 8;
        }
    }
};

namespace {
bool execute(ggml_backend_t backend, ggml_tensor * dst, void * userdata) {
    auto & call = *static_cast<moe_call *>(userdata);
    auto & state = *call.owner;
    @autoreleasepool {
        try {
            for (int i = 0; i < GGML_MAX_SRC && dst->src[i]; ++i) {
                require(ggml_backend_metal_tensor_is_shared(dst->src[i]), "Core ML MoE requires shared Metal tensors");
            }
            require(ggml_backend_metal_tensor_is_shared(dst), "Core ML MoE requires shared Metal tensors");
            if (call.join) {
                require(!state.pending.empty(), "Core ML MoE join without plan");
                auto job = state.pending.front();
                state.pending.pop_front();
                ggml_backend_metal_shared_event(backend, (__bridge void *) state.done, job->value, true);
                return true;
            }
            auto job = std::make_shared<moe_job>();
            job->value = ++state.sequence;
            job->buf = (int) (job->value % 2);
            job->layer = state.layer_phys[call.il];
            job->n_tokens = dst->ne[1];
            memcpy(&job->row0, (const char *) dst->op_params + row0_offset, sizeof(int64_t));
            job->x = static_cast<const float *>(dst->src[0]->data);
            job->ids = static_cast<const int32_t *>(dst->src[1]->data);
            job->weights = static_cast<const float *>(dst->src[2]->data);
            job->gpu_ids = static_cast<int32_t *>(dst->data);
            job->t_start = clock_type::now();
            require(job->row0 >= 0 && job->row0 + job->n_tokens <= state.part->ne[1], "Core ML MoE rows out of range");
            state.pending.push_back(job);
            ggml_backend_metal_shared_event(backend, (__bridge void *) state.ready, job->value, false);
            llama_coreml_moe * owner = &state;
            dispatch_async(state.plan_queue, ^{
                @autoreleasepool {
                    bool ok = true;
                    try { owner->plan(*job); owner->gather(*job); } catch (const std::exception & e) { owner->fail(e.what()); ok = false; }
                    if (owner->planned.signaledValue < job->value) { owner->planned.signaledValue = job->value; }
                    dispatch_async(owner->ane_queue, ^{
                        @autoreleasepool {
                            if (ok) {
                                try { owner->run(*job); } catch (const std::exception & e) { owner->fail(e.what()); }
                            }
                            // release the GPU in any case, a failure is reported after the graph
                            owner->done.signaledValue = job->value;
                        }
                    });
                }
            });
            // the GPU expert mat-muls read the ids once the worker has planned
            ggml_backend_metal_shared_event(backend, (__bridge void *) state.planned, job->value, true);
            return true;
        } catch (const std::exception & e) {
            state.fail(e.what());
            return false;
        }
    }
}

std::vector<std::string> read_lines(const std::string & path) {
    std::ifstream in(path);
    require(in.good(), "cannot read " + path);
    std::vector<std::string> lines;
    for (std::string line; std::getline(in, line);) {
        if (!line.empty() && line[0] != '#') { lines.push_back(line); }
    }
    return lines;
}
} // namespace

llama_coreml_moe * llama_coreml_moe_load(const char * directory, const llama_model & model,
        const std::vector<int> & layer_phys, int64_t n_ubatch, std::string & error) {
    @autoreleasepool {
        try {
            require(directory && directory[0], "no Core ML MoE directory");
            const std::string dir = directory;
            auto state = std::make_unique<llama_coreml_moe>();
            state->n_embd = model.hparams.n_embd;
            state->n_expert = model.hparams.n_expert;
            state->layer_phys = layer_phys;
            int n_phys = 0;
            for (int p : layer_phys) { n_phys = std::max(n_phys, p + 1); }
            for (const auto & line : read_lines(dir + "/config.txt")) {
                std::istringstream in(line);
                std::string key; int value = 0;
                in >> key >> value;
                if (key == "n_embd") { require(value == state->n_embd, "Core ML MoE programs are for another hidden size"); }
                if (key == "n_ff") { state->n_ff = value; }
                if (key == "experts") { state->n_set = value; }
                if (key == "capacity") { state->capacity = value; }
                if (key == "halves") { state->n_halves = value; }
                if (key == "min_tokens") { state->min_tokens = value; }
            }
            if (const char * min = getenv("LLAMA_COREML_MOE_MIN_TOKENS")) { state->min_tokens = atoi(min); }
            require(state->n_set > 0 && state->capacity > 0 && state->n_halves >= 1 && state->n_set % state->n_halves == 0,
                "invalid Core ML MoE config");
            const auto sets = read_lines(dir + "/experts.txt");
            require((int) sets.size() == n_phys, "experts.txt needs one line per physical layer");
            id<MTLDevice> device = MTLCreateSystemDefaultDevice();
            require(device, "no Metal device");
            state->ready = [device newSharedEvent];
            state->planned = [device newSharedEvent];
            state->done = [device newSharedEvent];
            state->plan_queue = dispatch_queue_create("llama-coreml-moe-plan", DISPATCH_QUEUE_SERIAL);
            state->ane_queue = dispatch_queue_create("llama-coreml-moe-ane", DISPATCH_QUEUE_SERIAL);
            {
                ggml_init_params params = { 2 * ggml_tensor_overhead(), nullptr, true };
                state->part_ctx = ggml_init(params);
                state->part = ggml_new_tensor_2d(state->part_ctx, GGML_TYPE_F32, state->n_embd, n_ubatch);
                ggml_set_name(state->part, "coreml_moe_part");
                require(model.dev_layer(0) != nullptr, "Core ML MoE needs the layers on a device");
                state->part_buf = ggml_backend_alloc_ctx_tensors_from_buft(state->part_ctx, ggml_backend_dev_buffer_type(model.dev_layer(0)));
                require(state->part_buf && ggml_backend_metal_tensor_is_shared(state->part), "Core ML MoE needs a shared Metal buffer");
                ggml_backend_buffer_clear(state->part_buf, 0);
                state->dirty.assign(n_ubatch, 0);
            }
            const size_t rows = (size_t) state->n_set * state->capacity;
            for (auto & b : state->bufs) {
                b.x_in.assign(rows * state->n_embd, 0);
                b.w_in.assign(rows, 0);
                b.y_out.assign(rows * state->n_embd, 0);
            }
            MLModelConfiguration * configuration = [[MLModelConfiguration alloc] init];
            configuration.computeUnits = MLComputeUnitsCPUAndNeuralEngine;
            for (int p = 0; p < n_phys; ++p) {
                moe_layer layer;
                layer.slot_of.assign(state->n_expert, -1);
                std::istringstream in(sets[p]);
                int e, s = 0;
                while (in >> e) {
                    require(e >= 0 && e < state->n_expert && layer.slot_of[e] < 0 && s < state->n_set, "invalid experts.txt line");
                    layer.slot_of[e] = s++;
                }
                require(s == state->n_set, "experts.txt line has the wrong number of experts");
                for (int h = 0; h < state->n_halves; ++h) {
                    NSString * path = [NSString stringWithFormat:@"%s/layer%02d_%d.mlmodelc", directory, p, h];
                    NSError * failure = nil;
                    MLModel * program = [MLModel modelWithContentsOfURL:[NSURL fileURLWithPath:path] configuration:configuration error:&failure];
                    require(program, std::string(path.UTF8String) + ": " + failure_message(failure, "Core ML MoE load failed"));
                    layer.halves.push_back(program);
                }
                state->layers.push_back(std::move(layer));
            }
            // the Neural Engine runs a program at full speed only from about its third prediction
            for (int p = 0; p < n_phys; ++p) {
                for (int h = 0; h < state->n_halves; ++h) {
                    for (int r = 0; r < 3; ++r) { state->predict(p, h, state->bufs[0]); }
                }
            }
            for (size_t il = 0; il < layer_phys.size(); ++il) {
                state->plans.push_back(std::make_unique<moe_call>(moe_call{state.get(), (int) il, false}));
                state->joins.push_back(std::make_unique<moe_call>(moe_call{state.get(), (int) il, true}));
            }
            {
                std::lock_guard<std::mutex> lock(registry_mutex);
                ggml_backend_metal_set_custom_serial(moe_op_cpu, execute);
                ++registered_runtimes;
                state->registered = true;
            }
            LLAMA_LOG_INFO("Core ML MoE: %d physical layers, %d resident experts each in %d programs, capacity %d, from %d tokens\n",
                n_phys, state->n_set, state->n_halves, state->capacity, state->min_tokens);
            return state.release();
        } catch (const std::exception & e) {
            error = e.what();
            return nullptr;
        }
    }
}

void llama_coreml_moe_free(llama_coreml_moe * runtime) { delete runtime; }

bool llama_coreml_moe_active(const llama_coreml_moe * runtime, int il, int64_t n_tokens) {
    return runtime && il >= 0 && il < (int) runtime->layer_phys.size() && n_tokens >= runtime->min_tokens;
}

int64_t llama_coreml_moe_min_tokens(const llama_coreml_moe * runtime) {
    return runtime ? runtime->min_tokens : 0;
}

ggml_tensor * llama_coreml_moe_plan(llama_coreml_moe * rt, ggml_context * ctx, ggml_cgraph * graph,
        ggml_tensor * cur, ggml_tensor * selected, ggml_tensor * weights, int il, int64_t row0) {
    const int64_t n_used = selected->ne[0], n_tokens = selected->ne[1];
    GGML_ASSERT(n_used == 8 && cur->ne[0] == rt->n_embd && cur->ne[1] == n_tokens);
    GGML_ASSERT(row0 >= 0 && row0 + n_tokens <= rt->part->ne[1]);
    ggml_tensor * srcs[] = {
        ggml_is_contiguous(cur) ? cur : ggml_cont(ctx, cur),
        ggml_is_contiguous(selected) ? selected : ggml_cont(ctx, selected),
        ggml_cont_2d(ctx, weights, n_used, n_tokens),
    };
    ggml_tensor * ids = ggml_custom_4d(ctx, GGML_TYPE_I32, n_used, n_tokens, 1, 1, srcs, 3, moe_op_cpu, 1, rt->plans[il].get());
    // the call's first row in part, past the custom op's own parameters (function, task count, userdata)
    memcpy((char *) ids->op_params + row0_offset, &row0, sizeof(int64_t));
    ggml_format_name(ids, "coreml_moe_plan-%d", il);
    ggml_build_forward_expand(graph, ids);
    rt->plan_inputs[{il, row0}] = srcs[0];
    return ids;
}

ggml_tensor * llama_coreml_moe_join(llama_coreml_moe * rt, ggml_context * ctx, ggml_cgraph * graph,
        ggml_tensor * moe_out, int il, int64_t row0) {
    GGML_ASSERT(row0 >= 0 && row0 + moe_out->ne[1] <= rt->part->ne[1]);
    ggml_tensor * part = ggml_view_2d(ctx, rt->part, moe_out->ne[0], moe_out->ne[1], rt->part->nb[1], row0 * rt->part->nb[1]);
    // the identity op makes the GPU wait for the worker, then the rows are added; it reads the plan's input, which the
    // worker gathers after the GPU went on, so that the allocator does not reuse that memory before
    const auto it = rt->plan_inputs.find({il, row0});
    GGML_ASSERT(it != rt->plan_inputs.end());
    ggml_tensor * srcs[] = { part, it->second };
    ggml_tensor * joined = ggml_custom_inplace(ctx, moe_out, srcs, 2, moe_op_cpu, 1, rt->joins[il].get());
    ggml_format_name(joined, "coreml_moe_join-%d", il);
    ggml_build_forward_expand(graph, joined);
    return ggml_add(ctx, joined, part);
}

bool llama_coreml_moe_check(llama_coreml_moe * runtime) {
    if (!runtime) { return true; }
    if (runtime->sequence == runtime->checked && !runtime->failed.load()) { return true; }
    dispatch_sync(runtime->plan_queue, ^{});
    dispatch_sync(runtime->ane_queue, ^{});
    runtime->checked = runtime->sequence;
    if (runtime->trace && runtime->n_calls) {
        std::lock_guard<std::mutex> lock(runtime->trace_mutex);
        const double c = (double) runtime->n_calls;
        LLAMA_LOG_INFO("Core ML MoE trace: %llu calls, per call ms: wait %.2f plan+gather %.2f predict %.2f scatter %.2f; ANE took %.1f%% of the pairs\n",
            (unsigned long long) runtime->n_calls, runtime->t_wait / c, runtime->t_plan / c, runtime->t_predict / c,
            runtime->t_scatter / c, 100.0 * runtime->n_slotted / runtime->n_pairs);
        runtime->t_wait = runtime->t_plan = runtime->t_predict = runtime->t_scatter = 0;
        runtime->n_calls = runtime->n_slotted = runtime->n_pairs = 0;
    }
    const bool stopped = !runtime->pending.empty();
    runtime->pending.clear();
    std::lock_guard<std::mutex> lock(runtime->error_mutex);
    if (runtime->error.empty()) { return !stopped; }
    LLAMA_LOG_ERROR("Core ML MoE: %s\n", runtime->error.c_str());
    runtime->error.clear();
    runtime->failed.store(false);
    return false;
}
