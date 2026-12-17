#include <chrono>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <mutex>
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cuda.h"
#include "json.hpp"
#include "model_io/gguf_io.h"
#include "model/diffusion/dflow.hpp"
#include "stable-diffusion.h"

using Json = nlohmann::json;
static thread_local std::string last_error;
static void check(bool ok, const std::string& message) {
    if (!ok) throw std::runtime_error(message);
}

struct Graph {
    ggml_context* ctx = nullptr;
    ggml_gallocr_t alloc = nullptr;
    ggml_cgraph* graph = nullptr;
    ggml_cgraph* single_op = nullptr;
    ggml_tensor* out = nullptr;
    std::vector<std::pair<ggml_tensor*, int>> inputs;
    int64_t n = 0, l = 0;
    float scale = 1.f;
    bool mask = false;
    bool base_mask = false;
    ~Graph() {
        if (alloc) ggml_gallocr_free(alloc);
        if (ctx) ggml_free(ctx);
    }
};

struct Bridge {
    ggml_backend_t backend = nullptr;
    ggml_context* params = nullptr;
    ggml_backend_buffer_t buffer = nullptr;
    std::unique_ptr<DFlow::Model> model;
    std::map<int, std::unique_ptr<Graph>> graphs;
    std::mutex mutex;
    std::map<std::string, uint64_t> calls{{"refiner",0},{"full",0},{"drop",0}};
    std::map<int, size_t> bf16_activation_matmuls;
    size_t quantized = 0, count = 0, max_graph_bytes = 0, graph_builds = 0;
    int64_t text_width = 2304;
    double milliseconds = 0;
    std::map<std::string, std::map<std::string, double>> stage_ms;
    std::map<std::string, std::map<std::string, double>> op_profile_ms;
    bool low_memory = true;
    bool profile_each_op = std::getenv("DFLOW_PROFILE_OPS") != nullptr;
    std::string info;
    ~Bridge() {
        if (backend) ggml_backend_synchronize(backend);
        graphs.clear();
        if (buffer) ggml_backend_buffer_free(buffer);
        if (params) ggml_free(params);
        if (backend) ggml_backend_free(backend);
    }
    void load(const std::string& path, const std::string& variant) {
        check(variant == "BF16" || variant == "Q4_K", "Variant must be BF16 or Q4_K");
        std::vector<TensorStorage> storage;
        std::string error;
        check(read_gguf_file(path, storage, &error), error);
        check(storage.size() == 468, "Unexpected GGUF inventory");
        String2TensorStorage weights;
        for (auto& s : storage) check(weights.emplace(s.name,s).second, "Duplicate weight");
        backend = ggml_backend_cuda_init(0);
        check(backend, "GGML CUDA required; no CPU fallback");
        // Keep the validated F32 activation interface to CUDA quantized matmuls.
        model = std::make_unique<DFlow::Model>(DFlow::DFlowConfig::detect_from_weights(weights,"denoiser"));
        params = ggml_init({ggml_tensor_overhead()*1024, nullptr, true});
        check(params, "Parameter context");
        model->init(params, weights, "denoiser");
        std::map<std::string,ggml_tensor*> tensors;
        model->get_param_tensors(tensors, "denoiser");
        count = tensors.size();
        check(count == 461, "Expected all 461 native parameters");
        buffer = ggml_backend_alloc_ctx_tensors(params, backend);
        check(buffer, "Weight allocation failed");
        ggml_backend_buffer_set_usage(buffer, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        std::ifstream file(path, std::ios::binary);
        auto file_size = std::filesystem::file_size(path);
        for (auto& [name,tensor] : tensors) {
            const auto& s = weights.at(name);
            check(s.type == tensor->type && s.nbytes() == ggml_nbytes(tensor), "Weight dtype/size mismatch: " + name);
            check(s.offset <= file_size && s.nbytes() <= file_size-s.offset, "Truncated weight");
            std::vector<char> bytes(s.nbytes()), back(s.nbytes());
            file.seekg(s.offset); file.read(bytes.data(), bytes.size());
            check(bool(file), "Weight read failed");
            ggml_backend_tensor_set(tensor, bytes.data(), 0, bytes.size());
            ggml_backend_tensor_get(tensor, back.data(), 0, back.size());
            check(bytes == back, "Backend upload mismatch");
            if (ggml_is_quantized(s.type)) {
                check(variant == "Q4_K" && s.type == GGML_TYPE_Q4_K, "Unexpected quantization");
                ++quantized;
            }
        }
        check(quantized == (variant == "BF16" ? 0 : 120), "Quantized tensor count");
    }
    Graph& graph(int64_t n, int64_t l, int path, float scale, bool has_mask, bool has_base_mask) {
        const int key = n == 0 ? 0 : path+1;
        if (low_memory) {
            for (auto it = graphs.begin(); it != graphs.end();) {
                if (it->first != key) {
                    it = graphs.erase(it);
                } else {
                    ++it;
                }
            }
        }
        auto& current = graphs[key];
        if (current && current->n == n && current->l == l && current->scale == scale && current->mask == has_mask && current->base_mask == has_base_mask)
            return *current;
        current.reset();
        auto g = std::make_unique<Graph>();
        g->n = n; g->l = l; g->scale = scale; g->mask = has_mask;
        g->base_mask = has_base_mask;
        g->ctx = ggml_init({ggml_tensor_overhead()*32768 + ggml_graph_overhead_custom(16384,false),nullptr,true});
        check(g->ctx, "Graph context allocation");
        auto input = [&](std::initializer_list<int64_t> dims, int index) {
            auto* tensor = ggml_new_tensor(g->ctx, GGML_TYPE_F32, dims.size(), dims.begin());
            ggml_set_input(tensor); g->inputs.emplace_back(tensor,index); return tensor;
        };
        auto* tx = input({text_width,l},1);
        auto* pe = input({2,2,64,n+l},3);
        if (n == 0) g->out = model->prepare_text(g->ctx,tx,pe);
        else {
            auto* latent = input({96,n},0);
            auto* time = input({256,1},2);
            auto* bias = has_mask ? ggml_cast(g->ctx,input({n+l,(n+l+31)/32*32},4),GGML_TYPE_F16) : nullptr;
            auto* base_bias = has_base_mask ? ggml_cast(g->ctx,input({n+l,(n+l+31)/32*32},5),GGML_TYPE_F16) : nullptr;
            g->out = model->forward(g->ctx,latent,tx,time,pe,path == 0 ? DFlow::Path::Full : DFlow::Path::Drop,scale,bias,base_bias);
        }
        check(g->out->type == GGML_TYPE_F32, "Output must be F32");
        ggml_set_output(g->out);
        g->graph = ggml_new_graph_custom(g->ctx,16384,false);
        ggml_build_forward_expand(g->graph,g->out);
        if (profile_each_op) g->single_op = ggml_new_graph_custom(g->ctx,8,false);
        bf16_activation_matmuls[key] = 0;
        for (int i=0; i<ggml_graph_n_nodes(g->graph); ++i) {
            auto* node = ggml_graph_node(g->graph,i);
            if (node->op == GGML_OP_MUL_MAT && node->src[0]->type == GGML_TYPE_Q4_K && node->src[1]->type == GGML_TYPE_BF16)
                ++bf16_activation_matmuls[key];
            check(ggml_backend_supports_op(backend,node),
                  std::string("Unsupported ")+ggml_backend_name(backend)+" operation "+ggml_op_name(node->op));
        }
        // Cached tensors retain their buffer pointers: each graph owns its allocator.
        g->alloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
        check(g->alloc && ggml_gallocr_alloc_graph(g->alloc,g->graph), "Graph allocation failed");
        current = std::move(g);
        size_t graph_bytes = 0;
        for (auto& [id,cached] : graphs)
            if (cached) graph_bytes += ggml_gallocr_get_buffer_size(cached->alloc,0);
        max_graph_bytes = std::max(max_graph_bytes,graph_bytes);
        ++graph_builds;
        return *current;
    }
    void run(int64_t n, int64_t l, int path, float scale, const float* x, const float* text,
             const float* time, const float* pe, const float* mask, float* destination, const float* base_mask = nullptr) {
        std::lock_guard<std::mutex> guard(mutex);
        check(n >= 0 && n <= 8192 && l > 3 && l < 2048 && (path == 0 || path == 1) && std::isfinite(scale), "Invalid shape/path/scale");
        check(text && pe && destination && (!n || (x && time)), "Null input/output pointer");
        ggml_backend_synchronize(backend);
        auto started = std::chrono::steady_clock::now();
        auto& g = graph(n,l,path,scale,mask != nullptr,base_mask != nullptr);
        auto built = std::chrono::steady_clock::now();
        const float* pointers[] = {x,text,time,pe,mask,base_mask};
        for (auto& [tensor,index] : g.inputs)
            ggml_backend_tensor_set(tensor,pointers[index],0,ggml_nbytes(tensor));
        auto uploaded = std::chrono::steady_clock::now();
        const auto route = n == 0 ? "refiner" : path == 0 ? "full" : "drop";
        if (profile_each_op) {
            // Diagnostic execution serializes every node and disables cross-node fusion.
            for (int i=0; i<ggml_graph_n_nodes(g.graph); ++i) {
                auto* node = ggml_graph_node(g.graph,i);
                if (node->op == GGML_OP_NONE || node->op == GGML_OP_VIEW || node->op == GGML_OP_RESHAPE ||
                    node->op == GGML_OP_PERMUTE || node->op == GGML_OP_TRANSPOSE) continue;
                ggml_graph_clear(g.single_op);
                ggml_graph_add_node(g.single_op,node);
                auto begin = std::chrono::steady_clock::now();
                check(ggml_backend_graph_compute(backend,g.single_op) == GGML_STATUS_SUCCESS, "Profile node failed");
                ggml_backend_synchronize(backend);
                auto end = std::chrono::steady_clock::now();
                std::string label = ggml_op_name(node->op);
                if (node->src[0]) label += std::string(":") + ggml_type_name(node->src[0]->type);
                op_profile_ms[route][label] += std::chrono::duration<double,std::milli>(end-begin).count();
            }
        } else {
            check(ggml_backend_graph_compute(backend,g.graph) == GGML_STATUS_SUCCESS, "Native graph compute failed");
        }
        ggml_backend_synchronize(backend);
        auto computed = std::chrono::steady_clock::now();
        ggml_backend_tensor_get(g.out,destination,0,ggml_nbytes(g.out));
        auto finished = std::chrono::steady_clock::now();
        ++calls.at(route);
        auto ms = [](auto end, auto begin) { return std::chrono::duration<double,std::milli>(end-begin).count(); };
        stage_ms[route]["graph_ms"] += ms(built,started);
        stage_ms[route]["upload_ms"] += ms(uploaded,built);
        stage_ms[route]["compute_and_sync_ms"] += ms(computed,uploaded);
        stage_ms[route]["download_ms"] += ms(finished,computed);
        milliseconds += ms(finished,started);
    }
    const char* describe() {
        info = Json({{"backend",ggml_backend_name(backend)}, {"graph_cache_policy",low_memory ? "one_graph" : "per_route"}, {"bf16_activation_matmuls",bf16_activation_matmuls}, {"calls",calls}, {"weight_tensors",count},
            {"quantized_weight_tensors",quantized}, {"weight_buffer_bytes",ggml_backend_buffer_get_size(buffer)},
            {"uploads_byte_exact",true}, {"max_cached_graph_buffer_bytes",max_graph_bytes},
            {"bridge_ms",milliseconds}, {"stage_ms",stage_ms}, {"graph_builds",graph_builds},
            {"profile_each_op",profile_each_op}, {"op_profile_ms",op_profile_ms},
            {"transfer","host staging; included in image time"}}).dump();
        return info.c_str();
    }
};
extern "C" {
const char* dflow_native_error() { return last_error.c_str(); }
void* dflow_native_open(const char* path, const char* variant) {
    try { check(path && variant,"Null model path/variant"); auto b=std::make_unique<Bridge>(); b->load(path,variant); return b.release(); }
    catch (const std::exception& e) { last_error=e.what(); return nullptr; }
}
int dflow_native_run(void* h,int64_t n,int64_t l,int path,float scale,const float* x,const float* text,
                     const float* time,const float* pe,const float* mask,float* output) {
    try { check(h,"Null model handle"); static_cast<Bridge*>(h)->run(n,l,path,scale,x,text,time,pe,mask,output); return 0; }
    catch (const std::exception& e) { last_error=e.what(); return -1; }
}
int dflow_native_run_v07(void* h,int64_t n,int64_t l,int path,float scale,const float* x,const float* text,
                        const float* time,const float* pe,const float* mask,const float* base_mask,float* output) {
    try { check(h,"Null model handle"); static_cast<Bridge*>(h)->run(n,l,path,scale,x,text,time,pe,mask,output,base_mask); return 0; }
    catch (const std::exception& e) { last_error=e.what(); return -1; }
}
const char* dflow_native_info(void* h) { return static_cast<Bridge*>(h)->describe(); }
void dflow_native_close(void* h) { delete static_cast<Bridge*>(h); }
}
