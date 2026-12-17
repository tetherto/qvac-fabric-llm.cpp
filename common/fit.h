#pragma once

#include "ggml.h"
#include "llama.h"

#include <string>
#include <vector>

enum common_params_fit_status {
    COMMON_PARAMS_FIT_STATUS_SUCCESS = 0, // found allocations that are projected to fit
    COMMON_PARAMS_FIT_STATUS_FAILURE = 1, // could not find allocations that are projected to fit
    COMMON_PARAMS_FIT_STATUS_ERROR   = 2, // a hard error occurred, e.g. because no model could be found at the specified path
};

// a second model that shares the devices of the main model, e.g. a draft model
//   - its context follows the context of the main model, so its memory is measured again whenever that context changes
//   - shares_model tells the fit that the weights are already counted in the main model, as for an MTP context
struct common_fit_extra_model {
    std::vector<std::string> paths_model;
    llama_model_params * mparams;
    llama_context_params * cparams;
    bool shares_model;
};

// fits mparams and cparams to free device memory (system memory counts only where a device shares it)
//   - returns SUCCESS if parameters fit, FAILURE if they cannot fit, or ERROR on a hard error
//   - restores parameters, tensor split, and null-terminated overrides on FAILURE or ERROR
//   - fit/memory probes are serialized; log-level filtering affects only the probe thread
//   - only parameters that have the same value as in llama_default_model_params are modified
//     with the exception of the context size which is modified if and only if equal to 0
common_params_fit_status common_fit_params(
     const std::vector<std::string> & paths_model,
                 llama_model_params * mparams,
               llama_context_params * cparams,
                              float * tensor_split,          // writable buffer for tensor split, needs at least llama_max_devices elements
   llama_model_tensor_buft_override * tensor_buft_overrides, // null-terminated overrides; automatic placement needs llama_max_tensor_buft_overrides elements
                             size_t * margins,               // margins of memory to leave per device in bytes
                           uint32_t   n_ctx_min,             // minimum context size to set when trying to reduce memory use
       const common_fit_extra_model * extra,                  // model to fit alongside the main one, nullptr if there is none
                               bool   prefetch_weights_auto, // enable prefetch when fitting a dense model
                     ggml_log_level   log_level,              // minimum log level on the probe thread; lower levels go to debug log
                               bool   moe_cache_auto_explicit = false); // opt in to automatic caching on non-CUDA backends

// Automatic acceleration policies, exposed for hardware-independent tests.
bool common_fit_auto_moe_cache_backend(const char * backend_name, bool explicit_auto);

bool common_fit_auto_moe_cache(
        const llama_model_params & mparams, const llama_context_params & cparams,
        uint32_t n_expert, size_t n_devices, bool shares_host, bool cache_supported);

bool common_fit_auto_prefetch_weights(
        const llama_context_params & cparams, bool automatic,
        uint32_t n_expert, size_t n_devices, bool shares_host, bool copy_stream);

// Whether the host-side weights are file pages the system can evict: the load maps the file
// (MMAP, or AUTO where mapping is supported) and no device shares host memory with it.
bool common_fit_host_weights_evictable(
        enum llama_load_mode load_mode, bool mmap_supported, bool any_device_shares_host);

// Bytes a device wraps beyond the mapped weights when it holds them in views no larger than
// max_buffer_size. Consecutive views overlap by the largest tensor plus a page, so no tensor
// straddles two views, and the device counts the overlap twice (see ggml_metal_buffer_map).
size_t common_fit_mapped_views_overlap(
        size_t mapped_size, size_t max_buffer_size, size_t max_tensor_size, size_t page_size);

// Pure decision arithmetic, exposed for tests (tests/test-fit-params.cpp).
// The projected figures are resident demand per row; "shares_host" marks
// devices whose memory is the same physical pool as the host's.

// Deficit (in bytes, >= 0) of the combined host + shared-memory-device budget
// against available host memory. 0 means the combined budget is met.
int64_t common_fit_shared_pool_deficit(
        const std::vector<int64_t> & dev_projected,
        const std::vector<bool>    & shares_host,
                           int64_t   host_free,
                           int64_t   host_projected_resident,
                           int64_t   host_margin);

// Per-device cap for a device that draws from the host pool. The pool budget
// is what stays free after the host's own demand and margin, split evenly
// between the devices that share it. A negative budget is returned unsplit.
int64_t common_fit_shared_pool_target(
                           int64_t   host_free,
                           int64_t   host_projected_resident,
                           int64_t   host_margin,
                            size_t   n_shares_host);

// Context size after the step-2 linear interpolation, guarded against a
// context-independent memory delta (returns n_ctx_min) and clamped to the
// training context. Returns 0 when no reduction can meet the target.
uint32_t common_fit_reduced_n_ctx(
        int64_t  sum_used_target,
        int64_t  sum_projected_used,
        int64_t  sum_projected_used_min_ctx,
        uint32_t hp_nct,
        uint32_t n_ctx_min,
        uint32_t n_streams);

// print estimated memory to stdout
void common_fit_print(
     const std::vector<std::string> & paths_model,
                 llama_model_params * mparams,
               llama_context_params * cparams);

void common_memory_breakdown_print(const llama_context * ctx);

// one row of the memory breakdown: a device, the host or another buffer type
struct common_memory_breakdown_row {
    enum kind_t { DEVICE, HOST, BUFFER_TYPE };

    kind_t      kind = DEVICE;
    std::string name;        // device or buffer type name, "Host" for the host row
    std::string description; // device description, empty otherwise
    int64_t     total = 0;   // device memory in bytes, 0 unless kind == DEVICE
    int64_t     free  = 0;   // free device memory in bytes, 0 unless kind == DEVICE
    size_t      model   = 0; // bytes held by this context, by kind of buffer
    size_t      context = 0;
    size_t      compute = 0;
};

// memory a model needs at the min and max context --fit may pick
struct common_memory_reports {
    uint32_t n_ctx_train = 0;
    uint32_t n_ctx_max   = 0; // the largest context that fits the free device memory right now
    uint32_t n_ctx_min   = 0; // --fit-ctx (the smallest context --fit may pick), with the placement set in params
    std::vector<common_memory_breakdown_row> info_max; // breakdown at n_ctx_max
    std::vector<common_memory_breakdown_row> info_min; // breakdown at n_ctx_min
};

// rows of common_memory_breakdown_print: model devices first, then host
std::vector<common_memory_breakdown_row> common_memory_breakdown_rows(const llama_context * ctx);

// load model + context with no_alloc and return the memory breakdown, params are used as-is
// n_ctx_train and n_ctx are optional outputs; throws on failure
std::vector<common_memory_breakdown_row> common_fit_measure(
     const std::vector<std::string> & paths_model,
           const llama_model_params * mparams,
         const llama_context_params * cparams,
                           uint32_t * n_ctx_train,
                           uint32_t * n_ctx,
                     ggml_log_level   log_level);

struct common_params;

// measure min and max without allocating, params may be modified as with --fit; throws on failure
common_memory_reports common_measure_memory(common_params & params);

struct common_device_memory_data {
    int64_t total;
    int64_t free;
    size_t  model;
    size_t  context;
    size_t  compute;
    size_t  model_copied  = 0; // part of model the CPU holds in its own layout, such as CPU_REPACK; host row only
    size_t  model_wrapped = 0; // part of model a device's mapping wraps too, such as a tied embedding; host row only
};

using common_device_memory_data_vec = std::vector<common_device_memory_data>;

// Host-side weights the load keeps resident: only the copied ones when the mapped file pages are evictable
// (see common_fit_host_weights_evictable), otherwise all of them but those a device's mapping wraps too,
// which its own row already counts.
size_t common_fit_host_model_resident(
           const llama_model_params & mparams,
    const std::vector<ggml_backend_dev_t> & devs,
    const common_device_memory_data & host_row);

// Load a model + context with no_alloc and return the per-device memory breakdown.
common_device_memory_data_vec common_get_device_memory_data(
     const std::vector<std::string> & paths_model,
           const llama_model_params * mparams,
         const llama_context_params * cparams,
    std::vector<ggml_backend_dev_t> & devs,
                           uint32_t & hp_ngl,
                           uint32_t & hp_ngl_skip,
                           uint32_t & hp_n_ctx_train,
                           uint32_t & hp_n_expert,
                     ggml_log_level   log_level);

// memory of the extra model of a fit, measured as the fit measures it; a borrowing draft is measured next to the main model
// the rows are the extra model's own, on its devices
common_device_memory_data_vec common_get_extra_device_memory_data(
       const common_fit_extra_model * extra,
     const std::vector<std::string> & paths_main,
           const llama_model_params * mparams_main,
         const llama_context_params * cparams_main,
    std::vector<ggml_backend_dev_t> & devs,
                           uint32_t & hp_ngl,
                           uint32_t & hp_ngl_skip,
                           uint32_t & hp_n_ctx_train,
                           uint32_t & hp_n_expert,
                     ggml_log_level   log_level);

// what common_get_device_memory_data reports for the main model at the parameters a fit leaves in place
struct common_fit_measurement {
    bool                            measured     = false;
    common_device_memory_data_vec   memory;               // one row per device, then a trailing host row
    std::vector<ggml_backend_dev_t> devs;
    uint32_t                        n_layer      = 0;
    uint32_t                        n_layer_skip = 0;   // skipped NextN layers, as hp_ngl_skip
    uint32_t                        n_ctx_train  = 0;
    uint32_t                        n_expert     = 0;
};

// common_fit_params, then the memory of the parameters it leaves in mparams and cparams
//   - a fit that needs no changes reuses its first probe; any other outcome is measured by one more probe
//   - nothing is measured on ERROR
common_params_fit_status common_fit_params_measured(
     const std::vector<std::string> & paths_model,
                 llama_model_params * mparams,
               llama_context_params * cparams,
                              float * tensor_split,
   llama_model_tensor_buft_override * tensor_buft_overrides,
                             size_t * margins,
                           uint32_t   n_ctx_min,
      const common_fit_extra_model * extra,
                               bool   prefetch_weights_auto,
                     ggml_log_level   log_level,
             common_fit_measurement * measurement,
                               bool   moe_cache_auto_explicit = false);
