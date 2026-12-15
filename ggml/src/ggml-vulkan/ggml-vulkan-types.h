#pragma once

#include "ggml-vulkan.h"

#include <vulkan/vulkan_core.h>

#if defined(GGML_VULKAN_RUN_TESTS) || defined(GGML_VULKAN_CHECK_RESULTS)
#include <chrono>
#include "ggml-cpu.h"
#endif

#define VULKAN_HPP_DISPATCH_LOADER_DYNAMIC 1

#if VK_HEADER_VERSION >= 301
namespace vk::detail { class DispatchLoaderDynamic; }
using vk::detail::DispatchLoaderDynamic;
#else
namespace vk { class DispatchLoaderDynamic; }
using vk::DispatchLoaderDynamic;
#endif

DispatchLoaderDynamic & ggml_vk_default_dispatcher();

#define VULKAN_HPP_DEFAULT_DISPATCHER ggml_vk_default_dispatcher()

#include <vulkan/vulkan.hpp>

#ifndef VK_NV_cooperative_matrix_decode_vector
#define VK_NV_cooperative_matrix_decode_vector 1
#define VK_NV_COOPERATIVE_MATRIX_DECODE_VECTOR_EXTENSION_NAME "VK_NV_cooperative_matrix_decode_vector"
#define VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_DECODE_VECTOR_FEATURES_NV ((VkStructureType)1000689000)
typedef struct VkPhysicalDeviceCooperativeMatrixDecodeVectorFeaturesNV {
    VkStructureType    sType;
    void*              pNext;
    VkBool32           cooperativeMatrixDecodeVector;
} VkPhysicalDeviceCooperativeMatrixDecodeVectorFeaturesNV;
#endif

#if __has_include(<spirv/unified1/spirv.hpp>)
#    include <spirv/unified1/spirv.hpp>
#elif __has_include(<spirv-headers/spirv.hpp>)
#    include <spirv-headers/spirv.hpp>
#elif __has_include(<spirv.hpp>)
#    include <spirv.hpp>
#else
     // Fallback to let the compiler throw a standard "file not found" error
#    include <spirv/unified1/spirv.hpp>
#endif

#define VMA_VULKAN_VERSION 1004000
#if defined(ANDROID)
#define VMA_STATIC_VULKAN_FUNCTIONS 0
#define VMA_DYNAMIC_VULKAN_FUNCTIONS 1
#endif
#include "vma/VmaUsage.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>

#include <cmath>
#include <cstdint>
#include <cstdlib>

#include <functional>
#include <iomanip>
#include <iostream>
#include <tuple>
#include <vector>
#include <deque>
#include <sstream>
#include <utility>
#include <memory>
#include <limits>
#include <map>
#include <numeric>
#include <set>
#include <unordered_map>
#include <unordered_set>
#include <shared_mutex>
#include <mutex>
#include <future>
#include <condition_variable>
#include <thread>

#if defined(_MSC_VER)
# define NOMINMAX 1
# include <windows.h>
# define YIELD() YieldProcessor()
#elif defined(__clang__) || defined(__GNUC__)
# if defined(__x86_64__) ||defined(__i386__)
#  include <immintrin.h>
#  define YIELD() _mm_pause()
# elif defined(__arm__) || defined(__aarch64__)
#  if defined(__clang__)
#   include <arm_acle.h>
#   define YIELD() __yield()
#  else
#   define YIELD() asm volatile("yield")
#  endif
# endif
#endif

#if !defined(YIELD)
#define YIELD()
#endif

#include "ggml-impl.h"
#include "ggml-backend-impl.h"
#include "vulkan-shaders/flash_attn_shared.h"
#include "ggml-vulkan-shaders.hpp"

#if !defined(VK_KHR_shader_bfloat16)

#define VK_KHR_shader_bfloat16 1
#define VK_KHR_SHADER_BFLOAT16_SPEC_VERSION                          1
#define VK_KHR_SHADER_BFLOAT16_EXTENSION_NAME                        "VK_KHR_shader_bfloat16"
#define VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_BFLOAT16_FEATURES_KHR ((VkStructureType)1000141000)
#define VK_COMPONENT_TYPE_BFLOAT16_KHR                               ((VkComponentTypeKHR)1000141000)

typedef struct VkPhysicalDeviceShaderBfloat16FeaturesKHR {
    VkStructureType                       sType;
    void*                                 pNext;
    VkBool32                              shaderBFloat16Type;
    VkBool32                              shaderBFloat16DotProduct;
    VkBool32                              shaderBFloat16CooperativeMatrix;
} VkPhysicalDeviceShaderBfloat16FeaturesKHR;
#endif

#if !defined(VK_VALVE_shader_mixed_float_dot_product)
#define VK_VALVE_shader_mixed_float_dot_product 1
#define VK_VALVE_SHADER_MIXED_FLOAT_DOT_PRODUCT_SPEC_VERSION 1
#define VK_VALVE_SHADER_MIXED_FLOAT_DOT_PRODUCT_EXTENSION_NAME "VK_VALVE_shader_mixed_float_dot_product"
#define VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_MIXED_FLOAT_DOT_PRODUCT_FEATURES_VALVE ((VkStructureType)1000673000)
typedef struct VkPhysicalDeviceShaderMixedFloatDotProductFeaturesVALVE {
    VkStructureType    sType;
    void*              pNext;
    VkBool32           shaderMixedFloatDotProductFloat16AccFloat32;
    VkBool32           shaderMixedFloatDotProductFloat16AccFloat16;
    VkBool32           shaderMixedFloatDotProductBFloat16Acc;
    VkBool32           shaderMixedFloatDotProductFloat8AccFloat32;
} VkPhysicalDeviceShaderMixedFloatDotProductFeaturesVALVE;
#endif

#if !defined(VK_EXT_shader_ocp_microscaling_types)
#define VK_EXT_shader_ocp_microscaling_types 1
#define VK_EXT_SHADER_OCP_MICROSCALING_TYPES_SPEC_VERSION 1
#define VK_EXT_SHADER_OCP_MICROSCALING_TYPES_EXTENSION_NAME "VK_EXT_shader_ocp_microscaling_types"
#define VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_OCP_MICROSCALING_TYPES_FEATURES_EXT ((VkStructureType)1000672000)
typedef struct VkPhysicalDeviceShaderOCPMicroscalingTypesFeaturesEXT {
    VkStructureType    sType;
    void*              pNext;
    VkBool32           shaderFloat4;
    VkBool32           shaderFloat6;
    VkBool32           shaderFloat8UnsignedE8M0;
    VkBool32           shaderMXInt8;
} VkPhysicalDeviceShaderOCPMicroscalingTypesFeaturesEXT;
#endif

#if !defined(VK_EXT_shader_float8)
#define VK_EXT_shader_float8 1
#define VK_EXT_SHADER_FLOAT8_SPEC_VERSION 1
#define VK_EXT_SHADER_FLOAT8_EXTENSION_NAME "VK_EXT_shader_float8"
#define VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT8_FEATURES_EXT ((VkStructureType)1000567000)
typedef struct VkPhysicalDeviceShaderFloat8FeaturesEXT {
    VkStructureType    sType;
    void*              pNext;
    VkBool32           shaderFloat8;
    VkBool32           shaderFloat8CooperativeMatrix;
} VkPhysicalDeviceShaderFloat8FeaturesEXT;
#endif

#ifndef VK_KHR_INTERNALLY_SYNCHRONIZED_QUEUES_EXTENSION_NAME
#define VK_KHR_INTERNALLY_SYNCHRONIZED_QUEUES_EXTENSION_NAME "VK_KHR_internally_synchronized_queues"
#define VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_INTERNALLY_SYNCHRONIZED_QUEUES_FEATURES_KHR ((VkStructureType)1000504000)
#define VK_DEVICE_QUEUE_CREATE_INTERNALLY_SYNCHRONIZED_BIT_KHR ((VkDeviceQueueCreateFlagBits)0x00000004)

// Compile-time constant guaranteed; no runtime initialization overhead
static constexpr vk::DeviceQueueCreateFlagBits eInternallySynchronizedKHR =
    static_cast<vk::DeviceQueueCreateFlagBits>(0x00000004);

typedef struct VkPhysicalDeviceInternallySynchronizedQueuesFeaturesKHR {
    VkStructureType    sType;
    void* pNext;
    VkBool32           internallySynchronizedQueues;
} VkPhysicalDeviceInternallySynchronizedQueuesFeaturesKHR;
#else
static constexpr vk::DeviceQueueCreateFlagBits eInternallySynchronizedKHR = vk::DeviceQueueCreateFlagBits::eInternallySynchronizedKHR;
#endif

#define ROUNDUP_POW2(M, N) (((M) + (N) - 1) & ~((N) - 1))

#define CEIL_DIV(M, N) (((M) / (N)) + (((M) % (N)) != 0))

static bool is_pow2(uint32_t x) { return x > 1 && (x & (x-1)) == 0; }

#define VK_VENDOR_ID_AMD 0x1002

#define VK_VENDOR_ID_APPLE 0x106b

#define VK_VENDOR_ID_INTEL 0x8086

#define VK_VENDOR_ID_NVIDIA 0x10de

#define VK_VENDOR_ID_QUALCOMM 0x5143
#define VK_VENDOR_ID_ARM 0x13B5

#define VK_VENDOR_ID_SAMSUNG 0x144d

#define VK_DEVICE_DESCRIPTOR_POOL_SIZE 256

#define MINIMUM_TILE_SIZE 32

#define VK_CHECK(err, msg, dev)                                     \
    do {                                                            \
        vk::Result err_;                                            \
        try {                                                       \
            err_ = (err);                                           \
        } catch (vk::DeviceLostError &) {                           \
            ggml_vk_print_device_lost_info(dev);                    \
            GGML_LOG_ERROR("ggml_vulkan: %s at %s:%d\n",            \
                #err, __FILE__, __LINE__);                          \
            throw;                                                  \
        }                                                           \
        if (err_ != vk::Result::eSuccess) {                         \
            GGML_LOG_ERROR("ggml_vulkan: %s error %s at %s:%d\n",   \
                #err, to_string(err_).c_str(), __FILE__, __LINE__); \
            throw vk::SystemError(vk::make_error_code(err_),        \
                "ggml_vulkan: " msg);                               \
        }                                                           \
    } while (0)

#if defined(GGML_VULKAN_DEBUG)
#define VK_LOG_DEBUG(msg)                       \
    do {                                        \
        std::stringstream ss;                   \
        ss << msg;                              \
        GGML_LOG_DEBUG("%s", ss.str().c_str()); \
    } while (0)
#else
#define VK_LOG_DEBUG(msg) ((void) 0)
#endif // GGML_VULKAN_DEBUG

#define MAX_PARAMETER_COUNT 12
// Multi-add's 12-entry ABI stays fixed. A normalized Q8 G2 with both optional
// inputs needs one more storage descriptor on devices whose layout supports it.
static constexpr uint32_t vk_max_storage_bindings = 13;

#define MAX_FUSED_ADDS (MAX_PARAMETER_COUNT - 3)

struct vk_pipeline_struct;

typedef std::shared_ptr<struct vk_pipeline_struct> vk_pipeline;

// the arguments ggml_vk_create_pipeline_func compiles from, kept so a lazy compile skips the registration walk
struct vk_pipeline_creation {
    size_t spv_size;
    const void * spv_data;
    std::string entrypoint;
    uint32_t parameter_count;
    std::array<uint32_t, 3> wg_denoms;
    std::vector<uint32_t> specialization_constants;
    bool disable_robustness;
    bool require_full_subgroups;
    uint32_t required_subgroup_size;
};

struct vk_pipeline_struct {
    std::string name;
    vk::ShaderModule shader_module;
    vk::PipelineLayout layout;
    vk::Pipeline pipeline;
    uint32_t push_constant_size;
    uint32_t parameter_count;
    std::array<uint32_t, 3> wg_denoms;
    uint32_t align;
    // true if fields have been set by ggml_vk_create_pipeline
    bool initialized {};
    // set once under device->compile_mutex when the pipeline is registered, immutable afterwards
    std::unique_ptr<const vk_pipeline_creation> creation;
    // true while a compile is in flight, used to dedupe concurrent claims.
    // Protected by device->compile_mutex.
    bool compile_pending {};
    // set to true when the shader has been compiled
    std::atomic<bool> compiled {};
    // number of registers used, extracted from pipeline executable properties
    uint32_t register_count {};
    // spilled SGPRs + VGPRs and scratch bytes, from the same statistics (RADV reports them)
    uint32_t spilled_regs {};
    uint32_t scratch_size {};

#if defined(VK_EXT_shader_64bit_indexing)
    bool is_64b_indexing {};
#endif
    // linked list of pipelines for multiple compilation variants.
    // currently only used to compile a 64-bit indexing variant.
    vk_pipeline next;
};

typedef std::weak_ptr<vk_pipeline_struct> vk_pipeline_ref;

struct vk_matmul_pipeline_key {
    ggml_type type_a;
    ggml_type type_b;
    bool mul_mat_id;
    bool f16acc;
    bool full_f32 = false;
    bool pf = false;    // register-prefetch KHR coopmat variant (mul_mm_pf_funcs.glsl)
    bool xl = false;    // its 256x256 tile, chosen per shape by ggml_vk_mm_xl_pipeline
    bool stream_k = false;

    bool operator<(const vk_matmul_pipeline_key & o) const {
        return std::tie(type_a, type_b, mul_mat_id, f16acc, full_f32, pf, xl, stream_k)
             < std::tie(o.type_a, o.type_b, o.mul_mat_id, o.f16acc, o.full_f32, o.pf, o.xl, o.stream_k);
    }
};

inline vk_matmul_pipeline_key ggml_vk_full_f32_matmul_key() {
    return { GGML_TYPE_F32, GGML_TYPE_F32, false, false, true };
}

struct vk_matmul_pipeline_pair {
    vk_pipeline unaligned;
    vk_pipeline aligned;
    uint32_t align;
    uint32_t narrow_n_max = 0;
};

struct vk_tile_config {
    std::vector<uint32_t> warptile;
    std::array<uint32_t, 3> wg_denoms;
    uint32_t align;
    uint32_t narrow_n_max = 0;
};

using matmul_tile_selector_t = std::function<uint32_t(
    uint32_t m, uint32_t n, uint32_t k, uint32_t shader_core_count,
    const std::vector<vk_matmul_pipeline_pair>& configs)>;

struct vk_device_struct;
struct vk_irq_keeper;

typedef std::shared_ptr<vk_device_struct> vk_device;

typedef std::weak_ptr<vk_device_struct> vk_device_ref;

struct vk_buffer_struct;

typedef std::shared_ptr<vk_buffer_struct> vk_buffer;

typedef std::weak_ptr<vk_buffer_struct> vk_buffer_ref;

struct ggml_backend_vk_buffer_type_context {
    std::string name;
    vk_device device;
};

struct vk_command_buffer {
    vk::CommandBuffer buf;
    uint64_t use_counter = 0;
    bool in_use = false;
};

struct vk_queue;

struct vk_command_pool {
    void init(vk_device& device, vk_queue *q_);
    void destroy(vk::Device& device);

    vk::CommandPool pool;
    // Using deque so the pointers to command buffers
    // remain valid even if we add more
    std::deque<vk_command_buffer> cmd_buffers;

    vk_queue *q;

    size_t buffers_in_use() const {
        return std::count_if(cmd_buffers.begin(), cmd_buffers.end(),
            [](const auto& cb) { return cb.in_use; });
    }
};

struct vk_queue_handle {
    vk::Queue queue;
    vk_device_ref device;
    std::mutex * device_submit_mutex = nullptr;
    virtual void submit(vk::ArrayProxy<const vk::SubmitInfo> submits, vk::Fence fence) = 0;
    virtual void lock()   {}   // no-op by default (internally synchronized case)
    virtual void unlock() {}
    virtual ~vk_queue_handle() = default;
};

struct vk_queue_handle_synchronized : vk_queue_handle {
    std::mutex mutex;
    void submit(vk::ArrayProxy<const vk::SubmitInfo> submits, vk::Fence fence) override;

    void lock()   override { mutex.lock(); }
    void unlock() override { mutex.unlock(); }
};

struct vk_queue_handle_unsynchronized : vk_queue_handle {
    void submit(vk::ArrayProxy<const vk::SubmitInfo> submits, vk::Fence fence) override;

    // lock()/unlock() inherited no-ops
};

struct vk_queue {
    uint32_t queue_family_index;
    std::shared_ptr<vk_queue_handle> handle;

    vk_command_pool cmd_pool;

    vk::PipelineStageFlags stage_flags;

    bool transfer_only;
};

static constexpr uint32_t mul_mat_vec_max_cols = 8;
// Integer-dot mat-vec column limit where ggml_vk_mmvq_wide() allows it past mul_mat_vec_max_cols.
static constexpr uint32_t mul_mat_vecq_max_cols = 16;
// The WMMA mat-vecs of RADV RDNA3 run up to three 16-column activation tiles.
static constexpr uint32_t mul_mat_vecq_wmma_wide_max_cols = 48;
// The decode hc_up mat-vec fused with DSV4_HC_PRE covers the single column where the unfused Q8_0 k=256 node is the f32 mat-vec.
static constexpr uint32_t hc_up_pre_vec_tokens = 1;
static constexpr uint32_t mul_mat_vec_id_max_tokens = 8;
static constexpr uint32_t mul_mat_vec_id_max_tokens_radv_rdna3 = 16;
// RADV RDNA3: a dense Q8_0 GEMM wider than this runs as column chunks of this width. Smaller weights than
// dense_n_chunk_min_weights change their split_k per chunk and lose more to the extra dispatches than they gain.
static constexpr int64_t dense_n_chunk_cols_radv_rdna3 = 512;
static constexpr int64_t dense_n_chunk_min_weights = 2097152;
// ... while a Q8_0 or F32 GEMM with a smaller weight and more than one row tile (Qwen4's shared-expert and k/v
// projections, its MoE router) runs as chunks of this width, since past 4096 columns it slows down per column
static constexpr int64_t dense_n_chunk_wide_cols_radv_rdna3 = 2048;

static constexpr uint32_t p021_max_gqa_ratio = 8;

enum vk_device_architecture {
    OTHER,
    AMD_GCN,
    AMD_RDNA1,
    AMD_RDNA2,
    AMD_RDNA3,
    AMD_RDNA4,
    INTEL_XE1,
    INTEL_XE2,
    NVIDIA_PRE_TURING,
    NVIDIA_TURING,
    QUALCOMM_ADRENO,
};

enum vk_conv_shapes {
    CONV_SHAPE_128x128,
    CONV_SHAPE_64x32,
    CONV_SHAPE_32x256,
    CONV_SHAPE_64x128,
    CONV_SHAPE_256x128,
    CONV_SHAPE_COUNT,
};

struct vk_conv_block_size {
    uint32_t K;
    uint32_t NPQ;
    uint32_t CRS;
};

inline vk_conv_block_size vk_conv_block_sizes[CONV_SHAPE_COUNT] = {
    // K   NPQ  CRS
    { 128, 128, 16 }, // CONV_SHAPE_128x128
    {  64,  32, 32 }, // CONV_SHAPE_64x32
    {  32, 256, 16 }, // CONV_SHAPE_32x256
    {  64, 128, 16 }, // CONV_SHAPE_64x128
    { 256, 128, 16 }, // CONV_SHAPE_256x128
};

enum dmmv_wg_sizes {
    DMMV_WG_SIZE_SUBGROUP,
    DMMV_WG_SIZE_LARGE,
    DMMV_WG_SIZE_COUNT,
};

enum FaCodePath {
    FA_SCALAR,
    FA_COOPMAT1,
    FA_COOPMAT2,
};

// vk_fa_pipeline_state::flags bits above the ones get_fa_pipeline_state derives from its arguments
// (1..128, and 256 = GGML_VK_FA_FLAG_QJL_FULL_PROJ); the shader side is flash_attn_base.glsl /
// flash_attn_cm1_mr.comp
static constexpr uint32_t FA_FLAG_V_TRANSPOSED = 512;   // V is read from the per-head V^T scratch
static constexpr uint32_t FA_FLAG_MULTI_ROW    = 1024;  // host only: build the pipeline from flash_attn_cm1_mr
static constexpr uint32_t FA_FLAG_MR_LAZY      = 2048;  // multi-row: skip identity O rescales
static constexpr uint32_t FA_FLAG_MR_NOEB      = 4096;  // multi-row: no loop-end barrier
static constexpr uint32_t FA_FLAG_MR_VPOST     = 8192;  // multi-row: V^T loads before the softmax barrier
static constexpr uint32_t FA_FLAG_KV_ROWS      = 16384; // K/V rows are read through the kv_rows lists (binding 7)
static constexpr uint32_t FA_FLAG_BIAS_SUB     = 32768; // the bias table is read minus a per-query value (binding 10)
static constexpr uint32_t FA_FLAG_BIAS_COOP    = 65536; // coopmat1: the tile's mask and indexed bias are staged per row with vector loads
static constexpr uint32_t FA_FLAG_BIAS_FOLD    = 131072; // with BIAS_COOP: the tiles compute the table from its MUL_MAT inputs (bindings 8, 11)
static constexpr uint32_t FA_FLAG_MR_GROUPS    = FA_SHARED_FLAG_MR_GROUPS; // multi-row: binding 7 lists the kept 4-key groups
static constexpr uint32_t FA_FLAG_MR_VSTAGE    = FA_SHARED_FLAG_MR_VSTAGE; // multi-row groups: V rows staged per tile in LDS
static constexpr uint32_t FA_FLAG_MR_LB        = 524288; // host only: the staged-V group-list route from its own module (MR_LB)
static constexpr uint32_t FA_FLAG_MR_PREP      = 1u << 23; // host only: build the group list inside MR_LB

struct vk_fa_pipeline_state {
    uint32_t HSK, HSV;
    uint32_t Br, Bc;
    uint32_t D_split, row_split;
    bool shmem_staging;
    FaCodePath path;
    uint32_t workgroup_size, subgroup_size;
    bool aligned;
    bool f32acc;
    uint32_t flags;
    uint32_t limit_occupancy_shmem;
    ggml_type k_type;
    ggml_type v_type;
    uint32_t bias_bins;

    bool operator<(const vk_fa_pipeline_state &b) const {
        return std::tie(HSK, HSV, Br, Bc, D_split, row_split, shmem_staging, path, workgroup_size, subgroup_size, aligned, f32acc, flags, limit_occupancy_shmem, k_type, v_type, bias_bins) <
               std::tie(b.HSK, b.HSV, b.Br, b.Bc, b.D_split, b.row_split, b.shmem_staging, b.path, b.workgroup_size, b.subgroup_size, b.aligned, b.f32acc, b.flags, b.limit_occupancy_shmem, b.k_type, b.v_type, b.bias_bins);
    }
};

struct vk_xe_fa_pipeline_state {
    uint32_t HSK, HSV;
    uint32_t qk_ratio, pv_ratio;
    uint32_t decode_n;
    bool unaligned_seq_len;
    bool unaligned_q;
    bool partial_row_mask;
    bool multi_head_mask;

    bool operator<(const vk_xe_fa_pipeline_state &b) const {
        return std::tie(HSK, HSV, qk_ratio, pv_ratio, decode_n, unaligned_seq_len, unaligned_q, partial_row_mask, multi_head_mask) <
               std::tie(b.HSK, b.HSV, b.qk_ratio, b.pv_ratio, b.decode_n, b.unaligned_seq_len, b.unaligned_q, b.partial_row_mask, b.multi_head_mask);
    }
};

struct vk_fa_back_pipeline_state {
    uint32_t target;
    ggml_type kv_type;
    uint32_t HS, Br, Bc, D_split;
    uint32_t workgroup_size, subgroup_size;
    FaCodePath path;

    bool operator<(const vk_fa_back_pipeline_state &b) const {
        return std::tie(target, kv_type, HS, Br, Bc, D_split, workgroup_size, subgroup_size, path) <
               std::tie(b.target, b.kv_type, b.HS, b.Br, b.Bc, b.D_split, b.workgroup_size, b.subgroup_size, b.path);
    }
};

struct vk_conv2d_pipeline_state {
    vk_conv2d_pipeline_state(uint32_t s0, uint32_t s1, uint32_t p0, uint32_t p1, uint32_t d0, uint32_t d1, uint32_t KW, uint32_t KH, uint32_t aligned)
        : s0(s0), s1(s1), p0(p0), p1(p1), d0(d0), d1(d1), KW(KW), KH(KH), aligned(aligned) {}

    uint32_t s0, s1, p0, p1, d0, d1, KW, KH;
    // when set, shader can skip K/CRS/NPQ bounds checks and address clamps
    uint32_t aligned;

    bool operator<(const vk_conv2d_pipeline_state &b) const {
        return std::tie(s0, s1, p0, p1, d0, d1, KW, KH, aligned) <
               std::tie(b.s0, b.s1, b.p0, b.p1, b.d0, b.d1, b.KW, b.KH, b.aligned);
    }
};

struct vk_conv3d_pipeline_state {
    vk_conv3d_pipeline_state(uint32_t s0, uint32_t s1, uint32_t s2, uint32_t p0, uint32_t p1, uint32_t p2,
                             uint32_t d0, uint32_t d1, uint32_t d2, uint32_t KW, uint32_t KH, uint32_t KD, uint32_t aligned)
        : s0(s0), s1(s1), s2(s2), p0(p0), p1(p1), p2(p2), d0(d0), d1(d1), d2(d2), KW(KW), KH(KH), KD(KD), aligned(aligned) {}

    uint32_t s0, s1, s2, p0, p1, p2, d0, d1, d2, KW, KH, KD;
    uint32_t aligned;

    bool operator<(const vk_conv3d_pipeline_state &b) const {
        return std::tie(s0, s1, s2, p0, p1, p2, d0, d1, d2, KW, KH, KD, aligned) <
               std::tie(b.s0, b.s1, b.s2, b.p0, b.p1, b.p2, b.d0, b.d1, b.d2, b.KW, b.KH, b.KD, b.aligned);
    }
};

struct vk_solve_tri_pipeline_state {
    vk_solve_tri_pipeline_state(uint32_t N, uint32_t K)
        : N(N), K(K) {}

    uint32_t N, K;

    bool operator<(const vk_solve_tri_pipeline_state &b) const {
        return std::tie(N, K) <
               std::tie(b.N, b.K);
    }
};

enum shader_reduction_mode {
    SHADER_REDUCTION_MODE_SHMEM,
    SHADER_REDUCTION_MODE_HYBRID,
    SHADER_REDUCTION_MODE_SUBGROUP,
    SHADER_REDUCTION_MODE_COUNT,
};

static constexpr uint32_t num_argsort_pipelines = 11;

static constexpr uint32_t num_topk_moe_pipelines = 10;

static constexpr uint32_t num_topk_pipelines = 11;

static constexpr std::array<uint32_t, 3> select_mask_capacities = { 5120, 9216, 12288 };

// FWHT block widths with a dedicated pipeline. The subgroup shader keeps n/subgroup_size
// values per invocation, so widths above fwht_max_subgroup_n, or a subgroup narrow enough to
// exceed fwht_max_subgroup_el_w values, use the shared-memory shader with one row per
// workgroup instead.
static constexpr uint32_t num_fwht_pipelines     = 8;
static constexpr uint32_t fwht_max_subgroup_n    = 512;
static constexpr uint32_t fwht_max_subgroup_el_w = 64;
static constexpr uint32_t fwht_rows              = 4;

template <ggml_op NormOp>
static constexpr std::initializer_list<ggml_op> topk_moe_early_softmax_norm{ GGML_OP_SOFT_MAX, GGML_OP_RESHAPE,  GGML_OP_ARGSORT,
                                                                             GGML_OP_VIEW,     GGML_OP_GET_ROWS, GGML_OP_RESHAPE,
                                                                             GGML_OP_SUM_ROWS, NormOp,           GGML_OP_DIV,
                                                                             GGML_OP_RESHAPE };

template <ggml_op NormOp>
static constexpr std::initializer_list<ggml_op> topk_moe_sigmoid_norm_bias{ GGML_OP_UNARY,    GGML_OP_RESHAPE,  GGML_OP_ADD,
                                                                            GGML_OP_ARGSORT,  GGML_OP_VIEW,     GGML_OP_GET_ROWS,
                                                                            GGML_OP_RESHAPE,  GGML_OP_SUM_ROWS, NormOp,
                                                                            GGML_OP_DIV,      GGML_OP_RESHAPE };

template <ggml_op NormOp>
static constexpr std::initializer_list<ggml_op> topk_moe_sqrt_softplus_norm_bias{ GGML_OP_UNARY,    GGML_OP_SQRT,
                                                                                  GGML_OP_RESHAPE,  GGML_OP_ADD,
                                                                                  GGML_OP_ARGSORT,  GGML_OP_VIEW,
                                                                                  GGML_OP_GET_ROWS, GGML_OP_RESHAPE,
                                                                                  GGML_OP_SUM_ROWS, NormOp,
                                                                                  GGML_OP_DIV,      GGML_OP_RESHAPE };

static constexpr std::initializer_list<ggml_op> topk_moe_early_softmax     { GGML_OP_SOFT_MAX, GGML_OP_RESHAPE,  GGML_OP_ARGSORT,
                                                                             GGML_OP_VIEW,     GGML_OP_GET_ROWS };

static constexpr std::initializer_list<ggml_op> topk_moe_late_softmax      { GGML_OP_ARGSORT,  GGML_OP_VIEW,
                                                                             GGML_OP_GET_ROWS, GGML_OP_RESHAPE,
                                                                             GGML_OP_SOFT_MAX, GGML_OP_RESHAPE };

static constexpr std::initializer_list<ggml_op> snake_pattern              { GGML_OP_MUL,      GGML_OP_SIN,
                                                                             GGML_OP_SQR,      GGML_OP_MUL,
                                                                             GGML_OP_ADD };

static constexpr std::initializer_list<ggml_op> topk_qsa_pattern { GGML_OP_GET_ROWS, GGML_OP_PERMUTE,
                                                                   GGML_OP_CONT,     GGML_OP_CPY,
                                                                   GGML_OP_RESHAPE,  GGML_OP_ADD,
                                                                   GGML_OP_TOP_K };

static constexpr std::initializer_list<std::array<int, 3>> topk_qsa_edges {
    { 1, 0, 0 }, // permute->src[0] == get_rows
    { 2, 0, 1 }, // cont->src[0]    == permute
    { 4, 0, 3 }, // reshape->src[0] == cpy (mask cast)
    { 5, 0, 2 }, // add->src[0]     == cont
    { 5, 1, 4 }, // add->src[1]     == reshape
    { 6, 0, 5 }, // top_k->src[0]   == add
};

static constexpr std::initializer_list<ggml_op> rms_norm_mul_add_mul_pattern { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ADD, GGML_OP_MUL };

static constexpr std::initializer_list<ggml_op> rms_norm_mul_add_pattern     { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ADD };

static constexpr std::initializer_list<ggml_op> rms_norm_mul_rope_view_set_rows_pattern { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ROPE, GGML_OP_VIEW, GGML_OP_SET_ROWS };

static constexpr std::initializer_list<ggml_op> rms_norm_view_set_rows_pattern { GGML_OP_RMS_NORM, GGML_OP_VIEW, GGML_OP_SET_ROWS };

static constexpr std::initializer_list<ggml_op> rope_view_set_rows_pattern { GGML_OP_ROPE, GGML_OP_VIEW, GGML_OP_SET_ROWS };

// scale_out*sigmoid(scale_in*x) as the hc_post weights (qwen4exp hc_combine)
static constexpr std::initializer_list<ggml_op> hc_post_gate_pattern { GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_DSV4_HC_POST };

// the hc gate GEMM, its reshape and the DSV4_HC_PRE reading it, in the order of the HC_PRE GEMM epilogue (qwen4exp hc_pre)
static constexpr std::initializer_list<ggml_op> hc_pre_gate_pattern { GGML_OP_MUL_MAT, GGML_OP_RESHAPE, GGML_OP_DSV4_HC_PRE };

static constexpr std::initializer_list<std::array<int, 3>> hc_post_gate_edges {
    { 1, 0, 0 }, // sigmoid->src[0] == scale
    { 2, 0, 1 }, // scale->src[0]   == sigmoid
    { 3, 2, 2 }, // hc_post->src[2] == scale (post)
};

// situ(gate, up) = s1*tanh(s0*gate)*sigmoid(gate) * s3*tanh(s2*up), the MoE activation when gate and up
// are views of one merged gate_up matmul (Inkling 2)
static constexpr std::initializer_list<ggml_op> situ_pattern {
    GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_MUL,
    GGML_OP_VIEW, GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_MUL,
};

// (res + ssm_conv(x, w)) * scale, a width-4 conv with its residual and output scale (Inkling 2)
static constexpr std::initializer_list<ggml_op> short_conv_pattern { GGML_OP_SSM_CONV, GGML_OP_RESHAPE, GGML_OP_ADD, GGML_OP_SCALE };

static constexpr std::initializer_list<std::array<int, 3>> short_conv_edges {
    { 1, 0, 0 }, // reshape->src[0] == ssm_conv
    { 3, 0, 2 }, // scale->src[0]   == add
};

// the short conv with its concat and recurrent state copy: CONCAT(past, cur^T), its tail VIEW, the state VIEW, the CPY,
// then short_conv_pattern; built with views and other nodes between the CPY and the conv
static constexpr std::initializer_list<ggml_op> short_conv_state_pattern {
    GGML_OP_CONCAT, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_CPY, GGML_OP_SSM_CONV, GGML_OP_RESHAPE, GGML_OP_ADD, GGML_OP_SCALE };

// short_conv_state_pattern with the residual ADD the graph builds right behind the SCALE
static constexpr std::initializer_list<ggml_op> short_conv_state_add_pattern {
    GGML_OP_CONCAT, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_CPY, GGML_OP_SSM_CONV, GGML_OP_RESHAPE, GGML_OP_ADD, GGML_OP_SCALE, GGML_OP_ADD };
static constexpr int SHORT_CONV_STATE_ADD_NODES = (int) short_conv_state_add_pattern.size();

// (cur - tanh(f)*cur) + tanh(g)*m, the Inkling loop controller's mix; built with the gain mat-vec after the SUB
static constexpr std::initializer_list<ggml_op> control_mix_pattern { GGML_OP_UNARY, GGML_OP_MUL, GGML_OP_SUB, GGML_OP_UNARY, GGML_OP_MUL, GGML_OP_ADD };
static constexpr std::initializer_list<ggml_op> control_mix_built_pattern {
    GGML_OP_UNARY, GGML_OP_MUL, GGML_OP_SUB, GGML_OP_MUL_MAT, GGML_OP_UNARY, GGML_OP_MUL, GGML_OP_ADD };

static constexpr std::initializer_list<std::array<int, 3>> control_mix_edges {
    { 1, 0, 0 }, // mul->src[0] == tanh(f)
    { 2, 1, 1 }, // sub->src[1] == mul
    { 4, 0, 3 }, // mul->src[0] == tanh(g)
    { 5, 0, 2 }, // add->src[0] == sub
    { 5, 1, 4 }, // add->src[1] == mul
};

// Inkling 2's loop controller as control() builds it: the rms_norm of [cur; msg], the down projection, the forget and gain
// projections and the mix. Two passes run it (loop_ctrl_down.comp, loop_ctrl_up.comp) for a few tokens.
static constexpr std::initializer_list<ggml_op> loop_ctrl_pattern {
    GGML_OP_CONCAT, GGML_OP_RMS_NORM, GGML_OP_RESHAPE, GGML_OP_MUL_MAT, GGML_OP_MUL_MAT, GGML_OP_UNARY, GGML_OP_MUL, GGML_OP_SUB,
    GGML_OP_MUL_MAT, GGML_OP_UNARY, GGML_OP_MUL, GGML_OP_ADD };
static constexpr int loop_ctrl_nodes = 12;
// the node of the down projection (the gate, written by pass 1 and read by pass 2) and of the mix (the output)
static constexpr int loop_ctrl_gate_node = 3;
static constexpr int loop_ctrl_out_node  = loop_ctrl_nodes - 1;
static constexpr uint32_t vk_loop_ctrl_max_tokens = 8;  // as the CUDA fusion; more tokens keep the separate nodes
static constexpr uint32_t vk_loop_ctrl_block = 256;  // invocations per workgroup of both passes; pass 2 gives one subgroup to a channel

// softmax(scale * states^T queries) over the states, then the weighted sum of the states: Inkling 2's depth mix.
// The REPEAT of the queries is built for more than one token.
static constexpr std::initializer_list<ggml_op> depth_mix_pattern {
    GGML_OP_REPEAT, GGML_OP_MUL_MAT, GGML_OP_SOFT_MAX, GGML_OP_TRANSPOSE, GGML_OP_CONT, GGML_OP_MUL_MAT };
// in front: the RMS_NORM of the last state and the CONCAT of the stack with it
static constexpr std::initializer_list<ggml_op> depth_mix_head_pattern { GGML_OP_RMS_NORM, GGML_OP_CONCAT };
// after: the [n_embd, n_queries, n_tokens] layout of several queries, or the copy of a one-query mix
static constexpr std::initializer_list<ggml_op> depth_mix_permute_tail_pattern { GGML_OP_PERMUTE, GGML_OP_CONT };
static constexpr std::initializer_list<ggml_op> depth_mix_view_tail_pattern { GGML_OP_RESHAPE, GGML_OP_VIEW, GGML_OP_CONT };
static constexpr int vk_depth_mix_max_nodes = (int) (depth_mix_head_pattern.size() + depth_mix_pattern.size() + depth_mix_view_tail_pattern.size());

// depth_mix.comp's LAST_MODE: the states are the stack only, or the stack and a last state read as is (the CONCAT is
// fused) or RMS-normalized in the pass (the RMS_NORM is fused too)
enum vk_depth_mix_last { DEPTH_MIX_LAST_NONE, DEPTH_MIX_LAST_READ, DEPTH_MIX_LAST_NORM, DEPTH_MIX_LAST_COUNT };

// depth_mix.comp: one workgroup of vk_depth_mix_block_size per token; more states or queries keep the separate nodes
static constexpr uint32_t vk_depth_mix_block_size   = 512;
static constexpr uint32_t vk_depth_mix_max_states   = 8;
static constexpr uint32_t vk_depth_mix_max_queries  = 4;
static constexpr uint32_t vk_depth_mix_cached_steps = 5; // states of up to 2560 channels stay in registers (Inkling 2: 2304)

static constexpr std::initializer_list<std::array<int, 3>> situ_edges {
    { 1, 0, 0 }, // tanh->src[0]  == scale
    { 2, 0, 1 }, // scale->src[0] == tanh
    { 4, 0, 2 }, // mul->src[0]   == scale
    { 4, 1, 3 }, // mul->src[1]   == sigmoid
    { 6, 0, 5 }, // scale->src[0] == up view
    { 7, 0, 6 }, // tanh->src[0]  == scale
    { 8, 0, 7 }, // scale->src[0] == tanh
    { 9, 0, 4 }, // mul->src[0]   == gate product
    { 9, 1, 8 }, // mul->src[1]   == up product
};

static constexpr std::initializer_list<std::array<int, 3>> topk_moe_early_softmax_norm_edges {
    { 1, 0, 0 }, // reshape->src[0]  == softmax
    { 2, 0, 0 }, // argsort->src[0]  == softmax
    { 3, 0, 2 }, // view->src[0]     == argsort
    { 4, 0, 1 }, // get_rows->src[0] == reshape
    { 4, 1, 3 }, // get_rows->src[1] == view
    { 5, 0, 4 }, // reshape->src[0]  == get_rows
    { 6, 0, 5 }, // sum_rows->src[0] == reshape
    { 7, 0, 6 }, // denom->src[0]    == sum_rows
    { 8, 0, 5 }, // div->src[0]      == reshape
    { 8, 1, 7 }, // div->src[1]      == denom
    { 9, 0, 8 }, // reshape->src[0]  == div
};

static constexpr std::initializer_list<std::array<int, 3>> topk_moe_sigmoid_norm_bias_edges {
    { 1, 0, 0 }, // reshape->src[0]  == sigmoid
    { 2, 0, 0 }, // add->src[0]      == sigmoid
    { 3, 0, 2 }, // argsort->src[0]  == add
    { 4, 0, 3 }, // view->src[0]     == argsort
    { 5, 0, 1 }, // get_rows->src[0] == reshape
    { 5, 1, 4 }, // get_rows->src[1] == view
    { 6, 0, 5 }, // reshape->src[0]  == get_rows
    { 7, 0, 6 }, // sum_rows->src[0] == reshape
    { 8, 0, 7 }, // denom->src[0]    == sum_rows
    { 9, 0, 6 }, // div->src[0]      == reshape
    { 9, 1, 8 }, // div->src[1]      == denom
    {10, 0, 9 }, // reshape->src[0]  == div
};

static constexpr std::initializer_list<std::array<int, 3>> topk_moe_sqrt_softplus_norm_bias_edges {
    { 1, 0, 0 }, // sqrt->src[0]     == softplus
    { 2, 0, 1 }, // reshape->src[0]  == sqrt
    { 3, 0, 1 }, // add->src[0]      == sqrt
    { 4, 0, 3 }, // argsort->src[0]  == add
    { 5, 0, 4 }, // view->src[0]     == argsort
    { 6, 0, 2 }, // get_rows->src[0] == reshape
    { 6, 1, 5 }, // get_rows->src[1] == view
    { 7, 0, 6 }, // reshape->src[0]  == get_rows
    { 8, 0, 7 }, // sum_rows->src[0] == reshape
    { 9, 0, 8 }, // denom->src[0]    == sum_rows
    {10, 0, 7 }, // div->src[0]      == reshape
    {10, 1, 9 }, // div->src[1]      == denom
    {11, 0,10 }, // reshape->src[0]  == div
};

static constexpr std::initializer_list<std::array<int, 3>> topk_moe_early_softmax_edges {
    { 1, 0, 0 }, // reshape->src[0]  == softmax
    { 2, 0, 0 }, // argsort->src[0]  == softmax
    { 3, 0, 2 }, // view->src[0]     == argsort
    { 4, 0, 1 }, // get_rows->src[0] == reshape
    { 4, 1, 3 }, // get_rows->src[1] == view
};

static constexpr std::initializer_list<std::array<int, 3>> topk_moe_late_softmax_edges {
    { 1, 0, 0 }, // view->src[0]     == argsort
    { 2, 1, 1 }, // get_rows->src[1] == view
    { 3, 0, 2 }, // reshape->src[0]  == get_rows
    { 4, 0, 3 }, // soft_max->src[0] == reshape
    { 5, 0, 4 }, // reshape->src[0]  == soft_max
};

enum topk_moe_mode {
    TOPK_MOE_EARLY_SOFTMAX,
    TOPK_MOE_EARLY_SOFTMAX_NORM,
    TOPK_MOE_LATE_SOFTMAX,
    TOPK_MOE_SIGMOID_NORM_BIAS,
    TOPK_MOE_SQRT_SOFTPLUS_NORM_BIAS,
    TOPK_MOE_COUNT,
};

enum rms_norm_mode {
    RMS_NORM_MUL,
    RMS_NORM_MUL_ADD,
    RMS_NORM_MUL_ADD_MUL,
    RMS_NORM_MUL_ROPE,
    RMS_NORM_MUL_ROPE_VIEW_SET_ROWS,
    RMS_NORM_VIEW_SET_ROWS,
    RMS_NORM_MUL_MUL,   // short rows only: normalised * gamma * gate
    RMS_NORM_SCALE,     // short rows only: scale(rms_norm(x))
    RMS_NORM_COUNT,
};

static constexpr std::initializer_list<std::array<int, 3>> rope_view_set_rows_edges {
    { 1, 0, 0 }, // view->src[0]     == rope
    { 2, 0, 1 }, // set_rows->src[0] == view
};

static constexpr std::initializer_list<std::array<int, 3>> rms_norm_mul_rope_view_set_rows_edges {
    { 1, 0, 0 }, // mul->src[0]      == rms
    { 2, 0, 1 }, // rope->src[0]     == mul
    { 3, 0, 2 }, // view->src[0]     == rope
    { 4, 0, 3 }, // set_rows->src[0] == view
};

static constexpr std::initializer_list<std::array<int, 3>> rms_norm_view_set_rows_edges {
    { 1, 0, 0 }, // view->src[0]     == rms_norm
    { 2, 0, 1 }, // set_rows->src[0] == view
};

static constexpr std::array<ggml_type, 9> lightning_indexer_k_types = {
    GGML_TYPE_F32,
    GGML_TYPE_F16,
    GGML_TYPE_BF16,
    GGML_TYPE_Q8_0,
    GGML_TYPE_Q5_1,
    GGML_TYPE_Q5_0,
    GGML_TYPE_Q4_1,
    GGML_TYPE_Q4_0,
    GGML_TYPE_IQ4_NL,
};

class vk_memory_logger;

// rms_norm pipelines come in rms_norm_block_variants workgroup sizes; the smallest one that covers the row is used
static constexpr uint32_t rms_norm_block_variants = 3;
static constexpr uint32_t rms_norm_block_size_at(uint32_t i) { return 128u << i; }

struct vk_device_struct {
    std::recursive_mutex mutex;
    std::mutex queue_submit_mutex;

    // Guards compile_pending, all_pipelines, and the dynamic pipeline maps
    // (flash_attn, fa_mask_opt, solve_tri, conv2d, etc). The actual compile
    // runs with no lock held, so different pipelines can compile in parallel.
    // Lock order is device->mutex -> compile_mutex, never the reverse.
    std::mutex compile_mutex;
    std::condition_variable compile_cv;
#ifdef GGML_VULKAN_TEST_HOOKS
    // set by the creation identity test while it re-walks the registration table
    struct task_verify_state { uint64_t checked {}; uint64_t mismatched {}; bool perturb {}; };
    task_verify_state * task_verify {};
#endif

    uint32_t debug_cmdbuf_idx {};

    VmaAllocator allocator;

    vk::PhysicalDevice physical_device;
    vk::PhysicalDeviceProperties properties;
    std::string name;
    uint64_t max_memory_allocation_size;
    uint64_t max_buffer_size;
    uint64_t suballocation_block_size;
    uint64_t min_imported_host_pointer_alignment;
    bool external_memory_host {};
    bool external_semaphore {};
    uint64_t tiling_threshold;
    bool fp16;
    bool hc_gemm_integer_types {};
    bool bf16;
    bool pipeline_robustness;
    bool memory_priority;
    vk::Device device;
    uint32_t vendor_id;
    vk::DriverId driver_id;
    vk_device_architecture architecture;
    std::unique_ptr<vk_queue> compute_queue;
    std::unique_ptr<vk_queue> transfer_queue;
    bool single_queue;
    bool support_async;
    bool async_use_transfer_queue;
    bool has_internally_synchronized_queues = false;
    uint32_t subgroup_size;
    uint32_t subgroup_size_log2;
    uint32_t shader_core_count;
    bool uma;
    bool radv_gfx11 = false;
    bool rebar;
    bool prefer_host_memory;
    bool float_controls_rte_fp16;
    bool float_controls_denorm_preserve_fp16;
    bool subgroup_basic;
    bool subgroup_arithmetic;
    bool subgroup_shuffle;
    bool subgroup_ballot;
    bool subgroup_clustered;
    bool subgroup_vote;
    bool multi_add;
    bool shader_int64;
    bool buffer_device_address;
    bool vulkan_memory_model;

    bool add_rms_fusion;
    uint32_t partials_binding_alignment;
    uint32_t max_nodes_per_submit;
    uint32_t first_nodes_per_submit;

    bool shader_64b_indexing;

    bool integer_dot_product;
    // 0: default, 1: force mmvq, -1: disable mmvq
    int32_t mmvq_mode;

    bool subgroup_size_control;
    uint32_t subgroup_min_size;
    uint32_t subgroup_max_size;
    uint32_t max_compute_workgroup_subgroups {};
    bool subgroup_require_full_support;

    // TurboQuant / PolarQuant cooperative copy_to_quant pipelines run at
    // workgroup size 32 and use subgroupAdd / subgroupBallot. The shader is
    // generalized over gl_SubgroupSize via the SG_SIZE spec constant (see
    // copy_to_quant.comp): SG_SIZE >= 32 takes the original one-subgroup fast
    // path, SG_SIZE in {4,8,16} takes a shared-memory stitch path. This field
    // holds the value we pass to the pipeline. 0 means "use the device's
    // natural subgroup size" (original behaviour, no required_subgroup_size).
    // Populated from GGML_VK_TBQ_COPY_SG_SIZE at device init; tests override
    // this to exercise the stitch path on hardware that only has one SG size.
    uint32_t tbq_copy_sg_size;

    // floor(log2(maxComputeWorkGroupInvocations))
    uint32_t max_workgroup_size_log2 {};

    bool coopmat_support;
    bool coopmat_acc_f32_support {};
    bool coopmat_acc_f16_support {};
    bool coopmat_bf16_support {};
    bool coopmat_support_16x16x16_f16acc {};
    bool coopmat_support_16x16x16_f32acc {};
    bool coopmat1_fa_support {};
    uint32_t coopmat_m;
    uint32_t coopmat_n;
    uint32_t coopmat_k;

    bool coopmat_int_support;
    uint32_t coopmat_int_m;
    uint32_t coopmat_int_n;
    uint32_t coopmat_int_k;

    bool coopmat_f32_support {};
    bool coopmat_f32_acc_f32_support {};
    bool coopmat_f32_support_16x16x16_f32acc {};
    uint32_t coopmat_f32_m {};
    uint32_t coopmat_f32_n {};
    uint32_t coopmat_f32_k {};

    bool coopmat2;
    bool coopmat2_bf16_support {};
    bool coopmat2_decode_vector;
    bool shared_avail_to_barriers {};

    bool dot2_f16 {};
    bool ocp_fp4 {};

    bool workgroup_memory_explicit_layout {};
    bool workgroup_memory_explicit_layout_16bit {};

    bool pipeline_executable_properties_support {};

    bool device_fault {};
    PFN_vkGetDeviceFaultInfoEXT pfn_vkGetDeviceFaultInfoEXT {};

    bool serialize_submissions {};

    // GGML_VK_IRQ_KEEPER: keeps the CPU that takes the completion interrupts awake while the host waits
    vk_irq_keeper * irq_keeper {};

    const ggml_cgraph * diag_cgraph {};
    int diag_prev_start = -1;
    int diag_prev_end = -1;

    size_t idx;

    bool mul_mat_l[GGML_TYPE_COUNT];
    bool mul_mat_m[GGML_TYPE_COUNT];
    bool mul_mat_s[GGML_TYPE_COUNT];
    bool mul_mat_id_l[GGML_TYPE_COUNT];
    bool mul_mat_id_m[GGML_TYPE_COUNT];
    bool mul_mat_id_s[GGML_TYPE_COUNT];

    // Separate flags for the q8_1 (integer dot) mmq path, whose shader uses
    // a different shared-memory layout than the float matmul shaders.
    bool mul_mat_l_int[GGML_TYPE_COUNT];
    bool mul_mat_m_int[GGML_TYPE_COUNT];
    bool mul_mat_s_int[GGML_TYPE_COUNT];
    bool mul_mat_id_l_int[GGML_TYPE_COUNT];
    bool mul_mat_id_m_int[GGML_TYPE_COUNT];
    bool mul_mat_id_s_int[GGML_TYPE_COUNT];
    // int8 MUL_MAT_ID whose small tile is the 128x32 eight-wave tile: its tile follows the rows per expert
    bool mul_mat_id_rows_tile[GGML_TYPE_COUNT];

    vk::DescriptorSetLayout dsl;
    uint32_t storage_bindings = MAX_PARAMETER_COUNT;

    std::map<vk_matmul_pipeline_key, std::vector<vk_matmul_pipeline_pair>> pipeline_matmul;
    vk_pipeline pipeline_mmid_routed[GGML_TYPE_COUNT];
    vk_pipeline pipeline_mmid_routed_slots[GGML_TYPE_COUNT]; // unweighted packed f16 for HC combine
    vk_pipeline pipeline_mmid_routed_pair[GGML_TYPE_COUNT][2]; // output f32, staged f16
    vk_pipeline pipeline_mmid_routed_pair_plain[GGML_TYPE_COUNT]; // staged f16 without the A-fragment select (GGML_VK_MMID_PAIR_A_SELECT=0)
    vk_pipeline pipeline_count_experts_f16;
    vk_pipeline pipeline_zero_skipped_expert_rows[2]; // f32, packed HC f16
    matmul_tile_selector_t matmul_tile_selector;
    matmul_tile_selector_t matmul_id_tile_selector;
    vk_pipeline pipeline_dequant_mul_mat_mat_q8_0_bk64_f16acc;
    vk_pipeline pipeline_dequant_mul_mat_mat_q8_0_bk64_f32acc;
    vk_pipeline pipeline_ssm_in_conv, pipeline_ssm_in_conv_boundary;
    vk_pipeline pipeline_ssm_in_conv_l2, pipeline_ssm_in_conv_boundary_l2;
    vk_pipeline pipeline_ssm_deferred, pipeline_ssm_deferred_packed, pipeline_ssm_deferred_edge;
    vk_pipeline pipeline_ssm_in_conv_pack, pipeline_ssm_in_conv_l2_packed;
    vk_pipeline pipeline_q8_0_wmma_pack;
    vk_pipeline pipeline_q8_0_wmma_packed;
    vk_pipeline pipeline_q8_0_wmma_pw;
    vk_pipeline pipeline_q8_0_wmma_pw_wide;
    vk_pipeline pipeline_q8_0_wmma_hc_pre;
    vk_pipeline pipeline_hc_down_quant, pipeline_hc_down32, pipeline_hc_down64, pipeline_hc_down_edge, pipeline_hc_up;
    vk_pipeline pipeline_hc_producer_rms, pipeline_hc_producer_post, pipeline_hc_producer_moe;
    vk_pipeline pipeline_hc_up_pre_vec_f32;
    vk_pipeline pipeline_hc_up_norm_f16, pipeline_hc_producer_rms_norm_f16, pipeline_hc_producer_post_norm_f16,
                pipeline_hc_producer_moe_norm_f16;
    vk_pipeline pipeline_hc_producer_post_defer[2]; // F32/F16 normalized side output
    vk_pipeline pipeline_bf16_wmma_hc_pre;
    vk_pipeline pipeline_bf16_exp_scan;  // the largest exponent of a BF16 weight, for the f16 route's scale

    // QJL (Stage 2) correction pass applied after mul_mm.comp for standalone
    // MUL_MAT on TBQ3_0/TBQ4_0 when n > mul_mat_vec_max_cols. Indexed as
    // [src0_type][src1_is_f16]. Only TBQ3_0 and TBQ4_0 slots are populated.
    vk_pipeline pipeline_mul_mm_tbq_qjl[GGML_TYPE_COUNT][2];

    vk_pipeline pipeline_matmul_split_k_reduce;
    vk_pipeline pipeline_matmul_stream_k_fixup;
    vk_pipeline pipeline_quantize_q8_1_x4;
    vk_pipeline pipeline_swiglu_quantize_q8_1_x4;

    vk_pipeline pipeline_dequant[GGML_TYPE_COUNT];
    vk_pipeline pipeline_mmvq_wmma_wide_f16[mul_mat_vecq_wmma_wide_max_cols];  // Q8_0 with f16 activations
    vk_pipeline pipeline_dequant_transpose[GGML_TYPE_COUNT]; // fused dequant+transpose for FA quant-KV
    vk_pipeline pipeline_dequant_f16_transpose_vt; // f16 V -> per-head V^T for the coopmat1 FA (V_TRANSPOSED)
    vk_pipeline pipeline_dequant_mul_mat_vec_f32_f32[DMMV_WG_SIZE_COUNT][GGML_TYPE_COUNT][mul_mat_vec_max_cols];
    vk_pipeline pipeline_bf16_f32_order[mul_mat_vec_max_cols];  // BF16 weights in the F32 one-subgroup mat-vec layout
    vk_pipeline pipeline_dequant_mul_mat_vec_f16_f32[DMMV_WG_SIZE_COUNT][GGML_TYPE_COUNT][mul_mat_vec_max_cols];
    vk_pipeline pipeline_dequant_mul_mat_vec_id_f32[DMMV_WG_SIZE_COUNT][GGML_TYPE_COUNT];
    vk_pipeline pipeline_swiglu_matvec_q8_0[DMMV_WG_SIZE_COUNT][mul_mat_vec_max_cols];
    vk_pipeline pipeline_swiglu_matvec_id_q5_k[DMMV_WG_SIZE_COUNT];

    vk_pipeline pipeline_dequant_mul_mat_vec_q8_1_f32[DMMV_WG_SIZE_COUNT][GGML_TYPE_COUNT][mul_mat_vecq_max_cols];
    vk_pipeline pipeline_mmvq_wmma_wide[GGML_TYPE_COUNT][mul_mat_vecq_wmma_wide_max_cols];
    vk_pipeline pipeline_dequant_mul_mat_vec_id_q8_1_f32[DMMV_WG_SIZE_COUNT][GGML_TYPE_COUNT];
    vk_pipeline pipeline_draft_head_pack, pipeline_draft_head_act, pipeline_draft_head[2];
    vk_pipeline pipeline_mmvq_q4_k_pack, pipeline_mmvq_q4_k_tile;
    vk_pipeline pipeline_mmvq_q8_0_pack, pipeline_mmvq_q8_0_tile[2];
    vk_pipeline pipeline_hc_up_pack;
    vk_pipeline pipeline_hc_down_act;
    vk_pipeline pipeline_ffn_router;
    vk_pipeline pipeline_ssm_gates;
    vk_pipeline pipeline_ssm_qkvz;
    vk_pipeline pipeline_hc_up_gate[mul_mat_vec_max_cols];
    vk_pipeline pipeline_mmvq_q8_0_8[3][4]; // K = 2048, 4096, 8192, tile = 5..8 columns
    vk_pipeline pipeline_mmvq_id_q45_k[2];
    vk_pipeline pipeline_mmvq_id_swiglu[2];
    vk_pipeline pipeline_mmvq_id_groups;
    vk_pipeline pipeline_mmvq_id_gate[2]; // Q4_K, Q5_K
    vk_pipeline pipeline_mmvq_id_down[3]; // Q5_K, Q6_K, Q6_K with SwiGLU
    // One lookup per short K, keyed by the already selected (possibly fused) base pipeline.
    std::vector<std::unordered_map<const vk_pipeline_struct *, vk_pipeline>> small_k_matvec;

    vk_pipeline pipeline_mul_mat_vec_p021_f16_f32[p021_max_gqa_ratio];
    vk_pipeline pipeline_mul_mat_vec_nc_f16_f32;
    vk_pipeline pipeline_get_rows[GGML_TYPE_COUNT];
    vk_pipeline pipeline_get_rows_f32[GGML_TYPE_COUNT];
    vk_pipeline pipeline_get_rows_back_f32;
    vk_pipeline pipeline_acc_f32;
    vk_pipeline pipeline_set_f32;

    // [src0 0=fp32,1=fp16][src1 0=fp32,1=fp16][dst 0=fp32,1=fp16]
    vk_pipeline pipeline_add[2][2][2];
    vk_pipeline pipeline_add_norepeat[2][2][2];
    vk_pipeline pipeline_sub[2][2][2];
    vk_pipeline pipeline_sub_norepeat[2][2][2];
    vk_pipeline pipeline_mul[2][2][2];
    vk_pipeline pipeline_mul_norepeat[2][2][2];
    vk_pipeline pipeline_div[2][2][2];
    vk_pipeline pipeline_div_norepeat[2][2][2];
    vk_pipeline pipeline_add_rms[2][2][2];
    vk_pipeline pipeline_add_rms_norepeat[2][2][2];

    // indexed by num_additional_fused_ops == num_adds - 1
    vk_pipeline pipeline_multi_add[MAX_FUSED_ADDS];
    vk_pipeline pipeline_multi_add_rms[MAX_FUSED_ADDS];
    vk_pipeline pipeline_moe_gate_add[MAX_FUSED_ADDS];

    vk_pipeline pipeline_add_id_f32;

    vk_pipeline pipeline_concat_i8, pipeline_concat_i16, pipeline_concat_i32, pipeline_concat_i64;
    vk_pipeline pipeline_concat_transpose_i8, pipeline_concat_transpose_i16, pipeline_concat_transpose_i32;
    vk_pipeline pipeline_upscale_nearest_f32, pipeline_upscale_bilinear_f32, pipeline_upscale_bicubic_f32, pipeline_upscale_bilinear_antialias_f32;
    vk_pipeline pipeline_scale_f32;
    vk_pipeline pipeline_log[2];
    vk_pipeline pipeline_tri[2];
    vk_pipeline pipeline_diag[2];
    vk_pipeline pipeline_clamp[2];
    vk_pipeline pipeline_pad_f32;
    vk_pipeline pipeline_pad_reflect_1d_f32;
    vk_pipeline pipeline_roll_f32;
    vk_pipeline pipeline_repeat_i32, pipeline_repeat_back_f32;
    vk_pipeline pipeline_repeat_i16;
    vk_pipeline pipeline_cpy_32, pipeline_cpy_f32_f16, pipeline_cpy_16, pipeline_cpy_f16_f32, pipeline_cpy_f32_bf16, pipeline_cpy_bf16_f32, pipeline_cpy_bf16_f16, pipeline_cpy_f32_i32, pipeline_cpy_i32_f32;
    vk_pipeline pipeline_contig_cpy_32, pipeline_contig_cpy_f32_f16, pipeline_contig_cpy_16, pipeline_contig_cpy_f16_f32, pipeline_contig_cpy_f32_bf16, pipeline_contig_cpy_bf16_f32, pipeline_contig_cpy_bf16_f16, pipeline_contig_cpy_f32_i32, pipeline_contig_cpy_i32_f32;
    vk_pipeline pipeline_cpy_f32_quant[GGML_TYPE_COUNT];
    vk_pipeline pipeline_cpy_quant_f32[GGML_TYPE_COUNT];
    // f16 dequant output used by MUL_MAT to handle non-dim01-contiguous
    // quantized src0 entirely on the GPU (the f32 pipeline would require an
    // extra f32->f16 pass, and the prior behaviour was to fall back to CPU).
    vk_pipeline pipeline_cpy_quant_f16[GGML_TYPE_COUNT];
    vk_pipeline pipeline_cpy_transpose_16, pipeline_cpy_transpose_32;
    vk_pipeline pipeline_cpy_transpose_02_16, pipeline_cpy_transpose_02_32;
    // [src0 0=fp32,1=fp16][dst]
    vk_pipeline pipeline_set_rows_i32[2][GGML_TYPE_COUNT];
    vk_pipeline pipeline_set_rows_i64[2][GGML_TYPE_COUNT];
    vk_pipeline pipeline_norm_f32;
    vk_pipeline pipeline_norm_mul_add_f32;
    vk_pipeline pipeline_group_norm_f32;
    std::array<vk_pipeline, 3> pipeline_rms_norm_f32;
    std::array<vk_pipeline, 3> pipeline_rms_norm_mul_f32;
    std::array<vk_pipeline, 3> pipeline_rms_norm_mul_add_f32;
    std::array<vk_pipeline, 3> pipeline_rms_norm_hc_post_f32;
    vk_pipeline pipeline_rms_norm_hc_post_defer_f32;
    std::array<vk_pipeline, 3> pipeline_rms_norm_hc_post_q8_f32;
    std::array<vk_pipeline, 3> pipeline_rms_norm_mul_add_mul_f32;
    vk_pipeline pipeline_rms_norm_mul_add_partials_f32;
    vk_pipeline pipeline_rms_norm_mul_add_mul_partials_f32;
    vk_pipeline pipeline_rms_norm_set_rows_f32_f32;
    vk_pipeline pipeline_rms_norm_set_rows_f32_f16;
    vk_pipeline pipeline_rms_norm_small_f32;          // one subgroup per row, ne00 <= 256
    vk_pipeline pipeline_rms_norm_mul_small_f32;
    vk_pipeline pipeline_rms_norm_mul_mul_small_f32;  // + second multiplier (gated norm)
    vk_pipeline pipeline_rms_norm_mul_mul_sigmoid_small_f32;  // gated norm, gate = sigmoid(z) applied on load
    vk_pipeline pipeline_rms_norm_scale_small_f32;    // + SCALE (the GDN q/k l2 norm)
    vk_pipeline pipeline_rms_norm_partials_f32;
    vk_pipeline pipeline_rms_norm_mul_partials_f32;
    std::array<vk_pipeline, 3> pipeline_rms_norm_mul_rope_f32_f32;
    std::array<vk_pipeline, 3> pipeline_rms_norm_mul_rope_f32_f16;
    vk_pipeline pipeline_norm_imrope_short_f32, pipeline_norm_imrope_short_f16;
    vk_pipeline pipeline_rms_norm_back_f32;
    vk_pipeline pipeline_l2_norm_back_f32;
    vk_pipeline pipeline_l2_norm_f32;

    // [src/dst 0=fp32,1=fp16]
    vk_pipeline pipeline_exp[2];
    vk_pipeline pipeline_expm1[2];
    vk_pipeline pipeline_elu[2];
    vk_pipeline pipeline_gelu[2];
    vk_pipeline pipeline_gelu_erf[2];
    vk_pipeline pipeline_gelu_quick[2];
    vk_pipeline pipeline_silu[2];
    vk_pipeline pipeline_relu[2];
    vk_pipeline pipeline_sqr[2];
    vk_pipeline pipeline_sqrt[2];
    vk_pipeline pipeline_sin[2];
    vk_pipeline pipeline_cos[2];
    vk_pipeline pipeline_xielu[2];
    vk_pipeline pipeline_neg[2];
    vk_pipeline pipeline_tanh[2];
    vk_pipeline pipeline_sigmoid[2];
    vk_pipeline pipeline_hardsigmoid[2];
    vk_pipeline pipeline_hardswish[2];
    vk_pipeline pipeline_abs[2];
    vk_pipeline pipeline_softplus[2];
    vk_pipeline pipeline_step[2];
    vk_pipeline pipeline_round[2];
    vk_pipeline pipeline_ceil[2];
    vk_pipeline pipeline_floor[2];
    vk_pipeline pipeline_trunc[2];
    vk_pipeline pipeline_sgn[2];

    // fused UNARY+MUL pipelines: [op][f16][norepeat][op_on_b]
    vk_pipeline pipeline_unary_mul[4][2][2][2];

    vk_pipeline pipeline_add1_f16_f16;
    vk_pipeline pipeline_add1_f16_f32;
    vk_pipeline pipeline_add1_f32_f32;

    vk_pipeline pipeline_arange_f32;

    vk_pipeline pipeline_fill_f32;
    vk_pipeline pipeline_fill_f16;

    vk_pipeline pipeline_geglu[2];
    vk_pipeline pipeline_reglu[2];
    vk_pipeline pipeline_swiglu[2];
    vk_pipeline pipeline_swiglu_f32_f16;  // GLU_MUL_MAT f16 B of the XL tile
    vk_pipeline pipeline_swiglu_oai[2];
    vk_pipeline pipeline_swiglu_clamp[2];
    vk_pipeline pipeline_geglu_erf[2];
    vk_pipeline pipeline_geglu_quick[2];
    vk_pipeline pipeline_siglu[2];

    vk_pipeline pipeline_leaky_relu[2];
    vk_pipeline pipeline_silu_back_f32;
    vk_pipeline pipeline_gelu_back_f32;
    vk_pipeline pipeline_geglu_back_f32;
    vk_pipeline pipeline_sigmoid_back_f32;
    vk_pipeline pipeline_cross_entropy_loss_masked_back_f32;
    vk_pipeline pipeline_count_equal_masked_i32;
    vk_pipeline pipeline_soft_max_f32, pipeline_soft_max_f32_f16;
    vk_pipeline pipeline_soft_max_f32_wg512, pipeline_soft_max_f32_f16_wg512;
    vk_pipeline pipeline_soft_max_back_f32;

    vk_pipeline pipeline_soft_max_large1_f32, pipeline_soft_max_large1_f32_f16;
    vk_pipeline pipeline_soft_max_large2_f32, pipeline_soft_max_large2_f32_f16;
    vk_pipeline pipeline_soft_max_large3_f32, pipeline_soft_max_large3_f32_f16;

    vk_pipeline pipeline_rope_norm_f32, pipeline_rope_norm_f16, pipeline_rope_norm_f32_f16;
    vk_pipeline pipeline_rope_neox_f32, pipeline_rope_neox_f16, pipeline_rope_neox_f32_f16;
    vk_pipeline pipeline_rope_multi_f32, pipeline_rope_multi_f16, pipeline_rope_multi_f32_f16;
    vk_pipeline pipeline_rope_vision_f32, pipeline_rope_vision_f16;
    vk_pipeline pipeline_argsort_f32[num_argsort_pipelines];
    vk_pipeline pipeline_argsort_large_f32[num_argsort_pipelines];
    vk_pipeline pipeline_topk_f32[num_topk_pipelines];
    vk_pipeline pipeline_topk_radix_f32;
    vk_pipeline pipeline_topk_radix_qsa; // qwen4 QSA indexer fusion (f16 mask)
    vk_pipeline pipeline_sum_rows_f32;
    vk_pipeline pipeline_cross_entropy_loss_f32, pipeline_cross_entropy_loss_f32_wg512;
    vk_pipeline pipeline_cross_entropy_loss_masked_f32, pipeline_cross_entropy_loss_masked_f32_wg512;
    vk_pipeline pipeline_cross_entropy_loss_back_f32, pipeline_cross_entropy_loss_back_f32_wg512;
    vk_pipeline pipeline_ple_tap;
    vk_pipeline pipeline_fwht_f32[num_fwht_pipelines];
    vk_pipeline pipeline_fwht_f16[num_fwht_pipelines];
    vk_pipeline pipeline_mul_mat_convrot_f32, pipeline_mul_mat_convrot_f16;
    vk_pipeline pipeline_convrot_f32;
    vk_pipeline pipeline_rope_flux_f32;
    vk_pipeline pipeline_convrot_reconstruct_f32, pipeline_convrot_reconstruct_f16;
    vk_pipeline pipeline_convrot_convert_f32_f16, pipeline_convrot_convert_f16_f32, pipeline_convrot_round_f16;
    vk_pipeline pipeline_convrot_convert_i8_f16, pipeline_convrot_activation_split_f32, pipeline_convrot_activation_split_f16, pipeline_convrot_combine;
    vk_pipeline pipeline_convrot_tile_weights, pipeline_convrot_tile_activation, pipeline_convrot_accumulate;
    uint32_t    fwht_rows_per_wg[num_fwht_pipelines] = {};
    vk_pipeline pipeline_cumsum_f32;
    vk_pipeline pipeline_cumsum_small_f32;
    vk_pipeline pipeline_cumsum_multipass1_f32;
    vk_pipeline pipeline_cumsum_multipass2_f32;
    vk_pipeline pipeline_out_prod_f32;
    vk_pipeline pipeline_out_prod_f16_f32;
    vk_pipeline pipeline_out_prod_q4_0;
    vk_pipeline pipeline_out_prod_q8_0;
    vk_pipeline pipeline_out_prod_tq2_0;
    vk_pipeline pipeline_out_prod_tiled_f32;
    vk_pipeline pipeline_out_prod_tiled_f16_f32;
    vk_pipeline pipeline_out_prod_tiled_q4_0;
    vk_pipeline pipeline_out_prod_tiled_q8_0;
    vk_pipeline pipeline_out_prod_tiled_tq2_0;
    vk_pipeline pipeline_mul_mat_id_back_a_f32;
    vk_pipeline pipeline_mul_mat_id_back_b_f32;
    vk_pipeline pipeline_mul_mat_id_back_b_q8_0;
    vk_pipeline pipeline_mul_mat_id_back_b_quant[GGML_TYPE_COUNT];
    vk_pipeline pipeline_argmax_f32;
    vk_pipeline pipeline_argmax_wide_f32;
    vk_pipeline pipeline_farthest_point_sample_f32;
    vk_pipeline pipeline_count_equal_i32;
    vk_pipeline pipeline_dsv4_hc_comb_f32;
    vk_pipeline pipeline_dsv4_hc_pre_f32;
    vk_pipeline pipeline_dsv4_hc_pre_gated_f32;
    vk_pipeline pipeline_dsv4_hc_post_f32;
    vk_pipeline pipeline_dsv4_hc_post_nocomb_f32;
    vk_pipeline pipeline_moe_hc_combine[2]; // HC only / HC + weighted RMS norm
    // [mask - 1: defer=1, gate=2][bare / norm / norm+Q8 / norm+Q8+F16]
    vk_pipeline pipeline_moe_hc_extended[3][4];
    vk_pipeline pipeline_moe_hc_2048[3]; // same input/output storage, F32, BF16 or F16
    vk_pipeline pipeline_top_k_mask_f16;
    vk_pipeline pipeline_top_k_mask_f32;
    std::array<vk_pipeline, select_mask_capacities.size()> pipeline_select_mask;
    vk_pipeline pipeline_hc_act_f32;
    vk_pipeline pipeline_hc_act_q8_f32;
    vk_pipeline pipeline_situ_f32;
    std::map<vk_solve_tri_pipeline_state, vk_pipeline> pipeline_solve_tri_f32;
    vk_pipeline pipeline_im2col_f32, pipeline_im2col_f32_f16;
    vk_pipeline pipeline_im2col_3d_f32, pipeline_im2col_3d_f32_f16;
    vk_pipeline pipeline_timestep_embedding_f32;
    vk_pipeline pipeline_conv_transpose_1d_f32;
    vk_pipeline pipeline_col2im_1d_f32;
    vk_pipeline pipeline_col2im_1d_f16;
    vk_pipeline pipeline_col2im_1d_bf16;
    vk_pipeline pipeline_snake_f32;
    vk_pipeline pipeline_snake_f16;
    vk_pipeline pipeline_snake_bf16;
    vk_pipeline pipeline_pool1d_f32;
    vk_pipeline pipeline_pool2d_f32;
    vk_pipeline pipeline_pool2d_subgroup_f32;
    vk_pipeline pipeline_rwkv_wkv6_f32;
    vk_pipeline pipeline_rwkv_wkv7_f32;
    vk_pipeline pipeline_gated_linear_attn_f32;
    vk_pipeline pipeline_lightning_indexer_f32[GGML_TYPE_COUNT];
    vk_pipeline pipeline_lightning_indexer_rows_f32[GGML_TYPE_COUNT]; // K read through a row list (src[4])
    vk_pipeline pipeline_lightning_indexer_rows_fast;
    vk_pipeline pipeline_lightning_indexer_cm1;
    // [size_idx][kda] where size_idx: 0=d16, 1=d32, 2=d64, 3=d128
    vk_pipeline pipeline_gated_delta_net[4][2];
    vk_pipeline pipeline_gdn_gated_norm;
    vk_pipeline pipeline_gdn_gated_norm_f16out;
    vk_pipeline pipeline_gdn_gated_norm_window[2]; // F32 and packed F16 outputs
    vk_pipeline pipeline_gdn_gated_norm_token_ahead;
    vk_pipeline pipeline_gdn_gated_norm_ref;
    vk_pipeline pipeline_gdn_gated_norm_ref_f16out;
    // [size_idx][kda], as pipeline_gated_delta_net
    vk_pipeline pipeline_gated_delta_net_deferred[4][2];
    vk_pipeline pipeline_gdn_deferred_prefix;
    vk_pipeline pipeline_gdn_conv_deferred_f32;
    // [size_idx][kda] where size_idx: 0=d32, 1=d64, 2=d128 (no d16 backward; falls back to CPU)
    vk_pipeline pipeline_gated_delta_net_back[3][2];
    vk_pipeline pipeline_ssm_scan_f32_d128;
    vk_pipeline pipeline_ssm_scan_f32_d256;
    vk_pipeline pipeline_ssm_conv_f32;
    vk_pipeline pipeline_ssm_conv_silu_f32;
    vk_pipeline pipeline_ssm_conv_bias_silu_f32;
    vk_pipeline pipeline_gru_f32;
    vk_pipeline pipeline_gru_small_f32[3];  // H == 2, 4, 8 register-resident variants
    vk_pipeline pipeline_zero_upsample_f32;
    vk_pipeline pipeline_channel_shuffle_f32;
    vk_pipeline pipeline_affine_prelu_f32;
    vk_pipeline pipeline_conv_1d_dw_direct_f32;
    vk_pipeline pipeline_conv_1d_dw_direct_norm_channel_f32;
    vk_pipeline pipeline_norm_channel_f32;
    vk_pipeline pipeline_scale_residual_f32;
    vk_pipeline pipeline_bias_gelu_f32;
    vk_pipeline pipeline_pad_replicate_1d_f32;
    vk_pipeline pipeline_lstm_cell_f32;
    vk_pipeline pipeline_lstm_cell_masked_f32;
    vk_pipeline pipeline_tdt_step_i32;
    // CONCAT(state, x^T) + SSM_CONV + SILU without the transposed concat: the conv reads x and the state
    // directly, and the concat node only writes the tail columns its other readers (state copies) use
    vk_pipeline pipeline_ssm_conv_direct_silu_f32;
    vk_pipeline pipeline_ssm_conv_tail_f32;
    vk_pipeline pipeline_ssm_conv_silu_state_f32;
    vk_pipeline pipeline_ssm_decode_l2;
    vk_pipeline pipeline_dflash2_conv;
    vk_pipeline pipeline_short_conv_f32;
    vk_pipeline pipeline_short_conv_state_f32;
    vk_pipeline pipeline_short_conv_state_dyn_f32;
    vk_pipeline pipeline_short_conv_state_add_f32;
    vk_pipeline pipeline_control_mix_f32;
    vk_pipeline pipeline_merged_gates_f32;
    vk_pipeline pipeline_loop_ctrl_down_f32;
    vk_pipeline pipeline_loop_ctrl_up_f32;
    vk_pipeline pipeline_loop_ctrl_down_bf16;
    vk_pipeline pipeline_loop_ctrl_up_bf16;
    vk_pipeline pipeline_depth_mix_f32[DEPTH_MIX_LAST_COUNT];
    vk_pipeline pipeline_l2_clip_f32;
    vk_pipeline pipeline_ssm_conv_back_sx_f32;
    vk_pipeline pipeline_ssm_conv_back_c_f32;
    vk_pipeline pipeline_opt_step_adamw_f32;
    vk_pipeline pipeline_opt_step_sgd_f32;
    std::map<vk_conv2d_pipeline_state, vk_pipeline> pipeline_conv2d_f32[CONV_SHAPE_COUNT];
    std::map<vk_conv2d_pipeline_state, vk_pipeline> pipeline_conv2d_f16_f32[CONV_SHAPE_COUNT];
    std::map<vk_conv2d_pipeline_state, vk_pipeline> pipeline_conv_transpose_2d_f32[CONV_SHAPE_COUNT];
    std::map<vk_conv2d_pipeline_state, vk_pipeline> pipeline_conv_transpose_2d_f16_f32[CONV_SHAPE_COUNT];
    std::map<vk_conv3d_pipeline_state, vk_pipeline> pipeline_conv3d_f32[CONV_SHAPE_COUNT];
    std::map<vk_conv3d_pipeline_state, vk_pipeline> pipeline_conv3d_f16_f32[CONV_SHAPE_COUNT];
    vk_pipeline pipeline_conv2d_dw_whcn_f32, pipeline_conv2d_dw_whcn_f16_f32;
    vk_pipeline pipeline_conv2d_dw_cwhn_f32, pipeline_conv2d_dw_cwhn_f16_f32;

    std::map<vk_fa_pipeline_state, vk_pipeline> pipeline_flash_attn_f32_f16;
    std::map<vk_fa_back_pipeline_state, vk_pipeline> pipeline_flash_attn_back;
    vk_pipeline pipeline_flash_attn_back_absmax;

    std::map<std::pair<uint32_t, uint32_t>, vk_pipeline> pipeline_fa_mask_opt;

    vk_pipeline pipeline_fa_sparse_compact;
    vk_pipeline pipeline_fa_sparse_compact_subgroup;
    vk_pipeline pipeline_fa_kv_rows_blocks;
    vk_pipeline pipeline_fa_mr_groups;
    vk_pipeline pipeline_fa_kv_rows_gather_f16;
    bool fa_sparse_compact_use_subgroups;

    vk_pipeline pipeline_flash_attn_split_k_reduce;
    std::map<vk_xe_fa_pipeline_state, std::pair<vk_pipeline, vk_pipeline>> pipeline_xe_fa_decode_dual_phases;
    std::map<vk_xe_fa_pipeline_state, vk_pipeline> pipeline_xe_fa_prefill;
    vk_pipeline pipeline_count_experts;
    vk_pipeline pipeline_count_experts_hist;
    vk_pipeline pipeline_count_experts_scan;
    vk_pipeline pipeline_count_experts_scatter[2]; // f32 / f16 skipped rows

    // [2] is for whether to take n_experts from spec constant (0) or push constant (1)
    vk_pipeline pipeline_topk_moe[num_topk_moe_pipelines][2];

    std::vector<vk_pipeline_ref> all_pipelines;

    vk::Fence fence;
    vk_buffer sync_staging;

    ggml_backend_buffer_type buffer_type;

    bool disable_fusion;
    std::atomic<bool> fusion_stats_enabled {false};
    std::mutex fusion_mutex;
    std::map<std::string, uint64_t> fusion_counts;
    bool disable_descriptor_reuse;
    std::atomic<uint64_t> buffer_destroy_count {};
    bool disable_stream_k;
    bool force_stream_k;
    bool disable_graph_optimize;
    bool xe_fa_support {};
    bool disable_narrow_mul_mat;

    std::unique_ptr<vk_memory_logger> memory_logger;

    ~vk_device_struct();

};

inline void vk_command_pool::init(vk_device& device, vk_queue *q_) {
    cmd_buffers.clear();
    q = q_;

    vk::CommandPoolCreateInfo command_pool_create_info(
        vk::CommandPoolCreateFlags(VK_COMMAND_POOL_CREATE_TRANSIENT_BIT | VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT),
        q->queue_family_index);
    pool = device->device.createCommandPool(command_pool_create_info);
}

inline void vk_command_pool::destroy(vk::Device& device) {
    device.destroyCommandPool(pool);
    pool = nullptr;
    cmd_buffers.clear();
}

struct vk_buffer_struct {
    vk::Buffer buffer = VK_NULL_HANDLE;
    vk::MemoryPropertyFlags memory_property_flags;
    VmaAllocation allocation;
    VmaAllocationInfo info;
    size_t size = 0;
    vk::DeviceAddress bda_addr {};

    vk_device device;

    ~vk_buffer_struct() {
        if (size == 0) {
            return;
        }
        VK_LOG_DEBUG("~vk_buffer_struct(" << buffer << ", " << size << ")");

        // bump before destroying, so a thread that sees the buffer gone also sees the new count
        device->buffer_destroy_count.fetch_add(1, std::memory_order_release);
        vmaDestroyBuffer(device->allocator, buffer, allocation);
    }
};

struct vk_subbuffer {
    vk_buffer buffer;
    uint64_t offset;
    uint64_t size;

    operator vk::DescriptorBufferInfo() const {
        return { buffer->buffer, offset, size };
    }
};

struct vk_semaphore {
    vk::Semaphore s;
    uint64_t value;
};

struct vk_event {
    std::vector<vk::Event> events_free; // Events available for reuse
    std::vector<vk::Event> events_submitted; // Events that are fully submitted and can be reused on next synchronize
    vk::Event event;
    bool has_event;

    vk_semaphore tl_semaphore;
    vk_command_buffer* cmd_buffer = nullptr;
    uint64_t cmd_buffer_use_counter = 0;
};

struct vk_submission {
    vk_command_buffer* buffer = nullptr;
    std::vector<vk_semaphore> wait_semaphores;
    std::vector<vk_semaphore> signal_semaphores;
    // submit waits until *ready >= ready_value
    const std::atomic<uint64_t> * ready = nullptr;
    uint64_t ready_value = 0;
};

typedef std::vector<vk_submission> vk_sequence;

// Push constants for the TBQ QJL (Stage 2) correction pass
// (mul_mm_tbq_qjl_correction.comp). It used to borrow vk_mat_mat_push_constants,
// but that is upstream's struct and it grows fields in the middle, so the QJL
// pass carries its own layout. src0 strides are in BLOCK units; dim2 and dim3
// are kept separate because a permuted TBQ view has nb[3] != ne[2] * nb[2].
struct vk_mat_mat_qjl_push_constants {
    uint32_t M; uint32_t N; uint32_t K;
    uint32_t stride_a; uint32_t stride_b; uint32_t stride_d;
    uint32_t batch_stride_a; uint32_t batch_stride_b; uint32_t batch_stride_d;
    uint32_t batch_stride3_a;
    uint32_t ne02; uint32_t ne12; uint32_t broadcast2; uint32_t broadcast3;
    uint32_t padded_N;
};

#define MAT_VEC_FUSION_FLAGS_BIAS0 0x1

#define MAT_VEC_FUSION_FLAGS_BIAS1 0x2

#define MAT_VEC_FUSION_FLAGS_SCALE0 0x4

#define MAT_VEC_FUSION_FLAGS_SCALE1 0x8

// MUL_MAT_ID: the scale has one row of expert slots per token, not one row shared by all tokens
#define MAT_VEC_FUSION_FLAGS_SCALE0_PER_TOKEN 0x10

#define MAT_VEC_FUSION_FLAGS_SCALE1_PER_TOKEN 0x20

// not a fusion: the float mat-vec rotates its K loop start per workgroup (see K_ROTATE in mul_mat_vec.comp)
#define MAT_VEC_FUSION_FLAGS_K_ROTATE 0x40

struct vk_staging_memcpy {
    vk_staging_memcpy(void * _dst, const void * _src, size_t _n) : dst(_dst), src(_src), n(_n) {}

    void * dst;
    const void * src;
    size_t n;
};

struct vk_staging_memset {
    vk_staging_memset(void * _dst, uint32_t _val, size_t _n) : dst(_dst), val(_val), n(_n) {}

    void * dst;
    uint32_t val;
    size_t n;
};

struct vk_buffer_region {
    vk_buffer buf;
    size_t offset;
    void * host;
    size_t size;
};

struct vk_buffer_copy_region {
    vk_buffer dst;
    size_t dst_offset;
    vk_buffer src;
    size_t src_offset;
    size_t size;
};

struct vk_context_struct {
    vk_submission * s;
    std::vector<vk_sequence> seqs;

    int exit_tensor_idx;

    std::vector<vk_staging_memcpy> in_memcpys;
    std::vector<vk_staging_memcpy> out_memcpys;
    std::vector<vk_staging_memset> memsets;

    std::vector<std::string> debug_labels;

    // buffers its dispatches read that nothing else keeps until the work completes (the context lives until then)
    std::vector<vk_buffer> keep_alive;

    vk_command_pool * p {};
};

typedef std::shared_ptr<vk_context_struct> vk_context;

typedef std::weak_ptr<vk_context_struct> vk_context_ref;

struct ggml_vk_garbage_collector {
    std::vector<vk_semaphore> tl_semaphores;
    std::vector<vk_semaphore> semaphores;
    std::vector<vk::Event> events;
    std::vector<vk_context> contexts;
};

#define VK_LOG_MEMORY(msg) if (vk_memory_logger_enabled) { std::cerr << "ggml_vulkan memory: " << msg << std::endl; }

static std::string format_size(size_t size) {
    const size_t kib = 1024;
    const size_t mib = kib * 1024;
    const size_t gib = mib * 1024;

    std::ostringstream oss;
    oss << std::fixed << std::setprecision(2);

    if (size >= gib) {
        oss << static_cast<double>(size) / gib << " GiB";
    } else if (size >= mib) {
        oss << static_cast<double>(size) / mib << " MiB";
    } else if (size >= kib) {
        oss << static_cast<double>(size) / kib << " KiB";
    } else {
        oss << size << " B";
    }

    return oss.str();
}

class vk_memory_logger {
public:
    vk_memory_logger(): total_device(0), total_host(0) {}
    void log_allocation(vk_buffer_ref buf_ref, size_t size);
    void log_deallocation(vk_buffer_ref buf_ref);

private:
    std::map<vk::Buffer, size_t> allocations; // Track allocations
    size_t total_device;
    size_t total_host;
    static std::mutex log_mutex;
};

inline std::mutex vk_memory_logger::log_mutex;

struct triplet_timing_info {
    std::string operation_type;     // Specific Vulkan matmul operation name
    std::string triplet;
    std::string size_combination;
    std::vector<uint64_t> times;
    uint64_t total_time = 0;
    size_t count = 0;
    double avg_time_us = 0.0;
};

class vk_perf_logger {
  public:
    explicit vk_perf_logger(const vk_device & device) : device(device) {}
    void print_timings(bool force = false);


    std::string get_node_fusion_name(const ggml_tensor * node, const char *fusion_name, uint64_t *n_flops);


    void log_timing(const ggml_tensor * node, const char *fusion_name, uint64_t time) {
        uint64_t n_flops;
        std::string name = get_node_fusion_name(node, fusion_name, &n_flops);
        if (n_flops) {
            flops[name].push_back(n_flops);
            if (time > 0 && (node->op == GGML_OP_MUL_MAT || node->op == GGML_OP_MUL_MAT_ID)) {
                std::string op_type = determine_matmul_operation_type(node);
                log_triplet_timing(node, time, op_type);
            }
        }
        timings[name].push_back(time);
    }

    // Log a sub-node interval under a caller-supplied name. Used for work a node's handler
    // dispatches before the op itself (e.g. the FA K/V contiguize/dequant pass), which would
    // otherwise be billed to the op and invisible. No flops: these move bytes, not math.
    void log_timing_named(const char *name, uint64_t time) {
        timings[std::string(name)].push_back(time);
    }

    void log_timing(const std::vector<ggml_tensor *> &nodes, const std::vector<const char *> &names, uint64_t time) {
        uint64_t total_flops = 0;
        std::string name;
        for (size_t n = 0; n < nodes.size(); ++n) {
            uint64_t n_flops = 0;
            name += get_node_fusion_name(nodes[n], names[n], &n_flops);
            total_flops += n_flops;

            if (n != nodes.size() - 1) {
                name += ", ";
            }
        }
        if (total_flops) {
            flops[name].push_back(total_flops);
        }
        timings[name].push_back(time);
    }

  private:
    vk_device device;
    std::map<std::string, std::vector<uint64_t>> timings;
    std::map<std::string, std::vector<uint64_t>> flops;
    std::map<std::string, triplet_timing_info> triplet_timings;
    uint32_t print_count {};

    void log_triplet_timing(const ggml_tensor * node, uint64_t time, const std::string& operation_type = "generic_matmul") {
        if (!node || !node->src[0] || !node->src[1] || time == 0) return;

        try {
            // Extract tensor type information
            std::string src0_type = ggml_type_name(node->src[0]->type);
            std::string src1_type = ggml_type_name(node->src[1]->type);
            std::string dst_type = ggml_type_name(node->type);

            // Create triplet string (using safe ASCII characters)
            std::string triplet = src0_type + " x " + src1_type + " -> " + dst_type;

            // Extract dimensions
            const uint64_t m = node->src[0]->ne[1];
            const uint64_t n = node->src[1]->ne[1];
            const uint64_t k = node->src[1]->ne[0];

            // Create size combination string
            std::string size_combo = "[" + std::to_string(k) + "x" + std::to_string(m) + "] x " +
                                    "[" + std::to_string(k) + "x" + std::to_string(n) + "] -> " +
                                    "[" + std::to_string(m) + "x" + std::to_string(n) + "]";

            // Create combined key including operation type
            std::string full_key = operation_type + " | " + triplet + " | " + size_combo;

            // Update triplet timing info
            auto& info = triplet_timings[full_key];
            info.operation_type = operation_type;
            info.triplet = triplet;
            info.size_combination = size_combo;
            info.times.push_back(time);
            info.total_time += time;
            info.count++;
            info.avg_time_us = (info.total_time / info.count) / 1000.0;
        } catch (...) {
            // Silently ignore errors to prevent crashes
        }
    }

    // Determine operation type based on tensor characteristics
    std::string determine_matmul_operation_type(const ggml_tensor * node) {
        if (!node || !node->src[0] || !node->src[1]) return "unknown_matmul";

        try {
            const uint64_t n = node->src[1]->ne[1];  // Number of columns in second tensor
            const bool is_permuted_src0 = ggml_is_permuted(node->src[0]);
            const bool is_permuted_src1 = ggml_is_permuted(node->src[1]);
            const bool is_contiguous_src0 = ggml_is_contiguous(node->src[0]);
            const ggml_type src0_type = node->src[0]->type;
            // const ggml_type src1_type = node->src[1]->type; // unused for now

            // Logic based on ggml_vk_mul_mat function selection
            if (src0_type == GGML_TYPE_F16 && is_permuted_src0 && is_permuted_src1 && n == 1) {
                return "ggml_vk_mul_mat_vec_p021_f16_f32";
            } else if (src0_type == GGML_TYPE_F16 && !is_contiguous_src0 && !ggml_is_transposed(node->src[1]) && n == 1 &&
                       !is_permuted_src0 && !is_permuted_src1) {
                return "ggml_vk_mul_mat_vec_nc_f16_f32";
            } else if (n == 1 && (src0_type == GGML_TYPE_F32 || src0_type == GGML_TYPE_F16 ||
                       src0_type == GGML_TYPE_BF16 || ggml_is_quantized(src0_type))) {
                return "ggml_vk_mul_mat_vec_q_f16";
            } else if (node->op == GGML_OP_MUL_MAT_ID) {
                if (n == 1) {
                    return "ggml_vk_mul_mat_vec_id_q_f16";
                } else {
                    return "ggml_vk_mul_mat_id_q_f16";
                }
            } else {
                return "ggml_vk_mul_mat_q_f16";
            }
        } catch (...) {
            return "unknown_matmul";
        }
    }

    void print_legacy_timings() {
        if (timings.empty()) {
            return;
        }
        std::stringstream ss;
        uint64_t total_all_op_times = 0;
        ss << "Legacy Timing Summary:\n---------------------" << std::endl;
        for (const auto & t : timings) {
            uint64_t total_op_times = 0;
            for (const auto & time : t.second) {
                total_op_times += time;
            }
            ss << t.first << ": " << t.second.size() << " x " << (total_op_times / t.second.size() / 1000.0)
                      << " us";

            // If we have as many flops entries as timing entries for the op, then compute and log the flops/S.
            auto it = flops.find(t.first);
            if (it != flops.end() && (it->second).size() == t.second.size()) {
                uint64_t total_op_flops = 0;
                for (const auto & elem : it->second) {
                    total_op_flops += elem;
                }
                ss << " ("
                          << (double(total_op_flops) / (1000.0 * 1000.0 * 1000.0)) /
                                 (double(total_op_times) / (1000.0 * 1000.0 * 1000.0))
                          << " GFLOPS/s)";
            }

            total_all_op_times += total_op_times;

            ss << std::endl;
        }

        if (timings.size() > 0) {
            ss << "Total time: " << total_all_op_times / 1000.0 << " us." << std::endl;
        }
        ss << std::endl;
        GGML_LOG_DEBUG("%s", ss.str().c_str());
    }

    void print_triplet_timings() {
        std::stringstream ss;
        try {
            if (triplet_timings.empty()) {
                ss << "No triplet timing data available." << std::endl;
                return;
            }

            ss << "Enhanced Triplet Timing Analysis by Operation Type:" << std::endl;
            ss << "====================================================" << std::endl;

            // Group by operation type
            std::map<std::string, std::vector<triplet_timing_info*>> operation_groups;
            for (auto& [key, info] : triplet_timings) {
                operation_groups[info.operation_type].push_back(&info);
            }

            // Print results organized by operation type
            for (const auto& [operation_type, entries] : operation_groups) {
                ss << "\n" << operation_type << ":" << std::endl;
                ss << std::string(operation_type.length() + 1, '-') << std::endl;

                uint64_t operation_total_time = 0;
                size_t operation_total_count = 0;

                for (const auto& info : entries) {
                    if (info->count > 0) {
                        ss << "  " << info->triplet << " | " << info->size_combination
                                 << ": " << info->count << " ops, "
                                 << std::fixed << std::setprecision(2) << info->avg_time_us << " us avg" << std::endl;

                        operation_total_time += info->total_time;
                        operation_total_count += info->count;
                    }
                }

                if (operation_total_count > 0) {
                    double operation_avg_us = (operation_total_time / operation_total_count) / 1000.0;
                    ss << "  -> " << operation_type << " Summary: " << operation_total_count
                             << " total ops, " << std::fixed << std::setprecision(2) << operation_avg_us << " us avg" << std::endl;
                }
            }

            ss << "\nOverall Statistics:" << std::endl;
            ss << "Total operation types: " << operation_groups.size() << std::endl;
            ss << "Total variations: " << triplet_timings.size() << std::endl;
            ss << std::endl;
            GGML_LOG_DEBUG("%s", ss.str().c_str());
        } catch (...) {
            GGML_LOG_DEBUG("Error in triplet timing analysis - analysis skipped.\n");
        }
    }
};

// One memoized device-local capacity decision for a flash attention scratch, see ggml_vk_fa_scratch_fits
struct vk_fa_scratch_gate {
    uint64_t sz;
    bool fits;
    bool logged;
};

// a BF16 weight's place: its buffer and (offset, size)
struct vk_bf16_weight_key {
    const void * buffer;
    size_t offset;
    size_t size;

    bool operator<(const vk_bf16_weight_key & b) const {
        return std::tie(buffer, offset, size) < std::tie(b.buffer, b.offset, b.size);
    }
};

// the exponent slot of a BF16 weight and the buffer epoch its scan read
struct vk_bf16_weight_slot {
    uint32_t index;
    uint64_t epoch;
};

inline uint64_t ggml_vk_next_bf16_epoch() {
    static std::atomic<uint64_t> source {0};
    return source.fetch_add(1, std::memory_order_relaxed) + 1;
}

struct vk_weight_tiles {
    vk_buffer tiles;
    uint64_t epoch;
};

// Different row widths need different layouts even for the same byte range.
struct vk_weight_tile_cache {
    vk_weight_tile_cache(size_t entries, size_t mib) : max_entries(entries), max_bytes(mib * 1024 * 1024) {}

    size_t max_entries;
    size_t max_bytes;
#ifdef GGML_VULKAN_TEST_HOOKS
    uint64_t fills = 0;
    uint64_t hits  = 0;
#endif
    std::map<std::pair<vk_bf16_weight_key, uint32_t>, vk_weight_tiles> weights;
    size_t bytes = 0;
};

struct vk_planned_flops {
    ggml_tensor ** nodes;
    int n_nodes;
    uint64_t flops;
};

struct ggml_backend_vk_context {
    std::string name;

    vk_device device;

    // Workaround for drivers moving VRAM contents off the GPU when idle
    std::promise<void> keepalive_stop;
    std::thread keepalive_thread;

    size_t semaphore_idx, binary_semaphore_idx, event_idx;
    ggml_vk_garbage_collector gc;
    size_t prealloc_size_x, prealloc_size_y, prealloc_size_split_k, prealloc_size_add_rms_partials, prealloc_size_add_rms_partials_offset, prealloc_size_tile;
    vk_buffer prealloc_x, prealloc_y, prealloc_split_k, prealloc_add_rms_partials, prealloc_tile, sync_staging;
    // HC tiles survive unrelated GEMMs between the grouped norm and the down projection.
    vk_buffer hc_producer_tiles;
    size_t hc_producer_bytes = 0;
    // Optional, private inter-layer activation buffer for wide HC prefill.
    vk_buffer hc_residual_buffer;
    size_t hc_residual_bytes = 0;
    const ggml_tensor * hc_residual = nullptr;
    ggml_type hc_residual_type = GGML_TYPE_F32;
    std::atomic<uint64_t> hc_residual_count {};
    const ggml_tensor * hc_producer_consumer = nullptr;
    bool hc_producer_need_sync = false;
    vk_buffer gdn_f16b_buf;
    size_t gdn_f16b_bytes = 0;
    uint32_t gdn_f16b_padding = 0; // extra half elements between rows of the private B matrix
    const ggml_tensor * gdn_f16b_consumer = nullptr;
    bool gdn_f16b_need_sync = false;
    bool gdn_f16b_forced = false;
    struct hc_norm_plan {
        const ggml_tensor * up = nullptr;
        int pre = -1;
    } hc_norm;
    size_t hc_norm_offset = 0; // private half stream follows the tiles and partials
    // ConvRot scratch, kept apart from the GEMM scratch that prealloc_x/y may resize
    size_t prealloc_size_convrot_w = 0, prealloc_size_convrot_a = 0;
    vk_buffer prealloc_convrot_w, prealloc_convrot_a;
    size_t prealloc_size_convrot_low_a = 0, prealloc_size_convrot_low_d = 0;
    vk_buffer prealloc_convrot_low_a, prealloc_convrot_low_d, prealloc_convrot_flag;
    size_t prealloc_size_convrot_tile_a = 0, prealloc_size_convrot_tile_d = 0;
    vk_buffer prealloc_convrot_tile_hi, prealloc_convrot_tile_lo, prealloc_convrot_tile_d;
    // memoized capacity decisions for the FA scratch in prealloc_x, see ggml_vk_fa_scratch_fits
    vk_fa_scratch_gate fa_dequant_gate; // the K/V scratch alone
    vk_fa_scratch_gate fa_vt_gate;      // K/V scratch + V^T
    bool fa_mr_groups_enabled = true; // test switch: off runs the row-sparse multi-row kernel over 16-key tiles
    bool select_mask_enabled = true;
    bool fa_mr_vstage_enabled = true; // test switch: off makes the group-list kernel read the V^T scratch
    bool fa_mr_list4_enabled = true;  // test switch: off keeps 8-token lists at every KV length
    bool fa_prep_fuse_enabled = true;
    vk::Fence fence, almost_ready_fence;
    bool submit_pending {};
    // weight buffers written asynchronously since the last synchronize; no BF16 copy is read from them before it
    std::vector<ggml_backend_buffer_t> bf16_pending_writes;
    bool almost_ready_fence_pending {};
    // Set before op_add and unset after op_rms_norm to indicate that the add should
    // write partial sums to accumulate the square of the vector components
    bool do_add_rms_partials_offset_calculation;
    bool do_add_rms_partials;

    std::unordered_map<const ggml_cgraph *, vk_planned_flops> planned_flops;
    uint32_t last_submit_count {};

    // Cache most recent tensor that was converted into prealloc_y, and what pipeline it used to convert.
    vk_pipeline_struct * prealloc_y_last_pipeline_used {};
    const ggml_tensor * prealloc_y_last_tensor_used {};
    // True when the K dimension in prealloc_y is padded.
    bool prealloc_y_last_k_padded {};

    // BF16-weight f16 route: the largest finite exponents of BF16 weights, each scanned once per buffer epoch
    vk_buffer bf16_exp_slots;
    std::map<vk_bf16_weight_key, vk_bf16_weight_slot> bf16_weight_slots;

    // Per-context packed weights use the same buffer write tracker.
    vk_weight_tile_cache q4_k_tiles  { 128,  192 };
    vk_weight_tile_cache q8_0_tiles  { 256, 1536 };
    vk_weight_tile_cache hc_up_tiles { 128,  192 };
    vk_weight_tile_cache ssm_tiles   {  32, 1536 };
    vk_weight_tile_cache dense_tiles { 192, 1536 };

    struct {
        vk_buffer buffer;
        size_t offset = 0;
        uint64_t epoch = 0;
        uint32_t rows = 0;
    } draft_head[2];

    struct buffer_range {
        vk_buffer buffer;
        size_t base;
        size_t size;
    };

    // Track which buffer ranges have been used since the last sync, and whether they were written to.
    std::vector<buffer_range> unsynced_nodes_written;
    std::vector<buffer_range> unsynced_nodes_read;
    // Track which prealloc buffers have pending reads that need to be synchronized.
    // These are checked before writing to the buffer (and call ggml_vk_sync_buffers if set),
    // and set to true after the buffer contents are consumed.
    bool prealloc_x_need_sync, prealloc_y_need_sync, prealloc_split_k_need_sync;

    vk_context_ref compute_ctx;

    vk_context_ref transfer_ctx;
    vk_semaphore transfer_semaphore;
    uint64_t transfer_semaphore_last_submitted {};

    std::vector<vk_context_ref> tensor_ctxs;

    std::vector<vk::DescriptorPool> descriptor_pools;
    std::vector<vk::DescriptorSet> descriptor_sets;
    // last bindings written to each set; descriptor_sets is append-only so an index always names the same set
    std::vector<std::vector<vk::DescriptorBufferInfo>> descriptor_set_bindings;
    uint64_t descriptor_set_bindings_destroy_count {};
    uint32_t descriptor_set_idx {};
    uint32_t pipeline_descriptor_set_requirements {};

    vk_command_pool compute_cmd_pool;
    vk_command_pool transfer_cmd_pool;

    // number of additional consecutive nodes that are being fused with the
    // node currently being processed
    int num_additional_fused_ops {};
    // Bitmask of which fused ops need to write an intermediate value to memory.
    // Bit 'i' means nodes[start_of_fusion + i] writes to memory.
    // If there's no fusion, bit 0 is still set.
    int fused_ops_write_mask {};
    topk_moe_mode fused_topk_moe_mode {};
    bool fused_topk_moe_scale {};
    // QSA indexer gather+add+top_k fused into one radix-select
    bool fused_topk_qsa {};
    vk_pipeline fused_select_mask;
    bool fused_attn_gate_pack {};
    bool fused_hc_act {};
    bool fused_ffn_router {};
    bool fused_ssm_gates {};
    bool fused_hc_post_gate {};
    bool fused_hc_post_rms_norm {};
    bool fused_sigmoid_gated_norm {};
    bool fused_situ {};
    bool fused_short_conv {};
    bool fused_short_conv_state {};
    bool fused_control_mix {};
    bool fused_merged_gates {};
    bool fused_loop_ctrl {};
    bool fused_depth_mix {};
    bool fused_l2_clip {};
    // GATED_DELTA_NET (or _DEFERRED) + CPY: the recurrent cache view the gdn writes its state to
    const ggml_tensor * fused_gdn_cache {};
    const ggml_tensor * fused_gdn_z {};
    const ggml_tensor * fused_gdn_gamma {};
    const ggml_tensor * fused_gdn_output {};
    const ggml_tensor * fused_gdn_f16b {};
    float fused_gdn_eps {};
    rms_norm_mode fused_rms_norm_mode {RMS_NORM_COUNT};
    // direct GDN conv: concats matched in this graph (decided at the concat, consumed at its SSM_CONV)
    struct ssm_conv_direct_match {
        const ggml_tensor * concat;
        const ggml_tensor * state;   // [ncs, C, S], contiguous
        const ggml_tensor * x;       // x^T's storage, holding x [C, T, S] with rows of at least C channels
        uint32_t x_nb1;              // x token stride, bytes
        uint32_t x_nb2;              // x sequence stride, bytes
        const ggml_tensor * kern;    // [ncs + 1, C]
        ggml_tensor * out;           // the SILU node
        int conv_idx;
        int64_t tail_from;           // first concat column read by anything but the conv
    };
    std::vector<ssm_conv_direct_match> ssm_conv_direct_matches;
    bool fused_ssm_conv_silu_state {};
    bool fused_ssm_in_conv {};
    bool fused_gdn_l2 {};
    uint32_t ssm_in_conv_tail_from {};
    int fused_concat_tail {-1};      // current CONCAT writes only its tail (index into ssm_conv_direct_matches)
    int fused_ssm_conv_direct {-1};  // current SSM_CONV (+SILU) runs direct (index into ssm_conv_direct_matches)
    // set while the current node reads or writes tensors outside node->src and node (direct conv: x, state; a skipped
    // producer's inputs; the dynamic-tap conv: past, cur, w, taps and the state it writes) for the sync tracking
    const ggml_tensor * fused_extra_srcs[7] {};
    const ggml_tensor * fused_extra_dst {};
    // Skipped producers (a bias-table SUB or its MUL_MAT, a REPEAT) are not dispatched: their only reader reads their
    // inputs. The matchers refuse a skip when a node before the reader writes an input (alloc deps keep the bias inputs).
    std::vector<const ggml_tensor *> skipped_nodes;
    bool fused_skip_node {};                   // the current node is one of them
    const ggml_tensor * fused_fa_bias_sub {};  // the current flash attention reads this skipped SUB's inputs
    ggml_tensor * fused_fa_bias_fold {};       // and computes this skipped table MUL_MAT, or runs it first
    const ggml_tensor * fused_get_rows_bcast {};  // the current GET_ROWS reads this skipped REPEAT's source
    // per node index of this graph: not dispatched, a later fused pass writes what it would have
    std::vector<uint8_t> skip_node;
    // dynamic-tap short convs (Inkling 2) matched in this graph: decided at the CONCAT, run at the SCALE
    struct short_conv_dyn_match {
        int scale;                  // node index of the SCALE the fused pass writes
        const ggml_tensor * past;   // [3, C, S]
        const ggml_tensor * cur;    // [C, T * S], the conv input and the residual
        const ggml_tensor * w;      // [4, C]
        const ggml_tensor * taps;   // [4 * n_heads, T * S]
        const ggml_tensor * state;  // [3 * C, S], the state rows the CPY writes
        int64_t head_size;
    };
    std::vector<short_conv_dyn_match> short_conv_dyn_matches;
    int fused_dflash2_conv_steps {};
    int fused_short_conv_dyn {-1};  // current SCALE runs a dynamic-tap conv (index into short_conv_dyn_matches)
    bool fused_fwht_signed {};
    bool fused_ple_tap {};
    // GLU whose result the next MUL_MAT writes as its B straight from the GLU inputs (GLU_MUL_MAT: q8_1, or f16 for XL)
    ggml_tensor * fused_glu_q8_1 {};
    bool fused_glu_matvec {};
    ggml_type routed_pair_output = GGML_TYPE_COUNT;
    // Grouped verification reuses the same routes in gate, up and down.
    vk_buffer mmid_groups;
    const ggml_tensor * mmid_group_ids {};
    uint32_t mmid_group_offset {};
    const ggml_tensor * routed_map_down {};
    uint32_t routed_map_row_ids_offset {};
    std::atomic<uint64_t> routed_map_reuse_count {};
    std::atomic<uint64_t> count_experts_wg_count {};
#ifdef GGML_VULKAN_TEST_HOOKS
    bool test_force_mmid_gemm {};
#endif
    std::atomic<uint64_t> ssm_conv_silu_state_fusion_count {};
    bool moe_hc_write_slots {};
    struct moe_hc_match {
        ggml_tensor * slots {};
        ggml_tensor * router {};
        ggml_tensor * shared {};
        int add = -1;
        int hc = -1;
        bool norm {};
        const ggml_tensor * deferred_post = nullptr;
        const ggml_tensor * shared_logit = nullptr;
        bool pack_residual {};
    } moe_hc;
    const ggml_tensor * hc_deferred_post = nullptr;
    std::atomic<uint64_t> hc_defer_post_count {};
    std::atomic<uint64_t> hc_shared_gate_count {};
    std::atomic<uint64_t> moe_hc_combine_count {};
    std::atomic<uint64_t> hc_combine_v2_count {};
    struct moe_gate_add_match {
        ggml_tensor * shared {};
        ggml_tensor * gate {};
        int first = -1;
        int last = -1;
    } moe_gate_add;
    std::atomic<uint64_t> moe_gate_add_count {};
    std::atomic<uint64_t> fwht_fusion_count {};
    std::atomic<uint64_t> ple_tap_count {};
    std::atomic<uint64_t> ple_tap_add_count {};
    std::atomic<uint64_t> glu_mul_mat_fusion_count {};
    std::atomic<uint64_t> glu_matvec_fusion_count {};
    std::atomic<uint64_t> dense_q8_0_wmma_count {};
    std::atomic<uint64_t> ssm_in_conv_count {};
    std::atomic<uint64_t> gdn_l2_count {};
    std::atomic<uint64_t> dense_q8_0_wmma_pw_wide_count {};  // short-K dense Q8_0 GEMMs on the wide producer-wave tile
    std::atomic<uint64_t> dense_n_chunk_count {};  // dense Q8_0 GEMMs run as column chunks
    std::atomic<uint64_t> bf16_f16_mm_count {};  // BF16 weight GEMMs read as f16 on coopmat1
    std::atomic<uint64_t> mmvq_wmma_wide_f16_count {};  // mat-vecs of 9 to 48 columns that ran on the f16 WMMA pipelines
    std::atomic<uint64_t> mmvq_wmma_wide_count {};  // mat-vecs of 9 to 48 columns that ran on the int8 wide WMMA pipelines
    std::array<std::atomic<uint64_t>, mul_mat_vecq_wmma_wide_max_cols + 1> mmvq_wmma_wide_by_cols {};  // the same by column count
    std::atomic<uint64_t> mmv_large_wg_count {};  // mat-vecs the RADV GFX11 rule puts on the four-subgroup workgroup
    std::atomic<uint64_t> mmv_k_rotate_count {};  // float mat-vecs with a rotated K start per workgroup
    std::atomic<uint64_t> hc_pre_epilogue_count {};
    std::atomic<uint64_t> hc_gemm_count {};
    std::atomic<uint64_t> hc_producer_q8_count {};
    std::atomic<uint64_t> hc_norm_f16_count {};
    std::atomic<uint64_t> hc_norm_q8_count {};
    std::atomic<uint64_t> gdn_cache_fusion_count {};
    std::atomic<uint64_t> gdn_gated_norm_count {};
    std::atomic<uint64_t> gdn_token_ahead_count {};
    std::atomic<uint64_t> gdn_ref_count {};
    std::atomic<uint64_t> gdn_ref_f16out_count {};
    std::atomic<uint64_t> gdn_out_f16b_count {};
    std::atomic<uint64_t> norm_imrope_count {};
    std::atomic<uint64_t> norm_imrope_set_rows_count {};
    std::atomic<uint64_t> gdn_wide_count {};
    std::atomic<uint64_t> control_mix_fusion_count {};
    std::atomic<uint64_t> depth_mix_fusion_count {};
    std::atomic<uint64_t> l2_clip_fusion_count {};
    std::atomic<uint64_t> loop_ctrl_fusion_count {};
    std::atomic<uint64_t> mmid_mul_mul_fusion_count {};
    std::atomic<uint64_t> mmid_vec_scale_fusion_count {};  // MUL_MAT_ID mat-vecs with their MUL fused
    std::atomic<uint64_t> ramp_submit_count {};  // submits at a ramped node limit below max_nodes_per_submit
    std::atomic<uint64_t> mmid_prefetch_count {};
    std::atomic<uint64_t> mmid_routed_count {};
    std::atomic<uint64_t> mmid_routed_scale_count {};
    std::atomic<uint64_t> mmid_routed_pair_count {};
    std::atomic<uint64_t> mmid_routed_pair_f16_count {};
    std::atomic<uint64_t> mmid_routed_pair_a_select_count {};
    std::atomic<uint64_t> mmid_routed_pair_k256_count {};
    std::atomic<uint64_t> small_k_matvec_count {};  // Q6_K expert mat-vecs on a small-K pipeline
    std::atomic<uint64_t> mmid_prefetch_q4_k_wide_count {};  // Q4_K expert GEMMs on the 128x32 register-prefetch tile
    std::atomic<uint64_t> mmid_prefetch_k_gate_up_count {};
    std::atomic<uint64_t> mmid_prefetch_k_high_rows_count {};
    std::atomic<uint64_t> loop_ctrl_bf16_count {};
    std::atomic<uint64_t> bf16_copy_count {};  // BF16 weight copies this context allocated
    std::atomic<uint64_t> mmv_bf16_weight_count {};  // mat-vecs that read an exactly-BF16 F32 weight through its BF16 copy
    std::atomic<uint64_t> fa_bias_sub_fusion_count {};
    std::atomic<uint64_t> fa_bias_coop_count {};
    std::atomic<uint64_t> fa_bias_fold_count {};
    std::atomic<uint64_t> fa_bias_fold_fallback_count {};
    std::atomic<uint64_t> fa_mr_bias_count {};
    std::atomic<uint64_t> dense_n_chunk_wide_count {}; // wide GEMMs of a small weight run as column chunks
    std::atomic<uint64_t> fa_mr_groups_count {}; // multi-row FA dispatches over the kept 4-key group lists
    std::atomic<uint64_t> fa_mr_vstage_count {}; // group-list FA dispatches that stage V rows in LDS
    std::atomic<uint64_t> fa_mr_list4_count {};  // group-list FA dispatches over 4-token lists
    std::atomic<uint64_t> fa_mr_lb_count {};     // staged-V group-list FA dispatches from the MR_LB module
    std::atomic<uint64_t> fa_prep_fuse_count {};
    std::atomic<uint64_t> indexer_fast_count {};
    std::atomic<uint64_t> indexer_rows_plain_count {};
    std::atomic<uint64_t> indexer_rows_fast_count {};
    std::atomic<uint64_t> select_mask_count {};
    std::atomic<uint64_t> attn_gate_pack_fusion_count {};
    std::atomic<uint64_t> hc_act_fusion_count {};
    std::atomic<uint64_t> hc_down_act_fusion_count {};
    std::atomic<uint64_t> ffn_router_count {};
    std::atomic<uint64_t> mmvq_id_swiglu_count {};
    std::atomic<uint64_t> ssm_gates_count {};
    std::atomic<uint64_t> ssm_qkvz_count {};
    std::atomic<uint64_t> quantize_dispatch_count {};
    std::atomic<uint64_t> hc_q8_fold_norm_count {};
    std::atomic<uint64_t> hc_q8_fold_act_count {};
    bool hc_q8_fold = false;
    bool hc_q8_fold_perturb = false;
    std::atomic<uint64_t> get_rows_bcast_fusion_count {};
    std::atomic<uint64_t> merged_gates_fusion_count {};
    std::atomic<uint64_t> dflash2_conv_fusion_count {};
    std::atomic<uint64_t> short_conv_dyn_fusion_count {};
    std::atomic<uint64_t> short_conv_state_add_fusion_count {};

    // for GGML_VK_PERF_LOGGER
    std::unique_ptr<vk_perf_logger> perf_logger;
    vk::QueryPool query_pool;
    std::vector<const char *> query_fusion_names;
    std::vector<int> query_fusion_node_count;
    std::vector<ggml_tensor *> query_nodes;
    std::vector<int> query_node_idx;
    // non-null => this query slot closes a sub-node interval logged under this literal name,
    // not a graph node. See ggml_vk_perf_mark_subop.
    std::vector<const char *> query_sub_names;
    int32_t num_queries {};
    int32_t query_idx {};
};

struct ggml_backend_vk_buffer_context {
    vk_device_ref device;
    vk_buffer dev_buffer;
    std::string name;

    // BF16 copies of F32 weights in this buffer, keyed by (offset, size); null when the values do not all fit BF16
    std::mutex bf16_copies_mutex;
    std::map<std::pair<size_t, size_t>, vk_buffer> bf16_copies;
    // a new value on every write into this buffer, unique across buffers: the BF16 weight scans of an older epoch are stale
    std::atomic<uint64_t> bf16_epoch;

    ggml_backend_vk_buffer_context(vk_device_ref device, vk_buffer&& dev_buffer, std::string& name) :
        device(device),
        dev_buffer(dev_buffer),
        name(name),
        bf16_epoch(ggml_vk_next_bf16_epoch()) {
    }

    ~ggml_backend_vk_buffer_context();

};

struct vk_host_allocation {
    void *    base = nullptr;
    size_t    size = 0;
    vk_buffer views[GGML_VK_MAX_DEVICES];  // indexed by device->idx; null = not (yet) mapped here
};

struct vk_instance_t {
    vk::Instance instance;

    bool debug_utils_support = false;  // VK_EXT_debug_utils enabled
    PFN_vkSetDebugUtilsObjectNameEXT pfn_vkSetDebugUtilsObjectNameEXT = {};
    PFN_vkQueueBeginDebugUtilsLabelEXT pfn_vkQueueBeginDebugUtilsLabelEXT = {};
    PFN_vkQueueEndDebugUtilsLabelEXT   pfn_vkQueueEndDebugUtilsLabelEXT   = {};
    PFN_vkCmdBeginDebugUtilsLabelEXT   pfn_vkCmdBeginDebugUtilsLabelEXT   = {};
    PFN_vkCmdEndDebugUtilsLabelEXT pfn_vkCmdEndDebugUtilsLabelEXT = {};
    PFN_vkCmdInsertDebugUtilsLabelEXT  pfn_vkCmdInsertDebugUtilsLabelEXT  = {};

    std::vector<size_t> device_indices;
    std::vector<bool>   device_supports_membudget;
    std::vector<bool>   device_host_buffer_import;
    vk_device devices[GGML_VK_MAX_DEVICES];

    std::vector<vk_host_allocation> host_allocations;
    std::shared_mutex               host_allocations_mutex;

    size_t host_import_alignment = 0;
    uint32_t host_import_failed = 0;  // bitmask by device->idx, guarded by host_allocations_mutex

    bool multi_device = false;
    bool allreduce_disabled = false;
};

typedef void (*ggml_vk_func_t)(ggml_backend_vk_context * ctx, vk_context& subctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst);

static constexpr uint32_t kSpvOpCooperativeMatrixLoadTensorNV = 5367;

static constexpr uint32_t kSpvCapabilityCooperativeMatrixDecodeVectorNV = 5447;

static constexpr uint32_t kSpvTensorAddressingDecodeVectorFuncBit = 0x4;

static constexpr uint32_t kSpvOpCooperativeMatrixLoadKHR  = 4457;
static constexpr uint32_t kSpvOpCooperativeMatrixStoreKHR = 4458;

struct vk_fa_tuning_params {
    FaCodePath path;
    uint32_t workgroup_size;
    uint32_t subgroup_size;
    uint32_t block_rows;
    uint32_t block_cols;
    uint32_t d_split;
    uint32_t row_split;
    bool shmem_staging;
    bool disable_subgroups;
    bool q_in_regs;
    bool flip;
    bool flip_direct;
    bool qjl_full_proj;
    uint32_t limit_occupancy_shmem;

    void print() const {
        std::cerr << "path=" << path << " workgroup_size=" << workgroup_size << " subgroup_size=" << subgroup_size <<
                     " block_rows=" << block_rows << " block_cols=" << block_cols << " d_split=" << d_split <<
                     " row_split=" << row_split << " shmem_staging=" << shmem_staging << " disable_subgroups=" << disable_subgroups <<
                     " q_in_regs=" << q_in_regs << " flip=" << flip << " flip_direct=" << flip_direct << " qjl_full_proj=" << qjl_full_proj <<
                     " limit_occupancy_shmem=" << limit_occupancy_shmem << std::endl;
    }
};

struct vk_xe_fa_tuning_params {
    size_t shmem_sz;
    std::array<uint32_t, 2> workgroup_size;
    std::array<uint32_t, 2> subgroup_size;
    uint32_t tm;
    uint32_t tn;
    uint32_t tk;

    struct {
        uint32_t wg_row;
        uint32_t gqa_fold;
        uint32_t q_in_reg;
        uint32_t p_per_iter;
        uint32_t sg_col;
        uint32_t acc_count;
        uint32_t pipeline_flag;
    } prefill_params;

    struct {
        uint32_t p_chunk_ph1;
        uint32_t out_per_wg_ph1;
        uint32_t split_p_per_iter_ph2;
        uint32_t out_row_per_wg_ph2;
        uint32_t out_col_per_wg_ph2;
        uint32_t pipeline_flag_ph2;
    } decode_params;
};

struct GpuPipelineConfig {
    // GPU architecture identifier.
    // Example: vk_device_architecture::AMD_GCN
    vk_device_architecture arch;

    // Mapping of pipeline names to their specific subgroup sizes.
    // Example: {"soft_max_f32", 64}
    std::unordered_map<std::string, uint32_t> pipelines;

    // Default subgroup size for this GPU.
    // Defaults to 0 if not explicitly provided.
    uint32_t default_subgroup_size = 0;
};

static constexpr uint32_t RDNA_DEFAULT_SUBGROUP_SIZE = 32;

struct CompileTask {
    vk_pipeline pipeline;
    size_t spv_size;
    const void * spv_data;
    std::string entrypoint;
    uint32_t parameter_count;
    std::array<uint32_t, 3> wg_denoms;
    std::vector<uint32_t> specialization_constants;
    bool disable_robustness;
    bool require_full_subgroups;
    uint32_t required_subgroup_size;
};

struct ggml_vk_debug_label {
    // at most one of these is set, depending on the scope the label was opened in
    vk_context_struct * subctx {};
    vk_queue_handle *   qhandle {};

    // one region per dispatch, e.g. "matmul_q4_k_f32_f16acc_aligned_m (192,8,1)".
    // RGP cannot recover the pipeline name on its own, it only has the hash
    ggml_vk_debug_label(vk_context & ctx, const std::string & pipeline_name, uint32_t wg0, uint32_t wg1, uint32_t wg2);


    // one region per graph node
    // fused nodes are joined with '+', e.g. "RMS_NORM+MUL+ROPE Qcur-19"
    ggml_vk_debug_label(vk_context & ctx, const ggml_cgraph * cgraph, int node_idx, int n_fused);


    // one region per graph evaluation, opened on the queue instead of a command buffer
    // so it spans every submit the evaluation makes
    ggml_vk_debug_label(vk_queue_handle * handle, const char * name);


    // call before the command buffer can end, the destructor covers the rest
    void close();


    ~ggml_vk_debug_label() {
        close();
    }

    ggml_vk_debug_label(const ggml_vk_debug_label &) = delete;
    ggml_vk_debug_label & operator=(const ggml_vk_debug_label &) = delete;

private:
    // the constructors check this too, so the name is not built when markers are off
    void begin(vk_context & ctx, const std::string & name);

};

#define UNUSED GGML_UNUSED

struct ggml_backend_vk_device_context {
    size_t device;
    std::string name;
    std::string description;
    bool is_integrated_gpu;
    std::string pci_bus_id;
    int op_offload_min_batch_size;
};
