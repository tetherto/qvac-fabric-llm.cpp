#pragma once

#include "ggml-backend.h"

#ifdef  __cplusplus
extern "C" {
#endif

// qvac fork: downstream ggml_op insertions shift the serialized op ids
// relative to upstream, so the wire format is incompatible with stock
// llama.cpp peers even though the message framing is unchanged. Keep the
// major version in the fork's own range so mismatched peers are rejected
// at the HELLO handshake instead of misdecoding graphs. The b13326 line
// starts at 150: the b12859 line uses 110 to 135 with other op ids and
// without upstream's RPC_CMD_SUPPORTS_OP, so a shared number would pass
// HELLO and abort later. Bump it on every change of the op and type enums,
// the RPC commands or the message structs. The HELLO fields are uint8_t on
// the wire, so the value must stay <= 255.
// 151 adds RPC_CMD_SYNCHRONIZE and the op ids of the all-reduce.
// 152 adds butterfly communicator rounds and round-tagged peer frames.
// 152.1 adds RPC_CMD_SET_TENSOR_2D_HASH.
// 153 keeps the numbers of this line exactly 30 above the majors of the
//     b12859 line, so a bump picked from there becomes +30.
// 154 adds cache flags to SET_TENSOR and SET_TENSOR_2D.
// 155 widens rpc_tensor::name with GGML_MAX_NAME 128.
// 156 adds the speech ops to the ggml_op enum.
// 157 adds GATED_DELTA_NET_DEFERRED and GDN_CONV_DEFERRED to the ggml_op enum.
// 158 is not used: the b12859 line's 128 moved no id either.
// 159 moves the TBQ/PQ types from 44-51 to 52-59.
// 160 adds SSM_CONV_RAGGED and GATED_DELTA_NET_RAGGED to the ggml_op enum.
// 161 adds MUL_MAT_CONVROT and CONVROT to the ggml_op enum.
// 162 adds ROPE_FLUX to the ggml_op enum.
// 163 is not used: TOP_K_ROWS is upstream's internal op here, no id moves.
// 164 adds FARTHEST_POINT_SAMPLE to the ggml_op enum.
// 165 widens rpc_tensor::name with GGML_MAX_NAME 160.
// A minor bump is additive: the client still accepts a server with an older
// minor and must gate every command introduced by a later minor on the minor
// the server announces at HELLO.
#define RPC_PROTO_MAJOR_VERSION    165
#define RPC_PROTO_MINOR_VERSION    0
#define RPC_PROTO_PATCH_VERSION    0

// Any change to these ids breaks the wire format, so it needs a major bump.
// GGML_TYPE_COUNT is pinned by PQ2_0/PTQ1_0 and does not move with the types
// below it; the TBQ/PQ family can move without changing the count, so check
// its first id instead.
#ifdef  __cplusplus
static_assert(GGML_MAX_NAME == 160, "GGML_MAX_NAME has changed - update RPC_PROTO_MAJOR_VERSION");
static_assert(GGML_OP_COUNT == 132, "GGML_OP_COUNT has changed - update RPC_PROTO_MAJOR_VERSION");
static_assert(GGML_TYPE_TBQ3_0 == 52, "GGML_TYPE_TBQ3_0 has moved - update RPC_PROTO_MAJOR_VERSION");
#endif

#define GGML_RPC_MAX_SERVERS       16

// backend API
GGML_BACKEND_API ggml_backend_t ggml_backend_rpc_init(const char * endpoint, uint32_t device);

GGML_BACKEND_API bool ggml_backend_is_rpc(ggml_backend_t backend);

GGML_BACKEND_API ggml_backend_buffer_type_t ggml_backend_rpc_buffer_type(const char * endpoint, uint32_t device);

GGML_BACKEND_API void ggml_backend_rpc_get_device_memory(const char * endpoint, uint32_t device, size_t * free, size_t * total);

GGML_BACKEND_API void ggml_backend_rpc_start_server(
        const char * endpoint,
        const char * cache_dir,
        size_t n_threads,
        size_t n_devices,
        ggml_backend_dev_t * devices);

// Managed server lifecycle for in-process hosts such as mobile Bare apps.
// create() initializes devices and binds the listening socket synchronously;
// run() blocks until stop() is requested and must be called from a worker
// thread. The caller must wait for run() to return before calling free().
// An endpoint with port 0 binds an ephemeral port; get_port() returns it.
typedef struct ggml_backend_rpc_server * ggml_backend_rpc_server_t;
GGML_BACKEND_API ggml_backend_rpc_server_t ggml_backend_rpc_server_create(
        const char * endpoint, const char * cache_dir,
        size_t n_threads, size_t n_devices, ggml_backend_dev_t * devices);
GGML_BACKEND_API void ggml_backend_rpc_server_run(ggml_backend_rpc_server_t server);
GGML_BACKEND_API void ggml_backend_rpc_server_stop(ggml_backend_rpc_server_t server);
GGML_BACKEND_API void ggml_backend_rpc_server_free(ggml_backend_rpc_server_t server);
// Port the server is listening on (always > 0), or -1 when server is NULL.
GGML_BACKEND_API int ggml_backend_rpc_server_get_port(ggml_backend_rpc_server_t server);

// True when new connections will try RDMA: the RDMA library loaded, it lists an
// RDMA device, and GGML_RPC_NO_RDMA is unset. Connections fall back to TCP when
// the peer or the link cannot use it.
GGML_BACKEND_API bool ggml_backend_rpc_rdma_supported(void);

GGML_BACKEND_API ggml_backend_reg_t ggml_backend_rpc_reg(void);
GGML_BACKEND_API ggml_backend_reg_t ggml_backend_rpc_add_server(const char * endpoint);

// Connects to `endpoint` and caches the connection without registering it as a backend.
// Different endpoints can connect concurrently; same-endpoint callers share one attempt.
GGML_BACKEND_API bool ggml_backend_rpc_prefetch_connection(const char * endpoint);

#ifdef  __cplusplus
}
#endif
