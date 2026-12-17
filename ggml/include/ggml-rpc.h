#pragma once

#include "ggml-backend.h"

#ifdef  __cplusplus
extern "C" {
#endif

// qvac fork: downstream ggml_op insertions shift the serialized op ids
// relative to upstream, so the wire format is incompatible with stock
// llama.cpp peers even though the message framing is unchanged. Keep the
// major version in the downstream namespace (>= 100), bumping it for
// incompatible changes, so mismatched peers are rejected at the HELLO
// handshake instead of misdecoding graphs. The
// HELLO fields are uint8_t on the wire, so the value must stay <= 255.
// upstream b11514 owns 8 (fork 108); the fork wire diverged at pick 300
// (command queue, session ids, acks), so fork majors here run one ahead of
// the b11259 fork. Upstream b12429 owns 10 (fork base 110), so the b12032
// fork's majors are rebased two up on the b12429 line.
// Upstream b12859 still owns 10, but this line keeps upstream's slot for
// GGML_OP_SIGMOID_BACK where the b12429 fork inserted it mid-enum, so every
// op after it serializes one id lower than on that fork. A line must not
// reuse a major that an earlier line shipped (qvac-b12429 ends on 121), so
// this line runs the b12429 fork's majors twelve up: add 12 to every major
// bump picked from that fork.
// 123 adds butterfly communicator rounds and round-tagged peer frames
//     (b12429 fork: 111, b12032 fork: 109, b11259 fork: 108). Not
//     wire-compatible with fork 109/110/111.
// 123.1 adds RPC_CMD_SET_TENSOR_2D_HASH (b12429 fork: 111.1, b12032 fork:
//     109.1, b11259 fork: 108.1).
// 124 adds cache flags to SET_TENSOR and SET_TENSOR_2D (b12429 fork: 112,
//     b12032 fork: 110, b11259 fork: 109).
// 125 widens rpc_tensor::name with GGML_MAX_NAME 128 (b12429 fork: 113,
//     b12032 fork: 111, temp-11018: 110).
// 126 adds the speech ops to the ggml_op enum (b12429 fork: 114, b12032 fork:
//     112, temp-11018: 111).
// 127 adds GATED_DELTA_NET_DEFERRED and GDN_CONV_DEFERRED to the ggml_op enum
//     (b12429 fork: 115, b12032 fork: 113, temp-11259: 112).
// 128 is the b12429 fork's 116 (b12032 fork: 114), which renumbers ops and
//     types for upstream b12032. b12859 already has those ids, so no id
//     moves on this line; the number is taken so majors stay twelve up from
//     the b12429 fork.
// 129 moves the TBQ/PQ types from 44-51 to 52-59 (b12429 fork: 117, b12032
//     fork: 115).
// 130 adds SSM_CONV_RAGGED and GATED_DELTA_NET_RAGGED to the ggml_op enum
//     (b12429 fork: 118, b12032 fork: 116, temp-11739: 116).
// 131 adds MUL_MAT_CONVROT and CONVROT to the ggml_op enum (b12429 fork: 119,
//     b12032 fork: 117, temp-11739: 115).
// 132 adds ROPE_FLUX to the ggml_op enum (b12429 fork: 120, b12032 fork: 118,
//     temp-11739: 117).
// 133 adds TOP_K_ROWS to the ggml_op enum (b12429 fork: 121, b12032 fork: 119,
//     temp-11739: 118).
// 134 adds FARTHEST_POINT_SAMPLE to the ggml_op enum (temp-12429: 122).
// A minor bump is additive: the client still accepts a server with an older
// minor and must gate every command introduced by a later minor on the minor
// the server announces at HELLO.
#define RPC_PROTO_MAJOR_VERSION    135
#define RPC_PROTO_MINOR_VERSION    0
#define RPC_PROTO_PATCH_VERSION    0

// Any change to these ids breaks the wire format, so it needs a major bump.
// GGML_TYPE_COUNT is pinned by PQ2_0/PTQ1_0 and does not move with the types
// below it; the TBQ/PQ family can move without changing the count, so check
// its first id instead.
#ifdef  __cplusplus
static_assert(GGML_MAX_NAME == 160, "GGML_MAX_NAME has changed - update RPC_PROTO_MAJOR_VERSION");
static_assert(GGML_OP_COUNT == 133, "GGML_OP_COUNT has changed - update RPC_PROTO_MAJOR_VERSION");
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
