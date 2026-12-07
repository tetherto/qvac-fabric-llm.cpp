#pragma once

#include <stddef.h>
#include <stdint.h>

#if defined(_WIN32) && !defined(QVAC_SERVER_STATIC)
#  ifdef QVAC_SERVER_BUILD
#    define QVAC_SERVER_API __declspec(dllexport)
#  else
#    define QVAC_SERVER_API __declspec(dllimport)
#  endif
#elif defined(_WIN32)
#  define QVAC_SERVER_API
#else
#  define QVAC_SERVER_API __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

typedef struct qvac_fabric_server qvac_fabric_server;

typedef struct qvac_fabric_server_stats {
    uint32_t struct_size;
    double ttft_ms;
    double tokens_per_second;
    double prompt_tokens_per_second;
    int64_t prompt_tokens;
    int64_t generated_tokens;
    int64_t cached_tokens;
    int32_t backend_device; // 0: CPU, 1: GPU
} qvac_fabric_server_stats;

// Calls are synchronous; the host must run create/run/count/destroy off its JS thread.
// Errors are copied to the caller's buffer. No exception or allocation crosses the ABI.
QVAC_SERVER_API uint32_t qvac_fabric_server_abi(void);
QVAC_SERVER_API qvac_fabric_server * qvac_fabric_server_create(
    const char * config, size_t size, char * error, size_t error_size);
QVAC_SERVER_API void qvac_fabric_server_destroy(qvac_fabric_server * server);

// Register before dispatch, so a cancel cannot fall between admission and run.
// Different registered jobs may run concurrently. IDs cannot be reused while live.
QVAC_SERVER_API int qvac_fabric_server_job_begin(
    qvac_fabric_server * server, uint64_t id, char * error, size_t error_size);
QVAC_SERVER_API void qvac_fabric_server_job_cancel(qvac_fabric_server * server, uint64_t id);
QVAC_SERVER_API void qvac_fabric_server_cancel_all(qvac_fabric_server * server);

typedef void (*qvac_fabric_server_token_cb)(const char * data, size_t size, void * user);

// Payload is the existing addon's array of text messages. The callback is called
// on the run caller's thread; its bytes are borrowed until the callback returns.
// One successful run yields one stats snapshot. The host owns JS event delivery.
QVAC_SERVER_API int qvac_fabric_server_run(
    qvac_fabric_server * server, uint64_t id, const char * payload, size_t size,
    qvac_fabric_server_token_cb token, void * user,
    qvac_fabric_server_stats * stats, char * error, size_t error_size);
QVAC_SERVER_API int qvac_fabric_server_count_tokens(
    qvac_fabric_server * server, const char * payload, size_t size,
    int64_t * count, char * error, size_t error_size);

#ifdef __cplusplus
}
#endif
