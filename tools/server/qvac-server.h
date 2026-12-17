#pragma once

#include <stddef.h>
#include <stdint.h>

#if defined(_WIN32) && !defined(QVAC_SERVER_STATIC)
#    ifdef QVAC_SERVER_BUILD
#        define QVAC_SERVER_API __declspec(dllexport)
#    else
#        define QVAC_SERVER_API __declspec(dllimport)
#    endif
#elif defined(_WIN32)
#    define QVAC_SERVER_API
#else
#    define QVAC_SERVER_API __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

typedef struct qvac_fabric_server qvac_fabric_server;

typedef struct qvac_fabric_server_media {
    const uint8_t * data;
    size_t          size;
} qvac_fabric_server_media;

// Cooperative embedding interface. All calls and callbacks run on the context
// owner. Callbacks must not reenter the service. Callback data is borrowed.
// Return nonzero from an Output or BatchOutput callback to cancel that job.
typedef int (*qvac_fabric_server_event_cb)(uint64_t job, const char * event, const char * data, size_t size, void * user);
QVAC_SERVER_API qvac_fabric_server * qvac_fabric_server_create_cooperative(
    const char * config, size_t size, char * error, size_t error_size);
enum {
    QVAC_FABRIC_SERVER_MODEL_LOAD_FAILED = -3,
    QVAC_FABRIC_SERVER_DRAFT_MODEL_MISMATCH = QVAC_FABRIC_SERVER_MODEL_LOAD_FAILED,
};
QVAC_SERVER_API qvac_fabric_server * qvac_fabric_server_create_cooperative_ex(
    const char * config, size_t size, int * status, char * error, size_t error_size);
QVAC_SERVER_API int qvac_fabric_server_submit_cooperative(
    qvac_fabric_server * server, uint64_t job, const char * payload, size_t size, char * error, size_t error_size);
enum { QVAC_FABRIC_SERVER_GENERATION_PARAMS_INVALID = -4 };
// A prompt that leaves no room in its slot's context. The error is the engine's
// "context overflow: ..." detail; each addon formats its own message from it.
enum { QVAC_FABRIC_SERVER_CONTEXT_OVERFLOW = -5 };
// The host stages binary parts separately from the JSON envelopes. Buffers are
// borrowed during submission and follow the order of media markers in history.
QVAC_SERVER_API int qvac_fabric_server_submit_cooperative_media(
    qvac_fabric_server * server, uint64_t job, const char * payload, size_t size,
    const qvac_fabric_server_media * media, size_t media_count, char * error, size_t error_size);
// Batch JSON is an array of {id, messages, mediaCount}. Binary parts are grouped
// by item in the same order. BatchResult precedes JobEnded on success.
QVAC_SERVER_API int qvac_fabric_server_submit_cooperative_batch(
    qvac_fabric_server * server, uint64_t job, const char * payload, size_t size,
    const qvac_fabric_server_media * media, size_t media_count, char * error, size_t error_size);
QVAC_SERVER_API int qvac_fabric_server_cancel_cooperative(
    qvac_fabric_server * server, uint64_t job, char * error, size_t error_size);
QVAC_SERVER_API int qvac_fabric_server_step_cooperative(
    qvac_fabric_server * server, qvac_fabric_server_event_cb callback, void * user, char * error, size_t error_size);
// Number of unfinished requests, including queued batch members.
QVAC_SERVER_API size_t qvac_fabric_server_pending_cooperative(const qvac_fabric_server * server);
QVAC_SERVER_API int qvac_fabric_server_request_cache_cooperative(
    qvac_fabric_server * server, uint64_t operation, const char * key, size_t key_size, int discard,
    char * error, size_t error_size);
// Returns 1 while pending, 0 once saved or discarded, or a negative error status.
QVAC_SERVER_API int qvac_fabric_server_poll_cache_cooperative(
    qvac_fabric_server * server, uint64_t operation, char * error, size_t error_size);
QVAC_SERVER_API int qvac_fabric_server_flush_caches_cooperative(
    qvac_fabric_server * server, char * error, size_t error_size);

// Runs on the context owner and registers the job for the duration of the call.
// FinetuneControl polls the host between batches. Return 1 to stop or 2 to pause
// with a checkpoint. FinetuneProgress can return the same stop modes.
// FinetuneCheckpoint carries a complete local directory path; return nonzero
// if publication fails. JobEnded carries the terminal training result.
QVAC_SERVER_API int qvac_fabric_server_finetune_cooperative(
    qvac_fabric_server * server, uint64_t job, const char * payload, size_t size,
    qvac_fabric_server_event_cb callback, void * user, char * error, size_t error_size);

typedef struct qvac_fabric_server_stats {
    uint32_t struct_size;
    double   ttft_ms;  // Legacy JS prefill-evaluation time for generation requests.
    double   tokens_per_second;
    double   prompt_tokens_per_second;
    int64_t  prompt_tokens;
    int64_t  generated_tokens;
    int64_t  cached_tokens;
    int32_t  backend_device;  // 0: CPU, 1: GPU
    int32_t  stop_reason;
    double   avg_concurrent_seq;
    double   vision_encode_ms;
    int64_t  vision_encode_tiles;
    double   prompt_work_ms;
    double   decode_work_ms;
    int64_t  draft_tokens;
    int64_t  draft_accepted_tokens;
    int32_t  speculative;
    int64_t  tool_definitions_dropped; // Requests where the chat template omitted the supplied tools.
} qvac_fabric_server_stats;

// Calls are synchronous; the host must run create/run/count/destroy off its JS thread.
// Errors are copied to the caller's buffer. No exception or allocation crosses the ABI.
QVAC_SERVER_API uint32_t qvac_fabric_server_abi(void);
typedef void (*qvac_fabric_server_log_cb)(int32_t priority, const char * message, void * user);
// Installs the process-wide embedding logger once. It must outlive all engines.
QVAC_SERVER_API void                 qvac_fabric_server_set_logger(qvac_fabric_server_log_cb callback, void * user);
QVAC_SERVER_API qvac_fabric_server * qvac_fabric_server_create(const char * config,
                                                               size_t       size,
                                                               char *       error,
                                                               size_t       error_size);
QVAC_SERVER_API qvac_fabric_server * qvac_fabric_server_create_ex(const char * config,
                                                                  size_t       size,
                                                                  int *        status,
                                                                  char *       error,
                                                                  size_t       error_size);
QVAC_SERVER_API void                 qvac_fabric_server_destroy(qvac_fabric_server * server);
QVAC_SERVER_API int                  qvac_fabric_server_cache(qvac_fabric_server * server,
                                                              const char *         key,
                                                              size_t               key_size,
                                                              int                  discard,
                                                              char *               error,
                                                              size_t               error_size);

// Register before dispatch, so a cancel cannot fall between admission and run.
// Different registered jobs may run concurrently. IDs cannot be reused while live.
QVAC_SERVER_API int  qvac_fabric_server_job_begin(qvac_fabric_server * server,
                                                  uint64_t             id,
                                                  char *               error,
                                                  size_t               error_size);
QVAC_SERVER_API void qvac_fabric_server_job_set_pause_checkpoint(qvac_fabric_server * server, uint64_t id, int save);
QVAC_SERVER_API void qvac_fabric_server_job_cancel(qvac_fabric_server * server, uint64_t id);
QVAC_SERVER_API void qvac_fabric_server_cancel_all(qvac_fabric_server * server);

typedef void (*qvac_fabric_server_token_cb)(const char * data, size_t size, void * user);

// Metadata-only fit projection; the JSON result is borrowed during the callback.
QVAC_SERVER_API int qvac_fabric_server_assess_fit(const char *                payload,
                                                  size_t                      size,
                                                  qvac_fabric_server_token_cb result,
                                                  void *                      user,
                                                  char *                      error,
                                                  size_t                      error_size);

// Browser fit validation. The host handles the explicit CPU shortcut. Budget
// flags keep absent values distinct and pass non-finite doubles unchanged.
// The callback receives a borrowed {"reason": ...} result without a memory estimate.
QVAC_SERVER_API int qvac_fabric_server_validate_browser_fit(
    const char * path, const char * config, size_t config_size,
    int has_min_ctx, double min_ctx, int has_margin, double margin,
    qvac_fabric_server_token_cb result, void * user, char * error, size_t error_size);

// Runs exclusively; progress and terminal events retain the existing JS schema.
QVAC_SERVER_API int qvac_fabric_server_finetune(qvac_fabric_server *        server,
                                                uint64_t                    id,
                                                const char *                payload,
                                                size_t                      size,
                                                qvac_fabric_server_token_cb result,
                                                void *                      user,
                                                char *                      error,
                                                size_t                      error_size);

// Collect the terminal result separately so a host can publish it after releasing its job slot.
QVAC_SERVER_API int qvac_fabric_server_finetune_ex(qvac_fabric_server *        server,
                                                   uint64_t                    id,
                                                   const char *                payload,
                                                   size_t                      size,
                                                   qvac_fabric_server_token_cb progress,
                                                   qvac_fabric_server_token_cb result,
                                                   void *                      user,
                                                   char *                      error,
                                                   size_t                      error_size);

// Payload is the existing addon's input envelopes; media buffers follow hoisting order.
// The callback is called
// on the run caller's thread; its bytes are borrowed until the callback returns.
// One successful run yields one stats snapshot. The host owns JS event delivery.
QVAC_SERVER_API int qvac_fabric_server_run(qvac_fabric_server *             server,
                                           uint64_t                         id,
                                           const char *                     payload,
                                           size_t                           size,
                                           const qvac_fabric_server_media * media,
                                           size_t                           media_count,
                                           qvac_fabric_server_token_cb      token,
                                           void *                           user,
                                           qvac_fabric_server_stats *       stats,
                                           char *                           error,
                                           size_t                           error_size);
// As qvac_fabric_server_run, and with generationParams.top_logprobs each sampled
// token's {"type":"token_logprobs",id,text,logprob,topLogprobs} JSON goes to
// logprobs, on the same thread and before any text that token adds. A batch
// payload, or a null logprobs callback, refuses top_logprobs.
QVAC_SERVER_API int qvac_fabric_server_run_ex(qvac_fabric_server *             server,
                                              uint64_t                         id,
                                              const char *                     payload,
                                              size_t                           size,
                                              const qvac_fabric_server_media * media,
                                              size_t                           media_count,
                                              qvac_fabric_server_token_cb      token,
                                              qvac_fabric_server_token_cb      logprobs,
                                              void *                           user,
                                              qvac_fabric_server_stats *       stats,
                                              char *                           error,
                                              size_t                           error_size);
QVAC_SERVER_API int qvac_fabric_server_count_tokens(qvac_fabric_server * server,
                                                    const char *         payload,
                                                    size_t               size,
                                                    int64_t *            count,
                                                    char *               error,
                                                    size_t               error_size);

#ifdef __cplusplus
}
#endif
