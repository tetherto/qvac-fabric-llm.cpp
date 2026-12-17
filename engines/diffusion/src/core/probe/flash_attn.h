#ifndef __SD_CORE_PROBE_FLASH_ATTN_H__
#define __SD_CORE_PROBE_FLASH_ATTN_H__

#include "core/probe/flash_attn_policy.h"
#include "ggml-backend.h"

FlashAttentionAutoAction sd_flash_attention_auto_action(ggml_backend_t backend, FlashAttentionWorkload workload);
bool sd_measure_flash_attention(ggml_backend_t backend, int n_threads);

#endif  // __SD_CORE_PROBE_FLASH_ATTN_H__
