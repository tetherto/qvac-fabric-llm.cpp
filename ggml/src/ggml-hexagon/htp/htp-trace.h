#ifndef HTP_TRACE_H
#define HTP_TRACE_H

#include <stdint.h>

#include "hex-utils.h"
#include "htp-ops.h"

#define HTP_TRACE_EVT_START 0
#define HTP_TRACE_EVT_STOP  1

struct htp_thread_trace {
    uint32_t count;
    uint32_t max_events;
    struct htp_trace_desc * events;
    // Each worker owns its counters. Separate starts allow nested stages.
    uint32_t summary;
    uint32_t started[4];
    uint64_t elapsed[4];
    uint32_t moe_push, moe_wait, moe_expansions, moe_jobs, moe_weighted, moe_depth;
};

static inline void htp_trace_event(struct htp_thread_trace * tr, uint16_t id, uint16_t info, uint32_t type) {
    if (!tr->max_events) {
        if (tr->summary) {
            unsigned stage;
            switch (id) {
                case HTP_TRACE_EVT_HMX_COMP:      stage = 0; break;
                case HTP_TRACE_EVT_HVX_A_PREP:    stage = 1; break;
                case HTP_TRACE_EVT_HVX_W_DEQUANT: stage = 2; break;
                case HTP_TRACE_EVT_HVX_O_PROC:    stage = 3; break;
                default: return;
            }
            const uint32_t now = (uint32_t) hex_get_cycles();
            if (type == HTP_TRACE_EVT_START) tr->started[stage] = now;
            else tr->elapsed[stage] += (uint32_t) (now - tr->started[stage]);
        }
        return;
    }
    uint32_t i = tr->count++;
    if (i < tr->max_events) {
        tr->events[i].id     = id;
        tr->events[i].info   = info | (type == HTP_TRACE_EVT_STOP ? 0x8000 : 0);
        tr->events[i].cycles = (uint32_t) hex_get_cycles();
    }
}

static inline void htp_trace_event_start(struct htp_thread_trace * tr, uint16_t id, uint16_t info) {
    htp_trace_event(tr, id, info, HTP_TRACE_EVT_START);
}

static inline void htp_trace_event_stop(struct htp_thread_trace * tr, uint16_t id, uint16_t info) {
    htp_trace_event(tr, id, info, HTP_TRACE_EVT_STOP);
}

#endif /* HTP_TRACE_H */
