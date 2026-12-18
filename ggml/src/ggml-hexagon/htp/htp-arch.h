#pragma once

#include <stdbool.h>

enum htp_queue_mode {
    HTP_QUEUE_CALLBACK,
    HTP_QUEUE_TIMED,
    HTP_QUEUE_POLL,
};

// FastRPC forbids blocking reads on queues imported with a packet callback.
static inline enum htp_queue_mode htp_queue_mode_for(int arch, int use_callbacks) {
    if (use_callbacks) {
        return HTP_QUEUE_CALLBACK;
    }
    return arch == 69 ? HTP_QUEUE_TIMED : HTP_QUEUE_POLL;
}
