#pragma once

#include <stdbool.h>

// Only schedule HMX where the kernels know the column scale encoding.
static inline bool htp_has_hmx_kernels(int arch) {
    return arch == 69 || (arch >= 73 && arch <= 85);
}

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
