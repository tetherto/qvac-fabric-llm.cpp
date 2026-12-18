#pragma once

#include "ggml.h"

#include <string>

inline void nmt_log(ggml_log_level level, const std::string & message) {
    ggml_log_callback callback;
    void * user_data;
    ggml_log_get(&callback, &user_data);

    const std::string line = "[indictrans] " + message + '\n';
    callback(level, line.c_str(), user_data);
}
