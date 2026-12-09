// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Tether Data, S.A. de C.V.
#pragma once
#include "log.h"

#include <algorithm>
#include <cctype>
#include <stdexcept>
#include <string>
#include <string_view>
enum class Priority { ERROR, WARNING, INFO, DEBUG };

inline void qvac_compat_log(Priority priority, const std::string & message) {
    const auto level = priority == Priority::ERROR   ? GGML_LOG_LEVEL_ERROR :
                       priority == Priority::WARNING ? GGML_LOG_LEVEL_WARN :
                       priority == Priority::INFO    ? GGML_LOG_LEVEL_INFO :
                                                       GGML_LOG_LEVEL_DEBUG;
    common_log_add(common_log_main(), level, "%s", message.c_str());
}

#define QLOG_IF(priority, message) qvac_compat_log(priority, message)

namespace qvac_service_compat::utils {
inline bool isMedPsyBasename(std::string_view basename) {
    std::string lower(basename);
    std::transform(lower.begin(), lower.end(), lower.begin(), [](unsigned char c) { return std::tolower(c); });
    return lower == "medpsy";
}
}  // namespace qvac_service_compat::utils
