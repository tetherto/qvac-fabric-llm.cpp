// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Tether Data, S.A. de C.V.
// Adapted from @qvac/llm-llamacpp load policy at 0f04f3f1f.
#include "handlers/LlmParsers.hpp"

#include "qvac-compat-support.h"

#include <charconv>
#include <cmath>
#include <limits>

namespace qvac_service_compat::parsers {

int parseReasoningBudgetConfig(std::string_view raw) {
    int          value   = 0;
    const char * begin   = raw.data();
    const char * end     = begin + raw.size();
    const auto [ptr, ec] = std::from_chars(begin, end, value);
    if (ec != std::errc{} || ptr != end || value < -1) {
        throw std::invalid_argument(
            "reasoning-budget must be -1 (unrestricted), 0 (disabled), or a "
            "positive integer (token cap)");
    }
    return value;
}

int validateReasoningBudgetOverride(double raw) {
    if (raw < -1 || raw != std::floor(raw) || raw > static_cast<double>(std::numeric_limits<int>::max())) {
        throw std::invalid_argument(
            "generationParams.reasoning_budget must be -1 (unrestricted), "
            "0 (disabled), or a positive integer (token cap)");
    }
    return static_cast<int>(raw);
}

}  // namespace qvac_service_compat::parsers
