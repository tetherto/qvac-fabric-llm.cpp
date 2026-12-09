// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Tether Data, S.A. de C.V.
// Adapted from @qvac/llm-llamacpp load policy at 0f04f3f1f.
#pragma once

#include <string_view>

namespace qvac_service_compat::parsers {

// Per-request reasoning_budget override (JS number): -1/0/positive. Throws on
// fractional, below -1, or above INT_MAX.
int validateReasoningBudgetOverride(double raw);

// Load-time reasoning-budget (string): -1/0/positive. Throws on non-integer or
// below -1.
int parseReasoningBudgetConfig(std::string_view raw);

}  // namespace qvac_service_compat::parsers
