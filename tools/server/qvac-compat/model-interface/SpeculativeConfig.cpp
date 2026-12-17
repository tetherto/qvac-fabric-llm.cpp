// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Tether Data, S.A. de C.V.
// Adapted from @qvac/llm-llamacpp 0f04f3f1f.
#include "SpeculativeConfig.hpp"

#include "qvac-compat-support.h"
#include "utils/ParseUnsigned.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <stdexcept>

namespace qvac_service_compat::speculative {
namespace {
inline std::optional<std::pair<std::string, std::string>> takeConfigKey(
    std::unordered_map<std::string, std::string> & config,
    const char *                                   underscoreKey,
    const char *                                   dashedKey) {
    const auto underscore = config.find(underscoreKey);
    const auto dashed     = config.find(dashedKey);
    if (underscore != config.end() && dashed != config.end()) {
        throw std::invalid_argument(std::string(underscoreKey) + " and " + dashedKey + " must not both be set");
    }
    const auto it = underscore != config.end() ? underscore : dashed;
    if (it == config.end()) {
        return std::nullopt;
    }
    std::pair<std::string, std::string> taken{ it->first, it->second };
    config.erase(it);
    return taken;
}

float parseProbability(const std::string & raw, const std::string & option) {
    // strtof rather than std::from_chars: floating-point from_chars is missing
    // from some of the libc++ versions the addon is built with.
    char *      end   = nullptr;
    const float value = raw.empty() ? NAN : std::strtof(raw.c_str(), &end);
    if (end != raw.c_str() + raw.size() || !std::isfinite(value) || value < 0.0F || value > 1.0F) {
        throw std::invalid_argument(option + " must be a number between 0 and 1, got: \"" + raw + "\"");
    }
    return value;
}

float parsePositive(const std::string & raw, const std::string & option) {
    char *      end   = nullptr;
    const float value = raw.empty() ? NAN : std::strtof(raw.c_str(), &end);
    if (end != raw.c_str() + raw.size() || !std::isfinite(value) || value <= 0.0F) {
        throw std::invalid_argument(option + " must be a number above 0, got: \"" + raw + "\"");
    }
    return value;
}

// The types `spec-draft-model` and the `spec-draft-*` options apply to.
constexpr const char * SPEC_TYPES_WITH_DRAFT = "\"draft-mtp\", \"draft-dflash\", \"draft-dspark\" or \"auto\"";

// Only the DFlash family walks a lattice: fabric rejects n-short for the
// other types when it initializes them.
constexpr const char * N_SHORT_NEEDS_A_LATTICE_TYPE =
    "spec-draft-n-short requires spec-type \"draft-dflash\" or \"auto\" with a "
    "lattice draft (DFlash2, DSpine or LiliCorr)";

}  // namespace

SpeculativeConfig parseSpeculativeConfig(std::unordered_map<std::string, std::string> & config) {
    SpeculativeConfig result;
    if (const auto type = takeConfigKey(config, SPEC_TYPE_KEY, SPEC_TYPE_KEY_DASHED)) {
        if (type->second == "draft-mtp") {
            result.type = COMMON_SPECULATIVE_TYPE_DRAFT_MTP;
        } else if (type->second == "draft-dflash") {
            result.type = COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH;
        } else if (type->second == "draft-dspark") {
            result.type = COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK;
        } else if (type->second == "auto") {
            result.autoDetect = true;
        } else if (type->second != "none") {
            throw std::invalid_argument(type->first +
                                        " must be \"none\", \"draft-mtp\", \"draft-dflash\", "
                                        "\"draft-dspark\" or \"auto\", got: \"" +
                                        type->second + "\"");
        }
    }
    if (const auto draftModel = takeConfigKey(config, SPEC_DRAFT_MODEL_KEY, SPEC_DRAFT_MODEL_KEY_DASHED)) {
        // A DFlash or DSpark model, or an external MTP head (llama-server's
        // `--spec-type draft-mtp -md`).
        if (!result.enabled()) {
            throw std::invalid_argument(draftModel->first + " requires spec-type " + SPEC_TYPES_WITH_DRAFT);
        }
        const std::string & path        = draftModel->second;
        const auto          isSeparator = [](char c) {
            return c == '/' || c == '\\';
        };
        // A leading double separator is a network share or a Windows device
        // path, which `is_absolute` accepts there.
        if (path.empty() || !std::filesystem::path(path).is_absolute() ||
            (path.size() >= 2 && isSeparator(path[0]) && isSeparator(path[1]))) {
            throw std::invalid_argument(draftModel->first + " must be an absolute local path, got: \"" + path + "\"");
        }
        result.draftModelPath = path;
    }
    if (result.draftModelPath.empty()) {
        if (result.type == COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH) {
            throw std::invalid_argument("spec-type \"draft-dflash\" requires spec-draft-model");
        }
        if (result.type == COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK) {
            throw std::invalid_argument("spec-type \"draft-dspark\" requires spec-draft-model");
        }
        if (result.autoDetect) {
            throw std::invalid_argument(
                "spec-type \"auto\" requires spec-draft-model, whose header it "
                "reads the type from");
        }
    }
    const common_params_speculative_draft defaults;
    if (const auto nMax = takeConfigKey(config, SPEC_DRAFT_N_MAX_KEY, SPEC_DRAFT_N_MAX_KEY_DASHED)) {
        result.draftNMax =
            static_cast<int32_t>(parseUnsignedInRange(nMax->second, 1, MAX_SPEC_DRAFT_N_MAX, nMax->first));
    }
    if (const auto nMin = takeConfigKey(config, SPEC_DRAFT_N_MIN_KEY, SPEC_DRAFT_N_MIN_KEY_DASHED)) {
        result.draftNMin =
            static_cast<int32_t>(parseUnsignedInRange(nMin->second, 0, MAX_SPEC_DRAFT_N_MAX, nMin->first));
    }
    if (const auto pMin = takeConfigKey(config, SPEC_DRAFT_P_MIN_KEY, SPEC_DRAFT_P_MIN_KEY_DASHED)) {
        result.draftPMin = parseProbability(pMin->second, pMin->first);
    }
    if (const auto nShort = takeConfigKey(config, SPEC_DRAFT_N_SHORT_KEY, SPEC_DRAFT_N_SHORT_KEY_DASHED)) {
        result.draftNShort =
            static_cast<int32_t>(parseUnsignedInRange(nShort->second, 0, MAX_SPEC_DRAFT_N_MAX, nShort->first));
    }
    if (const auto longCost = takeConfigKey(config, SPEC_DRAFT_LONG_COST_KEY, SPEC_DRAFT_LONG_COST_KEY_DASHED)) {
        result.draftLongCost = parsePositive(longCost->second, longCost->first);
    }
    const bool hasDraftOption = result.draftNMax.has_value() || result.draftNMin.has_value() ||
                                result.draftPMin.has_value() || result.draftNShort.has_value() ||
                                result.draftLongCost.has_value();
    if (hasDraftOption && !result.enabled()) {
        throw std::invalid_argument(std::string("spec-draft-* options require spec-type ") + SPEC_TYPES_WITH_DRAFT);
    }
    // `auto` is checked once applySpeculativeConfig detects its type.
    if (result.draftNShort.value_or(0) > 0 && !result.autoDetect &&
        result.type != COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH) {
        throw std::invalid_argument(N_SHORT_NEEDS_A_LATTICE_TYPE);
    }
    // A step cut to n-short drafts below n-min would be discarded.
    if (result.draftNShort.value_or(0) > 0 && *result.draftNShort < result.draftNMin.value_or(defaults.n_min)) {
        throw std::invalid_argument("spec-draft-n-short must be 0 or at least spec-draft-n-min (" +
                                    std::to_string(result.draftNMin.value_or(defaults.n_min)) + ")");
    }
    // Without spec-draft-n-max the default depends on the type, which `auto`
    // only knows once the draft model is read; applySpeculativeConfig checks
    // n-min against it.
    if (result.draftNMax.has_value() && result.draftNMin.value_or(defaults.n_min) > *result.draftNMax) {
        throw std::invalid_argument("spec-draft-n-min must not exceed spec-draft-n-max (" +
                                    std::to_string(*result.draftNMax) + ")");
    }
    return result;
}

void requireDraftModelFile(const SpeculativeConfig & config) {
    if (config.draftModelPath.empty()) {
        return;
    }
    std::error_code error;
    if (!std::filesystem::is_regular_file(config.draftModelPath, error)) {
        throw std::invalid_argument("spec-draft-model is not a regular file: \"" + config.draftModelPath + "\"");
    }
}

common_speculative_type detectSpeculativeType(const std::string & path) {
    // Fabric's own detection, which llama-server runs for -md without
    // --spec-type; it reads the first file of a split model.
    const auto types = common_speculative_types_from_gguf(path);
    if (types.empty()) {
        throw std::invalid_argument("spec-type \"auto\" detected no speculative type from '" + path +
                                    "': it is neither a DFlash or DSpark model nor a model whose last "
                                    "block has an MTP projection (blk.N.nextn.eh_proj); set spec-type "
                                    "explicitly");
    }
    return types.front();
}

void applySpeculativeConfig(const SpeculativeConfig & requested, common_params & params) {
    if (!requested.enabled()) {
        return;
    }
    SpeculativeConfig config = requested;
    if (config.autoDetect) {
        config.type       = detectSpeculativeType(config.draftModelPath);
        config.autoDetect = false;
        QLOG_IF(Priority::INFO,
                string_format("[Speculative] spec-type \"auto\" detected \"%s\" from '%s'\n",
                              common_speculative_type_to_str(config.type).c_str(), config.draftModelPath.c_str()));
    }
    // `auto` may detect draft-mtp; checked before params change, so assessFit
    // rejects what the load would.
    if (config.draftNShort.value_or(0) > 0 && config.type != COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH) {
        throw std::invalid_argument(N_SHORT_NEEDS_A_LATTICE_TYPE);
    }
    params.speculative.types = { config.type };
    if (config.draftNMax.has_value()) {
        params.speculative.draft.n_max          = *config.draftNMax;
        params.speculative.draft.n_max_explicit = true;
    }
    if (!config.draftModelPath.empty()) {
        // llama-server's -md, with -ngld / -devd following the target model:
        // the addon's device and gpu-layers settings apply to both models.
        params.speculative.draft.mparams.path = config.draftModelPath;
        params.speculative.draft.n_gpu_layers = params.n_gpu_layers;
        params.speculative.draft.devices      = params.devices;
    }
    // As fabric's argument parser does once the types and the draft model path
    // are final: draft-dflash drafts n_max_dflash tokens unless
    // spec-draft-n-max is set or the draft has a Markov head (DSpark).
    common_speculative_set_default_n_max(params.speculative);
    if (config.draftNMin.has_value()) {
        if (*config.draftNMin > params.speculative.draft.n_max) {
            throw std::invalid_argument("spec-draft-n-min must not exceed spec-draft-n-max (" +
                                        std::to_string(params.speculative.draft.n_max) + ")");
        }
        params.speculative.draft.n_min = *config.draftNMin;
    }
    if (config.draftPMin.has_value()) {
        params.speculative.draft.p_min = *config.draftPMin;
    }
    if (config.draftNShort.has_value()) {
        params.speculative.draft.n_short = *config.draftNShort;
    }
    if (config.draftLongCost.has_value()) {
        params.speculative.draft.long_cost = *config.draftLongCost;
    }
    // As fabric's argument parser checks once n-min is final.
    if (params.speculative.draft.n_short > 0 && params.speculative.draft.n_short < params.speculative.draft.n_min) {
        throw std::invalid_argument("spec-draft-n-short must be 0 or at least spec-draft-n-min (" +
                                    std::to_string(params.speculative.draft.n_min) + ")");
    }

    // Every generating sequence feeds its sample plus its whole draft in one
    // step: the batch scheduler grants a sequence at most one ubatch and drops
    // a draft that does not fit, and DFlash and DSpark draft every sequence in
    // one batch of n_batch tokens, which fabric asserts on overflow.
    const int32_t perSeqTokens =
        std::min(std::min(params.n_ubatch, params.n_batch), params.n_batch / std::max<int32_t>(1, params.n_parallel));
    const int32_t nMaxLimit = perSeqTokens - 1;
    if (nMaxLimit < 1) {
        throw std::invalid_argument(
            "speculative decoding needs room for a sampled and a drafted token per "
            "sequence: raise batch-size / ubatch-size or lower parallel");
    }
    auto & draft = params.speculative.draft;
    if (draft.n_max > nMaxLimit) {
        QLOG_IF(Priority::WARNING,
                string_format("[Speculative] spec-draft-n-max %d lowered to %d to fit the batch "
                              "(batch-size %d, ubatch-size %d, parallel %d)\n",
                              draft.n_max, nMaxLimit, params.n_batch, params.n_ubatch, params.n_parallel));
        draft.n_max = nMaxLimit;
        draft.n_min = std::min(draft.n_min, draft.n_max);
    }

    // server_output_limits: a verification step reads one output per drafted
    // token plus the sampled one, for every sequence.
    if (!params.embedding &&
        (params.pooling_type == LLAMA_POOLING_TYPE_UNSPECIFIED || params.pooling_type == LLAMA_POOLING_TYPE_NONE)) {
        auto limits          = common_speculative_get_output_limits(params.n_batch, params.n_parallel,
                                                                    common_speculative_n_max(&params.speculative));
        params.n_outputs_max = std::max<int32_t>(1, limits.total);
        params.n_outputs_max_per_seq = std::max<int32_t>(1, limits.per_seq);
    }
}

}  // namespace qvac_service_compat::speculative
