// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Tether Data, S.A. de C.V.
// Adapted from @qvac/llm-llamacpp 0f04f3f1f.
#pragma once

#include "common/common.h"
#include "common/fit.h"
#include "common/speculative.h"
#include "llama.h"

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

namespace qvac_service_compat::speculative {

/// Load-config keys, spelled like llama-server's flags. The underscore
/// spelling is accepted too, like every other addon-only key.
inline constexpr const char * SPEC_TYPE_KEY               = "spec_type";
inline constexpr const char * SPEC_TYPE_KEY_DASHED        = "spec-type";
inline constexpr const char * SPEC_DRAFT_N_MAX_KEY        = "spec_draft_n_max";
inline constexpr const char * SPEC_DRAFT_N_MAX_KEY_DASHED = "spec-draft-n-max";
inline constexpr const char * SPEC_DRAFT_N_MIN_KEY        = "spec_draft_n_min";
inline constexpr const char * SPEC_DRAFT_N_MIN_KEY_DASHED = "spec-draft-n-min";
inline constexpr const char * SPEC_DRAFT_P_MIN_KEY        = "spec_draft_p_min";
inline constexpr const char * SPEC_DRAFT_P_MIN_KEY_DASHED = "spec-draft-p-min";
inline constexpr const char * SPEC_DRAFT_N_SHORT_KEY        = "spec_draft_n_short";
inline constexpr const char * SPEC_DRAFT_N_SHORT_KEY_DASHED = "spec-draft-n-short";
inline constexpr const char * SPEC_DRAFT_LONG_COST_KEY        = "spec_draft_long_cost";
inline constexpr const char * SPEC_DRAFT_LONG_COST_KEY_DASHED = "spec-draft-long-cost";
inline constexpr const char * SPEC_DRAFT_MODEL_KEY        = "spec_draft_model";
inline constexpr const char * SPEC_DRAFT_MODEL_KEY_DASHED = "spec-draft-model";

/// Upper bound for `spec-draft-n-max`. A verification step decodes the
/// sampled token plus the whole draft, so the draft has to fit one ubatch
/// with room to spare; llama-server does not bound it, but no MTP head or
/// DFlash block produces useful drafts this long.
inline constexpr unsigned MAX_SPEC_DRAFT_N_MAX = 64;

/// Speculative-decoding options from the load config. Absent keys keep
/// llama.cpp's `common_params_speculative` defaults.
struct SpeculativeConfig {
    /// `COMMON_SPECULATIVE_TYPE_NONE` when `spec-type` is absent, "none" or
    /// "auto" (until `applySpeculativeConfig` detects it).
    common_speculative_type type       = COMMON_SPECULATIVE_TYPE_NONE;
    /// `spec-type: "auto"`: the type is read from the draft model's header, as
    /// llama-server does for `-md` without `--spec-type`.
    bool                    autoDetect = false;
    std::optional<int32_t>  draftNMax;
    std::optional<int32_t>  draftNMin;
    std::optional<float>    draftPMin;
    /// Lattice drafters (DFlash2, DSpine, LiliCorr) only: keep `draftNShort`
    /// drafts unless the full draft's expected accepted tokens pay for
    /// `draftLongCost` (`--spec-draft-n-short`, `--spec-draft-long-cost`).
    std::optional<int32_t>  draftNShort;
    std::optional<float>    draftLongCost;
    /// The draft model file (`spec-draft-model`, llama-server's `-md`): the
    /// DFlash or DSpark model, or an external MTP head for `draft-mtp`.
    std::string             draftModelPath;

    /// True for a resolved type and for an unresolved `auto`.
    [[nodiscard]] bool enabled() const { return autoDetect || type != COMMON_SPECULATIVE_TYPE_NONE; }
};

/// Consumes the speculative keys from the load config. `spec-type` accepts
/// `none`, `draft-mtp`, which drafts with the target model's own
/// next-token heads or with the external MTP head given as
/// `spec-draft-model`, `draft-dflash`, which drafts with the DFlash model
/// given as `spec-draft-model`, `draft-dspark`, which drafts with the DSpark
/// model given as `spec-draft-model`, and `auto`, which reads the type from
/// the `spec-draft-model` header (see `detectSpeculativeType`). Throws
/// std::invalid_argument for an unknown type, a malformed or out-of-range
/// value, both spellings of one key, draft options without a type,
/// `draft-dflash`, `draft-dspark` or `auto` without `spec-draft-model`, a
/// `spec-draft-model` that is not an absolute local path, or one without a
/// type.
SpeculativeConfig parseSpeculativeConfig(std::unordered_map<std::string, std::string> & config);

/// Throws std::invalid_argument when `spec-draft-model` is set and is not a
/// regular file. Separate from parsing, which only checks the path's form.
void requireDraftModelFile(const SpeculativeConfig & config);

/// The speculative type of the draft model at `path`, read by fabric's
/// `common_speculative_types_from_gguf` as llama-server does for `-md`
/// without `--spec-type`: `draft-dspark` for a `dflash` model with a Markov
/// head, `draft-dflash` for one without, `draft-mtp` for a model whose last
/// block has an MTP projection. Throws std::invalid_argument when it detects
/// none, as for an unreadable file or a Gemma 4 assistant.
common_speculative_type detectSpeculativeType(const std::string & path);

/// Resolves `spec-type: "auto"` with `detectSpeculativeType`, then copies
/// `config` into `params.speculative` and sizes the target context's
/// output buffers for a verification batch, exactly as llama-server does
/// before it creates the target context (`server_output_limits`). Without
/// `spec-draft-n-max`, `n_max` takes fabric's default for the resolved type
/// (`common_speculative_set_default_n_max`: 5 for `draft-dflash`, 3
/// otherwise); throws `std::invalid_argument` when `spec-draft-n-min`
/// exceeds it. A draft
/// model (DFlash or an external MTP head) is placed like the target model
/// (its GPU layers and devices), since the addon has no separate options for
/// it. `n_max` is
/// lowered to fit one ubatch and the batch's per-sequence share; throws
/// `std::invalid_argument` when not even one draft token fits. Must run
/// before `common_init_from_params`: `load_mtp` and `n_rs_seq` are derived
/// from `params.speculative` when the model and context are created.
void applySpeculativeConfig(const SpeculativeConfig & config, common_params & params);

}  // namespace qvac_service_compat::speculative
