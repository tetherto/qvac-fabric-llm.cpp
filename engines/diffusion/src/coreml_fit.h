#ifndef __SD_COREML_FIT_H__
#define __SD_COREML_FIT_H__

#include "core/fit_params.h"
#include "model.h"

#include <map>

namespace sd::fit_params {
    struct CoreMLMemory {
        size_t denoiser = 0;
        size_t encoder  = 0;
        size_t decoder  = 0;
        bool on_demand  = false;
        bool cpu_vae    = false;

        bool read(sd_ctx_params_t params);
        bool read_flux_override(const sd_ctx_params_t& params);
        bool active() const;
        bool apply(SDVersion version, bool tiny_vae, std::map<SDBackendModule, ModuleMemory>& modules) const;
    };
}

#endif  // __SD_COREML_FIT_H__
