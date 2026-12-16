#ifndef __SD_COREML_FIT_H__
#define __SD_COREML_FIT_H__

#include "core/fit_params.h"
#include "model.h"

#include <map>
#include <string>
#include <vector>

namespace sd::fit_params {
    struct CoreMLMemory {
        size_t denoiser = 0;
        size_t encoder  = 0;
        size_t decoder  = 0;
        bool on_demand  = false;
        bool cpu_vae    = false;
        bool cpu_only   = false;

        bool read(sd_ctx_params_t params);
        bool resolve_flux(const sd_ctx_params_t& params);
        bool active() const;
        bool apply(SDVersion version, bool tiny_vae, std::map<SDBackendModule, ModuleMemory>& modules) const;

    private:
        std::vector<std::string> denoiser_chunks;
    };
}

#endif  // __SD_COREML_FIT_H__
