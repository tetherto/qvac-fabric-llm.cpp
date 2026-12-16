#ifndef __SD_MODEL_INTEGRATIONS_FLUX_HPP__
#define __SD_MODEL_INTEGRATIONS_FLUX_HPP__
#include "model.h"
const char* flux_coreml_model_path(const char* path);
bool flux2_coreml_load_on_demand(const sd_ctx_params_t& params);
float flux_guidance_flow_shift(const String2TensorStorage& weights);
#endif
