#include "model_definition.h"

const std::vector<ModelDefinition>& dflow_definitions() {
    static const std::vector<ModelDefinition> definitions = [] {
        ModelDefinition definition;
        definition.version                     = VERSION_DFLOW;
        definition.name                        = "DFlow-2B-v0.7";
        definition.traits.is_dit               = true;
        definition.geometry                    = {16, 96, 3};
        definition.sampling.default_prediction = FLOW_PRED;
        return std::vector<ModelDefinition>{definition};
    }();
    return definitions;
}
