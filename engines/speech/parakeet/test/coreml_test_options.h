#pragma once

// Device tests that compare a Core ML sidecar against ggml wait for every
// sidecar at construction. Sidecars load in the background, so
// without this the first calls would run on ggml while the load is in flight.

#include "parakeet/coreml_options.h"

#include <string>

inline parakeet::CoremlOptions coreml_ready_options() {
    parakeet::CoremlOptions options;
    options.wait = parakeet::CoremlOptions::Wait::construct;
    options.prewarm = parakeet::CoremlOptions::Prewarm::all;
    return options;
}

// True when the engine planned a Core ML sidecar (an adjacent prebuilt
// `.mlmodelc`, or a generated one), from Engine::coreml_status_json(): a
// stage's route reads `prebuilt`, or `generated` or `cached` once its
// generated artifact exists (the gates wait at construction). A gate that finds Core ML
// inactive while a sidecar is planned must fail, not skip: a skip there would
// let the lane go green without exercising Core ML.
inline bool coreml_sidecar_planned(const std::string & status_json) {
    for (const char * route : {"prebuilt", "generated", "cached"}) {
        if (status_json.find(std::string("\"route\":\"") + route + "\"") != std::string::npos) return true;
    }
    return false;
}
