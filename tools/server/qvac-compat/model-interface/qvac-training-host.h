// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Tether Data, S.A. de C.V.
#pragma once
#include "LoadFitNormalization.hpp"

class qvac_training_host {
  public:
    virtual ~qvac_training_host()                                                                       = default;
    virtual void                                      prepareTraining()                                 = 0;
    virtual void                                      reload(const FinetuneConfigOverrides & overrides) = 0;
    virtual llama_context *                           getContext()                                      = 0;
    virtual llama_model *                             getModel()                                        = 0;
    virtual void                                      closeFinetuneCancellationWindow()                 = 0;
    virtual const ModelMetaData &                     metadata() const                                  = 0;
    virtual int64_t                                   runtimeBackendDevice() const                      = 0;
    virtual const load_fit_normalization::ConfigMap & config() const                                    = 0;
};
