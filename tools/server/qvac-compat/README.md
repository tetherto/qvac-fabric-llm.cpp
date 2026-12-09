# QVAC compatibility policy

These Apache-2.0 sources are adapted from `@qvac/llm-llamacpp` in
`tetherto/qvac` at `0f04f3f1ff048f37bb40808b12f31e96ae177d73`.
Copyright 2026 Tether Data, S.A. de C.V.; see [LICENSE](LICENSE).

The load/backend policy and LoRA training helpers move into Fabric so the JS
addon can retain its API without owning inference implementation. They have no
JS, Bare or inference-addon-cpp dependency. Errors and logging use native Fabric
facilities; training reaches model ownership through `qvac_training_host`.
The service uses the server argument table so chat options remain available.

This directory contains no copied inference scheduler, sampler or decode loop.
`server-context` remains the implementation of inference. The legacy addon path
remains in QVAC during the opt-in migration; policy changes need reconciliation
until that path is retired.
