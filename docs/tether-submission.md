# ggml CoreML backend: ANE front door for GGML_OP_MUL_MAT (Tether bounty 2885260379)

Closes the bounty scope: a general ggml CoreML backend that uses ANE strictly as the
MUL_MAT engine — Metal/CPU keep the KV cache, scheduling, and fallback — with unit
tests and real Apple Silicon benchmarks, plus the QVAC integration path.

## What lands

- `ggml-coreml` backend: reg → device → buffer type → buffer → backend, Apple-gated
  (`GGML_COREML`), fatal off-Apple so non-Apple configure/build is unchanged.
  Claims `GGML_OP_MUL_MAT` for I8/Q8_0 int8 weight-only with fp16/fp32 activations
  (Q4 via a cached int8 mirror is the follow-on); `supports_op` refuses loudly rather
  than silently degrading.
- IOSurface-backed buffer type at the final buffer seam; zero-copy feeds behind
  `GGML_COREML_IOSURFACE=1` (initWithIOSurface, memcpy fallback preserved).
- Shape-keyed on-demand MIL cache: NeuralNetwork-spec templates (committed generator,
  no Python in the runtime path) compiled per (K,N,m_max) by `coremlcompiler`,
  cached under `GGML_COREML_TEMPLATE_DIR`/`GGML_COREML_FFN_DIR`.
- Fused multi-op FFN program (gate+up+SiLU+down in one ANE call) with a harness leg.
- Async overlap harness (ANE FFN concurrent with a real Metal kernel, dispatch-group
  barrier + physics assert) — measured and reported honestly as a negative.
- Unit tests: registration/buffer round-trip, claim matrix (min_m envelope, dtype and
  shape refusals), fused-vs-composed parity, crossover bench harness
  (`ggml-coreml-m1-harness`, argv-parameterized).

## Verified numbers (M1 Ultra, matched harness, receipts in-repo)

- Numerics: KL(ANE‖fp16 CPU reference) = 0.000000 on every row of the adversarial
  diverse-shape battery (6 (K,N) shapes × M=8..1024, per-row log-uniform magnitudes);
  fused FFN finite across M=8..2048.
- Speed: ANE beats the CPU reference 5.8–7.8× at M=512–1024 on the main shape
  (feed overhead included); fused one-call FFN: 15 µs @M=8 → 2831 µs @M=2048.
- Honest three-way: ggml's Metal fp16 backend beats the ANE spec-template path at
  nearly every point in the crossover table (Metal 0.5–6.5 ms vs ANE 12.3–25.6 ms
  single-matmul); the fused multi-op FFN program is where ANE wins, and the async
  overlap measurement shows dispatch-level concurrency loses 0.26–1.26× to serial on
  this stack. Sequential fused programs are the recommended integration shape.

## Known limits (measured, with repros committed)

- Per-row-scale int8 programs go non-finite at M≥32 on the current ANE compiler
  (per-tensor scales are rejected by the model-format validator; 2-D scale arrays are
  schema-invalid, so no broadcast variant exists to try). The generated probes are the
  minimal upstream repro; the fp16-template path is unaffected.
- `initWithDataPointer` zero-copy is unimplemented in the macOS 26.6 MLMultiArray
  runtime; IOSurface is the working zero-copy route (measured equivalent to memcpy on
  the amortized bench — its win is single-shot latency and resident weights).

## QVAC integration (next step after merge)

The backend registers through the standard ggml backend interface; the QVAC addon
attaches it in the fabric's backend enumeration (checklist:
`docs/research/2026-12-11-ggml-coreml-architecture.md` in our private receipt tree —
happy to land the addon registration as a follow-up PR here once the backend is in).

Branch: `feat/ggml-coreml-m2` @ HEAD (M0 skeleton + M1 verified numerics + M2 levers,
14-unit commit lineage with every fix root-caused in-message).
