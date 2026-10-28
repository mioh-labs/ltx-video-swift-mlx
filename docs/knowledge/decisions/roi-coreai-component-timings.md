---
okf_version: "0.1"
---

# ROI DiT component timing experiment

Measured 2026-10-29 on the same host as the ROI group experiments, using OS
Core AI with GPU preferred, layer 0 of Sulphur distil and the v6 step-3000
separate bf16 LoRA. Inputs are seeded synthetic tensors, 2560 tokens,
1024 context tokens, two warm-ups followed by ten timed calls. Timings include
Python output materialization. These are isolated exported graphs, not an
additive breakdown of the complete group: compiler fusion, input distributions,
memory residency and call overhead differ.

| Component | Median ms |
| --- | ---: |
| Complete layer | 59.23 |
| Self attention | 22.28 |
| Cross attention | 15.52 |
| Cross attention, fixed cached key/value | 12.97 |
| FFN with LoRA | 29.30 |
| FFN without LoRA | 28.62 |
| Isolated FFN low-rank branches | 6.26 |

The FFN with/without-LoRA difference is approximately 0.68 ms in this trial.
The isolated low-rank branch result must not be substituted for that delta:
independent graph overhead and fusion change the cost. This suggests FFN
matrix operations and attention deserve investigation before removing or
reducing LoRA, which would change model behavior.

## Follow-up parity checks

Same-run cross attention: 16.26 ms; fixed key/value: 12.90 ms.
Precomputation used PyTorch bf16 projections and RMS normalization with the
same weights. Relative L2 error versus Core AI on-the-fly projections was
0.0015523, mean absolute error 0.00018215, max 0.02618. This is not an
equivalent-output optimization. In addition, a production cache must handle
every schedule and negative context and include memory costs.

Same-run FFN: 29.33 ms. Chunks of 512: 28.20 ms; chunks of 1280: 27.81 ms.
Both chunk sizes had relative L2 error 0.00165845 against the unsplit graph,
mean absolute error 0.0164099, max 7.3640 in hidden-state units. These are
not RGB pixel errors. Same arithmetic and dtype do not guarantee identical
Core AI results when matrix shapes change. No candidate was installed into
the production pack.

Reproduce with the parent mioh repository's
`scripts/apple/benchmark_roi_refine_components.py`, using `USE_OS_COREAI=1`.
The `--modes` option selects candidates. The script writes experimental assets
and a JSON report to a new directory and never edits the production pack.
