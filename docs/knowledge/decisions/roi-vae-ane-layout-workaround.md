---
okf_version: "0.1"
---

# VAE decoder ANE layout workaround (experimental)

On 2026-10-29, localized the severe Core ML ANE decoder discrepancy with
synthetic inputs and progressively longer decoder prefixes. The first
convolution agreed with GPU (relative L2 ~0.000744). Adding the first
residual stack gave ~7.85 relative L2 disagreement.

## Layout rewrites

1. PixelNorm: reshape NCTHW into NC(TH)W, calculate channel RMS normalization
   on a rank-4 tensor, then restore NCTHW. PyTorch full-decoder output remains
   exactly identical. The first residual-stack disagreement falls to ~0.0653.
   Preserving normalization in float32 did not improve that remaining error.
2. Depth-to-space: replace the rank-5 transpose sequence with rank-4
   `pixel_shuffle` for spatial expansion and rank-4 transposes for temporal
   expansion. Preserve the existing temporal first-frame trim and final
   unpatchify channel ordering. Coordinate-coded unit tests cover strides
   (2,2,2), (1,2,2), (2,1,1), (1,4,4), including temporal trimming.

The first upsample previously amplified cross-device relative L2 disagreement
to 1.4085; the new layout gives 0.02637. Through the second upsample the
disagreement is 0.01826. These experiments identify graph-layout workarounds;
they do not establish the exact Apple compiler/runtime defect. Standalone
prefix graphs also change compiler fusion, so individual differences must
not be interpreted as an additive error budget.

## Complete decoder check

Fixed 33 output frames at 512px; deterministic normalized random latent,
seed 0. Rank-4 normalization alone did not fix final output (correlation
about -0.0198). Both rewrites together yield correlation 0.999725 against
the original float32 ltx-core output in the exporter's ALL test. GPU
conversion still agrees with ltx-core (correlation 0.99999956).

Repeated direct device-policy comparisons for the corrected fp16 decoder:

| Policy | Calls in seconds | Relative L2 vs GPU | Mean abs | Correlation |
| --- | --- | ---: | ---: | ---: |
| CPU_AND_GPU | 8.805, 8.723, 8.719 | 0 | 0 | 1 |
| CPU_AND_NE | 7.005, 6.963, 6.959 | 0.018262 | 0.006985 | 0.9997245 |
| ALL | 7.002, 6.985, 6.968 | 0.018262 | 0.006985 | 0.9997245 |

CPU_AND_NE excludes GPU. Its compute plan reports 519 ANE operations,
876 unknown operations, and ANE estimated cost weight ~1. GPU device
utilization was 0% in samples during the GPU-excluded check. This supports
using the decoder as an experimental ANE offload candidate, not a claim
that every operation runs on ANE. This Core ML GPU comparison is not the
production MLX decoder baseline.

## Limits and next checks

This is an experimental fp16 Core ML decoder, not the production bf16 MLX
path. Errors are nonzero. Clean video quality, temporal stability, encoder
behavior and concurrent DiT-GPU/VAE-ANE throughput have not been verified.
No application or production pack was changed. Do not promise an overall
fps increase from these isolated decoder timings.

The parent mioh exporter adds opt-in `--rank4-pixelnorm` and
`--ane-depth-to-space`. `--no-trace-check` skips repeated CPU tracing only;
the explicit original/rewrite reference check still runs. Reproduce with
`scripts/apple/export_ltx23_vae_coreml.py --part decoder --precision float16`
and both layout flags. The diagnostic harness is
`scripts/apple/diagnose_roi_vae_ane_prefixes.py`.

Artifacts live at Project_HD's `mioh-roi-refine-vae-ane-trial/`:
`decoder-ane-layout-f33-512.mlpackage`, `decoder-ane-layout-plan.json`, and
`ane-layout-device-policy-report.json`.
