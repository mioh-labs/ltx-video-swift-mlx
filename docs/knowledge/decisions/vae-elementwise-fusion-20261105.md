---
okf_version: "0.1"
---

# Encoder norm/activation and VAE bias/residual fusion: exact synthetic outputs

M5 Pro 48 GB, macOS 27.2, synthetic121 internal512 ROI. Source media was
not viewed. No trained weight/dtype changes or app pack selection changes.

ROIEncoderNormProbe compiles PixelNorm->SiLU at the existing channel axis1,
epsilon1e-8 and BF16. LTX_ENCODER_NORM_GPU=compiled opts in; default reference.
ROIPackedVAEConvolution can temporarily hold a block residual and compile
(convolution+bias)+residual without changing the order. Encoder and Pruna
ordinary residual blocks opt in with LTX_VAE_RESIDUAL_GPU=1. Default off.
The residual is restored with defer; unsupported convolution falls back to
reference+residual. Pruna narrowing shortcuts and decoder norm/activation
are unchanged. The existing per-instance serialized graph-build scope is
retained; this does not introduce parallel reuse of one mutable model.

Full v8+Pruna with both previous packing optimizations active:

| Variant | Median of 3 timed calls after warmup | fps |
| --- | ---: | ---: |
| packing only | 8.495 s | 14.24 |
| + encoder norm/activation compile | 8.248 s | 14.67 |
| + bias/residual compile | 8.145 s | 14.86 |

~4.1% less total time in this pass. Encoder phase ~4.4 ->4.0 s; DiT~1.5,
Pruna~2.4. Installed-pack reverse-order measurement also improves (see raw
report for exact medians), about6.6% less time; do not merge the two passes
into a spurious precise percentage. The prior unpacked11.22 s figure is a
previous measurement, not a newly repeated three-way baseline.

Noise encoder latent exactly matches. Gradient/mask full-pipeline outputs
are finite and byte-identical, 190,316,544 bytes, matching prior baseline:
11f5cd2e8dd1d03da74e96e186081e28cfcb0338f134b7b7dfe72da683a29bdc.
This is synthetic numerical evidence, not real-media quality assessment or
proof for all possible inputs. Two targeted tests pass: norm+SiLU at zero,
unit and large input scale; convolution temporal boundaries/cache reuse,
bias+residual exactness, and residual scope restoration.

Encoder-only resident medians: reference3.632 s, norm-compiled3.543 s,
combined3.561 s. No separate resident encoder residual-fusion gain was
established; the end-to-end comparison is the adoption evidence.

Rejected channels-last normalization trials: 3.680 s and3.609 s with/without
compile, both latent L2 drift~5.39%. Do not enable these in the trial pack.
Changing mathematically identical reduction layouts is numerically material.

No additional packed weights beyond the existing~1.24 GiB. MLX active
allocation peak in the encoder-only benchmark rises~15.715 ->16.247 GB.
Memory.peakMemory excludes allocator cache; not whole-process physical RAM.

Optional installed pack:
/path/to/storage/mioh-models/mioh-dedicated-dit-v8-pruna-gpu-fused.
Model/constants link to original sibling v8-Pruna directory; retain it.
Wrapper enables both earlier packing flags, encoder norm compiled and VAE
residual fusion. Set LTX_ENCODER_NORM_GPU=reference and
LTX_VAE_RESIDUAL_GPU=0 to disable just the new fusions.
Installed-pack smoke output also matches. App selection unchanged.

Artifacts, forward/reverse reports, installed verification and source/runtime
PC backups: mioh/tmp/encoder-norm-gpu/.
Detailed Japanese report: worktree docs/ane/2026-11-05-vae-fusion-gpu-results-ja.md.
Runtime backups omit shared model weights. Detection, guide creation,
1080p composition and video IO are excluded. No1080p30 claim.
