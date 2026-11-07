---
okf_version: "0.1"
---

# v8 LTX encoder ANE: 121-frame streaming probe, not deployed

M5 Pro 48 GB, macOS 27.2 (26B123), Xcode/SDK 27.2. Synthetic inputs only;
no source media was viewed. Fixed internal 512px ROI, not full-frame 1080p.
The existing v8 + Pruna pack and application selection were preserved.

## Shape and causal correctness

The fixed 33-frame Core ML encoder had 589 nonconstant operations preferred
on ANE. The same 121-frame graph had all 589 nonconstant operations on CPU;
CPU_AND_NE inference crashed inside Espresso CPU Conv3d with SIGBUS.
An exact time-tiled 121-frame graph (FP32 relative L2 1.82e-7) still had all
1973 nonconstant operations on CPU and was gated before inference.

A streaming rewrite carries two previous temporal samples at each causal
convolution, including the correct first-only padding at downsample layers.
Schedule: first 1 frame, then fifteen 8-frame updates. It preserves 42 layer
states totaling 234,881,024 bytes at FP16. PyTorch FP32 full121 vs streaming
relative L2 is 1.55e-6, maximum absolute difference 1.12e-5.

The first1/next8 Core ML models prefer all 627/579 nonconstant operations on
ANE. CPU_AND_NE excludes GPU but includes CPU host packing and state
transfers. A compute plan is not device-duration instrumentation.

## First measured path fails both speed and accuracy

121-frame CPU_AND_NE calls: warmup 9.985 s; timed 9.878 and 9.877 s,
median 9.877 s (12.25 encoder fps). MLX BF16 encoder-only resident timing
was 7.093, 4.589, 4.586 s after initial warmup; median 4.589 s. The earlier
~6.7 s encoder measurement inside the complete v8 + Pruna pipeline has a
different cache/lifetime condition and is not this resident baseline.

Initial Core ML ANE latent relative L2 vs MLX BF16 was 3.781, despite finite
outputs. CPU_AND_GPU produced NaNs. Neither is a usable conversion.

## FP16 range and layout findings

FP32 activation at down_blocks.7 reaches ~205,575 in a synthetic 9-frame
probe, beyond FP16's largest finite value, 65,504. Squared normalization
inputs also exceed FP16 range. A naive FP16 conversion is not safe here.
The FP32 reference itself differs ~5.79% relative L2 from production BF16
on the first two latent slots; distinguish this from conversion error.

Rescale residual streams and absorb the factors into convolution weights,
biases, downsample skips and normalization epsilon. On 9 synthetic frames,
FP32 equivalence is relative L2 2.44e-6. Core ML GPU is now finite and differs
~6.14%/5.15% from production BF16 in the first two slots. ANE still differs
~289%/349%, so range alone does not explain its discrepancy.

Rank-4 pixel_unshuffle and rank-4 temporal permutations for SpaceToDepth,
plus rank-4 skip reduction, are exact on coordinate-coded stride tests
(2,2,2), (1,2,2), (2,1,1), (1,4,4). FP32 full graph parity remains 2.44e-6.
ANE discrepancy falls to ~70.0%/55.3%, still unacceptable. State comparisons
show exact patchify, ~0.8–8.4% early-state errors, ~37.7% after the final
spatial reduction, and ~69.8% at the first latent. These are cumulative
comparisons, not proof that one particular operation is the sole cause.

The dynamic per-position maximum normalization variant has FP32 relative L2
2.97e-6 on the 9-frame probe; its variance floor means arbitrary-input exact
equivalence is not guaranteed. All first1 nonconstant ops (875) prefer ANE;
next8 has 826 ANE ops and one CPU reshape. All 42 convolutions prefer ANE.
121-frame times: 8.542 s warmup, 8.395 and 8.413 s timed;
median 8.404 s (~14.40 encoder fps). Outputs/states are finite,
but latent relative L2 vs MLX BF16 is 0.57634. Reject: slower than the
resident GPU encoder and numerically incompatible. The 121/30 = 4.03 s
window budget cannot be met by simply overlapping this 8.4 s encoder with
GPU work. This is a rejection of tested paths, not proof that all ANE
architectures are incapable of the target.

## Artifacts and limits

Artifacts and scripts:
`mioh/tmp/ltx-encoder-ane/`.
Japanese plan and report are under that worktree's `docs/ane/`.
Swift synthetic reference command: `roi-encoder-benchmark`.

No real-media quality or final v8+Pruna output validation was performed.
The actual Pruna decoder has not been newly benchmarked on ANE. Existing
standard LTX decoder timing must not be presented as a Pruna measurement.
No practical ANE pack was deployed and no 1080p30 result was established.
