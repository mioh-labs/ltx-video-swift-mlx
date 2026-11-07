---
okf_version: "0.1"
---

# Pruna GPU packing: byte-identical synthetic output, ~7% further pipeline gain

M5 Pro 48 GB, macOS 27.2. Pure synthetic121 input, internal512 ROI.
No source media viewed; model weights and app pack selection unchanged.

Generalized ROIEncoderGPUProbe to ROIPackedVAEConvolution. Encoder and
Pruna each own their cache and TaskLocal scope. Noncausal Pruna padding
replicates first/last once; causal encoder padding replicates the first
twice. Pack input BTHWC once and reuse contiguous weights across calls.
The three conv2d operations, accumulation order, BF16, norms, SiLU and
upsampling remain the existing ones. Unsupported cases use the reference.

Opt-in: LTX_PRUNA_PACKED_GPU=1. Disabled by default and bypassed when the
previous aligned-Pruna or TensorOps experiment is selected. This differs
from the previously rejected aligned-im2col/FP16 Pruna trials: no new
matrix arithmetic is used by this packed path.

Full pipeline with encoder packing enabled in both cases:

| Path | Post-warmup seconds | Median | fps |
| --- | --- | ---: | ---: |
| Encoder only | 9.263, 9.285, 9.433 | 9.285 | 13.03 |
| Encoder + Pruna | 8.617, 8.598, 8.621 | 8.617 | 14.04 |

Additional time reduction ~7.2%. Rounded decoder phase drops ~3.2–3.3 s
to ~2.4–2.5 s. The earlier unpacked reference was ~11.22 s; comparing that
previous measurement to 8.62 s gives ~23% less time, not a new three-way
same-session benchmark.

Final outputs are finite and byte-identical (190,316,544 bytes), including
the earlier unoptimized baseline, SHA-256:
11f5cd2e8dd1d03da74e96e186081e28cfcb0338f134b7b7dfe72da683a29bdc.
These synthetic samples do not constitute a proof for all inputs or a
visual quality assessment.

One targeted test covers eight causal/noncausal, 1/9-frame, changed-input
cases with weight-cache reuse. All agree exactly with the old convolution;
TaskLocal restores after each scope. swift test -c release --filter
ROIPackedVAEConvolutionTests passed after placing the matching default
metallib alongside the test bundle executable as mlx.metallib.

New optional pack:
/path/to/storage/mioh-models/mioh-dedicated-dit-v8-pruna-gpu.
Both encoder and Pruna packing are enabled by its wrapper. Model/constants
are relative symlinks to the original sibling v8-Pruna pack; retain it.
The installed pack completed synthetic121 in 8.778 s and matched the hash;
this first-request smoke timing is not included in the benchmark median.
LTX_PRUNA_PACKED_GPU=0 and LTX_ENCODER_PACKED_GPU=0 disable individually.

Additional Pruna weight cache: 689,375,232 bytes (~657 MiB); encoder+Pruna
combined: 1,327,214,592 bytes (~1.24 GiB). These are weight totals, not
measured whole-process peak memory.

Source/runtime PC backups, tests/logs, assembly and installed-pack verification:
mioh/tmp/pruna-packed-gpu/.
Detailed report: worktree docs/ane/2026-11-05-pruna-packed-gpu-results-ja.md.
Runtime backups exclude the shared model weights. Detector, guide creation,
1080p composition and video IO are excluded. No 1080p30 claim.
