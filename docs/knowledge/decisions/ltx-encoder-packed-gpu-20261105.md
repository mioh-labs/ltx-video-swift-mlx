---
okf_version: "0.1"
---

# LTX encoder GPU packing: exact synthetic outputs and ~17% pipeline time reduction

M5 Pro 48 GB, macOS 27.2. No source media viewed; synthetic inputs only.
121-frame internal512 ROI, not full-frame1080p. No model/training changes.

Pack BCTHW input to BTHWC once per convolution, rather than once for each
of three temporal taps. Cache contiguous 2D weight taps per encoder instance.
Keep BF16 and the existing three conv2d calls and addition order. Scope only
the encoder graph with TaskLocal; unsupported shapes/padding/dtypes fall
back. LTX_ENCODER_PACKED_GPU=1 opts in; default remains off. Weight cache
adds 637,839,360 bytes (~608 MiB); this is not total process peak memory.

Encoder-only resident medians: 4.562 -> 3.600 seconds (~21% less time).
Full v8+Pruna medians, three post-warmup requests: 11.221 -> 9.353 seconds
(~16.7% less time, ~20% throughput increase, 10.78 -> 12.94 fps).
Encoder phase inside the full pipeline is ~6.3 -> 4.4 seconds; do not
conflate its cache/lifetime conditions with the resident-only benchmark.
Per-convolution synchronized profiling is slower and not a normal baseline.

Random synthetic encoder latent is exactly equal. Gradient/mask synthetic
full-pipeline output is byte-identical (190,316,544 bytes), SHA-256:
11f5cd2e8dd1d03da74e96e186081e28cfcb0338f134b7b7dfe72da683a29bdc.
This also matches the saved previous baseline. These samples are numerical
checks, not visual assessment or proof for every possible input.

Rejected alternative: native 3D convolution with bounded temporal chunks,
11.222 seconds and ~4.70% latent relative L2 drift. Not used in the pack.

Optional pack installed, app selection unchanged:
/path/to/storage/mioh-models/mioh-dedicated-dit-v8-pruna-encoder-gpu.
Weights/constants are relative links to the original sibling v8-Pruna pack;
keep both directories. Installed wrapper + binary completed a synthetic121
request in 9.484 seconds and matched the baseline output hash. To disable,
select the original pack or set LTX_ENCODER_PACKED_GPU=0.

Artifacts, source/runtime PC backups and assembly/verification scripts:
mioh/tmp/ltx-encoder-gpu/.
Detailed Japanese report: that worktree's
docs/ane/2026-11-05-ltx-encoder-gpu-results-ja.md.

Detector, restoration guide creation, 1080p composition and video IO are
excluded. No 1080p30 result was established.
