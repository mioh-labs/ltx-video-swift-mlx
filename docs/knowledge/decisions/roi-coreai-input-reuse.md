---
okf_version: "0.1"
---

# Reuse Core AI inputs across guidance passes

Status: experiment rejected for deployment on 2026-10-29. Runtime source was
restored after benchmarking. The candidate patch is retained in the parent
mioh repository at `scripts/apple/experiments/roi-coreai-input-reuse.patch`.

The ROI denoiser previously read the projected hidden state and row-selection
map from MLX into Swift arrays, constructed new MLX arrays for each guidance
call, and read those arrays back again to construct Core AI NDArrays. CFG
repeated the transfer for the negative pass. Modulation tensors were also
converted on every window and step despite being fixed by the constants file.

Prepare the hidden state NDArray once per step and share it across conditional,
negative and perturbed passes. Prepare the row-selection NDArray once per
window. Cache modulation and prompt modulation by constants path and exported
schedule row, so different schedules and canvas constants cannot collide.

This does not change precision, sampling, STG blocks, ROI geometry or window
overlap. Core AI inputs are treated as immutable, as already required by the
existing common-prefix STG path. The final hidden state still crosses back to
MLX for the output head and Euler update.

Validation uses the same synthetic RGB ramps and mask, seed, 512 canvas,
33 frames, 4 steps, CFG 1, STG 1 and rescale 0.7 for both binaries. Keep server
startup and the first request separate from warm timings. See the parent mioh
repository's `scripts/apple/benchmark_roi_refine_input_reuse.py` for the harness.
This is a transfer/allocation optimization; do not infer a throughput gain
without measuring the complete scene.

## Measurements

All five paired outputs (including warm-ups) were byte-identical as float16.
First order: original warm 27.64 s, candidate warm 31.10 s.
Reverse order, two warm requests per binary: candidate 29.5 / 29.7 s,
original 28.7 / 29.2 s. This provides no evidence of improved throughput;
the candidate was approximately 2% slower in the reverse-order comparison.
Original warm DiT accounted for about 22 of 29 seconds. Do not ship the
candidate as a speed improvement. Next work should profile or optimize the
DiT execution itself while preserving the existing numerical reference.
