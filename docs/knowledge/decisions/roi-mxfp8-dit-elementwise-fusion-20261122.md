---
type: Decision
title: MXFP8 DiT gains 10-13% from compiled elementwise kernels, shared inputs and shared encodes, all bit-identical
timestamp: 2026-11-22T12:00:00+09:00
---

M5 Pro, macOS 27.3, v13 step12000 MXFP8 + Pruna pack, seed 42, 512 px, 121-frame window, CFG 1, reference cache on, one request at a time (no app server running). Every comparison below switches one thing in the same binary or against a binary built from the previous commit; outputs are compared byte for byte.

## What was changed (all in ltx-video-swift-mlx)

1. `roiDenoiseStep` no longer takes `x` and `rowSelect` through `asArray` and `MLXArray(values, shape)` each step when the DiT is the native MXFP8 one (a 128 MiB host round trip per step). MXFP8 only reads its MLX inputs, so they are shared; the Core AI groups keep the copy because they may reuse the buffers.
2. The overlapping-window (`averagedWindows`, hop 88) and latent-chained scene paths encode the scene once when the reference equals the video (mosaic-reference packs, reference 512 px, no downscale). Equality is checked on the frames; `LTX_ROI_SHARE_ENCODE=0` keeps two encodes. 200 frames, 2 windows: encode 12.1 -> 6.5 s.
3. The MXFP8 DiT's elementwise chains run as `MLX.compile` kernels: RMS norm + modulation (3 per block), q/k RMS norm, RoPE, gated residual. RoPE is not `shapeless` (`Split` cannot infer shapes there). `LTX_ROI_FUSE=0` restores the plain ops.

## Results

| Case | before | after |
| --- | ---: | ---: |
| 1 window, 4 steps, STG 0, input reuse | denoise 62.9 s | 59.8 s |
| same, STG 1 | 124.0 s | 119.5 s |
| fusion off -> on, STG 0 | 57.7 / 55.7 s | 51.2 / 50.4 s |
| fusion off -> on, STG 1 | 118.8 s | 103.6 s |
| 200 frames, hop 88, STG 0, fusion off -> on | 174.3 s | 151.7 s |

Output `output.f16` is identical in every pair, and identical to the first binary for STG 0, STG 1 and the two-window run. STG 1 overall: denoise 124.0 -> about 105 s (-15%), request 134.6 -> about 115 s. 8-step times scale with the step count (not measured).

## Where the time goes after fusion (STG 0, 4 steps, `LTX_ROI_MXFP8_PROFILE`)

* MXFP8 TensorOps GPU: 21.5 s. About 528 TFLOP in that time is about 18 TFLOPS, above an estimated 8-9 TFLOPS for ordinary M5 Pro shaders, and a hardware-counter run by another tool saw about 33% Neural Accelerator occupancy.
* MLX evaluation before the linears: 22.6 s, of which SDPA is about 10 s (measured by replacing the attention output with q; about 13 TFLOPS) and the rest about 12 s.
* Commit to GPU start: 5.3 s over 1152 command buffers (4.6 ms each); completion notice 0.13 s.
* The 576 MiB per-token modulation expansion costs about 0.5 s by a bandwidth estimate (not measured), so fusing it is not worth doing.

## Tried and not adopted

* A residency set on the MXFP8 queue holding all packed weights: STG 0 denoise 50.3 -> 48.8 s, STG 1 105.4 -> 106.1 s, output identical. Inconsistent, not adopted.
* Unretained command-buffer references: no change.
* Fusing the bf16 LoRA add with `addMM` would change rounding; not tried.
