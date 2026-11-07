---
okf_version: "0.1"
---

# Production MLX parity, overlap and ANE optimization trials

Measured 2026-10-29. This follows the decoder layout workaround; correctness
of a runnable ANE graph does not establish efficient offload.

## Reference parity and temporal checks

Added an experimental CLI that calls the production `decodeFrames` funnel
with the same light memory policy, temporal tile size 8/overlap 1, bf16 input
and the current pack's VAE weights. Three bf16 latent probes: a repeated static
slot, a one-latent-pixel horizontal shift per slot, and random temporal slots.
Each decodes to 33 x 512 x 512. Both paths use exactly the same bf16-rounded
inputs. Core ML output is normalized and clipped to [0,1] as the MLX path is.

| Case | MLX warm seconds | ANE seconds | MAE | PSNR dB | Fine-energy ratio |
| --- | ---: | ---: | ---: | ---: | ---: |
| pan | 1.409 | ~6.98 | 0.004677 | 44.258 | 0.98865 |
| random | 1.372 | ~6.98 | 0.004610 | 44.373 | 0.98835 |
| static | 1.376 | ~6.98 | 0.004394 | 44.870 | 0.99198 |

Fine energy is grayscale Laplacian RMS, not perceptual detail correctness.
Maximum pixel differences were 0.10083, 0.10017 and 0.06885. These are nonzero
differences; do not claim preserved visual quality from PSNR alone.

Temporal RMS (reference / ANE) was 0.07576 / 0.07504 for pan,
0.08225 / 0.08152 for random and 0.02644 / 0.02584 for static.
RMS of the change in decoder disagreement between adjacent frames was
0.004942, 0.005009 and 0.003534. This is not optical-flow-compensated flicker
measurement or a real-video assessment. No large temporal-energy increase
was seen in these controlled inputs; that does not establish natural-video
temporal quality.

## Isolated overlap experiment

Two resident processes, one repeatedly running the saved Core AI DiT layer
on GPU, one decoding with Core ML CPU_AND_NE. This does not model the full
48-layer memory footprint or actual application frame throughput.

| Work | GPU serial | ANE serial | Concurrent wall | GPU concurrent |
| --- | ---: | ---: | ---: | ---: |
| 200 DiT calls / 2 decodes | 11.006 s | 13.941 s | 14.249 s | 14.245 s |
| 400 DiT calls / 1 decode | 21.982 s | 6.980 s | 25.437 s | 25.420 s |

Second trial's GPU-only repeat after overlap took 23.756 s, indicating
time/order/thermal variation as well as possible shared-resource contention.
Serial/concurrent output hashes matched in that trial. Work overlaps, but GPU
latency increases. The serial sum with an ANE decoder is the wrong production
baseline: the existing MLX decoder takes only ~1.4 s. For example, 200 GPU
calls plus two measured MLX decodes would be roughly 13.8 s, not the 24.95 s
ANE serial sum. This mixed-run estimate is not an end-to-end measurement,
but it shows why overlap alone cannot justify adopting the slower decoder.

## ANE optimization attempts

Core ML estimated-cost rankings put ~65.5% in the top 25 convolutions. These
are placement estimates, not operation hardware timings.

Converted temporal Conv3d into Conv2d with the full original receptive field:

* Fold temporal taps into input channels, preserving weight element order.
* Run separate Conv2d per temporal tap, sum outputs and add bias once.

Padding/receptive-field tests pass against PyTorch for causal/noncausal and
zero/reflect padding. Decoder-prefix CPU_AND_NE warm medians (two warm-ups,
five measurements) were 57.57 ms for the working native Conv3d layout,
296.55 ms for folded channels, and 71.32 ms for separate taps. Folded-channel
output relative L2 disagreement vs native ANE prefix was 0.14138; separate
taps 0.001035. Neither variant is suitable as a speed improvement.

The full decoder's `FastPrediction` + `Infrequent` reshape hints gave
6.9675 s vs default 6.9559 s. Output hashes matched. No useful gain.

Follow-up: batch-one Conv2d with temporal frames stacked vertically and a
separate spatial halo per frame took 83.12 ms vs native 57.46 ms (two warm-ups,
five measurements). Relative L2 vs the native ANE prefix was 0.000996.
PyTorch padding/receptive-field tests pass, including the stacked variant.
This verifies boundary arithmetic, not IOSurface transfers or individual
hardware operation timings; the slowdown's transfer cause is unproven.

Returning the final convolution as 48 x 33 x 128 x 128 packed fp16 values,
then performing the exact 4x spatial unpatchify and float32 conversion on CPU,
took 6.9714 s vs 6.9605 s for the original complete ANE decoder. CPU layout
cost ~13–14 ms; reconstructed output was bit-identical. Thus removing this
tail does not address the observed decoder bottleneck. Report:
`/path/to/storage/mioh-vae-ane-packed-output-trial/report.json`.

## Decision

Keep the existing MLX VAE in production. Keep the opt-in ANE decoder and
benchmark tools for further experiments, without claiming overall fps gains
or completed ANE optimization. Encoder and real-video quality are unverified.
No production pack or application was replaced by these tests.

Reports live in Project_HD's `mioh-vae-ane-production-compare`,
`mioh-dit-gpu-vae-ane-overlap[-g400-a1]`, and `mioh-roi-refine-vae-ane-trial`.
