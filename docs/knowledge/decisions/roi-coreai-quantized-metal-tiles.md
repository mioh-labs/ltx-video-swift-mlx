---
okf_version: "0.1"
---

# Core AI quantized Metal tiles: memory-first single-Linear pilot

2026-10-29, M5 Pro 48 GiB, macOS 27.2 RC, coreai-torch 0.4.2.
The user prioritizes memory over latency. No production pack or application
was changed; restoration remains stopped.

## Mechanism and verified scope

Public Core AI TorchMetalKernel plus Metal Performance Primitives matmul2d.
The GPU reads packed Q4 or signed Q8 constants and scales. Only a 32x64
bf16 tile (4 KiB per threadgroup) is expanded, then consumed by matmul.
There is no full floating-point weight allocation in this custom graph.
This uses the GPU, including its supported TensorOps implementation; it is
not an ANE implementation and does not eliminate activation memory.

The test is the saved v6 layer-0 FFN first Linear, base weights only,
without LoRA: M=2560, N=16384, K=4096. Identical quantization is used within
each bit-depth comparison, symmetric group64 with fp16 scales. Weight-only
storage: dense bf16 128 MiB, Q8 64 MiB, Q4 32 MiB, plus 2 MiB scales.
Input/output buffers, Core AI caches and copies remain in process memory.
Float32 output alone is 160 MiB; process peak is not weight storage size.

IR inspection of Q8 custom asset confirms signed-int8 [16384,4096]
constant, fp16 [16384,64] scales, bf16 bias and custom Metal dispatch;
no dense floating [16384,4096] tensor or graph dequantization op.

## Native process measurements

Separate processes, eager model residency, eight invocations each, two
warmups discarded for latency. Order custom/baseline/dense then reverse.
Physical footprint and lifetime peak use public proc_pid_rusage v4.
The baseline is Core AI WeightDequantizeModule followed by bf16 Linear.
The dense case stores the same quantized values already expanded to bf16.

| Variant | Process peak GiB (two runs) | Median invocation ms (two runs) |
| --- | --- | --- |
| Q4 tile custom | 0.948 / 0.911 | 72.13 / 71.27 |
| Q4 standard dequantization | 1.117 / 1.080 | 25.82 / 27.29 |
| Q4 values stored dense | 0.957 / 0.828 | 24.98 / 25.12 |
| Q8 tile custom | 0.940 / 0.911 | 68.56 / 68.86 |
| Q8 standard dequantization | 4.164 / 0.954 | 25.57 / 26.07 |
| Q8 values stored dense | 0.957 / 0.828 | 25.61 / 26.18 |

Q8 standard first-run peak includes specialization/compiler/cache effects:
its post-load footprint was already 3.636 GiB, versus 0.269 GiB on rerun.
Do not claim this 3+ GiB difference as permanent model-memory savings.
Warm Q8 custom saves about 44 MiB versus standard; Q4 saves about
173 MiB in both orderings. Dense-cache variation also prevents attributing
all process differences to weight tensors. No whole-DiT memory ratio has
been established.

Tile kernel versus standard output relative L2: Q4 0.0016590, Q8
0.0016585. Both outputs finite. The tile kernel closely matches a CPU
bf16 reference (relative L2 0.0000406 / 0.0000477), but the optimized
standard matmul has different rounding/fusion behavior. This is numerical
validation, not video-quality validation or a percentage of lost quality.

## Direct Q4 TensorOps variant

Also tested int4b_format RHS, scaling each K64 partial sum in fp32.
The hardware format requires 128-byte row alignment: pad each 32-byte
packed row to 128 bytes in threadgroup memory, explicit strides {1,256}.
32x32 version ~57 ms; 64x64 ~72 ms, both ~0.94 GiB process peak.
Both output hashes identical. Relative L2 against per-weight-rounded Q4
CPU baseline 0.0023064; scaling order intentionally differs. Larger tiles
did not lower process memory enough to change the decision.

## Decision and next integration boundary

Feasibility demonstrated: packed weights can be consumed without allocating
the complete dense weight matrix using public Apple APIs. The memory-first
direction is valid even though this simple kernel is slower. Do not deploy
from this one-op result: integrate into a separate four-layer experimental
asset including unchanged LoRA, attention and other original operations,
then measure cold/warm peaks plus VAE/STG residency and video parity.
Keep existing application pack unchanged until that result is available.

Scripts in parent lada workspace:
scripts/apple/probe_coreai_q4_metal.py,
scripts/apple/probe_coreai_q8_metal.py,
scripts/apple/probe_roi_coreai_release.swift.
Artifacts: /path/to/storage/mioh-ane-pipeline-validation/
coreai-q4-metal-ffn and coreai-q8-metal-ffn, with summary.json,
reference.npy, native JSONL memory records and final output buffers.
Native Q4 variants in coreai-q4-metal-ffn-native and
coreai-q4-metal-ffn-native64. No private APIs used.
