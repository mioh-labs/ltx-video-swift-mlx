---
okf_version: "0.1"
---

# 1750 INT8: Core AI, MLX and Core ML four-layer pilot

2026-10-29: user clarified that the older 1750 pack already uses INT8 and
requested comparing that path with MLX, then adding Core ML. The earlier
v6 bf16-versus-MLX-Q8 weight savings do not answer this different question.
Export remained stopped throughout; no production model/runtime changed.

## Matching inputs and model construction

Core AI runs the actual pack-sulphur-iclora1750-v5/blocks/group00.aimodel
(layers 0...3), preferred GPU, one resident function, twelve calls.
Metadata: int8Group 64, asset size 1,110,505,113 bytes. Native Swift lifetime
probe uses public Core AI and proc_pid_rusage v4.

For MLX, reconstruct those four layers from the local Sulphur Distill bf16
checkpoint plus build/ltx2-mac/lora/lora_weights_step_01750.safetensors,
merged as the older pack. Reproduce the exporter's signed symmetric Q8,
group 64, bf16-rounded scale, only matrices with >=64 output rows. Transcode
signed integers to MLX unsigned packed Q8 with q_unsigned=q_signed+128 and
affine bias=-128*scale; do not apply another affine quantization pass.
Prepare/save in a separate process; replay loads only prequantized tensors.
Gates and tables stay unquantized. Saved layer weights total 1.065 GiB.

Verified all seven raw Core AI inputs equal the MLX safetensors inputs
elementwise. Both paths round activations to bf16. Core AI outputs and MLX
outputs are individually repeatable, but differ between engines. The old
pack does not expose a source-checkpoint hash in metadata, so reconstruction
from its documented source/LoRA is not an independent byte-level audit of
every original asset constant.

Core ML rebuilds the same four-layer graph from reconstructed dequantized
weights and compresses main matrices to symmetric INT8, block 64; gates and
tables are excluded. coremltools 9 computes internally in fp16 rather than
bf16 and re-encodes quantization scales, so this is not identical arithmetic
or a bit-for-bit compression transcode. Model contains 40 blockwise
decompression ops and 48 linear ops. Conversion and replay use separate
processes, so conversion peaks are not reported as inference memory.

## Results

2560 target/reference tokens total, 1024 context tokens, two warm-ups and
ten measured calls, including output materialization. Sequential process
order Core AI, MLX, MLX, Core AI; repeated MLX after bounding idle cache to
256 MiB, then Core ML CPU_AND_GPU and ALL. Python MLX 0.31.0 and Python
Core ML are not the Swift application's full server implementation.

| Path | Warm median ms | Peak process footprint GiB | Final footprint GiB | Relative L2 vs Core AI |
| --- | ---: | ---: | ---: | ---: |
| Native Core AI INT8, run A | 237.79 | 2.54 | 2.29 | 0 |
| Native Core AI INT8, run B | 237.92 | 1.49 | 1.25 | 0 |
| MLX Q8, 256 MiB cache, A | 276.25 | 2.70 | 1.69 | 0.007419 |
| MLX Q8, 256 MiB cache, B | 277.35 | 2.70 | 1.88 | 0.007419 |
| Core ML Q8/fp16, CPU_AND_GPU | 230.42 | 1.79 | 1.65 | 0.005273 |
| Core ML Q8/fp16, ALL | 230.74 | 1.79 | 1.53 | 0.005273 |

Core ML outputs are finite and equal across its two compute-unit settings.
Both compute plans prefer GPU for 561 nonconstant operations, with 40
unknown entries and no identified Neural Engine assignment. ALL is not
evidence of ANE execution.

Core AI cold/warm cache state materially changes footprint accounting, as
in prior probes. Process physical footprint excludes some shared/file-backed
and helper/driver allocations; Python versus native runtime overhead also
differs. Do not conclude a complete-app RAM ratio from this table. Internal
relative L2 is not a percentage of visual quality loss. No full 48-layer,
VAE, temporal scene or real-video fidelity comparison was made.

## Decision

No demonstrated large memory advantage justifies switching the existing
INT8 pack to MLX Q8. MLX is about 16% slower in this isolated warmed trial.
Core ML is about 3% faster, not an established export acceleration or ANE
offload, and has no clear footprint advantage over warmed Core AI. Retain
the current production engine. A future whole-DiT residency experiment may
investigate reload avoidance, but cannot claim additional bit-width savings
when comparing Q8 with Q8.

Parent tools: scripts/apple/benchmark_roi_1750_mlx_int8.py,
scripts/apple/benchmark_roi_1750_coreml_int8.py,
scripts/apple/probe_roi_coreai_release.swift .
Reports, raw outputs, quantized weights and Core ML pilot:
/path/to/storage/mioh-ane-pipeline-validation/1750-coreai-mlx-int8-20261029/summary.json .
