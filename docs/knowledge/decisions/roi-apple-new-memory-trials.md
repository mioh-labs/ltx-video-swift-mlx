---
okf_version: "0.1"
---

# Four public Apple memory optimization trials

2026-10-29, M5 Pro 48 GiB, macOS 27.2 RC, Xcode 27.2 Metal toolchain,
coreai-torch 0.4.2. User prioritizes memory over speed. Four candidates were
implemented and measured; installed app and production pack were not replaced.
Normal video restoration remained stopped; full-server tests use synthetic RGB.

## 1. Preallocated output views and preferred input layout

Public InferenceFunction.MutableViews/outputViews and NDArray(descriptor:)
work. Resolve dynamic output dimensions from the unchanged DiT hidden shape
before allocating; allocating an unresolved descriptor traps in NDArray.

Single FFN Q8 Linear M2560,N16384,K4096, eight calls: warm standard process
peak 0.797 GiB, reusable output 0.641 GiB. Float32 output is 160 MiB.
Final SHA256 identical. Preferred input layout did not further lower the peak.

Actual 1750 four-layer group: ordinary 1.5044 / 1.5046 GiB, output reuse
plus preferred input layout 1.4538 / 1.4498 GiB. All final hashes identical,
~225...226 ms either way. Output is 40 MiB and input/output layouts already
have little conversion overhead.

Experimental runtime path LTX_ROI_REUSE_OUTPUTS=1 uses invocation-scoped
ping-pong outputs. Conditional and perturbed branches have separate slots,
descriptor compatibility is checked, NDArray mutable views preserve COW when
the shared prefix or caller retains a result. Slots never outlive the driver
invocation; model loads retain the existing cancellation/prefetch policy.
The experimental option is OFF by default.

Full synthetic ROI server: 512 canvas, 33 frames, three steps, CFG1/STG1,
rescale0.7, same v6 pack and seed, memory-first streaming. Existing installed
runtime f72c8d... versus candidate 7db38b...: output float16 bytes identical,
process peak 4.6211 -> 4.6028 GiB, ~18.75 MiB reduction. 58.0 -> 57.3 s
is a one-request result, not a speed claim. Startup recorded separately.
The end-to-end benefit is much smaller than the component benefit; do not
advertise a 160 MiB whole-server saving or enable globally on this evidence.

## 2. TensorOps streaming FlashAttention

New custom Metal kernel uses QK 16x32 tiles, online max/sum softmax,
bf16 probability tiles in threadgroup memory and fused PV accumulation.
No full SxS attention matrix is written to global memory. Shape H32,S2560,
D128, synthetic bf16 Q/K/V. Core AI's existing SDPA composite is the control.

| Path | Peak GiB, two processes | Invocation+copy ms, two medians |
| --- | --- | --- |
| Core AI SDPA | 0.429 / 0.426 | 16.40 / 16.36 |
| Custom streaming attention | 0.445 / 0.441 | 25.22 / 23.85 |

Finite outputs, relative L2 versus CPU bf16 SDPA 0.002548 for native and
0.001848 for custom; max absolute 0.000977. Output rounding differs.
The current SDPA is passed as a recognized composite, not manually expanded
by the exporter. Measurements do not support replacing it to save memory.
Do not infer an unoptimized full attention matrix from the composite's
generic IR decomposition alone. Retain current attention implementation.

## 3. Native MXFP8 and MXFP4 scale-plane tensors

Metal 4.1 supports tensor_blockwise<tensor_plane_scales,...UE8M0,32,1>.
Current Core AI custom kernel compilation rejects these identifiers because
its effective MSL feature set is older. The public metal4_kernel authoring
op in 0.4.2 exposes source/name/dispatch/shapes but no language-version option.
Do not fake feature macros or silently fall back to whole-matrix expansion.

Standalone public Metal 4.1 path successfully compiles and runs both formats.
MPP supports half activations with these RHS formats, not bf16 in this tested
overload. Convert the saved bf16 values to fp16 and reject overflow. The test
does not quantize activations. Scales are power-of-two UE8M0 and weights use
E4M3 or E2M1; this is a different quantizer from existing symmetric INT8/Q4.

Actual first FFN Linear base weights only, no LoRA: M2560,N16384,K4096.
128 MiB original bf16 weights become 64/32 MiB MXFP8/4 plus 2 MiB scales.
Only 4 KiB packed weight tile plus its scale tile is placed in threadgroup
memory; no global dense floating weight buffer. Tiny smoke cases exactly
match their CPU quantized references.

| Format | Process peak GiB | Metal allocated MiB | Relative L2 vs same-MX CPU | Output relative L2 vs original bf16 |
| --- | --- | --- | --- | --- |
| MXFP8 | 0.311 | 166.47 | 0.0000314 | 0.02659 |
| MXFP4 | 0.248 | 134.47 | 0.0000070 | 0.13548 |

GPU-only median timings ~39.13 / 30.02 ms. These cannot be directly compared
with earlier Core AI invocation+copy/process peaks: the standalone runner
keeps bf16 output and omits Core AI conversion/caching/Swift float copies.
The storage reduction and absence of global expansion are proven, but
whole-DiT peak reduction and video quality remain unmeasured. Relative L2 is
not a percentage of perceived quality loss. MXFP8 merits a separate full-layer
backend trial; MXFP4 has larger numerical changes and needs video evaluation.
Neither format was installed into mioh.

## 4. Ahead-of-time Core AI compilation

Public command: xcrun coreai-build compile SOURCE --platform macOS
--min-deployment-version 27.0 --preferred-compute gpu --architecture h17s
--output NEW_DIRECTORY. Device architecture read from AIModel, not guessed.
The compiled .aimodelc loads through the ordinary Core AI specialization API.
Source metadata/STG settings remain unchanged.

Actual 1750 four-layer group: AOT default peak 1.50444 GiB versus source
1.50440...1.50464. AOT+output reuse 1.45401 GiB. Hashes all identical;
no steady-state memory reduction demonstrated for AOT itself. It moves some
initial compilation work before inference; device/OS specialization remains.
The earlier 4 GiB cold Q8-Linear peak must not be treated as a universal
permanent memory saving from AOT.

Parent script precompile_roi_coreai.py supports one asset or a directory of
group assets, new output only, source SHA256 before/after, architecture-bound
manifest. Tested on the Q8 Linear asset; production group00 also compiled
and executed. Do not substitute an architecture-specific asset across OS or
hardware changes without specialization/validation.

## Reproduction and adoption

Parent lada scripts/apple/: probe_coreai_buffer_reuse.swift,
probe_coreai_flash_attention.py, probe_coreai_mx_metal.py,
probe_mx_metal.swift, precompile_roi_coreai.py,
summarize_coreai_memory_trials.py. benchmark_roi_refine_input_reuse.py now
supports candidate-only --reuse-outputs and --measure-memory.

Artifacts: /path/to/storage/mioh-ane-pipeline-validation/
coreai-new-memory-20261029/summary.json, per-case JSONL, reference/output
arrays, shader sources and .metallib, AOT assets and source-hash manifest.
Candidate runtime builds successfully with xcodebuild. Source option retained
for further memory experiments; installed runtime remains f72c8d... and no
automatic model swap, Git commit, lada_git sync or push was performed.
