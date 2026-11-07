---
okf_version: "0.1"
---

# Native MXFP8 DiT layers with separate LoRA

2026-10-29, M5 Pro 48 GiB, macOS 27.2 RC, Metal 4.1, Python MLX 0.31.0.
User requested an MXFP8 trial with memory as the priority. This extends the
single-Linear trial to one real layer, then layers 0...3 of the current v6
Sulphur Distill pack. No media processing, production-pack replacement,
app installation, Git commit, sync or push was performed.

## Representation and execution

Base checkpoint: local sulphur_distil_bf16.safetensors. Adapter: v6 step3000,
SHA256 546fbd6ebb8d6570af89f518b958d099d86493ad42c76b10f41697b3a41b7002.
Keep rank32 LoRA separate in bf16, matching the installed v6 export policy.
Do not merge adapters into quantized base matrices. Layer0 residual weights
(LoRA, gates, norms, modulation) exactly match the earlier saved layer0.

Quantize ten large base Linear matrices per layer to E4M3, power-of-two
UE8M0 scales per K32 block, conservatively choosing ceil(log2(amax/448)).
Small gate projections, norms, modulation tables and all adapters stay bf16.
Every output is rounded to bf16 before the unchanged separate LoRA path.

Native Swift/Metal dylib executes base Linear. MLX executes LoRA, RMSNorm,
split RoPE, SDPA, gates, GELU and residuals. MXFP8 TensorOps does not allocate
a full floating-point base-weight matrix. A threadgroup holds only packed
32x128 weight tiles and their scale plane. FP16 activations are converted
from bf16 values; reject overflow. The dense control uses the same bridge,
FP16 values converted from original bf16 weights, and bf16 outputs.
This control is numerically close to but not identical to Core AI bf16.

This is a validation bridge, not a production backend: each Linear crosses
between MLX and native Metal through CPU-accessible arrays. It does not use
private APIs and does not demonstrate classical ANE placement. No direct
GPU Neural Accelerator occupancy profiling was performed.

## Measured results

Saved neutral component tensors, S2560, H32, D128, context1024, one timestep.
Same adapter, inputs, operations and residual layout in both quantization
controls. One warmup plus three timed calls, forward and reverse process
orders. All outputs finite, repeated outputs deterministic.

### Initial copied-weight bridge

| Scope | Dense peak GiB | MXFP8 peak GiB | Dense median seconds | MXFP8 median seconds |
| --- | --- | --- | --- | --- |
| One layer, first order | 2.3733 | 2.0003 | 0.2582 | 0.3326 |
| One layer, reverse | 2.3727 | 1.9995 | 0.2788 | 0.3408 |
| Four layers, first | 3.9151 | 2.8145 | 1.1554 | 1.3598 |
| Four layers, reverse | 3.9276 | 2.8145 | 1.1462 | 1.4186 |

OS peak is proc_pid_rusage v4 lifetime physical footprint, in GiB.
These results include unnecessary copied weights and float32 interop.

### Improved memory path

Use bf16 bit-pattern input/output arrays instead of expanding the bridge to
float32 arrays. NumPy views share the evaluated MLX input; bf16 output bits
are copied once into MLX, without another float32 intermediate. Cache0
disables optional MLX idle cache. Both changes preserve output bytes.

Load compressed weight/scale/bias files with page-aligned mmap(MAP_PRIVATE)
and public Metal makeBuffer(bytesNoCopy:...). GPU read-only use leaves the
files unchanged; each buffer's deallocator unmaps its mapping. The dense
control gets exactly the same mapped loading treatment. Padding is only
used for buffer/page alignment; kernels respect original tensor extents.
All dense and MXFP8 outputs remain byte-identical to their copied controls.

| Four-layer mapped path, cache0 | Dense | MXFP8 |
| --- | --- | --- |
| Stored base + remaining weights GiB | 2.0278 | 1.0591 |
| Metal allocation after loading GiB | 2.1711 | 1.2024 |
| Metal allocation after invocation GiB | 2.4058 | 1.4370 |
| OS process peak GiB, two runs | 1.2811 / 1.2617 | 1.2811 / 1.2811 |
| Median seconds, two runs | 1.0180 / 1.0248 | 1.2140 / 1.2016 |

Important counter distinction: mapped file-backed weights change OS charging.
The two mapped variants have nearly identical physical-footprint peaks even
though Metal allocation and stored weights differ by 0.96875 GiB. Therefore
do not attribute the entire 3.9 -> 1.28 GiB decrease to MXFP8: mapping and
removing float32 copies improve dense execution as well. Metal allocation
is an allocated-resource measure, not a complete system physical-RAM reading.
Sampled RSS also omits some GPU-faulted mapped-page residency. Whole-system
memory pressure and swap under full-server load are not measured here.

### Actual Core AI group00 control

Same v6 group00, same saved inputs, GPU preference, one resident function,
six calls. Output SHA256 unchanged across probes:
61104c20aabb258da6327afd8c52d5ba0934aae2d905350da367a653271435a1.

Core AI invocation+copy median ~0.229 s, post-invocation Metal allocation
~3.440 GiB. OS peak 3.739 GiB on first executable/cache use, then 1.731 GiB
on rerun; sampled RSS 5.165 -> 3.158 GiB. This repeats the previously
documented specialization/cache sensitivity. Compared with warmed Core AI,
the MX mapped bridge shows 1.437 vs 3.440 GiB Metal allocation and ~1.28
vs1.73 GiB process peak, but different runtime memory/copy behavior applies.
Do not extrapolate to the full model or multiply peak savings by 12.

The experimental bridge is about five times slower than the current Core AI
four-layer call; the dense bridge is already ~four times slower. Thus most
of that gap is bridge/kernel implementation overhead, not the isolated cost
of MXFP8 quantization. User's memory priority does not make this a speed win.

## Numerical differences

MXFP8 vs dense bridge hidden-output relative L2: one layer 0.01052;
four layers 0.01547. Against actual Core AI four-layer bf16 output: dense
bridge 0.008425, MXFP8 0.01435. Do not call these perceived image-quality
loss percentages. Whole 48-layer denoising, multiple timesteps, CFG/STG,
decoded RGB detail, temporal stability and actual video quality are untested.

Decision: the representation and separate-LoRA execution are feasible, and
packed, mapped weights reduce the resource budget. Retain this as an
experimental backend candidate. Do not replace the app from a four-layer
hidden-state comparison. Next integration requires GPU-native MLX/Metal
interop or another way to remove host transfers, then full denoising and
neutral decoded-output validation plus system memory/swap measurements.

## Artifacts and reproduction

### Follow-up: remove intermediate CPU activation transfers

The user requested removing the bridge's CPU tensor transfers. Implemented
`roi_mx_linear_shared` in the Swift dylib and `--shared-buffers` in the replay.
MLX converts bf16 input to fp16 on GPU. Evaluated, contiguous MLX input/output
arrays are exported as NumPy buffer views (not copies), wrapped by public
Metal makeBuffer(bytesNoCopy:...), and kept alive until the Metal command
finishes. The native path never reads or writes tensor values on CPU, and
does not allocate its previous private activation scratch buffers. Native
Metal writes directly to MLX's bf16 output bit-pattern buffer.

Before submitting, MLX evaluation completes; after submitting, Metal command
completion is awaited. These synchronous queue boundaries remain: this is
not a custom asynchronous MLX graph primitive. A small GPU finiteness
reduction returns one CPU scalar; no large intermediate activation array is
transferred. Final benchmark output is still read on CPU for validation.
The original copied path remains available as an explicit control.

Validate positive shapes, K, page-aligned pointers and lengths, contiguous
arrays and writable output. No alignment fallback silently copies data.
Use unique, pre-evaluated MLX output arrays and retain both array/view owners
through completion; do not reuse or mutate another live MLX value.

One-layer smoke output is byte-identical to the original MXFP8 bridge.
Four-layer MXFP8 outputs in two shared runs and the dense shared control
are all byte-identical to their original copied controls. All outputs finite.

| Four layers, mapped weights, cache0 | Copy recheck | Shared buffers, A/B |
| --- | --- | --- |
| Median seconds | 1.1585 | 0.9670 / 0.9877 |
| OS lifetime physical-footprint peak GiB | 1.2519 | 0.9514 / 0.9417 |
| Post-call Metal allocated GiB | 1.4370 | 1.2417 |

This is ~15...17% less wall time and ~24...25% less process peak than the
contemporaneous copied recheck, without changing output. Earlier copied
runs were ~1.20...1.21 s; do not pick only those slower samples. Shared dense
control ~0.7679 s and current Core AI ~0.229 s: intermediate CPU copies
were only part of the gap. The shared MXFP8 candidate is still ~4.2...4.3x
slower than the current Core AI control. It is not installed into mioh.

Shared-library build artifact: build/mioh-memory-first/libroi-mxfp8-shared.dylib.
Logs and arrays named mxfp8-shared-a/b, dense-shared-a and
mxfp8-copy-recheck under the existing four-layer artifact directory.

Parent lada scripts/apple/:
prepare_roi_mxfp8_layer.py (saved layer or checkpoint + separate LoRA),
combine_roi_mxfp8_layers.py (shared native scratch pool),
roi_mxfp8_bridge.swift (public C ABI dylib),
benchmark_roi_mxfp8_layer.py (--bf16-interop --mapped-weights --cache-mib 0),
summarize_roi_mxfp8_trial.py. probe_roi_coreai_release.swift now optionally
records public Metal currentAllocatedSize alongside native process metrics.

Compile Metal source with xcrun metal -std=metal4.1 followed by xcrun metallib;
compile the bridge with swiftc -O -emit-library -framework Metal.
Run prepare and replay in separate processes so CPU quantization buffers do
not inflate inference peaks. Catalogs record checkpoint/layer/adapter hash.
Combined catalogs reference their original payload directories; keep them
together when moving these experiments.

Artifacts under /path/to/storage/mioh-ane-pipeline-validation/:
mxfp8-layer-lora-20261029 and mxfp8-group-lora-20261029/summary.json.
Per-case logs, outputs and packed/dense controls are retained. Installed v6
runtime and all source model files remain unchanged.


## Full 48-layer resident replay (2026-10-29)

Artifact: `/path/to/storage/mioh-ane-pipeline-validation/mxfp8-full-residency-20261029`.
Native Metal 4.1 MX device tensors replace explicit threadgroup weight copies.
The four-layer direct path takes 0.752 s, versus 0.967–0.988 s for the prior
shared-buffer tiled path, with byte-identical output in this case.

All 48 layers (480 base matrices, original separate LoRA) stay mapped at once.
One full 48-layer neutral replay took 44.77 s cold and 9.028 s warm. Warm disk
read delta was 12,288 bytes. System swap-in/out counters did not increase.
Native Metal allocation was 13,850,181,632 bytes (12.899 GiB), with MLX active
552,091,958 bytes and peak 1,491,423,702 bytes. The process's 1.27 GiB footprint
peak excludes substantial mapped GPU weight backing; it is not total RAM.
Full-chain relative L2 versus the original Core AI bf16 output was 0.04307.
This is hidden-state error, not a 4.3% perceptual-quality claim.

The 9.028 s replay is one DiT pass, not complete diffusion sampling, VAE, or
application fps. An opt-in external-worker bridge now allows the unchanged
Swift sampler/VAE/compositor to call the resident candidate for neutral
end-to-end measurement. It is not enabled in the installed app. The bridge
uses float32 safetensor IPC, includes IPC in measured time, and shares the
prefix preceding STG block 28 exactly once, branching the last 20 layers.


## Complete neutral ROI sampler A/B (2026-10-29)

Artifact: `/path/to/storage/mioh-ane-pipeline-validation/mxfp8-full-server-20261029/summary.json`.
Same neutral input, 512px canvas, 33 frames, 3 steps, CFG1/STG1/block28,
rescale0.7, same v6 base/LoRA, VAE and compositor. Original streaming batch2,
no retained groups. MXFP8 candidate only replaces the 48-layer DiT via the
experimental child worker; all weights remain mapped. Input/output IPC is
included in time. Installed app and selected pack remain unchanged.

Warm original 55.9765s (0.5895 fps), candidate 47.4799s (0.6950 fps): 1.179x,
15.18% less wall time. Denoise 48.9→38.7s, encode 4.6→4.8s, decode2.2→2.3s.
Cold requests 56.89→85.05s: candidate initial weight paging is slower and is
inside its first request. One cold and one warm request per variant only.
The worker's three warm step calls read zero additional disk bytes and took
12.856/12.858/12.886s. Native Metal allocation 14,106,558,464 bytes (13.14GiB)
and MLX peak1,642,952,882 bytes (1.53GiB), alongside the parent VAE process.
Across the measurement period, zero swap-outs, 44 swap-in pages (~704KiB) and 7 page-outs were observed.
Mapped GPU weight backing is not fully represented in process footprint.

Both variants repeat byte-identically within their own cold/warm runs.
Candidate versus original RGB mean abs0.02784/max0.23047 (normalized range).
Quantization changes output; numerical finiteness/repeatability does not
establish visual acceptance. This is not source-video/app fps: BasicVSR++,
multiple ROIs, temporal ring duplication, detection and export are excluded.
Do not apply the 0.695fps number directly to the user's ~0.3fps live export.


## Native Swift integration and local deployment (2026-10-29)

`ROIRefineMXFP8.swift` now runs all 48 layers inside the existing server.
Public `MLXArray.asMTLBuffer(noCopy: true)` wraps unique, evaluated MLX
fp16 input and uint16 output arrays. Metal writes bf16 bits into the output;
array/buffer lifetimes extend through command completion. No tensor IPC,
Python worker, extra inference process, or full floating-point base expansion.
Separate LoRA, norms, gates, GELU, attention, modulation and residuals stay in
MLX. STG replaces attended values with V only on selected blocks; common
prefix runs once. Per-projection/layer cancellation checks supplement the
existing parent process-stop mechanism. All mapped resources die with the
same server process. Apple10 GPU and macOS27 required; older devices keep
using their existing Core AI pack.

Portable packs use `ditBackend: mxfp8`, `mxfp8LoraSHA256` and a self-contained
`mxfp8/catalog.json` (format `mioh-mxfp8-e4m3-k32-v1`). Validate catalog layer
coverage, ten matrices per layer, payload byte lengths, relative paths staying
inside the pack, required residual weights and adapter matrix dimensions.
The server rejects catalog/manifest LoRA SHA mismatch. `LTX_ROI_DIT_BACKEND=coreai`
explicitly selects the preserved fallback assets; unknown values fail.
Offline `scripts/apple/assemble_roi_mxfp8_pack.py` checks original LoRA SHA and
all layer provenance, assembles by hardlinks/copies under a staging name, then
renames into place. Originals are never modified via hardlinks. No Python is
used during inference. Three assembly tests cover source preservation,
portable paths, adapter mismatch and truncated payload cleanup.

Native neutral A/B artifact: `mxfp8-native-server-20261029/summary.json` under
`/path/to/storage/mioh-ane-pipeline-validation`. Same 512px/33-frame/3-step,
CFG1/STG1/block28/rescale0.7, VAE and compositor. Warm Core AI56.3676s versus
native MXFP8 45.0153s (0.5854→0.7331fps), 1.252x, 20.14% less time.
Denoise49.3→37.5s. Native cold89.95s includes initial weight paging.
Native RGB is byte-identical to the Python MXFP8 prototype and to its own
warm repeat. It differs from original bf16, as expected; no perceptual
acceptance claimed from a neutral test. Native process peak5.02GiB excludes
some mapped GPU weight charges. Initial Metal allocation, with VAE loaded,
was15,108,620,288 bytes (~14.07GiB); this is not complete system RAM.

Additional final-binary checks: landscape/portrait aspect inputs under CFG3
and STG1 are finite; 384px CFG1/STG1 request completes (29.2s). These aspect
checks use the pack's existing square canvases: this v6 has no rectangle
constants, despite a historical rectangularWindows manifest entry.
No Python child process. SIGTERM during a new request exits in0.181s.
Final checks: `mxfp8-native-server-checks-20261029/report.json`.
Release xcodebuild and native mioh helper compilation pass; six Python tests
(pack assembly + existing memory policy) pass.

Deployed native pack:
`/path/to/storage/mioh-models/mioh-sulphur-v6-step3000-mxfp8`.
The currently selected long v6 pack path is now a relative symlink to it, so
existing settings require no UI changes. The original directory/runtime is
preserved at `/path/to/storage/mioh-models/mioh-sulphur-v6-step3000-coreai`.
The app's native helper logs the actual backend. Its previous binary and
installation hashes live in `mxfp8-native-deployment-20261029/install.json`.
App main binary unchanged; app re-signed ad hoc and deep/strict verification
passes. Both selected-path MXFP8 startup and explicit Core AI override startup
are verified. No video export started, Git commit/sync/push performed.

Rollback: select the saved Core AI directory in the existing model chooser.
To restore the old path's identity, remove only its symlink and rename the
saved Core AI directory back to that path. The native pack remains separate.
