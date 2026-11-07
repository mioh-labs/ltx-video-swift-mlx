---
okf_version: "0.1"
---

# ROI Refine memory priority before ANE parallelism

2026-10-29: user explicitly prioritized resolving memory pressure above speed.
ANE parallel experiments were suspended; no experimental decoder was enabled.

## Installed policy

The mioh native helper defaults ROI Refine to one native restoration lane,
even when its saved request asks for more (the inspected last settings asked
for four). Each lane otherwise holds a separate BasicVSR runner and scene
buffers while waiting for the same serialized ROI server. Decode ring is
capped at eight frames in this mode, preserving the user's resolution,
180-frame restoration context, DiT steps, LoRA and model precision. Other
restorers retain their requested lane count. The previously uncommitted
32-frame ring implementation was preserved; the memory-first cap is added
on top, with an explicit opt-out.

Child receives LTX_ROI_MEMORY_FIRST=1 and a default MLX cache ceiling of
256 MiB, versus the former 2 GiB. An explicit LTX_ROI_MLX_CACHE_MIB is honored
within the server's 0...2048 MiB range. An explicit ANE decoder in memory-first
mode is rejected rather than silently adding a second decoder model. Set
MIOH_ROI_REFINE_MEMORY_FIRST=0 for the old lane/ring policy and experiments.
The cache ceiling bounds idle MLX buffers, not all Core AI/Metal allocations.
No claim of eliminating every possible OOM follows from these settings.

Replaced only /Applications/mioh.app's native helper and the selected v6
bf16 pack's bin/ltx-video, after confirming no export process was running.
Model assets and saved application settings were not modified. Backup:
/path/to/storage/mioh-memory-first-backup-20261029-134151/manifest.json .
Re-signed the local ad-hoc app and verified its strict signature.

## Verification

Three native policy tests passed (ROI-only lane cap, opt-out, child cache
default/explicit override). Native swiftc and LTX xcodebuild Release passed.
Installed pack runtime starts its CLI; a one-frame 512px MLX VAE smoke decode
returns finite [0,1] pixels, shape [1,512,512,3]. This is not a full export
memory A/B: actual peak savings need a representative export. Model and
resolution settings were preserved by construction.

## INT8 probe: do not substitute storage size for actual RAM

Public proc_pid_rusage v4 measured physical footprint, lifetime peak and RSS
in separate processes, with the SDK's actual struct layout. First loaded
four-layer assets: bf16 v6 peak 3.862 GiB, old INT8 v4 peak 2.656 GiB. These
were different LoRAs and cache conditions, so the apparent 31% reduction
must not be generalized. Warm matching v6 bf16 replay had peak 1.816 GiB;
new matching v6 INT8 replay had peak 2.851 GiB. File-backed/mapped memory and
compilation caches materially change process accounting. RSS also differs
from phys_footprint; no full-model RAM reduction established.

Matching v6 INT8 group00 (group size 64, separate bf16 LoRA) has relative L2
0.007096 / cosine 0.999984 against current bf16 group output on the same
synthetic input. These are hidden-state errors, not RGB quality metrics.
It is retained as a pilot, not deployed or expanded to a full pack.
No fp8 dev checkpoint or rank-768 adapter was substituted for current distil.

Memory reports: /path/to/storage/mioh-ane-pipeline-validation/ .
Parent probe: scripts/apple/probe_roi_coreai_group_memory.py .

## Native lifetime and bounded DiT loading

The next user export still swapped actively (about 1.55 GiB swap-in and
339 MiB swap-out over 15 seconds). The user stopped it before these trials.
Ending a native task after one group does not return all private working
memory: about 0.93 GiB remained after a one-layer replay. This alone does
not prove that every released group remains resident.

The native probe was therefore extended to three distinct production v6
four-layer groups. Six calls (two per asset) returned identical SHA-256
outputs between all-resident and load/use/release modes. Final RSS was
8.87 GiB resident versus 2.32 GiB streaming. Lifetime physical footprints
were 2.94 versus 3.72 GiB; these are different memory accounting measures,
so do not claim a whole-system RAM saving from RSS alone. Warm group
invocations were about 0.25 seconds resident versus 0.66 seconds streaming.
Reports: /tmp/mioh-coreai-native-three-{eager,lazy}.log .

The user proposed reading three groups while executing the previous three.
Streaming mode now uses structured prefetch: one current chunk and at most
one next chunk, default three functions each. Completed functions are
released before adopting the next chunk; task-group scope cancels and joins
prefetch on inference failure/cancellation. Metadata and shared constants
remain resident. No weights, arithmetic, group order, STG branch or canvas
change. LTX_ROI_STREAM_DIT_GROUPS=0 retains all resident functions;
LTX_ROI_DIT_STREAM_BATCH=1...3 changes the bounded chunk size. Streaming
defaults on only when LTX_ROI_MEMORY_FIRST=1.

Apple's AIModelCache deletion methods manage specialized assets on disk,
not an explicit runtime memory purge. Never delete specialization caches on
each pass as a substitute for releasing inference functions.

Full v6 512px/33-frame synthetic structure-guide inference, three steps,
CFG 1/STG 0, 256 MiB MLX idle cache, sequential processes:

| DiT lifetime | Peak RSS GiB | Peak footprint GiB | Denoise seconds | Request seconds |
| --- | ---: | ---: | ---: | ---: |
| All 12 resident | 28.44 | 12.00 | 26.5 | 35.5 |
| Single group, no prefetch | 5.98 | 5.20 | 34.8 | 41.5 |
| Current 3 + next 3 | 16.57 | 4.95 | 33.8 | 40.7 |

All three raw Float16 scene outputs were byte-identical (SHA-256
db3f1567cd5edf5cee749b89299ead0b8c8d5ae31f6d65939e28edcecd1107fe).
The three-group prefetch speed gain over single-group loading is small in
this test, not a demonstrated large throughput gain. Cache/startup state
and background memory pressure differ; compare request denoise rather than
claiming cold startup or whole-machine swap reductions. The default chunk
size follows the user's request, while a batch of one remains available.
Full-scene fixtures/reports: /path/to/storage/mioh-ane-pipeline-validation/stream-dit-parity/ .

STG 1/rescale 0.7 comparison also returned byte-identical raw scene output
(2cdb854c1e4c397c52ea9f1346d7120b35807191b3abfd6d266b4a5608e650ca).
Resident versus three-plus-three: peak RSS 30.78/15.59 GiB, peak footprint
12.18/5.23 GiB, denoise 22.5/45.1 seconds. Reload costs are material: this
is a memory tradeoff, not a speed optimization when weights fit in RAM.
End-to-end process time was 55.73/56.28 seconds with differing startup
costs, so that near equality must not be advertised as steady throughput.

Release xcodebuild and three native policy tests passed. Installed the
runtime into the user's selected v6 pack after all test processes exited;
model assets, constants and saved application settings are unchanged.
Backup: /path/to/storage/mioh-stream-dit-backup-20261029-141316/manifest.json .
The existing app helper already sets memory-first for ROI Refine, so the
next export automatically selects the bounded streaming path. App export
was not restarted. Long exports and actual swap elimination remain to be
measured; do not infer them from one synthetic 33-frame test.

Subsequent user choice: change the default chunk size from three to two.
The current default is therefore two executing plus at most two prefetched
functions (four total). Explicit LTX_ROI_DIT_STREAM_BATCH=1...3 still
overrides this default. The measurements above document the earlier
three-plus-three trial; they are not measurements of two-plus-two.

Live two-plus-two export observation after the user's GPU utilization
report: five roughly three-second IOAccelerator samples gave device
utilization 75,82,86,88,91 percent (mean 84.4). System-wide swap-in over
that interval was 12.37 MiB and swap-out zero. Existing swap usage of about
2.6 GiB is not evidence of ongoing heavy swapping. This brief observation
does not establish the whole export's utilization or prove swap-free runs.
A two-second sample of the active LTX process included Core AI delegate
resolution, MPSGraph original-module deserialization, specialization and
runtime creation on CPU. Reload preparation therefore remains observable
alongside inference; do not attribute all remaining gaps to swap. Raw CPU
sample: /tmp/mioh-ltx-live-sample.txt . No live export binary was replaced.

Later low-utilization reproduction, active LTX PID 1041: twenty one-second
IOAccelerator samples gave device utilization 14...94%, mean 48.65%, with
5.375 MiB system swap-in and 10.375 MiB swap-out. Thus the earlier 84.4%
short-window mean was not representative of this later export. Current
settings: 512px, 33-frame windows, hop 24, condition 9, three steps, CFG 1,
STG 1, rescale 0.7, one native lane, memory-first enabled, default batch 2.

Three-second CPU stack sampling, symbolicated against the matching dSYM,
locates work both in loadChunk (line 360) and in runLoadedGroups (line 414).
The former reaches Core AI delegate/MPSGraph module deserialization; the
latter reaches getOutputTypes/specializedModule, optimization passes and
GPURegionRuntime construction on first inference. Prefetching specialize
and loadFunction therefore does not complete all input-shape-dependent
execution preparation. Batch barriers also wait for both functions, but
removing that barrier alone cannot eliminate the observed first-call work.
Frequent deallocation/reconstruction is a confirmed cost of the chosen
memory-saving policy. Exact attribution of all low-GPU intervals requires
timed signposts; samples are not a wall-time percentage breakdown.

Code also shows conditionalAndPerturbed completing the conditional tail,
then reloading its groups to compute the STG tail. A candidate worth testing
is to compute both hidden-state branches through each loaded group before
releasing it, preserving group order within each branch and the four-function
residency cap. This could reuse runtime preparation across the two passes;
numerical parity and speed have not been tested, so it is not deployed.
Reports: stream-dit-parity/live-gpu-diagnostic-20261029/ under the directory
listed above. Running export and model files were not modified.

## expectFrequentReshapes probe: rejected

Apple documents expectFrequentReshapes as skipping per-input-shape
optimization in favor of a generic dynamic implementation. User requested
a test after asking whether execution preparation could be cached ahead.
The native lifetime probe now accepts --frequent-reshapes and records load,
run-plus-output-copy, total time, physical footprint and raw Float32 output.
It also correctly distinguishes a directory-format .aimodel asset from a
directory containing several assets.

Tested production v6 group00 (four layers, 2560 tokens, 1024 context,
separate bf16 LoRA) in four sequential processes: default A, frequent A,
frequent B, default B. Each process loads/runs/releases three times, identical
inputs. The user's export remained active, so timings are contended probes,
not an isolated whole-model speed claim. No app or production pack changed.

Warm reload total times in default A/B were 0.70...0.89 seconds; warmed
frequent B was 1.07...1.11 seconds. Corresponding run-plus-copy times were
0.36...0.43 versus 0.61...0.72 seconds. Default process lifetime footprint
peaks were 1.66...1.69 GiB; warmed frequent B peak was 4.36 GiB (first-ever
frequent specialization peaked 5.32 GiB and cost 9.31 seconds to load).
Outputs were repeatable within each mode but differed between modes:
relative L2 0.005421, cosine 0.9999853, on the group's hidden state. This
does not establish RGB quality loss; it does establish lack of byte parity.

Decision: do not add or enable this option in production. It neither
improved the observed latency nor the footprint and does not cache the
prepared executor independently of its weights. No full-scene test was
justified after this unsuccessful bounded probe. Reports/raw outputs:
/path/to/storage/mioh-ane-pipeline-validation/frequent-reshapes-20261029/summary.json .
Official behavior: https://developer.apple.com/documentation/coreai/managing-model-specialization-and-caching .

## Paired conditional/STG execution

The streaming path now has a paired-tail implementation. After computing
the shared prefix once, each loaded tail group advances the conditional
state, then the independent perturbed state, before proceeding to the next
group. Both branches preserve their original layer order and their outputs
are never averaged. STG still affects exactly the configured layers. CFG
and the guider/rescale calculation are unchanged.

Current two-function chunks plus the next prefetched chunk still bound
resident functions to four. The two evolving hidden states coexist; actual
peak memory must be measured rather than inferred from the function cap.
Structured task scope joins/cancels prefetch and each inference checks
cancellation. LTX_ROI_PAIR_STG=0 selects the previous two-pass streaming path
for A/B testing. Non-streaming and STG-disabled paths are unchanged.

For the 12-group pack with STG block 28, normal plus perturbed inference
still executes 17 groups per step, but loadChunk now loads 12 instead of
17. LTX_ROI_PROFILE_GROUPS=1 records both load and execution timings.
Three-step 33-frame synthetic fixture uses 36 versus 51 loads. Benchmark
order is previous, paired, paired, previous, with the user's export left
active. Such wall times are contended observations, not isolated estimates
of production export throughput. Reports and raw scene outputs:
/path/to/storage/mioh-ane-pipeline-validation/paired-stg-20261029/ .

Release build passed. Four synthetic end-to-end runs (512px, 33 frames,
three steps, CFG 1/STG 1/rescale 0.7) all produced byte-identical Float16
scene outputs, SHA-256
2cdb854c1e4c397c52ea9f1346d7120b35807191b3abfd6d266b4a5608e650ca.

| Run | Denoise s | Loads | Peak footprint GiB | Peak RSS GiB |
| --- | ---: | ---: | ---: | ---: |
| Previous A | 76.4 | 51 | 5.56 | 11.64 |
| Paired A | 49.0 | 36 | 6.84 | 13.55 |
| Paired B | 61.8 | 36 | 6.04 | 10.28 |
| Previous B | 76.2 | 51 | 5.96 | 11.45 |

Paired execution improved both observations, with higher peak footprint.
Do not claim an isolated GPU utilization or export fps gain from this
contended test. It removes repeated loads/preparation while retaining the
chosen two-plus-two cap; there is no precision or resolution reduction.

Installed into the selected v6 pack by atomic file replacement, keeping
the user's active server PID 1041 running its original executable inode
943046. New executable inode 943165 starts only on a future server launch.
Verified CLI startup and matching source/installed hash. Backup manifest:
/path/to/storage/mioh-paired-stg-backup-20261029-150005/manifest.json .
App and model weights were not modified; the ongoing export was neither
stopped nor restarted. LTX_ROI_PAIR_STG=0 remains a rollback switch.
