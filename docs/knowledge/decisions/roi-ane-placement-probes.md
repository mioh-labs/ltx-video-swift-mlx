---
okf_version: "0.1"
---

# ROI DiT and VAE ANE placement probes

Measured 2026-10-29 with synthetic saved inputs; no production pack changed.

## DiT

Core AI GPU preference: 65.64 ms median for one bf16 layer. ANE preference:
61.26 ms, identical outputs. Both options allow CPU, GPU and Neural Engine,
so that comparison does not establish ANE placement.

An isolated Swift probe reused MiniMax H3's exported, interface-omitted
SpecializationOptions initializer to restrict allowed kinds to [.neuralEngine].
The probe verified the allowed set and preferred device, then successfully
loaded and ran the existing one-layer asset. Output was byte-identical to
the GPU reference. An initial time including writing the 40 MiB output to
an external disk was about 160 ms and must not be treated as inference time.

During a subsequent 200-call run, GPU device utilization from AGXAccelerator's
PerformanceStatistics rose from 0% to 97...99%, then returned to 0% two seconds
after termination. Warm awaited inference was about 54...55 ms. This strongly
indicates GPU execution remains active inside the delegate even with the outer
allowed set restricted to Neural Engine. The experiment does not establish
that any DiT work executed on ANE. Do not claim hardware isolation from the
outer option or its printed allowed set alone.

The converted Core ML fp16 layer with CPU_AND_NE had 168 CPU operations and
165 operations with unknown placement in its compute plan, no reported ANE
operations, and took about 2.50 s per prediction.

## VAE decoder

Exported a fixed 33-frame 512px fp16 decoder. The rank-5 rewrite matched the
original PyTorch output exactly before conversion. Core ML CPU_AND_GPU agreed
with the float32 ltx-core reference (max relative error 0.001798,
correlation 0.9999997).

The CPU_AND_NE plan reported 481 Neural Engine operations, 841 unknown
operations and ANE estimated cost weight ~1. These are anticipated placements,
not hardware-counter measurements. GPU-excluded execution and ALL both took
about 7.97 s and produced the same incorrect result relative to CPU_AND_GPU:
relative L2 2.9883, mean absolute RGB difference 1.2621, correlation -0.01787.
CPU_AND_GPU took about 9.19 s. Repeated policy tests reproduced the discrepancy.

The current fp16 VAE conversion is therefore not suitable for offloading to
ANE. It remains necessary to isolate the operation(s) responsible before a
DiT-GPU / VAE-ANE pipeline can be considered correct. The specific cause
(conversion, layout, precision, compiler or runtime) has not been established.
