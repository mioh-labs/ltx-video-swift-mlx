---
okf_version: "0.1"
---

# Full LTX block using Apple ANE Transformer principles

2026-10-29. Parent script `scripts/apple/benchmark_roi_block_apple_ane.py`.
Examined Apple reference commit 590eb35913622cdef217ebc5329047aab389ac98:
https://github.com/apple-aiml-research/ml-ane-transformers . This is an LTX
implementation of the layout/attention principles, not a stock Apple model
or a generic automatic LTX converter.

## Graph and correctness

Same real layer-0 weights, separate LoRA, 2560 video/reference tokens and
1024 text tokens as the previous production component probes. Channels-first
[1,4096,1,2560] throughout the main stream; Conv2d projections, 32 explicitly
separated attention heads, einsum `bchq,bkhc->bkhq` and `bkhq,bchk->bchq`.
Keep LTX's RMSNorm, split RoPE, gated attention, nine-way AdaLN, prompt AdaLN,
GELU and LoRA branches. Projections partition channels at 2048, following the
successful FFN placement probe. No token reduction or approximate attention.

Full float32 PyTorch rewrite relative L2 vs original Block: 9.77566e-7.
Core ML fp16 differs from production bf16: relative L2 0.004014 on GPU and
0.005256 on CPU+NE. Finite output on this single synthetic case does not
prove multi-layer fp16 overflow safety or natural-video quality.

## Placement and timing

GPU-excluded MLComputePlan assigns all 1251 nonconstant operations to ANE;
1370 unknown entries are exclusively constants. Includes 128 einsum and
64 softmax operations, not only projections. During 60 consecutive prepacked
ANE predictions, system-wide GPU activity samples were [70,0,0,0,0,0]%.
The first reading followed a GPU benchmark; subsequent zero readings support
offload. This is not a direct ANE power counter.

| Path | Median |
| --- | ---: |
| Current Core AI bf16 GPU block, fresh replay, 2 warm + 20 samples | 59.00 ms |
| Apple-layout Core ML fp16 CPU+GPU, host packing included | 107.16 ms |
| Apple-layout Core ML fp16 CPU+NE, host packing included | 169.46 ms |
| CPU+NE, already packed resident inputs, 58 warm samples | 144.78 ms |

Packing-included trial uses one warm-up then four samples. Prepacked replay
has a different run length/thermal state; do not attribute the entire timing
difference to packing alone. The original GPU replay matches saved output
exactly. Full app throughput, multi-ROI overlap and visual quality were not
measured. No application, production server or pack was changed.

## Decision

Apple's principles enable anticipated full-block ANE placement here; the
previous FFN-only probe was insufficient to rule that out. Nevertheless the
measured block is ~2.45x slower even with prepacked inputs than current GPU.
Keep GPU production path. This refutes this candidate as a latency improvement,
not all possible ANE implementations. Reports and model:
`/path/to/storage/mioh-roi-block-apple-ane-trial/{report,replay-report}.json`.
