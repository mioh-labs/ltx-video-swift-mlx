---
type: Decision
title: Pruna BF16 Metal TensorOps selective convolution trial
timestamp: 2026-11-05T00:00:00+09:00
---

Synthetic input only, M5 Pro 48 GiB. Implemented GPU im2col with replicated temporal borders and zero spatial borders plus Metal 4.1 TensorOps BF16 matmul, FP32 accumulation and BF16 output. No FP16/8-bit conversion. Noncausal 3x3x3 stride-one convolutions only. Zero-copy MLX/Metal buffers, four-frame scratch chunks; synchronous per-chunk submission. Transfers/packing/submission are included in isolated wall time.

Isolated 4-frame probes (three timed repeats after two warm-ups):
1024 -> 1024 at 16x16: native median 9.406 ms, TensorOps 5.604 ms, relative L2 0.4001%.
128 -> 128 at 64x64: native 1.592 ms, TensorOps 5.441 ms, relative L2 3.5350%.
64 -> 64 at 128x128: native 2.958 ms, TensorOps 9.444 ms, relative L2 0.2954%.

Integrated only 1024 -> 1024 at 16x16 into Pruna using opt-in LTX_PRUNA_TENSOROPS_LIBRARY=/path/pruna_conv.metallib. Same candidate binary and original v8+Pruna weights; baseline runs unset the option. No user pack/binary/selected setting changed. 121 synthetic frames, 512 canvas, one DiT step, one warm-up and two timed runs per mode. Baseline 11.8324/11.9636s; candidate 12.2444/11.8162s. Decoder rounded to 3.4s in both modes. Relative L2 of composed synthetic output 0.2456%, MAE 0.0005112, max abs 0.0078125; all finite. This does not establish visual quality or parity to a higher-precision reference.

Decision: no demonstrated whole-pipeline speedup, so not deployed as an optimized pack. This is one implementation, not an upper bound on TensorOps. GPU patch materialization, layout packing, and command synchronization remain costs; early single-layer benefit did not translate into a meaningful full-decoder improvement.

Artifacts: mioh/tmp/pruna-tensorops/ (Metal kernel, Swift bridge, run_pipeline.py, conv-report.json, report.json, integration.patch).

## V2: reduce boundary and layout overhead

2026-11-05: packed-weight cache keyed by retained source-array identity, persistent scratch buffer, one full output allocation (no chunk concat), and one Metal command buffer/wait per convolution instead of per four-frame chunk. The decoder retains the engine across windows/requests. Numerics and the targeted convolution set are unchanged.

New isolated-process comparison, one warm-up plus three timed 121-frame requests: baseline median 11.875325583s (10.189194322fps); v2 median 11.752155583s (10.295983502fps), 1.01048x. Rounded decoder phase 3.4s -> 3.3s. This is a small observed gain on one synthetic case, not a broad speed guarantee. Output is byte-identical to the previous TensorOps candidate; relative L2 to native baseline remains 0.2456%.

Saved as an optional, unselected trial pack /path/to/storage/mioh-models/mioh-dedicated-dit-v8-pruna-tensorops-v2. Model weights copied unchanged; launcher enables the bundled metallib by relative path. Original pack and app settings preserved. Artifacts: mioh/tmp/pruna-tensorops-v2/.
