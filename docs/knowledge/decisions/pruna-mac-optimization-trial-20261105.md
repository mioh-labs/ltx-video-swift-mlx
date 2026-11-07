---
type: Decision
title: Pruna Mac aligned BF16 and FP16 trials rejected
timestamp: 2026-11-05T00:00:00+09:00
---

M5 Pro 48 GiB, dedicated v8 + Pruna, 121 synthetic frames, internal 512px, one DiT step. No user media was used or viewed. Same candidate binary, each mode in its own resident process, one warm-up and two measured requests. Output comparisons include the composed synthetic ROI result, not raw decoder tensors and not a CUDA reference.

Baseline: 11.8197 / 11.8005 s overall, decoder rounded to 3.4 s.
Aligned BF16 decoder scope (four-frame patch-matrix convolutions, FP32 SiLU and PixelNorm mean): 13.1146 / 13.1569 s overall, decoder 4.7 / 4.8 s. Relative L2 to baseline 0.2521%, MAE 0.0005431, max absolute 0.0078125. Finite output. Slower: rejected.
FP16 Pruna only: 11.6271 / 11.6639 s overall, decoder 3.3 s. Relative L2 to baseline 21.0987%, MAE 0.0761473, max absolute 0.3203125. Finite output. Small timing gain with large numerical drift: rejected. The drift is observed, not root-caused; do not infer it proves visual degradation.

Experimental code is opt-in via LTX_DEDICATED_PRUNA_ALIGNED=1 or LTX_DEDICATED_PRUNA_FP16=1; defaults preserve existing behavior. No existing pack binary or selected app setting was changed and no candidate pack was deployed.

Reproduction and detailed results: mioh/tmp/pruna-aligned-benchmark/ (run.py, run_fp16.py, report.json, pruna-options.patch).
