---
okf_version: "0.1"
---

# Dedicated v8 head48 fast Attention trial: ~2.8x DiT speed, nonzero numerical drift

M5 Pro48GB, macOS27.2. Synthetic inputs only; no source media viewed.
FP32 stored weights, 24 layers, width1536, 32 heads, trained headDim48 stay
unchanged. App selection and previous exact-output GPU packs are preserved.

The vendored metal/scaled_dot_product_attention.cpp use_fallback conditions
support full SDPA head widths64/80/128;48 takes fallback. Pad Q/K/V with16
zeros AFTER the existing RMS/RoPE, keep scale1/sqrt(48), run64-wide fast
SDPA and slice its output to48 BEFORE gate/output projection. This preserves
the real-arithmetic function, but backend numerical evaluation differs.
LTX_DEDICATED_PAD_ATTENTION=1 opts in, default off; only trained headDim48
uses it. LTX_DEDICATED_FUSE_GPU=1 also compiles RMS/modulation/residual ops.

Synthetic4096-token bridge, warmup+4 timed calls:
- Reference:1.552s; MLX active allocation peak8.271GB.
- Padding:0.582s; latent L2 drift3.075e-5 (~0.003075%).
- Padding+fusion:0.562s; same drift; peak4.396GB.
Memory.peakMemory is not process physical RAM including allocator cache.

Full synthetic121 internal512 pipeline, previous encoder/Pruna optimizations
active in both cases; warmup+3 timed calls:
- Reference8.088s (14.96fps).
- Padded+fused7.202s (16.80fps), ~11% less time.
- DiT phase~1.5–1.6 ->0.6s; encoder~4.0–4.1s, Pruna~2.4s.

IMPORTANT: final output is NOT byte-identical. Measured relative L2 0.0025834
(~0.2583%), MAE0.00056028 (~0.143 levels on an8bit scale), max0.0078125
(~1.99 levels).~23.96% of FP16 colour elements change, mostly small changes;
this is not a visual quality percentage. No real-media quality or temporal
stability assessment was performed. Keep this as a separate trial.

QKV weight concatenation was exact on the synthetic latent but slower:
~1.550 ->1.602s and ~680MB extra packed weights. Disabled in the pack.
Pointwise fusion alone~1.538s gives only small gain; padding is the material
change. QKV cache does not allocate when its opt-in flag is disabled.

Initial small-window comparison to legacy with max2e-5 was invalid as an
accuracy assumption: both GPU routes have errors vs independent Double.
Targeted test now uses the same generated Float32 inputs and CPU Double
softmax(QK/sqrt(48))V. At9/33 tokens, legacy max errors0.001146/0.000525;
padded errors0.000855/0.000505; wrong sqrt64-scale reference errors0.07817/
0.02753. Test validates shape, finite output, correct-scale error<1e-3 and
<10% of wrong-scale error. It passes. This is limited synthetic evidence,
not a general accuracy bound or proof of visual improvement.

Optional installed pack:
/path/to/storage/mioh-models/mioh-dedicated-dit-v8-pruna-gpu-fast-attention.
Weights/constants link to original sibling v8-Pruna directory, so retain it.
Installed candidate output repeats the benchmark candidate SHA256:
093e7de7a684c3970ba4a351b84d618b18a54750e1dc3236e099befaf30e3efe.
First installed smoke8.144s is not included in steady-state median.

Select the previous gpu-fused pack, or set both
LTX_DEDICATED_PAD_ATTENTION=0 and LTX_DEDICATED_FUSE_GPU=0 to restore the
old DiT route. Encoder/Pruna earlier optimizations can remain active.

Artifacts, Double test logs, source/runtime PC backups, assembly/verification:
mioh/tmp/dit-gpu-20261106/.
Detailed Japanese report: worktree docs/ane/2026-11-06-dedicated-dit-fast-attention-ja.md.
Runtime backups omit shared model weights. Detection, guide creation,
1080p composition and video IO excluded; no1080p30 claim.
