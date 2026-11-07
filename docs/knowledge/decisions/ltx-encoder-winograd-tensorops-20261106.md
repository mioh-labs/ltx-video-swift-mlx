---
okf_version: "0.1"
---

# Encoder Winograd TensorOps: exact synthetic output, ~11% less pipeline time

M5 Pro48GB/macOS27.2; source media was not viewed. Deterministic synthetic
F9/F121 internal512 inputs only. Keep the checkpoint, encoder topology, BF16
temporal-tap accumulation order, bias and residual order unchanged.

Selected implementation keeps MLX's exact Winograd F(6x6,3x3) weight/input/
output transforms and replaces only the 64 transformed batched GEMMs with
Metal Performance Primitives TensorOps. A fused GPU preparation makes the
causal BTHWC halo and extends H/W to `6*ceil(H/6)+2`; added tail is zero.
The complete causal T+2 input is transformed once and each temporal tap
selects shifted transformed rows, avoiding three nearly identical input
transforms. Small transformed filters are cached, large-filter buffers reused.
`LTX_ENCODER_CONV_GPU=winograd` opts in. Missing/invalid optional libraries
fall back to the byte-compatible MLX packed route instead of crashing.

Encoder medians with1GiB MLX cache:
- F9: packed0.412s -> Winograd0.319s; exact latent;
  MLX peak3.842GB ->2.486GB.
- F121: packed3.918s -> Winograd2.927s; exact latent;
  MLX peak18.683GB ->7.293GB.

Native MTL work buffers are outside MLX's peak counter. Separate
`/usr/bin/time -l` F121 runs report peak memory footprint14,159,792,312 ->
10,343,729,336 bytes; max RSS is ~1.89GB for both. Treat these as
same-method comparisons under unified/compressed memory, not additive totals.

Full synthetic121/internal512 pipeline, warmup then3 calls, with all earlier
fast-prepare and padded-head48-Attention optimizations active:
packed median7.018s (17.24fps), Winograd6.009s (20.14fps), ~14.4% less time
or1.1679x throughput. Final files byte-match at SHA256
093e7de7a684c3970ba4a351b84d618b18a54750e1dc3236e099befaf30e3efe.
Therefore this encoder change adds no drift. It inherits the earlier padded
Attention candidate's ~0.26% L2 difference from the unoptimized pipeline.
No real-media visual claim.

Rejected alternatives:
- force direct MLX convolution without Winograd: F12110.445s, though closer
  to the independent PyTorch FP32 teacher;
- full im2col+TensorOps convolution: F1218.688s, lower MLX peak but slower.
The useful boundary is TensorOps after Winograd, not instead of Winograd.

Three targeted tests pass: Winograd tail padding is bit-preserving; existing
causal/noncausal halo, cached-weight and residual-scope checks still pass.
Final installed smoke6.140s matches the candidate hash and is excluded from
steady medians. First installed smoke failed because the SwiftPM binary did
not find its default metallib; package now carries the matching library both
as the custom-transform input and colocated `mlx.metallib`. Failure retained.

Optional pack:
`/path/to/storage/mioh-models/mioh-dedicated-dit-v8-pruna-gpu-fast-winograd`.
It uses relative links to the original v8-Pruna sibling. App selection is
unchanged. Artifacts, logs, source and runtime PC backup:
`mioh/tmp/encoder-direct-gpu-20261106/`.
Runtime backup excludes shared weights. Detection, guide generation, 1080p
composition and video IO excluded; no1080p30 result.
