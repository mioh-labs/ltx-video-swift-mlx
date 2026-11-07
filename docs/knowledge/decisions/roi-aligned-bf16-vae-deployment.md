---
type: Decision
title: ROI-only aligned bf16 VAE decode deployed to mioh packs
timestamp: 2026-10-30T17:35:00+09:00
---

The ROI decoder uses bf16 denormalization, fp32 SiLU followed by bf16,
and fp32 mean over bf16 squared PixelNorm values. Noncausal 3x3x3 convolutions
use four-frame patch-matrix chunks except output channels >=2048, which use
native conv3d. The verified single-window decode is about 2.07 seconds; CUDA
full-decode pixel relative L2 is 1.204%, versus 3.257% for the previous path.
These are numerical parity results, not visual quality or application fps.

Scope is decoder-instance opt-in at loadVideoVAEOnly and TaskLocal graph-build
scope. Encoder and other instances retain their previous arithmetic. fp32,
fp16, causal and unsupported convolution configurations retain the old path.
LTX_ROI_VAE_PARITY=0 restores previous ROI decode pixels exactly.

The deployed CLI and matching MLX bundle replaced the MXFP8 pack runtime,
Core AI fallback runtime and the saved-default 1750 pack runtime. The app
main executable, LoRA, model weights and selected settings were not changed.
Backup: /path/to/storage/mioh-vae-parity-backup-20261030-171803.

Release build and two scope/opt-out tests passed. Integrated decoder output
matches the standalone verified candidate exactly. Installed MXFP8 server
completed a 33-frame 512-canvas four-step job, plus separate tail, portrait
and 57-frame decoder checks. Deployment record is in the parent mioh repo:
tmp/parity-audit-20261030/deployment-installed.json.

Reproducible source lives in the parent repo's
packaging/macOS/standalone/ROIAlignedVAEDecode.swift and
scripts/apple/apply_roi_vae_aligned_decode.py. Rejected custom fused kernels
were not deployed.
