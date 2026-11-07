---
type: Decision
title: MXFP8 TensorOps tile sweep selects 64x64 for 512-canvas ROI inference
timestamp: 2026-10-30T18:54:00+09:00
---

On M5 Pro/macOS 27.2, neutral 33-frame 512-square 4-step ROI sampling with CFG1, STG1/rescale0.7 and a 256MiB MLX cache, stopped concurrent export and warm resources:

* 32x32/4 SIMD groups: denoise 49.2s (other repetitions 49.7/50.9s).
* 64x64/4 groups: denoise 38.4/39.8/38.3s; whole request 46.6/48.2/46.5s, versus baseline57.4s.
* 128x64/8 groups: denoise39.6/41.3s. Single-projection advantages did not translate into a full-sampler win.
* QKV batching:50.6/50.8s, no improvement, rejected. Production retains separate submissions and explicit completion/lifetime barriers.

Every full 33-frame output is byte-identical, SHA256 8bd3916e9548a620e84e009cac8248f51d998a538bc6c2c6003b39c72df76d41. The adapter arithmetic, stored weights and VAE graph are unchanged. This is evidence for the tested cases, not proof for all inputs.

32x32 profile: 49.6s DiT wall, 28.0s GPU TensorOps,17.8s MLX input eval including pending LoRA/norm/attention,31.3s commit/wait INCLUDING the GPU28s,0.09s buffer bridge. Do not double-count nested categories or call all waiting unnecessary.64x64 GPU work falls to~17s; MLX remains~17.5s. Earlier115.2s under unmatched machine/cache conditions is not the optimization baseline.

A real-weight microbenchmark swept through256x256. All tested output bits matched;128x128 and larger were slower on these shapes.32-row edge cases passed for64x64 and128x64. A separate9-frame/256-square/seed73 test, padded to the supported33-frame window, is byte-identical and speed-neutral(28.7vs28.5s denoise).constants-f9 is absent; a9-frame WINDOW cannot be used in this pack.

Deploy the signed runtime plus a metallib containing the existing32x32 entry and selected64x64 entry. The optional128x64 probe entry is not shipped. Auto mode falls back to32 when only the original library is present;LTX_ROI_MXFP8_TILE=32 opts out. Explicit test metallibs useLTX_ROI_MXFP8_METALLIB. Normal runs do not write profiles.

Canonical source and reproducible probes are in the parent repo: packaging/macOS/standalone/ROIRefineMXFP8.swift, scripts/apple/roi_mxfp8_direct.metal, apply_roi_mxfp8_tile.py, benchmark_roi_mxfp8_tiles.py and benchmark_roi_mxfp8_submissions.py. Audit:tmp/parity-audit-20261030/dit-performance. Backup:/path/to/storage/mioh-dit-tile-backup-20261030-185410. Parent scripts/apple/rollback_roi_mxfp8_tile.py restores only the runtime and TensorOps library, retaining aligned VAE. Existing MLX resource hashes match the new build exactly.

Installed-binary verification completed: auto-selected64x64,denoise37.6s/request45.6s; all25,952,256 f16 values finite, exact baseline SHA256. Replacement and backup checksums and codesign strict verification pass. No benchmark server remains.
