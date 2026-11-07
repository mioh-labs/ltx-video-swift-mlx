---
type: Decision
title: Preserve restoration as target and match colour from original unmasked surroundings
timestamp: 2026-10-30T20:14:00+09:00
---

User requests less unpleasant invented fine detail, keeps shape guide and v5 LoRA, explicitly enables post corrections, and requires colour to match original unmasked surroundings instead of BasicVSR.

Added explicit preserve mode. Shape/composite reference is constructed identically to redraw mode from original mosaic + low-passed BasicVSR guide. Only afterward is target video replaced with unfiltered BasicVSR restoration. Mask-derived target tokens are edited instead of composite-pack whole-window redraw. Sampler uses a suffix of actual exported timesteps, composing original exportedRows and remapping all time embedding/modulation arrays. With v5/v6 4step and ceiling0.5, actualsigma0.1/1step leaves0.9*restoration_latent in initial target. This is NOT a pixel quality percentage. Log both requested/effective counts. Legacy API default remains redraw; mioh defaults to preserve. A pack capability guard prevents silently using old servers.

ROI colour correction now accepts only original-source RGB, estimates robust per-channel median offsets from a near-mask annulus excluding the mosaic and a guard band, caps offsets at0.125, and edits only masked pixels with an interior feather. Insufficient context skips correction; never substitutes BasicVSR colour. Neighbour residual and Apple temporal filtering remain enabled by user choice.

Neutral33frame test verifies unchanged shape reference, changed target initialization, mask-only draws, exact latent mixture, finite output, and no state leak across redraw→preserve→redraw requests. Legacy v5 output remains byte-identical to pre-change build. One Xcode runtime test confirms exported-row/time-embedding identity. Colour tests confirm masked source/far-away changes do not affect correction and outside pixels remain exact. No subjective quality improvement has been established.

Parent repo docs/roi-preserve-refinement-ja.md and tmp/roi-preserve-refinement-20261030 record implementation and tests. Backup:/path/to/storage/mioh-preserve-refinement-backup-20261030-201419. Source patch is reproducible using parent scripts/apple/apply_roi_preserve_refinement.py. Preserve the user's shape guide, correction choices and LoRA when investigating remaining temporal instability.
