---
title: Conv VAE temporal tiles overlap by 8(n-1)+1 pixel frames
description: Treating one shared latent slot as eight shared output frames silently shortened long tiled decodes; the causal 8n+1 layout means one shared slot is one shared pixel frame.
tags: [vae, temporal-tiling, frame-count, roi-refine]
---

# Conv VAE temporal tiles overlap by `8(n-1)+1` pixel frames

The convolutional video VAE maps `N` latent frames to `8 * (N - 1) + 1`
pixel frames. Consequently, two temporal tiles sharing `n` latent slots share
`8 * (n - 1) + 1` output frames, not `8 * n`.

The old temporal-tile merge used `8 * overlap`. With tile size 8 and latent
overlap 1, a 24-latent (185-pixel-frame) decode returned only 169 frames before
the caller's trim. An ROI Refine trial requesting 180 frames therefore wrote
only 164 frames. The ordinary 5-latent / 33-frame non-tiled path did not hit the
bug.

The merge now uses:

```text
overlap == 0 ? 0 : 8 * (overlap - 1) + 1
```

The measured 24-latent trial returns the requested 180 frames after trimming.
`VAETemporalTilingTests` pins overlap 0, 1, 2, and 3 to 0, 1, 9, and 17 pixel
frames respectively.
