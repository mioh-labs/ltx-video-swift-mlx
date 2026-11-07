# 1024 ROI VAE reaches the M5 NAX split-K bug

2026-10-30. User-reported white1024 ROI reproduced on Apple M5 Pro. Original neutral sampler output had55.6% zeros and14.5% ones after clipping despite all values finite. Earlier shape/finite-only validation was insufficient; its success claim is superseded.

Saved1024 source/DiT latent values were normal. Decoding the same final latent with baseline VAE was healthy; aligned4-frame decoding went NaN in upBlocks0; aligned1-frame decoding was healthy. The exact1024 resblock shape is M=4096,N=1024,K=27648, reaching mlx#3797 NAX split-K dispatch. 768 has M=2304 and does not hit its minimum M*N boundary there. Existing MLXNAXSplitKWorkaround described and gated this bug for text connectors but ROI aligned convolution had not used the gate.

Fix: only affected hardware AND exact M*N>=2048^2,K>=10240,K>=3*max(M,N) casts the patch matrix and weights to f32 for matmul, then restores bf16 before bias. Keep all other arithmetic and four-frame chunks unchanged. No dependency bump.

Regression: constant large convolution test fails before and passes after; expected center3.4375/corner1.5625/all finite. Four ROIAligned tests pass, including gate boundaries. Standalone same-latent fixed decode mean.55022/std.00406/no saturation. Full-sampler512/768/1024 content checks and deployment recorded in root docs/roi-1024-white-fix-ja.md and tmp/roi-1024-white-20261030.
