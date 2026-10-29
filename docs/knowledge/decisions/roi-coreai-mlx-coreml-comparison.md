---
okf_version: "0.1"
---

# Isolated layer comparison: Core AI, MLX and Core ML

Measured 2026-10-29, layer 0 with the v6 step-3000 separate LoRA, 2560 target
and reference tokens, 1024 text tokens, seeded synthetic inputs. Two warm-ups
and ten measured calls; medians include output materialization. These tests
do not establish complete video throughput or visual quality.

| Path | Full layer ms | FFN ms |
| --- | ---: | ---: |
| OS Core AI GPU, bf16 | 61.21 | 31.32 |
| Python MLX 0.31.0, bf16 | 75.96 | 30.40 |
| Python MLX 0.31.0 compiled, bf16 | 67.35 | 27.80 |
| Core ML fp16, CPU_AND_GPU | 66.82 | 32.20 |
| Core ML fp16, ALL | 65.84 | 32.42 |
| Core ML fp32, CPU_AND_GPU | 229.50 | 105.91 |
| Core ML fp32, ALL | 229.37 | 105.43 |

Python MLX used exactly the saved bf16 weights and saved inputs. Its full-layer
relative L2 difference versus Core AI was about 0.00566; compiled isolated
self-attention about 0.00789, cross-attention 0.00459 and FFN 0.00236.
MLX compilation received all changing tensors as explicit arguments, avoiding
a zero-argument closure that could benchmark a cached result. Python MLX
0.31.0 is not the application's Swift MLX 0.31.6, so do not generalize this
result to every Swift graph or newer library release.

Installed Core ML Tools 9 provides FLOAT16/FLOAT32 conversion, not bf16 here.
Core ML used the same original bf16-rounded weights expanded to float32 for
tracing; saved inputs were first rounded to bf16 to match the original input
rounding. Internal math therefore differs from production. Full-layer fp16
relative L2 error versus Core AI was about 0.00400, fp32 0.00402. The fp32
result is not a bf16 reference. Both were finite on this single-layer input;
that does not establish safety from fp16 overflow over all 48 layers.

ALL permits the runtime to choose devices; its timing does not prove the
Neural Engine executed the model. No measured whole-layer speed advantage
justifies replacing the production Core AI path in these experiments.

The parent mioh repository contains the replay tools:

* `benchmark_roi_refine_components.py --save-tensors`
* `benchmark_roi_refine_mlx_components.py [--compile]`
* `benchmark_roi_refine_coreml_ffn.py --part block`

Reports and experimental assets are under Project_HD in
`mioh-roi-refine-coreai-mlx-compare`, `mioh-roi-refine-coreml-ffn-compare`,
and `mioh-roi-refine-coreml-block-compare`. Production packs were not edited.
