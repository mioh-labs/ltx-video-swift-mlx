---
okf_version: "0.1"
---

# ROI MLX quantized DiT memory pilot

2026-10-29: user requested stopping the current export and investigating
MLX Sulphur Distill for memory savings. Clicked mioh's Stop button, observed
the stopped UI, and confirmed the native helper, LTX server and BasicVSR
child had all exited. Export was not restarted.

Replayed the existing saved production-v6 layer-0 weights and synthetic
2560-token/1024-context inputs using Python MLX 0.31.0. Base linear weights
only were quantized, affine group size 64; LoRA stayed separate at its saved
precision. Compiled graphs, two warm-ups, ten measured calls, sequential
processes, export stopped. RMSNorm, split RoPE, attention gates, AdaLN and
GELU remain the component replay's implementations.

| Base precision | Retained layer weights MiB | Warm median ms | Relative L2 vs Core AI |
| --- | ---: | ---: | ---: |
| bf16 | 519.22 | 74.40 | 0.005663 |
| MLX 8bit | 278.98 | 85.55 | 0.006662 |
| MLX 4bit | 150.86 | 78.83 | 0.052727 |

Weights include unquantized tables, biases and separate LoRA. This is a
single-layer synthetic comparison. Relative L2 is a hidden-state metric,
not a percentage of image quality loss. The cross-engine bf16 discrepancy
already exists. Python MLX is not the Swift application's MLX runtime.

Weight-only storage falls about 46% for Q8 and 71% for Q4. Simply scaling
this layer by 48 suggests roughly 13.1/7.1 GiB of layer weights, but excludes
global projection/head weights, constants, VAE, activations and scene
buffers. These are rough projections, not a measured full-model footprint.
Quantization here starts from bf16, so initialization peaks also include
conversion transients; use prequantized weights for a production loader.

Decision: Q8 is the first fidelity-oriented candidate. Q4 is more aggressive
but needs complete inference/visual validation because the hidden-state
difference is larger. Neither quantized kernel beat bf16 on this input;
the potential speed gain is avoiding repeated Core AI reload/preparation by
holding packed MLX weights resident. Neither lower complete-app RAM than
current two-plus-two streaming nor export acceleration is established.

## Integration constraints

The current ROIRefineSession fixes DiT to CoreAIDiTGroups. A model-file swap
alone cannot use the MLX files. Preserve current structure-guide/reference
conditioning, constants and prompt context, sigma schedule, STG block 28,
CFG/rescale and temporal window chaining when adding an MLX backend.

The general Swift LoRAAdapter.fuseWeights quantized path dequantizes,
merges and requantizes, and retains copies of originals for unfusing. Avoid
that route here: it re-rounds LoRA and retains extra weights. Training's
LoRALinear already supports QuantizedLinear base execution plus float32
low-rank math; it is a useful implementation reference for an inference
adapter. Load/quantize by layer or load a prequantized video-only pack to
avoid materializing the entire bf16 checkpoint or unnecessary audio/Gemma
components. Use the known local Sulphur Distill checkpoint rather than
assuming a third-party fused checkpoint has identical provenance.

No production source path or installed runtime was changed by this pilot.
Only the parent component benchmark gained --bits, --only-block and an
explicit output path. It also preserves the Core AI exporter's float32
LoRA-add-then-cast semantics if the saved low-rank weights are float32.

Reports: /path/to/storage/mioh-ane-pipeline-validation/mlx-quantized-block-20261029/ .
Parent tool: scripts/apple/benchmark_roi_refine_mlx_components.py .
