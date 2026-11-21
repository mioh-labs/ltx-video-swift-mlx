---
type: Decision
title: Core AI cannot host the MXFP8 TensorOps kernel on macOS 27.3; stay on native Metal plus MLX
timestamp: 2026-11-22T12:30:00+09:00
---

macOS 27.3 (26C5047e), Xcode 27.2, M5 Pro. WWDC26 sessions 324, 325 and 330 describe `TorchMetalKernel` (Metal source embedded in a `.aimodel`), FP8/E8M0 TensorOps types and block scales, AOT compilation (`coreai-build`) and stateful models, but no way to choose the MSL language version and no MLX or `MTLBuffer` interop.

* `coreai-torch 0.4.2` (`.venv-coreai`): `probe_coreai_mx_metal.py --bits 8` exports, but loading fails to compile the kernel: `tensor_plane_scales` and `metal_fp8_e4m3_format` are undeclared (the custom-kernel compiler's feature set is older than Metal 4.1). Same result as the 2026-10-29 trial.
* `coreai-torch 0.4.4` / `coreai-core 1.0.0` (scratch venv, not installed in `.venv-coreai`): `optimize()` is gone from `AIProgram`, and even a trivial `x * 2` custom kernel fails at `load_function` with "Kernel coreai.metal4_kernel invoked with invalid parameters ... expected to be encoding value inference". The new package targets a newer runtime than this OS.
* Core AI for the non-linear parts only was not built: today's Core AI path copies MLX arrays through host memory (`NDArray(scalars:)`), so each block would add several 64 MB copies against about 65 ms of MLX elementwise work per block (estimate).

Retry when a newer macOS build or `coreai-torch` loads trivial custom kernels on this OS; the first check is whether `tensor_plane_scales` compiles.
