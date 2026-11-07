# ROI canvas ceilings require matching constants

2026-10-30. A maximumSide request of 1024 is a ceiling, not a fixed shape. ROIRefineSession discovers only existing constants/size-N directories (512 is the root). The v6 MXFP8 pack had only 384 and 512, so it could never select 768 or 1024. The native application separately rounded 768 down to512; this was fixed in its source, with a real Swift server-boundary test that failed before the change.

Generated matching v6 768/1024 constants for 33/65/89/121 frames with the existing exporter and local ltx-core. Re-exported512 tensors exactly equal the existing pack; for all8 new files non-RoPE tensors exactly equal their512 sources, with correct 2*latentFrames*(side/32)^2 RoPE tokens and finite values. Total added data ~2454MiB. No LoRA/base weights changed.

Root report: docs/roi-large-canvas-v6-ja.md. Evidence: tmp/roi-large-canvas-v6-20261030. Full33-frame neutral runtime tests cover both resolutions; results recorded in runtime-report.json. Requested size must not be presented as proof of actual canvas size or perceptual quality improvement. Small crops still select small canvases.
