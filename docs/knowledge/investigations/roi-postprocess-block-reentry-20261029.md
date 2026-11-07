---
title: Post-generation color/stabilization can reintroduce reference block structure
date: 2026-10-29
---

User reports standalone LTX output clean but mioh composite shows blocks and
jitter. This report is not independently confirmed on matched intermediate
frames of the actual video. No video frames were rendered, regenerated or
visually inspected in this investigation. Current app setting restoreMaskOnly
is false; historical config for the current completed file is unavailable
(completed scratch cleanup is enabled). Do not infer historical settings from
current preferences or stale unfinished exports sharing the same output name.

Code: packaging/macOS/standalone/NativePreviewPipeline.swift in parent lada.
The current structure-guide v6 uses usesStructureGuide=true and
usesOriginalInput=false. Its directInput for postprocessing is BasicVSR++, not
the original mosaic. Original-mosaic input mode has a separate fallback problem:
failed refine returns nil, yet directInput is used as the no-enhancer base.
Do not attribute that old mode's fallback problem to current structure-guide.

Color correction computes generated pixels minus boxblur9(generated reduced
to256 minus BasicVSR++). This transfers reference spatial structure as well
as color. Blocks substantially wider than nine pixels survive the lowpass.
The stabilization computes weighted (generated neighbour - reference neighbour
+ reference centre); reference temporal differences can enter clean output.
Both steps precede final composition and are unaffected by restoreMaskOnly.
Outer alpha also mixes source pixels when below one. Disabling mask-only
changes the outer blend, not those inner postprocesses. Feather0's legacy
whole-crop helper actually returns the detector mask; do not claim mask-only
off always replaces the whole rectangle independently of feather settings.

Reproduced the unmodified actual Swift color and stabilization functions in a
CPU-only harness (no proxy reimplementation). Neutral constant0.5 generated
frames, synthetic reference checkerboard0.48/0.52 with32px blocks at256 grid,
output512px. Color correction reintroduced range0.47998...0.52002 (5.105 of255
levels maximum deviation). A one-pixel shift of reference blocks changed output
by up to5.728 levels, at crop edges where clamped blur includes repeated border
samples. Stabilization alone changed otherwise identical generated frames by
up to1.370 levels. A uniform reference gave zero color-correction error.
These are synthetic mechanism measurements, not actual video symptom metrics.

Artifact /path/to/storage/mioh-ane-pipeline-validation/postprocess-block-reentry-20261029
contains probe.swift (extracted actual source) and report.json.
No production code or app settings changed. Next isolation: compare clean
pre-postprocess ROI and final composite with identical generated pixels;
separate color, temporal correction, alpha coverage and clip boundaries.
A correction should avoid spatial reference residual transfer, rather than
blindly retraining or attributing every symptom to LTX sampling.


## Output-correction bypass deployed (2026-10-30)

User explicitly requested removing color matching and temporal corrections.
`ROIRefineSceneEnhancer` now defaults to bypassing these output corrections:
colourMatch=false, stabilizationRadius=1 (pipeline skips neighbour correction),
temporalFilter=0 (no Apple temporal filter sessions). Explicit environment
`MIOH_ROI_REFINE_OUTPUT_CORRECTIONS=1` restores the previous requested values
for controlled A/B only. SwiftVR's separate enhancer is unchanged. Geometry
frame smoothing, LTX sampling/CFG/STG, resolution, steps, window overlap,
clip crossfade, alpha composition, model weights and user settings remain
unchanged. This does not assert the actual video's symptoms are all fixed.

Release native-helper build passes. An integration harness compiles the actual
ROIRefineSceneEnhancer and dependencies, using a tiny line-protocol fixture
server so no media or model inference is involved. Requested color=true,
radius5, temporal1, frameSmoothing3, 33frames/hop24/3steps yields default
false/1/0 with geometry/sampling retained. Explicit opt-in yields true/5/1.
Both constructors and child shutdown complete normally. Artifacts:
`/path/to/storage/mioh-ane-pipeline-validation/roi-output-corrections-bypass-20261030`.

Installed helper atomically, preserving the previous binary in that artifact
directory; app ad-hoc re-sign and deep/strict signature verification pass.
Main app and LTX pack executables/weights are unchanged. No export was started
or existing movie overwritten. New exports use the bypass and log it explicitly.
