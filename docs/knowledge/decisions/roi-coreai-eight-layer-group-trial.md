---
okf_version: "0.1"
---

# Eight-layer ROI DiT group trial: do not deploy

On 2026-10-29, replaced only groups 0 and 4 with one group covering layers
0 through 7 in an isolated pack. Other groups, constants, VAE, LoRA, bf16
precision, 512 canvas, 33 frames, 4 steps and STG block 28 remained the same.
The original model pack was not edited. Both runs used the same binary,
synthetic ramps, mask and seed, with group profiling enabled.

Original scene: cold 35.1 s, warm 24.4 s (DiT 19.1 s).
Candidate scene: cold 61.9 s, warm 41.8 s and 29.2 s (DiT 35.6 / 23.6 s).
This is not a controlled statistical throughput estimate: cold compilation
and memory state have substantial effects. There is no evidence of a speedup.

More importantly, float16 output comparison had maximum absolute difference
0.3046875 and mean absolute difference 0.010814552 on the 0...1 RGB scale.
Changing Core AI group boundaries is therefore not numerically transparent.
Do not deploy the candidate as an equivalent-output optimization.

Warm original group execution took 17.25 s in aggregate of the 19.1 s DiT
phase. Most four-layer groups took about 0.23...0.30 s per call. This only
localizes cost to the group execution; it does not isolate attention, linear
layers, LoRA, driver overhead or internal synchronization from each other.

`LTX_ROI_PROFILE_GROUPS=1` logs step, first layer, layer count, STG pass and
awaited inference duration to stderr. It defaults off and does not introduce
additional tensor materialization. The parent mioh benchmark supports
`--after-pack` and `--profile-groups` for reproducing isolated-pack comparisons.
