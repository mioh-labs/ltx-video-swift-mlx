---
okf_version: "0.1"
---

# DiT FFN 1x1 convolution and channel partition probe

Measured 2026-10-29, one real layer's saved weights and 2560-token input,
including separate LoRA branches. Repacked [2560,4096] to [1,4096,40,64].
All tokens are processed: this is not resolution reduction. Predictions
include host input packing and output unpacking, two warm-ups and five samples.

| Layout | CPU+GPU median | CPU+NE median | CPU+NE relative L2 vs saved Core AI bf16 |
| --- | ---: | ---: | ---: |
| Single large convolutions | 116.15 ms | 930.18 ms | 0.34957 |
| Input/output channel partitions of 2048 | 81.06 ms | 107.69 ms | 0.0012684 |

Float32 PyTorch rewrite relative L2 was 1.97e-6 (whole) / 9.87e-7
(partitioned). Core ML uses fp16, unlike production bf16. Single-conv CPU+NE
output is unacceptable despite an equivalent float32 rewrite.

Compute plans: whole layout has six convolutions, two adds and GELU on CPU.
Partitioned layout has 36 convolutions, 34 adds, ten slices, two concats and
GELU all assigned to Neural Engine. Thus explicit channel partitions changed
anticipated placement. This is not direct ANE hardware-counter evidence.

An application export was discovered running concurrently during the follow-up
activity probe (mioh native preview + ROI Refine server + BasicVSR runner).
GPU activity was already 89% before the probe. The short probe completed;
do not attribute GPU activity to this FFN or treat these latencies as isolated
backend speed comparisons. The earlier ~29 ms Core AI baseline is from a
different run. Repeat matched, idle-host measurements before a speed claim.
No production process was stopped or model replaced.

The channel split idea is also illustrated by ane-book's
`models/privacy-filter/build_scripts/build_pf_packed_iverson_v2.py`:
https://github.com/videlalvaro/ane-book . Its model and thresholds differ;
the empirical placement result here is specific to this graph and host.

Parent script: `scripts/apple/benchmark_roi_ffn_ane_conv.py`.
Reports: `/path/to/storage/mioh-roi-ffn-ane-conv[-chunk2048]-trial/report.json`.
Keep production on Core AI GPU; no end-to-end fps or visual parity established.

## Repeat after application processing stopped

Verified no native preview, ROI server or BasicVSR runner processes remained.
Used the same saved input, explicitly bf16-rounded for the ANE path to match
Core AI's input cast. Both models were resident. Three alternating-order
rounds, each two warm-ups and twenty timed calls; host packing/unpacking is
included for ANE. Full-layer/group and app throughput remain unmeasured here.

| Backend | Round medians (ms) | Pooled median (ms) |
| --- | --- | ---: |
| Current Core AI GPU FFN | 30.343 / 30.149 / 30.322 | 30.258 |
| Partitioned Core ML CPU+NE FFN | 102.382 / 102.083 / 102.424 | 102.220 |

ANE candidate is 3.38x slower for this complete host-to-host FFN call, with
relative L2 0.0012684 against the saved production result (GPU replay exact).
System-wide GPU activity after GPU rounds was 89%; after ANE rounds 7%.
During 150 additional GPU-excluded calls samples were [0,7,7,7,7,7]%, near
the desktop baseline. Together with the all-ANE compute plan this supports
offload without sustained GPU work, but is not a direct ANE power counter.
The initial unrounded-input run is retained separately and must not be used
for its larger error value. Correct report:
`/path/to/storage/mioh-roi-ffn-ane-conv-chunk2048-trial/idle-replay-rounded.json`.

Decision: this partition successfully enables anticipated ANE placement, but
does not improve latency. Keep current GPU FFN and production pack unchanged.

## Channel-partition sweep with application stopped

Verified application worker processes absent before new trials. Same full
2560-token input, bf16-rounded, fp16 Core ML candidates; two warm-ups and five
samples including host pack/unpack. New candidates change only partition size.

| Channels per partition | CPU+NE median | Relative L2 vs production |
| --- | ---: | ---: |
| 1024 | 104.44 ms | 0.001453 |
| 2048 (alternating replay above) | 102.22 ms | 0.001268 |
| 4096 | 141.94 ms | 0.001033 |

4096 reduces convolution count to 12, versus 36 for 2048, but is slower.
Its nonconstant operations remain anticipated ANE operations. Thus fewer
partitions alone do not improve latency. 1024 also fails to beat 2048. The
current GPU FFN's ~30.3 ms remains much faster for this tested workload.
This does not identify hardware cache/transfer causes or prove every possible
ANE graph slower. No new full-video speed or quality assessment was performed.
New reports: `mioh-roi-ffn-ane-conv-chunk1024-trial/report.json` and
`mioh-roi-ffn-ane-conv-chunk4096-trial/report.json` under Project_HD.
