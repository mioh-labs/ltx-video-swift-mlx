---
title: Bounded function residency versus model-handle retention
date: 2026-10-29
---

Artifacts: `/path/to/storage/mioh-ane-pipeline-validation/model-retention-20261029`
and `retained-groups-20261029-ab` in the same parent.

Retaining AIModel wrappers while repeatedly calling loadFunction is rejected:
three groups over nine calls reached 15.43 GiB physical peak and 21.15 GiB
Metal allocation. Retaining the actual InferenceFunctions reuses their GPU
resources instead.

Opt-in LTX_ROI_RETAIN_GROUPS=2 pins groups 0/4, streams one current and one
prefetched group (at most four functions). Identical neutral 512px/33-frame/
3-step CFG1/STG1/rescale0.7 server requests gave warm 57.18→48.82 s, 14.6%
faster. Outputs were byte-identical. Physical lifetime peak rose from 4.82
to 6.07 GiB, so equal function count is not equal workspace memory. Default
remains zero. Actual input-shape changes evict the cache; system memory
warning/critical events also evict and disable caching until normal pressure.
Build passes. The A/B preceded these extra eviction guards and used fixed shapes.
No installed app/runtime was replaced for these experiments.
