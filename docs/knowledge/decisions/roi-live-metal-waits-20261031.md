# Live profiling without changing the runtime

2026-10-31. Attached Metal System Trace for20s to running v6 ROI process34045. No runtime/settings/input/output changes and no extra generation job. Independent stack sampling located330/1013 restoration-thread samples in linear MLX eval and608/1013 in explicit Metal completion wait. These are CPU call-position proportions, not GPU idle rates.

Second trace with no simultaneous sample: observed target GPU execution union14.959s in20.339s (73.55%); all-process active union15.937s; uncovered4.403s (21.65%). Target interval gaps median39.542us,max20.234ms. First trace with sample had57.51% target active and a2.436s max gap. Instrument overhead and different workload windows preclude attributing that difference solely to the profiler; do not report either as whole-export utilization or removable synchronization overhead.

Merge nested/overlapping Active metal-gpu-intervals; never sum raw durations. Uncovered intervals can include missing trace activity and profiling effects. Current max1024 is an adaptive ceiling, not proof the observed ROI canvas was1024. Evidence: root tmp/roi-live-waits-20261031 with raw traces, exported XML, analyzer, summaries and README.
