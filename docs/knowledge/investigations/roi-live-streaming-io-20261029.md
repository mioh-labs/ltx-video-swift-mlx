# Live ROI export: resource reload I/O

2026-10-29, M5 Pro48GiB, macOS27.2. Read-only observations of the user's
running export; no stop, restart, model move or configuration change.

Actual settings: v6 bf16/separate-LoRA pack, one lane, restoration batch30,
temporal overlap8, ROI512 maximum, LTX33-frame windows/hop24, three steps,
CFG1/STG1/rescale0.7. Memory-first streaming holds two current groups and
prefetches two more. No MXFP8 runtime is installed.

Four actual scene calls: total59.6/56.2/56.2/56.3 seconds; corresponding
denoise51.9/48.9/48.7/48.6, encode4.5/4.6/4.9/5.0, decode2.3/2.6/2.5/2.5.
This persists after the first call. A steady batch contributes22 new frames
because8 are retained as overlap: 22/56.2=0.391fps before other overhead.
Do not count every30-frame log as30 newly exported frames. Additional ROIs
add work. Window hop24 means start-step24, not24 frames of overlap; current
30-frame scenes only use one LTX window.

91 process/system samples over90.005 seconds: GPU system-wide Device
Utilization median81%, mean72%, range31...99%. Not process attribution or
Neural Accelerator occupancy. Swapins=0, Swapouts=0, Pageouts=0 during this
interval; existing swap~727MiB does not prove active swap slowdown. Memory
compression/decompression remains active. LTX footprint1.927...5.217GiB,
lifetime peak5.938GiB. LTX CPU~69.96% of one core, BasicVSR++~0.415%, native
helper~2.32%. Rusage time fields use Mach ticks: timebase125/3, not ns.

LTX process read-byte delta124,145,897,472 in90.005s (~1.285GiB/s). All12
pack metadata files have int8Group0 and total assetBytes26,135,907,712.
Three sweeps are78,407,723,136 bytes (73.023GiB); measured read rate predicts
~77.5GB per56.2-second call, close to three full sweeps. Correlation supports
resource reload overhead, but is not a load/inference stage-time breakdown.

An eight-second live stack sample catches CoreAI/MPS graph resolution ->
MPSGraphPackage.readResources -> ResourceStorage.read -> platform_memmove.
Temporary payload-*.bin files are mapped under internal /private/var/folders.
This is sampled evidence, not an exact wall-time percentage.

Project_HD disk5s1 is APFS over physical disk4s2, USB. Discarding the boot-
average row, four physical iostat samples show internal disk0 at
1409.98/2062.68/1505.34/1485.38 MB/s and Project_HD disk4 at
0.01/0.62/0.04/0.00 MB/s. These are whole-device aggregate I/O, different
from per-process read bytes. Command options must precede device names:
iostat -d -w 1 -c 5 disk0 disk4. Synthesized disk5 cannot be monitored.

Current repeated traffic is predominantly internal. Moving original packs
from Project_HD may improve initial/cache-miss loads, but does not remove
internal resource reconstruction/copies or guarantee a steady-state gain.
Next experiment should reduce reloads under bounded residency, without
changing resolution, steps, precision or ROI geometry. Do not enable
unlimited residency or modify this running export. Measure memory and swap
again in a separate controlled trial after stopping.

Artifacts: /path/to/storage/mioh-ane-pipeline-validation/
live-export-20261029-2023/samples.jsonl, summary.json, stack reports and
physical-disks.txt. App log timings read through accessibility. GPU power
sampling required sudo authentication and was unavailable; no prompt was
issued and no GPU power or ANE occupancy claim was made.
