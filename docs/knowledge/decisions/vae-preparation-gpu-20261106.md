---
okf_version: "0.1"
---

# VAE preparation GPU trial: further ~3–4% time reduction, higher encoder peak

M5 Pro48GB/macOS27.2; synthetic121/internal512 ROI only, source media not
viewed. Existing model weights, BF16, convolution sum order unchanged.
Previous fast Attention remains active and its original~0.26% final-output
L2 discrepancy is inherited, not removed by this change.

Selected combination:
- LTX_ENCODER_IMPLICIT_PADDING_GPU=1: native conv2d padding1 instead of
  explicit spatial zero array. Causal temporal halo stays the same.
- LTX_PRUNA_PREPARE_GPU=1: MLXFast kernel combines BCTHW->BTHWC, temporal
  edge replication and spatial zeros. Uses actual input strides and32x32
  shared-memory transpose tiles unless channels are already contiguous.
  Stays on the MLX stream; no external Metal queue/wait.
Defaults remain off. Encoder prepare kernel, chunking and tap fusion are
NOT enabled by the installed wrapper.

Full pipeline medians after warmup,3 calls per case:
reference7.122s; encoder implicit7.048s; GPU preparation both6.930s;
encoder implicit+Pruna preparation6.916s (17.50fps),~2.9% less time.
Reverse-order medians: selected6.926s; Pruna preparation only7.069s;
reference7.215s (~4.0% less time for selected). Do not manufacture a single
more precise percentage from these passes.

All final outputs in both passes byte-match previous fast Attention:
093e7de7a684c3970ba4a351b84d618b18a54750e1dc3236e099befaf30e3efe.
This is synthetic validation, not real-media visual assessment.

Memory tradeoff: encoder-only MLX active allocation peak16.247 ->18.683GB,
~2.436GB higher. Not whole-process physical RAM including allocator cache.
No new packed weight cache. Setting encoder implicit flag0 retains just
Pruna preparation; reverse pass shows~2% benefit and avoids that encoder
peak increase. Selected pack is explicitly a speed-first optional trial.

Rejected cases (encoder medians with1GiB cache):
- Reference4.012s; implicit3.875s, exact.
- Implicit+chunk8:4.574s, latent L2~0.188%, peak7.334GB.
- Implicit+chunk32:5.298s, exact, peak9.108GB.
- Explicit+chunk16:5.312s, exact, peak8.457GB.
- Tap/bias/residual sum compile:4.393s, exact, peak21.709GB;
  with implicit4.293s, peak23.638GB.
- Encoder prepare kernel3.888s, exact, peak18.716GB;
  combined with implicit3.935s, exact.
Chunk8 crosses the vendored Winograd input-size threshold at the deepest
16x16 stage; correct causal halos alone do not ensure backend numerical
identity. Chunking also repeats transforms/synchronization and was slower.

The first standalone run used the large default cache and produced a42.4s
baseline outlier while host swap usage was~9.4GiB. Aborted our own process,
retained aborted-unbounded logs, set standalone benchmark cache limit1GiB
to match the dedicated pipeline, and repeated all comparisons. The actual
pipeline already used1GiB; no production memory setting was changed.
Earlier resident benchmarks with a large cache are different conditions.

Two targeted tests pass. Copy tests cover48 combinations of C3/48/128,
F1/9, two physical layouts, causal/noncausal, spatial padding on/off and
verify UInt16 bit equality; convolution boundaries/cache/residual scopes
also pass. Installed pack smoke7.582s matches candidate hash (first request,
not a steady benchmark). Source/runtime PC backup hashes verified.

Optional pack:
/path/to/storage/mioh-models/mioh-dedicated-dit-v8-pruna-gpu-fast-prepare.
Original sibling v8-Pruna directory is required for relative weight/constants
links. App selection unchanged. Previous fast-attention pack is retained.
Artifacts/source/runtime PC backups:
mioh/tmp/encoder-padding-gpu-20261106/.
Japanese report: worktree docs/ane/2026-11-06-vae-prepare-gpu-ja.md.
Runtime backup omits shared model weights. Detection, guide creation,
1080p composition and video IO excluded; no1080p30 result.

Unimplemented memory follow-up: loadVideoVAEOnly eagerly constructs and
evaluates the standard decoder even for a Pruna session. The original
checkpoint's decoder tensors total814,338,144 bytes. encodeVideoLatents
currently reads its statistics via that decoder. A future encoder-only
loader needs a real separate statistics contract, not a zero-weight decoder
placeholder that could silently be used for decoding. No loader changes
were made in this trial.
