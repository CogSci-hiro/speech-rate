# Cerebral Cortex epoch-construction trace — 2026-09-03

This trace was completed before implementing revised epoch extraction and without
inspecting rate-related EEG effects.

## Existing submitted path

The submitted workflow reads the saved per-run continuous files named
`preprocessing/<subject>/task-conversation/run-<run>/eeg_preprocessed_raw.fif`.
Those files were produced by selecting the 64 EEG channels, downsampling to 64 Hz,
filtering from 0.1 to 15 Hz, applying the precomputed ICA, interpolating the already
identified bad channels, and applying the average reference. Revision epoching must
consume these saved files and must not repeat or alter any of those operations.

The existing epoch code converts `self_ipu_onset` to an absolute sample as
`raw.first_samp + round(self_ipu_onset * raw.info["sfreq"])`, using NumPy's
deterministic nearest-even rounding. The submitted metadata `epoch_sample` agrees
with that conversion for all 4,747 canonical events with a maximum sample difference
of zero.

Existing epochs span `-2.0 <= t <= +0.5` at 64 Hz: 161 stored samples, including one
sample at `t = 0`. The confirmatory mask is reconstructed from stored coordinates as
`-2.0 <= t < 0`, giving exactly 128 samples. The `t = 0` sample is excluded from both
the confirmatory mask and the pre-onset detrend-fitting mask.

MNE's submitted construction applies linear detrending first and baseline correction
second. Thus the legacy replication performs a SciPy/MNE linear detrend over all 161
samples and then subtracts the channel-wise mean over the complete
`[-2.0, +0.5]` interval. MNE's default annotation rejection was technically enabled,
but the traced saved continuous files contain no annotations, so it rejected no
canonical event. No amplitude rejection dictionary or resampling was supplied during
epoch construction. The old path permitted recording-boundary drops; the revision
path instead fails closed before writing if any canonical epoch is out of bounds.

## Frozen-input coverage

The Step 3 canonical table maps one-to-one to 238 subject/task/run recording contexts.
All 238 source FIF files exist. Header-only inspection found one sampling frequency
(64 Hz), one channel count (64), one channel ordering with SHA-256
`b0fd4d69aaae1fe9d2f09f5f869e44fe7d320661dc08bfc6d13967f5eb896a8e`,
`first_samp = 0` throughout, no residual bad channels, and no annotations. All 4,747
canonical events are within the inclusive extraction bounds. The exact 238 source
paths, recording dimensions, event counts, annotation state, and input identities are
written to each protected run's `source_continuous_inventory.json` and provenance
manifest.

Thirty submitted legacy subject epoch files are available. Together they contain all
4,747 canonical event IDs in canonical subject order. They have 64 channels, 64-Hz
sampling, and 161 samples from -2.0 through +0.5 seconds. Regenerated legacy data are
compared numerically against the matching canonical rows during the protected legacy
development run. This comparison is transformation-only; it does not calculate or
inspect any predictor–EEG association.
