# Exploratory crossed-alignment EEG specification

Status: prospectively frozen for this exploratory extension on 2026-09-16, after
the primary partner-rate null result. This extension does not replace or reinterpret
Steps 7 or 8.

The analysis uses two alignments of the same participant's EEG and the same paired
events. They are not perception/production conditions or independent replications.

## Cohort

Start with the verified 4,747-row canonical table. Retain rows with strictly positive
`self_onset_s - other_offset_s`. Within EEG participant, task, run/source recording,
and `selected_other_ipu_id`, retain the self event with the smallest positive latency;
break exact ties by stable self-event ID. This gives 3,660 events from 30 participants
and 15 dyads. The ordered-event hash is
`ae88fd56a83cd52c8a20dbc9aa12da8e5a448063f2027beb4616f229fe6bef9c`
and the event-set hash is
`f4097f5a2f45c9b552bf412a87384630dec8452fdeed4b9ba618156cfa137389`.

The same rows and order are required at both alignments. No row may be silently
dropped after the cohort is frozen.

## Windows and occupancy

The self-onset window is `[-2, 0)` (128 samples at 64 Hz). The selected partner-offset
window is `[-1, 0)` (64 samples). Both exclude the anchor sample at `t=0`.

For each alignment, self-speech occupancy is the interval-union duration of all
positive-duration self-IPU annotations intersecting the half-open window, divided by
window duration. Rate-ineligible and zero-syllable IPUs remain in the union. Selected-
partner and any-partner occupancy are descriptive only. The offset-window sensitivity
flag means no annotated self IPU intersects the window; it is not a claim of silence.

## Models

At both alignments the full model is:

```text
EEG ~ self_rate + partner_rate
    + self_duration_s + partner_duration_s
    + latency + time_within_run + run
    + self_speech_occupancy
    + (1 | subject_id)
```

The conditional self-rate reduced model removes only `self_rate`. The conditional
partner-rate reduced model removes only `partner_rate`. `time_within_run` retains its
canonical self-onset definition. Continuous predictors use pooled `ddof=0` scaling on
the final 3,660-row cohort. Shared predictors use identical constants across
alignments; occupancy is alignment-specific. Numeric run is unscaled.

These effects are conditional on both exact selected-IPU durations and differ from
the separate Step 7 and Step 8 estimands.

## Inference and multiplicity

The four tests are onset/self-rate, onset/partner-rate, offset/self-rate, and
offset/partner-rate. Each uses the verified conditional partial-t reconstruction,
two-sided TFCE, BioSemi-64 adjacency, and its alignment-specific temporal adjacency.
Each test obtains its own sensor-time FWER map. Family p-values are
`min(1, 4 * p_map)`. Null maxima from different reduced models are not pooled.

One deterministic 5,000-capacity schedule with seed `2026091601` is shared across the
four tests. It uses participant-by-run circular shifts without crossing recordings and
is prefix-stable for 500, 1,000, and 5,000 targets. Every initial run is 500
permutations and preliminary; escalation is never automatic.

No alignment interaction, direct rate-difference contrast, or superiority-of-
alignment test belongs to this extension.

## Interpretation limitations

The selected partner offset is an IPU boundary, not necessarily a turn ending. Source
annotation files do not declare exhaustive coverage intervals and do not separately
label nonspeech vocalizations. Upstream annotation-to-EEG synchronization is inherited
from the canonical event construction rather than independently re-estimated here.

