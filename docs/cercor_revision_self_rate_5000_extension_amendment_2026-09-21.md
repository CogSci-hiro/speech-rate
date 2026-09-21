# Cerebral Cortex revision: self-rate 5,000-permutation extension amendment

Date: 2026-09-21  
Timing: after the successful 500-permutation stages and before any extension  
Scientific specifications changed: no

## Fixed execution plan

The following five existing self-rate EEG analyses will run sequentially to a
fixed total of 5,000 permutations, in this order:

1. early-baseline preprocessing sensitivity;
2. strictly pre-onset detrending sensitivity;
3. duration-omitted sensitivity;
4. within-/between-speaker self-rate analysis; and
5. previous-speech-adjusted prospective-specificity analysis.

Every analysis will run regardless of earlier extension results. The existing
500 records are retained exactly. A target-specific 1,000-permutation summary is
an automatic reporting milestone and is not a stopping gate; execution then
continues to 5,000. The original inferential families are unchanged. In
particular, the two newer production analyses retain
`p_family = min(1, 2 * p_map)` and no five-test family is introduced.

The extension changes Monte Carlo precision only. Preprocessing and duration
sensitivities retain their original roles, and the within-/between-speaker and
prospective-specificity analyses remain exploratory.

## Frozen scientific and execution invariants

All models retain their completed-500 cohort, event order, response data,
predictors, centering/scaling constants, formulas, random intercept, REML fit,
optimizer sequence, acceptance rules, response units and numerical scaling.
Inference retains participant-by-run uniform cyclic shifts, global-identity
exclusion, one shared row map over the complete 64-channel by 128-sample
strictly pre-onset domain (`-2 <= t < 0`), two-sided TFCE, the frozen adjacency,
and plus-one corrected p-values.

Execution uses one analysis at a time, batch size five, at most five permutation
workers, and one BLAS/OpenMP thread per worker. Checkpoints remain atomic. The
successful 500 summaries and manifests are immutable historical artifacts.
Target-specific 1,000 and 5,000 summaries and maps must not be labelled complete
until the corresponding checkpoint prefix is complete.

The two preprocessing sensitivities retain seed `2026090321`. The
duration-omitted, within-/between-speaker, and prospective-specificity analyses
retain seeds `2026090328`, `2026091801`, and `2026091802`, respectively. The
existing 5,000-capacity schedules are reused; no schedule is regenerated in
place and no completed mapping or null maximum may change.

The 15 completed leave-one-dyad-out observed-model refits are not rerun. No
primary Step 7, behavioural, partner-rate, crossed-alignment, direct-contrast,
nested-F, variance-partition, exclusion, figure, or manuscript task is part of
this amendment.

## Qualified 500-permutation parents

The read-only qualification found five successful complete manifests, matching
all recorded output hashes. Each checkpoint has exactly 500 finite leading null
maxima in a 5,000-slot vector and no finite values after that prefix.

| Analysis | Source commit | Master schedule SHA-256 | 500-prefix null-maxima SHA-256 |
|---|---|---|---|
| Early baseline | `c5702c6f33c1339d25346133ab05a008e23a092a` | `39437febcfaec9ad39e13fb3713d48c745ce8951d6db11cea707bf7140dc8a56` | `7fce6dc505d80b4e8f9dde8dd8df9cba623ceb538d651b1e86418661fafd83d6` |
| Pre-onset detrending | `c5702c6f33c1339d25346133ab05a008e23a092a` | `39437febcfaec9ad39e13fb3713d48c745ce8951d6db11cea707bf7140dc8a56` | `477e5e18b314c4032b14006b37fce9f27ab789b2ef4c8620cf65b40691cb3934` |
| Duration omitted | `ef5a4269086114332e692e75237f183cfb43ecfd` | `796b3e5650c6061a951d8aca3d405672919b033ad60d4cd91f66110774e142e9` | `5bc51c9854188636fb4c5bd13dd20034e86b53fb43c753e030948c493af2b029` |
| Within-between | `ef5a4269086114332e692e75237f183cfb43ecfd` | `4109b24d4ad166547181ef86b5b4e6db63ee26ae89d6922f76e15e780e0891f5` | `aa2bbe93281f2e50392984d555ad0353f0e308171bd246870dd37a7438977246` |
| Prospective specificity | `ef5a4269086114332e692e75237f183cfb43ecfd` | `7b64819a62a67eb95d22350bdd38941ade49d32df3609c23dadbd07c6082958e` | `36a6c45b00558860d76abef4aa51f71a853aeaae157fc762520b7e29a1371102` |

The preprocessing master schedule also regenerated with byte-identical first
1,000 row maps and offsets relative to the historical intermediate schedule.
The qualified sensitivity epoch producers retain their recorded dirty-worktree
provenance limitation; their artifact hashes and relevant frozen settings match,
so this amendment does not relabel or regenerate them.
