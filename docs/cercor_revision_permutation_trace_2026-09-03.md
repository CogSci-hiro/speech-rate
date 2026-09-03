# Cerebral Cortex permutation implementation trace — 2026-09-03

This read-only trace was completed before implementing the Step 5 backend. No study
EEG samples or study predictors were loaded, and no behavioural or EEG model was fit.

## Existing Python entry points

The command dispatcher in `src/rate/cli/main.py` exposes two relevant submitted
inference commands:

- `lmeeeg-group-stats`, implemented by
  `src/rate/cli/commands/lmeeeg_group_stats.py`, fits the pooled lmeEEG model and
  calls the installed package's public `lmeeeg.permute_fixed_effect` function.
- `lmeeeg-nested-group-stats`, implemented by
  `src/rate/cli/commands/lmeeeg_nested_group_stats.py`, expects
  `lmeeeg.api.infer.permute_fixed_block`. The installed lmeeeg 0.3.4 package does
  not provide that function, so this command stops with an import error before
  inference.

`src/rate/stats/mne_cluster.py` is a separate group-level wrapper around
`mne.stats.spatio_temporal_cluster_1samp_test`. It sign-flips already estimated
participant maps and is not an event-level reduced-model residual permutation.

`src/rate/lmeeeg/similarity.py` contains another separate refit-permutation path.
It circularly shifts predictor columns within configured groups, not reduced-model
response residuals, and therefore is not a valid implementation of the frozen Step 5
method.

## Existing R entry points

The Snakemake rules in `workflow/rules/stats.smk` call:

- `workflow/scripts/preprocess.R` for event preprocessing and an empty legacy null
  summary;
- `workflow/scripts/fit_lmeeeg.R` for behavioural full/reduced `lmerTest::lmer`
  fits and likelihood-ratio comparisons; and
- `workflow/scripts/build_behavioural_residuals.R` for in-sample behavioural
  predictions and residual exports.

None of these R scripts implements the event-level EEG permutation. The production
EEG permutation route is Python/lmeeeg. The inspected environment has R 4.5.3,
lme4 2.0.1, lmerTest 3.2.1, dplyr 1.2.1, and readr 2.2.0, but R is not required by
the intended Step 5 production path.

## What the submitted Python implementation permuted

The installed environment uses Python 3.13.12 and lmeeeg 0.3.4 from
`/opt/miniconda3/lib/python3.13/site-packages/lmeeeg`.

For max-statistic correction, lmeeeg 0.3.4 draws an unrestricted permutation of all
rows of the complete fixed design matrix, fits OLS to unchanged marginal EEG, and
stores the maximum absolute target t statistic. It does not preserve participant or
run blocks.

For cluster and TFCE correction, lmeeeg first removes all fixed-effect columns other
than the tested column from both the marginal EEG and the tested design column using
Moore–Penrose projections. It then applies an unrestricted random row permutation
within the single grouping factor represented in the fitted model. In this project
that grouping factor is participant. It does not create participant-by-run blocks,
does not chronologically order rows, and does not use circular shifts.

One row index is applied to the complete flattened channel-by-time response in each
cluster/TFCE iteration, so those paths do preserve a shared feature-wide mapping.
The max-statistic path similarly uses one shuffled design matrix for all features.

## Residual and fitted-value definitions

`lmeeeg.fit_lmm_mass_univariate` fits one statsmodels random-intercept MixedLM per
feature with REML. It subtracts the fitted participant random-intercept contribution
(empirical conditional/BLUP contribution) from the observed feature to form what the
package calls `marginal_eeg`. It then fits fixed-effect OLS maps to that marginalized
response.

Cluster/TFCE inference projects fixed nuisance columns out of this marginalized
response. Its permuted object is therefore a fixed-effect-residualized version of
random-intercept-marginalized EEG. It does not expose or preserve a complete reduced
mixed-model fitted value, does not explicitly form conditional or marginal
`fitted_reduced + P(residual_reduced)`, and does not refit the frozen full mixed model
to a reconstructed response. The existing max-statistic path does not use reduced
model residuals at all.

## Statistics and corrected p-values

The cluster/TFCE paths compute a partial-regression t map after residualizing the
tested column and response against the other fixed columns. Cluster inference uses
MNE's private `_find_clusters`, stores the largest absolute cluster statistic per
permutation, and assigns cluster p-values with
`(1 + count(null >= abs(observed_cluster_stat))) / (B + 1)`.

TFCE uses the same private MNE function with a TFCE threshold dictionary, stores the
maximum absolute TFCE score per permutation, and computes each corrected map value
with `(1 + count(null_max >= abs(observed_tfce))) / (B + 1)`. This tail handling is
appropriate for the existing two-sided t-map route. The nested positive-tail F path
cannot run because `permute_fixed_block` is unavailable. The separate
`rate.stats.mne_cluster` wrapper delegates sign-flip enumeration and p-values to the
public MNE one-sample cluster function.

## Production API limitation

The installed public API is
`permute_fixed_effect(fit_result, effect, correction, n_permutations, seed, tail,
threshold, adjacency, verbose)`. It accepts neither an explicit row permutation nor
a reconstructed response. Its fit API can accept a new EEG response cube, so an
external verified wrapper can refit reconstructed synthetic responses, but the
existing inference API cannot be configured to perform the frozen Step 5 algorithm.
The installed package also supports only one random-intercept grouping factor in this
path. The revision protocol already describes the EEG estimator as this participant
random-intercept approximation, so that estimator limitation is documented rather
than silently upgraded to a fuller mixed model.

## Frozen-definition conflict found during the trace

The Step 5 instruction requires each movable block's offset to be sampled uniformly
from `0, ..., n-1`, permits individual zero offsets, and excludes only a schedule in
which every movable block has offset zero. The committed protocol and configuration
instead require a nonzero middle-half offset from `ceil(n/4)` through
`floor(3n/4)` for every movable block. Specifically, see
`docs/cercor_revision_analysis_protocol_2026-09-03.md` section 4 and
`config/cercor_revision_2026.yaml` under
`inference.permutation_scheme.admissible_shift_rule`.

These rules generate different null schedules and are scientifically material. The
current configuration fingerprint
`d7082225dc85c8b88b59e2d33a392efb2e8380634d4860215876752706b27759`
therefore cannot truthfully identify an implementation using the Step 5 uniform rule.
Implementation must pause until a controlled amendment selects one definition and
updates the protocol, configuration, fingerprint validation, and relevant tests.
