# Cerebral Cortex major-revision analysis protocol

**Protocol ID:** `cercor_revision_2026`

**Frozen:** 2026-09-03

**Status:** result-independent specification; no revised analyses have been run

**Companion configuration:** `config/cercor_revision_2026.yaml`

This document prospectively fixes the analysis choices for the Cerebral Cortex major revision. The submitted-analysis configuration and outputs remain immutable. Revised work must write only beneath the revision namespace `cercor_revision_2026`, and development or smoke-test outputs must never be reported as scientific results.

## 1. Analysis population and event definition

The common analysis sample is fixed at 4,747 matched observations from 30 participants in 15 dyads. The complete analysed DUET dataset contains 32 participants, but only 30 contribute matched self-other events to these analyses.

The event definition is the one implemented in the repository:

- minimum IPU duration: 0.300 s;
- minimum syllable count: 3;
- the candidate partner IPU must come from the other speaker in the same dyad, run, and task;
- the partner offset must lie within plus or minus 1.000 s of self onset;
- select the eligible candidate whose offset is nearest to self onset;
- `latency = self onset - partner offset`;
- positive latency means the selected partner finished before self onset;
- negative latency means the selected partner overlaps self onset.

The observed latency subsets are fixed descriptive counts: 3,675 positive-latency trials, 1,070 negative-latency trials, and 2 zero-latency trials.

Stable `event_id` values are the row key. All primary self-rate, other-rate, joint, direct-contrast, nested, and variance-partition models must use the identical ordered set of 4,747 common-case event IDs. Every permutation within an analysis must preserve those rows and the effective sample size. The positive-latency control has its prespecified 3,675-row subset and must likewise retain an invariant ordered event set across its permutations.

The repository does not document the upstream pause rule used to create IPU annotations. Until that provenance is supplied, methods text must describe the implemented duration/syllable thresholds and avoid asserting an unverified pause threshold. Calling syllables divided by IPU duration “articulation rate” is conditional on confirming that speech-free pauses were excluded when the annotations were constructed.

## 2. EEG time windows and continuous input

The saved continuous FIF files produced by the submitted continuous preprocessing are the input boundary. They are already sampled at 64 Hz and filtered from 0.1 to 15 Hz. Continuous preprocessing is not repeated or changed in this revision step.

Epochs must contain `-2.0 <= t <= +0.5` s for visualization. Confirmatory anticipatory inference is restricted to `-2.0 <= t < 0` s. At 64 Hz this is expected to comprise 128 pre-onset samples; implementation must derive the mask from the stored time vector and assert that every selected time is strictly negative. The sample at speech onset and all samples after it are excluded from confirmatory pre-speech inference.

The `t >= 0` interval is a separate descriptive/exploratory articulation-and-feedback interval and cannot support claims about anticipatory preparation.

## 3. Epoch-correction variants and output isolation

The stable variant IDs, directories, and filenames are:

| Role | Variant ID | Directory beneath revision output root | Epoch filename |
|---|---|---|---|
| Primary revised | `primary_no_epoch_correction` | `epochs/primary_no_epoch_correction/` | `epochs-self_onset_primary_no_epoch_correction.fif` |
| Sensitivity A | `sensitivity_early_baseline` | `epochs/sensitivity_early_baseline/` | `epochs-self_onset_sensitivity_early_baseline.fif` |
| Sensitivity B | `sensitivity_preonset_detrend` | `epochs/sensitivity_preonset_detrend/` | `epochs-self_onset_sensitivity_preonset_detrend.fif` |
| Legacy replication | `legacy_whole_epoch_correction` | `epochs/legacy_whole_epoch_correction/` | `epochs-self_onset_legacy_whole_epoch_correction.fif` |

All derived statistics and figures must repeat the variant ID in their path or filename. Nothing may write to the submitted output paths.

### Primary revised pipeline

No epoch-wise baseline correction and no epoch-wise detrending are applied. The continuous data are already high-pass filtered at 0.1 Hz, and natural conversation provides no reliably neutral trial-specific prestimulus baseline. Confirmatory inference uses only `t < 0`.

### Sensitivity A: early pre-onset baseline

No epoch-wise detrending is applied. Subtract the channel-wise mean over `-2.0 <= t <= -1.5` s from each epoch. Confirmatory inference uses only `t < 0`. This interval avoids future-data leakage but can contain natural conversational activity, so it is a sensitivity analysis rather than an unquestionably neutral baseline.

### Sensitivity B: pre-onset-only linear detrending

For each epoch and channel, fit an intercept and linear time term using only samples with `t < 0`, then subtract the fitted line from every sample in that epoch. No `t >= 0` sample may contribute to estimating the trend. No baseline correction is applied. Confirmatory inference uses only `t < 0`.

### Legacy replication

Reproduce whole-epoch linear detrending and baseline correction over `-2.0 <= t <= +0.5` s only in the explicitly labelled legacy namespace. This is not a definitive revised analysis because post-onset activity contributes to transforming pre-onset samples.

## 4. Statistical inference and exchangeability

Primary coefficient, nested, direct-contrast, and prespecified control tests must not freely shuffle individual trials within participant.

The implementation target is a nuisance-aware reduced-model/Freedman-Lane-style procedure. For each tested coefficient or block, fit the reduced model, retain its fitted values, and circularly shift the complete event-level residual vectors within participant by run. Events are ordered by `self_ipu_onset`, with `event_id` as the deterministic tie-breaker. One shift is drawn independently for each participant-run and permutation, but that run-specific shift is applied identically to all sensor-time features of an event. This preserves local ordering and ensures overlapping epochs are not shuffled independently.

#### Amendment — 2026-09-03

This rule was amended before any revised scientific model was fit or revised scientific
result was inspected. Backend review identified that the earlier middle-half shift
restriction is not closed under composition and does not form the complete cyclic
transformation group. Uniform sampling over the direct product of the within-block
cyclic groups provides the clearer randomization-test interpretation. Allowing zero
shifts in individual blocks is necessary for uniform group sampling. The globally
unchanged transformation remains represented by the separately calculated observed
statistic and is not counted as a permutation. This methodological change was not
motivated by observed scientific results.

For a participant-run with `n > 1` selected events, sample the circular offset
uniformly from the complete set `0, ..., n-1`. Individual movable blocks may receive
offset zero. A participant-run with one event remains fixed and is explicitly
recorded. Exclude only the globally unchanged transformation in which every movable
block receives offset zero. Global schedules must be unique within a permutation run;
detected duplicates are redrawn deterministically from the seeded generator. No row
may move between participants or runs.

The resulting transformation space is the direct product of the within-block cyclic
groups with the global identity removed from the counted permutation schedule. The
schedule depends only on the configured seed and canonical row/block identity; it
must not depend on EEG values, predictor values, preprocessing variant, or observed
statistics.

Permuted outcomes are constructed by adding the shifted residual vector to the corresponding reduced-model fitted value. The same ordered selected rows, design matrix, nuisance fit, missingness mask, and sample size are used in every null iteration. The implementation must fail closed if an iteration changes row identity, introduces a non-finite value, changes effective N, shifts individual sensor-time features separately, or violates the participant-run grouping.

Before scientific use, the construction must be verified mathematically, against the installed lmeEEG API, and with synthetic tests to show that it:

1. preserves the intended nuisance effects;
2. preserves row identity and sample size;
3. introduces no missing observations;
4. applies one event-level shift to every sensor-time feature belonging to that event;
5. keeps overlapping/neighboring epochs together under the run-wise circular transformation; and
6. generates the intended null for the tested coefficient or model block.

The current lmeEEG permutation API does not expose this constrained residual-shift scheme, so a verified wrapper/backend extension is required. If circular residual shifting is not defensible for the installed estimator or the observed run structure, implementation must stop and propose a valid nuisance-aware temporal-block alternative for author approval. Ordinary trial shuffling is not an allowed fallback.

Coefficient tests are two-sided. Nested F tests use the positive tail because F is non-negative. TFCE is applied over the complete pre-onset sensor-by-time space, using the existing sensor adjacency only after its channel identity and ordering are verified. Family-wise error is controlled at alpha 0.05 separately for each prespecified scientific contrast.

Permutation stages are fixed as follows:

- smoke/development: 25 permutations, seed namespace beginning at `202609031`; outputs labelled `development_only` and never reported;
- intermediate validation: 1,000 permutations, seed namespace beginning at `202609032`;
- definitive reporting: 5,000 permutations, seed namespace beginning at `202609033`.

The companion configuration assigns a fixed contrast-specific seed within each namespace. Permutation counts cannot be changed in response to significance. If a later benchmark estimates more than 48 hours for one 5,000-permutation contrast, stop and report the estimate before requesting any reduction.

## 5. Behavioural convergence model

### Behavioural inference-controls amendment — 2026-09-03

This controlled amendment was made before any behavioural study-model execution or
inspection of revised scientific results. It resolves implementation omissions in
the frozen behavioural specification and was not informed by results. The previously
requested standalone adjacent-rate and lag-2 comparisons are withdrawn because they
conflicted with the already frozen joint local-specificity model. Only the 4,747-row
primary adjacent-rate model and the 4,642-row joint specificity model defined below
may be fitted.

Fit each model first with `bobyqa`, `maxfun = 200000`, and derivatives enabled. If
that primary fit fails the convergence requirements below, retry with `nloptwrap`
and `maxeval = 200000`. If both optimizers converge, retain `bobyqa` unless the
absolute log-likelihood difference exceeds `1e-4` or a focal coefficient differs by
more than `1e-4 * (1 + abs(coefficient))`. Material disagreement requires stopping;
the more favourable result must not be selected. Apply the frozen random-effect
simplification sequence only after both optimizers fail or the model remains
singular.

A fit is accepted only when its optimizer convergence code is zero, no lme4
convergence warning remains, all estimates and its likelihood are finite, its
maximum absolute scaled gradient is at most `0.002`, its Hessian is finite and
positive definite, and the ratio of the minimum to maximum Hessian eigenvalue is at
least `1e-6`. Record the raw optimizer, gradient, Hessian, eigenvalue, and likelihood
diagnostics. Assess singularity using `lme4::isSingular(model, tol = 1e-4)` and
follow only the frozen simplification sequence when singular.

The confirmatory inference remains the maximum-likelihood likelihood-ratio test on
identical rows with identical nuisance effects and random-effects structure. The
reduced model removes only the tested fixed effect and retains its corresponding
random slope. Report likelihood-ratio chi-square, one degree of freedom, and its
p-value; this is the decision-gate result. Complete coefficient tables use
`lmerTest` Satterthwaite denominator degrees of freedom and p-values and are labelled
as supporting coefficient-level inference, not the confirmatory test. Profile-
likelihood intervals and the frozen parametric-bootstrap fallback remain unchanged.

Diagnostics are warnings only and cannot trigger observation deletion or unplanned
model selection. Store residual-versus-fitted summaries, standardized residuals,
Q-Q data, residual skewness and excess kurtosis, design condition number, VIF/GVIF,
participant Cook's distances and DFBETAs, and leave-one-participant-out focal
coefficients. Flag any absolute standardized residual above 5, more than 1% above 3,
absolute skewness above 1, excess kurtosis above 3, condition number above 30
(severe above 100), VIF above 5 (severe above 10), Cook's distance above `4/30`,
absolute DFBETA above `2/sqrt(30)`, and any leave-one-participant-out sign reversal
or focal-coefficient change above 50%. Influential observations are never removed.

The primary behavioural model uses the 4,747 common-case observations. For responding participant `i`, calculate their trial-weighted mean partner rate across these observations, `mean_other_i`. Define the grand mean as the unweighted mean of the 30 participant-specific means. Then define:

```text
other_rate_within  = other_rate - mean_other_i
other_rate_between = mean_other_i - grand_mean_of_participant_means
```

The unstandardised primary formula is:

```text
self_rate ~ other_rate_within + other_rate_between + latency
          + time_within_run + run
          + (1 | subject_id) + (0 + other_rate_within | subject_id)
          + (1 | dyad_id)
```

`run` is numeric progression, not a categorical factor. The participant intercept and slope are specified as uncorrelated. Fit with maximum likelihood for nested fixed-effect comparisons. The focal local-adaptation test compares this model with an otherwise identical model omitting `other_rate_within`. Report the unstandardised slope in change in self syllables/s per 1 syllable/s within-participant increase in partner rate, a 95% profile-likelihood confidence interval, the likelihood-ratio test, Nakagawa marginal R2, and incremental marginal R2 (full minus reduced). Report a standardised coefficient from a labelled refit in which the outcome and focal within-participant predictor are pooled z-scores over the same rows.

Because `self_rate = syllable_count / duration_s`, self-IPU `duration_s` is excluded from the primary behavioural model. The submitted duration-adjusted fixed-effects specification is refitted on the same common rows as a labelled sensitivity analysis.

If the requested slope model is singular or non-identifiable, use this prespecified simplification sequence and report diagnostics at every step:

1. uncorrelated participant intercept/slope plus dyad intercept, as above;
2. participant intercept plus dyad intercept, dropping only the unsupported participant slope;
3. participant intercept alone only if the dyad variance is also estimated at the boundary.

The fixed-effect test may not be interpreted without reporting convergence, gradient/Hessian warnings, singularity, and estimated random-effect variances. If profile confidence intervals fail computationally after the supported random structure is established, use a 2,000-replicate parametric bootstrap with seed `2026090341` and record the fallback.

### Prespecified local-specificity control

#### Amendment — 2026-09-03

This definition was amended before examining any revised scientific result. The reviewer requested a non-adjacent partner-IPU control. The earlier completion-ranked definition selected the second-most-recent completed IPU, which changed the effective sequence lag for trials whose selected adjacent partner IPU overlapped self onset. The amended definition below maintains one consistent sequence-relative lag for all trials.

For each response event, locate its selected adjacent partner IPU. Within the same partner speaker, dyad, task, and run, order all partner IPUs meeting the canonical 0.300-s and three-syllable thresholds by onset, then offset, then stable annotation/event identifier. `other_rate_lag2` is the rate of the eligible partner IPU immediately preceding the selected adjacent IPU in that ordered partner sequence. The search never crosses speaker, dyad, task, or run boundaries, never reuses the selected adjacent IPU, and imposes no additional plus-or-minus-one-second window on the lag-2 candidate.

The candidate must end strictly before self onset. If the sequence predecessor does not satisfy `lag2_partner_offset < self_onset`, `other_rate_lag2` is unavailable for that trial and the violation is recorded rather than silently accepted. Availability, missingness, and predecessor-timing violations are reported overall and by selected-event latency class. A predictor-only audit compares the identifiers selected by the earlier and amended algorithms without fitting a model or inspecting an outcome association.

This control uses only common-case rows with a defined `other_rate_lag2`; its event IDs and attrition are recorded before outcome fitting. Construct within- and between-participant components for `other_rate_lag2` using the same centering rules as above. The full specificity model contains immediate `other_rate_within` and `other_rate_between`, lag-2 within and between terms, the same nuisance covariates, and the maximally supported prespecified random structure. Test the immediate `other_rate_within` term against an otherwise identical reduced model. This tests whether immediate local partner rate explains self rate beyond a non-adjacent completed partner IPU.

The joint model is fitted to the 4,642 lag-2-complete rows as:

```text
self_rate ~ other_rate_within + other_rate_between
          + other_rate_lag2_within + other_rate_lag2_between
          + latency + time_within_run + run
          + (1 | subject_id) + (0 + other_rate_within | subject_id)
          + (1 | dyad_id)
```

No standalone adjacent-rate or lag-2 model is permitted. Report incremental
Nakagawa marginal R2 for the primary adjacent within-speaker term and for that same
term conditional on lag-2 in the joint model, each using full minus reduced models
with identical rows and random-effects structure.

## 6. EEG model specification

### Self-rate EEG inference amendment — 2026-09-03

This controlled amendment was made before any corrected study-EEG analysis or
inspection of a corrected EEG result. It resolves the explicitly pending sensor
adjacency, exact model, TFCE, map-representation, component, decision-gate, and
stationarity-diagnostic choices, including the previous `0.01` versus `0.2` TFCE
step conflict. Sensor adjacency was selected from the acquisition-system template
independently of EEG results. The TFCE powers follow the canonical TFCE definition,
and step `0.2` was chosen prospectively to match the validated backend. No choice in
this amendment was informed by study EEG results.

### EEG numerical-fitting amendment — 2026-09-06

The original frozen reduced-model fit in volts produced one reproducible numerical
nonconvergence among the 8,192 sensor-by-time features. No focal full-model, TFCE,
or permutation result was available when this controlled amendment was specified.
Statsmodels' raw boundary warning compares a covariance against the absolute
threshold `0.01`; it was therefore uninformative when covariance was expressed in
volts squared and must not be interpreted as evidence that participant variance is
scientifically negligible. This amendment is numerical only and was not informed
by a focal scientific result. Event selection, predictors, formulas, random
effects, permutation mappings, TFCE settings, and decision rules remain unchanged.

The saved EEG input remains identified and hashed in volts. Immediately before
every reduced or full model fit, multiply the complete response by exactly `1e6`
and fit internally in microvolts. Apply the same conversion to the observed
response and every fitted-value-plus-shifted-residual permutation reconstruction.
Convert beta, standard error, fitted values, and residuals back to volts wherever
the existing output contract requires volts. Do not rescale t statistics, TFCE
values, or corrected p-values.

Each feature uses REML with the existing square-root covariance parameterization
and the deterministic optimizer sequence `lbfgs`, `bfgs`, then `cg`. Each attempt
uses `maxiter = 2000`, `disp = false`, and `full_output = true`. Stop at the first
converged optimizer; otherwise pass the preceding attempt's final parameters to the
next optimizer following Statsmodels' sequential-optimizer path. Record every
attempt, its convergence status, iteration history and warnings, and the final
selected optimizer. Optimizer choice must not depend on coefficient magnitude,
significance, or the focal effect. If all three optimizers fail for any feature,
the entire gate fails as before.

For boundary assessment, record random-intercept and residual variances in
microvolts squared and the scale-invariant ICC,
`random_variance / (random_variance + residual_variance)`, together with covariance
singularity and Hessian diagnostics. Count Statsmodels' raw boundary warnings but
label them as unit-dependent. Boundary warnings alone are diagnostic. Optimizer
nonconvergence, non-finite results, failed reconstruction, or unusable covariance
remain hard failures. No OLS fallback, random-intercept removal, feature dropping,
statistic interpolation, or formula change is permitted.

At every channel and negative-time sample, the primary full model is:

```text
EEG ~ self_rate + latency + duration_s + time_within_run + run
    + (1 | subject_id)
```

The reduced model is:

```text
EEG ~ latency + duration_s + time_within_run + run
    + (1 | subject_id)
```

`self_rate` is the upcoming self-IPU rate in syllables/second; `duration_s` is that
IPU's duration in seconds; `latency` is partner-offset-to-self-onset latency in
seconds, retaining negative values; and `time_within_run` and numeric `run` retain
their frozen definitions. All fixed continuous predictors use pooled `ddof=0`
standardisation over the 4,747-row common sample; numeric `run` remains
unstandardised. EEG remains stored and reported in volts and is fit internally in
microvolts under the numerical-fitting amendment. The model uses the documented
participant random-intercept lmeEEG approximation, and the tested statistic is the partial t
statistic for standardised `self_rate`. The duration-omitted sensitivity is not part
of this step.

Use MNE's packaged `biosemi64` adjacency template, matched bijectively and reordered
to the exact frozen epoch channel order after case-folding and removal of
non-alphanumeric formatting characters only. Require exact channel-set equality, a
symmetric binary zero-diagonal matrix, no isolated sensors, and one connected sensor
graph. Do not drop or substitute channels or derive adjacency from EEG results. At
the amendment, MNE 1.11.0 matched all 64 channels without renaming or reordering;
the zero-diagonal dense-uint8 C-order matrix hash was
`c34d58a54a55adf389124cda599272c7af51d9a9e40b8434799b3444ec3e7da0`, with
211 undirected edges and degree counts 3:3, 4:4, 5:11, 6:6, 7:14, and 8:26.
Record the runtime version, identity, mapping, hash, edge count, and degrees.

Temporal adjacency connects only consecutive samples on the monotonically
increasing 128-sample `-2 <= t < 0` grid, without first-to-last wrapping. Combined
nodes are adjacent only for neighboring sensors at the same time or the same sensor
at consecutive times. Maps use C-order channel-major flattening,
`flat_index = channel_index * n_times + time_index`, and are stored as channel by
time. Beta units are volts per one pooled-SD increase in self rate, SE units are
volts, t is dimensionless, TFCE is a transformed statistic, and corrected p is a
probability. Only beta values may later be converted to microvolts.

TFCE uses start `0.0`, step `0.2`, height power `H = 2.0`, and extent power
`E = 0.5`. For each signed t map, compute positive-tail TFCE from t and negative-tail
TFCE from `-t`; each permutation contributes the largest value across both tails and
the complete channel-by-negative-time domain. Nodewise corrected p-values are
`(1 + number of permutation maxima >= observed TFCE) / (B + 1)`, retaining the
original t sign for direction. Significance is corrected `p <= 0.05`.

For summary only, a significant component is a connected set of corrected
`p <= 0.05` nodes under the same adjacency. Find positive and negative t components
separately and never merge signs. Apply no minimum duration, channel, or node-count
threshold. Report direction, time range, channel union, node count, peak absolute-t
location, maximum TFCE, and minimum corrected p. Inference remains nodewise.

The intermediate gate uses exactly 1,000 unique nonidentity permutations, seed
`2026090321`, and minimum possible p `1/1001`. Minimum corrected `p <= 0.05` is a
provisional pass; `0.05 < p <= 0.10` is an inconclusive boundary result; and
`p > 0.10` is a provisional failure requiring a stop before expensive sensitivities
and an author-level interpretation decision. A pass or boundary result proceeds
later to the unchanged 5,000-permutation definitive run without model change. The
intermediate result is not final and must not be reported as such in the manuscript.

For every evaluable participant-by-run-by-channel-by-time residual sequence, record
end-to-end linear drift and first-half-minus-second-half mean difference divided by
the sequence residual SD, the bidirectional half-variance ratio, the circular wrap
jump divided by the median ordinary adjacent absolute jump, and lag-1
autocorrelation. Thresholds are respectively 1 residual SD, 1 residual SD, 4, 5,
and absolute autocorrelation 0.8. Autocorrelation is reported but is not alone a
stationarity failure. A severe warning occurs when more than 10% of evaluable
sequences exceed any one of the first four thresholds. These diagnostics are
warnings only and cannot trigger a new permutation method, filtering, exclusion, or
model change; non-finite residuals are a hard failure.

### Controlled execution amendment: 2026-09-11

The definitive Step 7 permutation refits may be evaluated concurrently by at most
three local worker processes. This execution-only amendment was made after the
definitive run had atomically checkpointed 430 of 5,000 permutations and before any
partial definitive scientific statistic or result was inspected. It responds only
to the observed serial runtime and available compute resources.

Parallel execution must retain the frozen schedule and its permutation-index order,
the same participant-by-run row maps, full and reduced models, response scaling,
optimizer sequence, TFCE calculation, adjacency, and corrected-p calculation. Each
worker receives one predetermined permutation index and returns only that index's
null maximum and non-scientific optimizer summary. Results are reordered by the
predetermined permutation index before a batch is committed. A batch is written to
the existing atomic checkpoint only after every member succeeds; worker failure
must leave the preceding valid checkpoint unchanged. The completed serial prefix is
reused without recalculation, and serial and parallel execution must be verified to
produce identical ordered maxima on synthetic data.

Worker count is an execution resource setting, not a scientific parameter. It must
be recorded in provenance but does not alter the scientific configuration
fingerprint or run identity. Resuming across the implementation amendment requires
an explicit reference to the original implementation commit and records both old
and new commits in the manifest. No sensitivity, partner-rate, direct-contrast, or
variance-partition analysis is authorized by this amendment.

#### Resource-calibration amendment: 2026-09-11

After two three-worker batches completed and the definitive run atomically
checkpointed 445 of 5,000 permutations, the execution cap was increased from three
to five workers. This decision was made before inspecting any partial definitive
scientific statistic or result. Monitoring showed normal memory pressure, 54–58%
memory available, no active compression increase, and no swap-out increase. With
the unchanged five-permutation checkpoint batch, three or four workers require two
compute waves, whereas five workers evaluate exactly one complete batch in one
wave. Five is therefore the maximum authorized worker count; higher counts provide
no benefit without changing the frozen batch size.

This amendment changes resource scheduling only. Batch size, completed serial and
three-worker prefixes, permutation schedule and order, models, scaling, optimizers,
TFCE, adjacency, seeds, corrected-p calculation, configuration fingerprint, and run
identity remain unchanged. The parent remains the sole atomic checkpoint writer,
and the first five-worker batch must be monitored for memory pressure and exact
checkpoint/diagnostic alignment.

The primary self-rate, other-rate, joint, direct-contrast, nested, and variance-partition models share the exact 4,747 common-case rows. EEG rate predictors and continuous nuisance predictors are pooled z-scores over that final common sample. `run` remains unstandardised numeric progression.

For the self-rate model, the primary nuisance covariates are latency, upcoming
self-IPU duration, time within run, and numeric run progression. Upcoming self-IPU
duration remains in that model to distinguish rate-associated activity from
activity associated with total upcoming utterance duration. A prespecified
sensitivity model omits duration because duration is mechanically related to
`self_rate`.

For all primary EEG models, a participant random intercept is represented through
the documented lmeEEG approximation. It must not be described as a full sensor-wise
mixed model or as including random slopes.

### Prospective Step 8 adjacent partner-rate gatekeeper amendment — 2026-09-14

This amendment was made before any Step 8 partner-rate EEG model call or result was
examined. It resolves the previous omission of a partner-rate-specific formula and
the resulting ambiguity in the general nuisance-covariate wording. The decisions
were specified prospectively for Step 8 and were not informed by a partner-rate EEG
map.

For each of the 4,747 common-case self-speech events, `partner_rate` is the syllable
count divided by total duration of the exact selected adjacent partner IPU recorded
by `selected_other_ipu_id`; `partner_duration_s` is the total duration of that same
IPU. The implementation must verify the shared selected-IPU identity and reconstruct
the rate from its syllable count and duration. `latency` remains self-IPU onset minus
that selected partner-IPU offset. Negative-, zero-, and positive-latency trials are
all retained.

The full model is:

```text
EEG ~ partner_rate + latency + partner_duration_s
    + time_within_run + run
    + (1 | subject_id)
```

The reduced model is identical except that it omits only the `partner_rate` fixed
effect:

```text
EEG ~ latency + partner_duration_s
    + time_within_run + run
    + (1 | subject_id)
```

This partner-duration choice replaces the earlier ambiguous application of upcoming
self-IPU duration to the partner-rate model; it does not alter the frozen self-rate
model. Predictor scaling, response scaling, estimator and optimizer policy,
acceptance and diagnostic rules, sensor-time domain, adjacency, TFCE, circular
residual-shift algorithm, corrected-p calculation, and component summarization are
otherwise identical to the successful definitive Step 7 analysis.

Step 8 is an intermediate gate with exactly 1,000 unique nonidentity schedules and
the already-frozen other-rate seed `2026090322`. No Step 8 command may request or
run 5,000 permutations. A provisional pass recommends later definitive escalation
for final precision; an inconclusive boundary recommends later definitive escalation
to resolve that boundary; and a provisional failure above 0.10 does not recommend
escalation because 1,000 permutations are adequate at that distance from the gate.
This is a recommendation only: escalation is not executed in Step 8. Comparison with
the originally reported
posterior effect around -0.8 to -0.4 s is descriptive only and may not select
channels or times or change any method.

## 7. Partner-overlap controls

### Control A: positive-latency subset

Refit the other-rate model on the fixed 3,675 trials satisfying `latency > 0`. This tests whether the association survives when the selected partner IPU ended before self onset. Scaling is recomputed and recorded over this fixed control subset; permutation rows and N remain invariant.

### Control B: partner-speech occupancy

For every common-case response onset, collect all valid positive-duration annotations from the partner in the same dyad, task, and run, irrespective of the 0.300-s/three-syllable event-eligibility thresholds. Clip each annotation interval to the half-open confirmatory window `[self_onset - 2.0, self_onset)`, merge overlapping clipped intervals, sum their union duration, and divide by 2.0 s. The resulting `partner_speech_occupancy_pre` lies in `[0, 1]` and measures occupancy by any partner speech, not only the selected IPU.

Before EEG outcome fitting, record its distribution and its Pearson and Spearman associations with other rate, latency, and selected partner-IPU duration. Also report missingness and boundary counts. Do not redefine or transform occupancy after viewing an EEG outcome. Add its pooled z-score as a nuisance covariate to the full common-sample other-rate model.

## 8. Direct self-versus-other EEG contrast

Separately pool-standardise self rate and other rate over the definitive common sample, then define:

```text
mean_rate       = (self_rate_z + other_rate_z) / 2
difference_rate = (self_rate_z - other_rate_z) / 2
```

Fit both terms with latency, upcoming self-IPU duration, time within run, numeric run progression, and the lmeEEG participant random-intercept approximation. If an equivalent joint model has coefficients `beta_self` and `beta_other`, then substitution of `self_rate_z = mean_rate + difference_rate` and `other_rate_z = mean_rate - difference_rate` gives `beta_difference = beta_self - beta_other`. This algebra and coefficient recovery must be verified in a synthetic unit test before scientific data are fitted.

The definitive constrained, two-sided TFCE procedure tests `difference_rate` over `t < 0`. A significant result means only that observable scalp-level associations differ at the identified sensor-time samples. It is not proof of separate representations, anatomical sources, or independent mechanisms.

## 9. Nested models, variance partitioning, and superseded analyses

Nested self-rate and other-rate comparisons use the same common rows and definitive constrained permutation scheme. Their partial F statistics use positive-tail TFCE.

Every constituent variance-partition model uses the same observations. Store and report raw signed self-unique, other-unique, shared, nuisance-model, and total marginal-R2 components. Negative components are not clipped to zero. Store full channel-time maps and exact aggregate summaries, including the nuisance-model marginal R2 benchmark. Variance partitioning is descriptive; nested tests provide inference.

The current commonality/bootstrap analysis is omitted by default because its post-selected ROI and eligibility/bootstrap behavior do not answer a reviewer-required question beyond the direct contrast and nested models. It may be reinstated only after a separate prospective justification and approval. Existing topographic similarity may be omitted or retained as explicitly descriptive; it cannot be cited as evidence that self-rate and other-rate effects differ.

## 10. Reproducibility and provenance

Every revised output must have a machine-readable run manifest containing:

- Git commit hash and dirty-worktree flag;
- complete resolved configuration and SHA-256 configuration hash;
- input paths plus identities based on relative path, byte size, and SHA-256 digest;
- event-selection counts, ordered selected event IDs, and SHA-256 hash of the ordered IDs;
- model formula and null/reduced formula where applicable;
- predictor scaling variables, means, standard deviations, degrees-of-freedom convention, and scaling population;
- epoch-correction variant and exact time masks;
- permutation construction, constraints, count, contrast-specific seed, and adjacency identity;
- software, Python, R, and package versions;
- UTC start/end timestamps, wall-clock runtime, host/compute metadata, and output identities.

Manifest writing and validation are Step 2 implementation work. Scientific execution must refuse to start if the resolved configuration could write into a submitted/legacy output directory or if the manifest cannot be completed.

## 11. Prospective decision gates

- If the corrected pre-onset self-rate effect does not survive, pause before secondary EEG analyses and reassess the central production-planning claim.
- If the within-participant behavioural effect does not survive, remove the claim of local behavioural convergence.
- If the other-rate effect does not survive the non-overlap and occupancy controls, interpret the original association as ongoing partner-speech processing rather than evidence relevant to perceptual-to-production transfer.
- If the direct self-versus-other contrast is not significant, remove claims that the neural effects are distinguishable, separable, or different.
- No preprocessing, model, permutation, or exclusion choice may be changed merely to recover statistical significance.

## Implementation boundary for Step 1

This protocol and its companion configuration are documentation only. They are not connected to the current Snakemake workflow, schema, or command-line execution. Step 1 does not extract epochs, fit models, run permutations, inspect revised outcomes, or modify submitted artifacts.
