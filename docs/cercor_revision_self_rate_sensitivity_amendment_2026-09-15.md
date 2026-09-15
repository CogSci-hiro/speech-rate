# Cerebral Cortex revision: self-rate preprocessing-sensitivity execution amendment

Date: 2026-09-15  
Timing: before either self-rate preprocessing-sensitivity inferential run  
Result informed: no

## Scope

The frozen early-baseline and pre-onset-detrending self-rate EEG sensitivities
will each first run to 500 permutations. This stage is preliminary and guides
execution priorities only. It does not inherit the existing 1,000-permutation
Step 7 pass/fail or escalation thresholds, and it does not establish an eventual
manuscript stopping rule. Both sensitivities must run regardless of the first
result. No observed result triggers automatic extension.

The exact Step 7 full and reduced models, pooled population-SD predictor
standardization, unscaled numeric run covariate, response scaling, optimizer
sequence, convergence rules, residual reconstruction, participant-by-run
circular shifts, inferential window, TFCE settings, adjacency, and diagnostic
criteria remain unchanged. Completed Step 7 and Step 8 results and their
historical configurations remain unchanged.

## Extendable schedule

Both preprocessing variants use seed `2026090321` and a single deterministic
schedule generated to a 5,000-permutation capacity. The 500-, 1,000-, and
5,000-permutation execution targets are strict prefixes of that schedule. The
first 1,000 mappings must be byte-identical to the existing self-rate
intermediate schedule generated with the same seed. The historical definitive
Step 7 run used seed `2026090331`; its schedule is not replaced or reinterpreted
by this amendment.

Scientific run identity is independent of the current execution target.
Checkpoints bind the variant, inputs, model, relevant configuration, backend,
and master schedule while recording the completed prefix. Each completed target
gets an immutable target-specific summary, so a later extension cannot overwrite
the provenance or result of an earlier stage. Corrected p-values use the actual
completed count; the denominator is 501 at the initial target.

## Input provenance

Existing frozen sensitivity epochs may be used only after their producer
configuration and relevant settings, manifests, ordered identities, channel and
time geometry, transformation metadata, file hashes, and reloaded aggregate data
hashes are verified. Their producer manifests record a dirty worktree. That
residual provenance limitation must remain explicit downstream. The artifacts
need not be regenerated when these checks pass because the recorded dirty paths
are fully identified and their later committed content can be reconciled, but
the limitation must not be silently upgraded to clean provenance.

## Qualification status

Qualification is recorded per analysis. The verified primary self-rate and
intermediate partner-rate paths remain qualified/executed. The two new
preprocessing sensitivities are authorized pending implementation and validation.
Joint, direct-contrast, and F-statistic paths remain unqualified.
