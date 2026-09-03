# Protected Cerebral Cortex permutation backend

The Step 5 backend lives in `rate.revision.permutation` and is exposed for synthetic
validation through `cercor-validate-permutations`. It does not use or modify the
unsupported lmeeeg 0.3.4 permutation API.

## Schedule construction

`build_permutation_blocks` requires one unique, non-missing `event_id` per row plus
`subject_id`, `run`, and finite `self_ipu_onset`. Rows within every participant-by-run
block are ordered by self onset and then event ID. `generate_permutation_schedule`
samples one offset uniformly from `0, ..., n-1` for every block with `n > 1`; singleton
blocks remain fixed. The generator rejects the global identity and deterministic
duplicates. It applies each accepted offset as a cyclic roll and verifies that every
result is a bijection restricted to its original block.

The pseudorandom stream is derived from the configured seed, ordered event-ID hash,
block-identity hash, and algorithm identifier. EEG values, predictors, preprocessing
variant, and observed statistics are absent from this derivation. Consequently one
schedule can be reused across preprocessing variants only when their ordered rows and
participant-run blocks are identical.

Schedules are serialized as compressed NumPy arrays without pickle. The companion
JSON contains the block table, seed, identity-bound effective seed, logical schedule
hash, serialized-file hash, rejection counts, transformation-space size, and asserted
invariants. `config/cercor_revision_permutation_schedule.schema.json` validates that
metadata. Reloading recomputes row/block identities and the logical schedule hash.

## Reduced-model reconstruction

For each tested coefficient, the wrapper calls the actual installed
`lmeeeg.fit_lmm_mass_univariate` fit path for the reduced model while retaining
participant random-intercept contributions. Its residual definition is conditional:

```text
residual_reduced = Y
                 - fixed_fitted_reduced
                 - participant_random_intercept_BLUP_reduced
```

It verifies numerical reconstruction of the original response. For each explicit
schedule row map it constructs:

```text
Y_perm = fitted_reduced + residual_reduced[row_map, ...]
```

The indexing operation addresses only the first/event dimension, so the same mapping
is necessarily shared across all channel-time features. Metadata and fixed-design rows
never move. The wrapper then invokes the actual lmeeeg mixed-model fit API for the
frozen full model on every reconstructed response and extracts the tested downstream
partial t map. Missing inputs, rank deficiency, non-convergence, row changes, and
non-finite reconstructed values or statistics are fatal.

## Family-wise correction

The backend supports the frozen two-sided TFCE coefficient path and max-statistic
reference checks. TFCE is calculated over the complete supplied channel-time map.
Each null iteration contributes the maximum tail-appropriate TFCE score; a two-sided
test uses absolute scores. Corrected values use exactly:

```text
p = (1 + count(null_max >= observed_extremeness)) / (B + 1)
```

The observed statistic is calculated separately. The excluded global identity is not
added to the permutation schedule or counted as a null iteration.

## Development validation

Plan the protected validation without fitting anything:

```bash
PYTHONPATH=src python -m rate.cli.main cercor-validate-permutations \
  --config config/cercor_revision_2026.yaml \
  --level development \
  --dry-run
```

Omitting `--dry-run` creates the configured 25-permutation development schedule and
runs only deterministic synthetic null and positive-control features. It writes the
schedule bundle, synthetic summary, mathematical/API report, and complete provenance
manifest below the protected `development_only` namespace. Intermediate and
definitive levels are refused.

The production estimator remains the protocol's participant random-intercept lmeEEG
approximation; this backend does not convert it into a full sensor-wise mixed model or
random-slope model. The local wrapper deliberately owns explicit reconstruction and
row maps because lmeeeg 0.3.4 cannot accept them through its inference API.
