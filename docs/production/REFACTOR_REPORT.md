# Accepted-v1 reproducibility refactor report

Date: 2026-11-19
Implementation branch: `codex/reproducibility-refactor-v1`
Verified numerical-evidence base: `0af0fbbee7ea64fd78bd7abb549feca5a7c7ede0`

## Outcome

The accepted-v1 analyses now have a single, isolated Snakemake dependency
graph. After configuring external roots and recreating the pinned environments,
the intended full command is:

```bash
snakemake --cores 5 reproduce
```

This target recomputes supported statistics and figures from declared
analysis-ready derivatives. It does not copy historical fits, permutation
checkpoints, or maps into the new result tree. A separate, bounded command:

```bash
snakemake --cores 1 figures_from_saved_results
```

regenerates supported figures from hash-verified preserved results without
fitting models or running permutations.

This implementation is **not yet a verified full recomputation**. The bounded
validation did not run the expensive models or permutations, the exact R
closure has not yet been rebuilt in an isolated library, and only 18 GiB was
free on the active APFS volume at the final check. A full run should not start
until at least 50 GiB is free and the isolated R environment passes its lock
verification.

## Preservation and implementation provenance

The implementation read the verified preservation snapshot at
`/Volumes/workdata/archive/speech-rate-preservation-20261118/`, including
`FREEZE_REPORT.md`, `RESTORE.md`, `audit/AUDIT.md`, the dependency inventory,
the result reproduction matrix, and `accepted-assets/MISSING_ASSETS.md`.
Preservation reports identify:

- v0 candidate: `58558beb1197e339391b06a0eb7a1217f57d7c76`;
- v1 numerical-evidence candidate: `0af0fbbee7ea64fd78bd7abb549feca5a7c7ede0`;
- a checksum-verified snapshot of about 117 GiB; and
- unresolved accepted-asset, exact dirty-producer, environment-portability,
  data-custody, and independent-backup evidence.

The refactor was performed in a new worktree and branch from the v1 candidate.
No preserved dirty source patch was copied into the active implementation:
changes are new orchestration, explicit path relocation, narrowly scoped
producer-provenance compatibility for newly regenerated clean artifacts,
relocation-aware saved-output hash verification, documentation, and tests.
Historical manifests and outputs are never rewritten or relabelled.

## Reproduction boundary

The supported boundary is **preserved analysis-ready derivatives to paper
results**. Declared starting inputs are the historical event table, submitted
4,747-event common-case selection, curated IPU annotations, and preprocessed
continuous EEG after manual ICA classification. Raw BIDS and ICA roots are
declared for custody and identity but manual annotations and ICA decisions are
not regenerated. The repository therefore does not claim raw-to-paper
reproduction.

The new input-preparation stage copies only the small event, dataset-index, and
selection tables to the work root. It changes path columns only, proves every
non-path column is exactly equal, checks all 252 annotation files and 252
qualified continuous recordings, and enforces 4,747 events, 30 participants,
15 dyads, and ordered event-ID SHA-256
`7b9693f70d9461cc5ab129e5a929835a2e4e3571abdd7b2e68ae6d64829fbdd6`.

## Changed structure

- Root `Snakefile`: safe accepted-v1 entry point; it does not parse the
  historical v0 workflow.
- `workflow/rules/reproduce_v1.smk`: explicit 27-job DAG, environment preflight,
  resource limits,
  logs, state records, frozen total permutation counts, and serialized
  expensive stages.
- `src/rate/reproducibility.py`: root isolation, path-only input relocation,
  clean-checkout/import-origin enforcement, stage launching, manifest/hash
  validation, and safe completed/resume handling.
- `config/reproducibility.example.yaml`: machine-local protected input, work,
  output, and resource roots. The real local config is ignored.
- `environment/`: exact Python and R inventories plus import/version checks.
- `docs/reproducibility.md`: boundary, DAG, invariants, recovery behavior,
  resource estimate, and full-run acceptance criteria.
- `docs/accepted_asset_mapping.md`: explicit supported/candidate/blocked asset
  mapping without treating an older draft as accepted.
- `docs/result_reproduction_matrix.csv`: implemented/tested, implemented but
  awaiting full recomputation, and blocked rows.
- Focused unit tests for isolation, input identity, saved-output relocation,
  and frozen targets.

The scientific implementation remains in the existing v1 commands. Small
changes there only allow explicit epoch manifests, derive run identities from
the frozen effective configuration, accept a clean isolated reproduction
producer alongside the qualified historical dirty producer, and relocate the
new output root while retaining the source configuration hash and snapshot.

## Bounded validation performed

The following checks were run without a full statistical recomputation:

1. `snakemake --cores 5 -n reproduce --quiet all`
   - Passed; resolved the complete DAG with primary total 5,000, retained secondary
     totals 1,000, and fixed serial ordering.
2. `snakemake --cores 1 -n figures_from_saved_results --quiet all`
   - Passed; resolved four jobs and no numerical-analysis or
     environment-preflight rules.
3. Input preparation into `/private/tmp/speech-rate-repro-validation-work`
   - Passed; 12,201 source events, exact 4,747-event selection, 30
     participants, 15 dyads, 252 annotations, and 252 qualified recordings.
4. Canonical metadata into the isolated output tree
   - Passed; exact 4,747/30/15 cohort; canonical table SHA-256
     `ebf775528aa57a5450f4faf0da0f0570c8d04a9a93804e62989650cef99f3478`;
     exact ordered event hash; lag-2 count 4,642; occupancy/design validation.
5. `snakemake --cores 1 figures_from_saved_results`
   - Passed for the behavioural candidate, primary self-rate candidate,
     Figure 4, and Figures S1-S3. All selected source hashes, axes, masks,
     totals, and scaling constants were validated. The primary plotting-array
     archive was byte-identical to both preserved renderer outputs (SHA-256
     `165e1dd8058552c8ba76150e297535d19a4835bdd5b81701f53e97a165354c56`).
     Rendered outputs were inspected for completeness and legibility; accepted
     export identity cannot be checked because those assets are unavailable.
6. Focused Python tests
   - 18 passed across the new orchestration, configuration/provenance, and two
     candidate figure renderers.
   - An expanded affected-suite run then passed 170 tests with one intentional
     skip across revision configuration, epochs, EEG gatekeepers, serial versus
     parallel permutation batches, crossed-alignment compatibility, follow-ups,
     occupancy, resumption, and figure code. `MNE_DONTWRITE_HOME=true` kept the
     test isolated from the user's MNE configuration.
7. Clean Python environment reconstruction
   - A new virtual environment in `/private/tmp` installed the exact lock,
     installed this checkout editable with no dependency resolution, passed
     `environment/verify_environment.py`, and resolved `rate` inside the
     isolated worktree.
8. R inventory verification
   - The recorded versions/imports passed against the existing local R 4.5.3
     installation without changing it. The final verifier was then tightened
     to reject every non-recommended package that resolves outside the
     configured isolated library. That stricter gate has not passed because an
     isolated R rebuild was not performed; it remains an explicit prerequisite.
9. Workflow lint and source hygiene
   - Syntax/dry-run checks passed. Snakemake lint reported three classes of
     non-scientific organization warning: helper functions share the rule
     file, rules use the repository's externally verified exact environment
     rather than per-rule Conda declarations, and shell commands reference
     top-level workflow variables. The repository-wide, fail-closed external
     exact lock is intentional; these warnings do not change the DAG but
     remain documented rather than hidden.
10. Missing-input failure
   - A temporary configuration with absent snapshot/evidence/annotation/BIDS/
     ICA/result/R-library roots failed before any output directory or analysis
     was created and listed every missing protected root in the error.

No tolerance was used for the validated table identities, hashes, plotting
arrays, cohort counts, or frozen constants. A representative epoch-extraction
launch was not completed within the bounded validation and is not claimed as
passing.

## Protected-state verification

All new writable paths were the isolated worktree, `/private/tmp` validation
roots, and the explicitly configured new output root. The original checkout,
historical result tree, raw BIDS, ICA products, annotations, and preservation
snapshot were never workflow outputs. The refactor's root validator rejects
overlap in either direction, existing destination symlinks, and missing
preserved roots. Source saved results are accepted after relocation only by a
unique filename match followed by exact SHA-256 verification.

## Full-run resource estimate and acceptance gate

Historical evidence records about 72.1 hours for the primary 5,000
permutations, 5.4-10.2 hours for an individual 1,000-permutation follow-up,
and about 9 hours for occupancy. With expensive jobs deliberately serialized,
the complete run is estimated at **130-170 wall-clock hours** on a comparable
Apple arm64 host. Peak RAM was not consolidated historically. Five workers are
fixed, with each BLAS/OpenMP library restricted to one thread; allow at least
50 GiB free for epoch variants, checkpoints, maps, logs, and safety margin.

Before accepting a full run, compare the new tree with the frozen baseline for:

- exact event and epoch order, participant/dyad counts, axes, and channels;
- exact formulas, design columns, predictor scaling, seeds, schedule metadata,
  correction-family labels, and permutation totals;
- exact checkpoints/prefixes, observed maps, partial-t/TFCE/corrected-p maps,
  masks, diagnostics, and component summaries on the validated platform;
- behavioural coefficients, intervals, likelihood-ratio tests, and units;
- exact figure source arrays/statistics plus manual appearance review; and
- successful manifests whose output hashes all verify.

Bit-for-bit comparison is the first test. Any numerical tolerance must be
justified by a documented platform/library cause and declared before examining
whether it makes a comparison pass.

## Readiness decision

The workflow implementation is ready for the **preflight immediately preceding
a full recomputation**, but the machine is not currently ready to launch that
run: free disk is below the documented 50-GiB minimum and the exact R closure
still needs an isolated rebuild and verification. Once those two gates pass,
the next scientific step can be the full `reproduce` command. The project must
not be described as fully reproducible until that run completes and all frozen
baseline comparisons above pass.
