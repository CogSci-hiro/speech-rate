# Accepted-v1 reproduction guide

## Scope and provenance

The workflow was constructed from the verified preservation snapshot described
in the [production records](production/README.md). Its Git base is
the verified v1 numerical-evidence commit
`0af0fbbee7ea64fd78bd7abb549feca5a7c7ede0`. Additional code changes are limited
to orchestration, path relocation, provenance compatibility, and tests. No
historical manifest or numerical result is edited.

The declared starting boundary is **analysis-ready derivatives to supported
paper results**. The event table, common-case selection, curated IPU
annotations, and preprocessed continuous EEG are inputs. The workflow checks
that all 252 qualified continuous recordings and 252 annotation files exist,
but it does not repeat manual annotation or ICA classification. Raw BIDS and
ICA roots remain explicit for custody and identity; they are not silently
treated as regenerated intermediates.

`prepare_inputs` copies only three small tables into the work root and rewrites
their path columns to the preserved roots. It verifies that every non-path
column is exactly unchanged, then checks:

- 4,747 selected events, 30 participants, and 15 dyads;
- ordered event-ID SHA-256
  `7b9693f70d9461cc5ab129e5a929835a2e4e3571abdd7b2e68ae6d64829fbdd6`;
- all relocated annotations and preprocessed EEG files exist; and
- all input/output table hashes are recorded in the boundary manifest.

## Configuration and isolation

Set up and activate the [locked environment](../environment/README.md). From
the repository root, run:

```bash
python -m rate.reproducibility configure --snapshot-root /path/to/verified-snapshot
snakemake --cores 5 --dry-run reproduce
snakemake --cores 5 reproduce
```

`configure` derives the input directories from the standard preservation
layout and writes the existing expanded format to
`config/reproducibility.local.yaml`. It checks the archive directory layout
and separation from protected paths without copying data or creating run
directories. Snakemake verifies the actual inputs and environment before
analysis.

By default, work and outputs live under
`~/.local/share/speech-rate/runs/accepted-v1/{work,output}`, and the locked R
library lives at `~/.local/share/speech-rate/environment/R-4.5.3/library`.
Use `--run-root /path/to/new-run` if those defaults are on an unsuitable or
low-space filesystem. Use a mounted native filesystem with at least 50 GiB of
free space for the run, and supply `--r-library-root /path/to/library` only if
you installed the locked R packages elsewhere.

Setup refuses to replace an existing config or select a nonempty work/output
directory. **To resume, reuse the original checkout and config**. Do not
regenerate paths for an existing run. For an archive with a different layout,
copy [the expanded example](../config/reproducibility.example.yaml) to
`config/reproducibility.local.yaml` and fill in the absolute paths manually.

| Root | Role | May workflow write? |
|---|---|---:|
| `snapshot_root` | preservation reports and custody root | no |
| `evidence_root` | preserved event tables, derivatives, results | no |
| `annotations_root` | curated speech annotations | no |
| `raw_bids_root` | raw DUET BIDS | no |
| `ica_root` | preserved ICA products/classification | no |
| `saved_results_root` | verified historical result namespace | no |
| `work_root` | logs, relocated tables, workflow state | yes |
| `output_root` | all newly generated analyses and figures | yes |
| `r_library_root` | exact isolated R package library | package installation only, before workflow |

Work and output roots must be disjoint from each other, the checkout, and all
protected roots. Existing symlink destinations are rejected. During a full
execution, imports must resolve to this checkout, the branch must be named
`codex/reproducibility-*`, the checkout must descend from the verified v1 base,
and Git must be clean.

The stage wrapper sets `R_LIBS_USER` to `r_library_root`, prevents MNE from
writing user-home configuration, and places Matplotlib/Numba caches under the
work root. An absent R library fails configuration loading; a library with
wrong packages fails the documented environment verification before launch.

The frozen YAML remains the scientific configuration identity. The output root
override is explicitly recorded in each manifest while the source snapshot and
configuration SHA-256 remain unchanged.

## Canonical DAG

`snakemake --cores 5 reproduce` resolves to the following dependency order:

1. Verify the exact Python environment and require all non-recommended R
   packages to resolve from the configured isolated library.
2. Validate and relocate declared inputs.
3. Build canonical metadata.
4. Extract primary, early-baseline, and pre-onset-detrended epochs.
5. Fit the behavioural adjacent-rate and conditional lag-2 models.
6. Run the primary 1,000-permutation checkpoint, then extend the exact prefix
   to the definitive 5,000 total.
7. Run partner rate to 1,000 total.
8. Run early-baseline and pre-onset-detrending checks from 500 to 1,000 total.
9. Prepare duration-omitted, within/between, and previous-self-speech designs;
   run each from 500 to 1,000 total in a fixed sequence.
10. Run partner-speech occupancy from 500 to 1,000 total.
11. Produce descriptive leave-one-dyad-out diagnostics and supported figures.

The workflow has 27 explicit jobs. Expensive analyses are serialized so five
workers never compete with another permutation controller. Each worker has
`OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS`, `MKL_NUM_THREADS`,
`VECLIB_MAXIMUM_THREADS`, `NUMEXPR_NUM_THREADS`, and `BLIS_NUM_THREADS` set to
one. Permutation seeds and schedules remain those in the frozen analysis
configurations. Each job has an explicit log and JSON state record.

The CLIs write atomic checkpoints. A retry searches only the expected run
namespace, rejects multiple candidates, validates completed manifest outputs
by SHA-256, and otherwise adds `--resume` to the same target. It never restarts
or combines an incompatible prefix. Figure jobs similarly recover a completed
manifest if rendering finished before the wrapper state was published.

The root `Snakefile` is the v1 workflow. The historical `workflow/Snakefile`
is retained for v0 recovery and is not included or parsed by the v1 entry
point. Parsing the v1 workflow performs no analysis and creates no outputs.

## Scientific invariants

- Primary sample: 4,747 events, 30 participants, 15 dyads.
- EEG geometry: 64 channels by 128 samples at 64 Hz; `-2 <= t < 0 s`.
- Primary formula: `EEG ~ self_rate + latency + duration_s +
  time_within_run + run + (1 | subject_id)`.
- Primary self rate: 5,000 constrained residual permutations.
- Partner rate and retained sensitivities: exactly 1,000 permutations each.
- Exchangeability: cyclic shifts within participant and run, excluding the
  global identity; plus-one corrected p-values.
- Correction: saved within-map joint two-sided TFCE families, plus the frozen
  two-analysis adjustment where specified.
- Leave-one-dyad-out: 15 descriptive refits and no p-values.
- Figure coefficient conversion: `beta_V * 1e6 / tested_predictor_sd`; the
  within-speaker and previous-speech panels retain SDs 1.4224886346797174 and
  1.4256907572040687 syllables/s rather than the pooled self-rate SD.

## Saved-result figures

`snakemake --cores 1 figures_from_saved_results` reads the preserved result
root and performs no fitting or permutation. Historical manifests contain
their original absolute paths, so a relocated snapshot is matched by unique
artifact filename and then required to equal the manifest SHA-256. Path alone
is never sufficient.

The target renders:

- the behavioural main-figure candidate;
- the primary self-rate EEG main-figure candidate;
- Figure 4; and
- Figures S1-S3.

The primary plotting-array NPZ produced in bounded validation was byte-for-byte
identical to both preserved renderer outputs (SHA-256
`165e1dd8058552c8ba76150e297535d19a4835bdd5b81701f53e97a165354c56`).
Figure 4/S1-S3 manifests validate every selected map, summary, checkpoint
prefix, correction mask, time/channel axis, and tested-predictor SD. Exact
accepted exports are not available, so visual inspection establishes only that
the renderers produce complete, legible figures—not accepted-asset identity.

## Full-run acceptance criteria

The first full recomputation must compare the new manifests against the frozen
baseline without editing either side. Required exact comparisons are:

- event IDs/order, participant/dyad counts, epoch order, time vector, and
  channel order;
- formulas, design columns, pooled and analysis-specific scaling constants;
- random seeds, schedule metadata, and every completed permutation prefix;
- target counts (5,000 primary; 1,000 retained secondaries);
- observed coefficient/partial-t maps, corrected-p maps, masks, diagnostics,
  and component summaries;
- behavioural coefficients, profile intervals, likelihood-ratio tests, and
  reported units; and
- figure source arrays/statistics (exact) and appearance (manual inspection).

Floating-point result equality should first be tested bit-for-bit on this
validated platform. Any nonzero tolerance requires a documented platform or
library cause and must be chosen before inspecting whether it makes a result
pass.

Historical runtimes were about 72.1 hours for the primary 5,000 permutations,
5.4-10.2 hours for an individual 1,000-permutation follow-up, and about 9 hours
for occupancy. A serial complete run is therefore expected to require roughly
130-170 wall-clock hours on a comparable Apple arm64 host. This is an estimate,
not a guarantee. Peak RAM was not consolidated historically. Existing selected
results occupy about 3.2 GB, but at least 50 GiB free space is recommended for
checkpoints, epoch variants, logs, and safety margin.

## Failure behavior

- Missing preserved roots fail while loading local configuration.
- Missing source tables, annotations, or EEG inputs fail before analysis.
- Output/protected-root overlap fails before any stage launches.
- Changed cohort counts or ordered event IDs fail input preparation.
- A dirty or wrong checkout fails before scientific execution.
- An incomplete or hash-mismatched manifest is never treated as complete.
- Existing protected outputs are never overwritten.
