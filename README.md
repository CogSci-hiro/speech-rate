# Pre-speech EEG and upcoming speech rate during conversation

This repository contains the accepted-paper event selection, behavioural
models, sensor-space EEG inference, retained sensitivity analyses, diagnostics,
and supported figure renderers for *Pre-speech EEG covaries with upcoming
speech rate during conversation*.

## Reproduction boundary

The accepted v1 workflow starts from preserved analysis-ready derivatives:

- the submitted event table and 4,747-event common-case selection;
- manually curated IPU annotations;
- preprocessed continuous EEG after manual ICA classification; and
- raw BIDS paths used for identity and inventory checks.

It does **not** recreate manual annotations or ICA decisions. It therefore
reproduces the supported paper analyses from declared derivatives, not raw
data-to-paper. These inputs are external because they contain controlled data.
See [docs/reproducibility.md](docs/reproducibility.md) for the exact boundary.

The frozen cohort is 4,747 events from 30 participants in 15 dyads. EEG is
sampled at 64 Hz and inference is restricted to `-2 <= t < 0 s`. The primary
self-rate model is:

```text
EEG ~ self_rate + latency + duration_s + time_within_run + run + (1 | subject_id)
```

Primary inference uses 5,000 permutations. Partner-rate and every retained
secondary permutation analysis use 1,000. Leave-one-dyad-out refits are
descriptive and produce no significance test.

## Environment

The validated environment is Python 3.14.2 plus R 4.5.3 on Apple arm64.
Pinned inventories and verification scripts are in `environment/`:

```bash
python3.14 -m venv .venv-reproduce
.venv-reproduce/bin/pip install \
  -r environment/requirements-reproducibility.lock.txt
.venv-reproduce/bin/pip install --no-build-isolation --no-deps -e .
PYTHONPATH=src .venv-reproduce/bin/python environment/verify_environment.py
R_LIBS_USER=/absolute/path/to/isolated-R-library \
R_LIBS_SITE=/absolute/path/to/isolated-R-library \
  Rscript environment/verify_r_environment.R
```

Install the locked R versions into an isolated R library before the final
command. The verifier requires non-recommended R packages to resolve from that
library. The Python lock was rebuilt and import-tested in a fresh environment;
the R inventory was version/import-tested locally, but the stricter isolated-
origin check still awaits the clean R rebuild. Other operating systems are not
yet validated.

## Local configuration

Copy the ignored machine-local template and edit only its absolute roots:

```bash
cp config/reproducibility.example.yaml config/reproducibility.local.yaml
```

`snapshot_root`, `evidence_root`, `annotations_root`, `raw_bids_root`,
`ica_root`, and `saved_results_root` are read-only inputs. `work_root` and
`output_root` must be new, disjoint locations outside the repository and every
protected input. `r_library_root` must identify the isolated library that
passed `environment/verify_r_environment.R`; the workflow exports it as
`R_LIBS_USER`. The workflow rejects overlapping or symlinked destinations.
Allow at least 50 GiB free space before a full run.

## Commands

Run these commands from the activated `.venv-reproduce` environment; the DAG's
first numerical preflight verifies the exact Python and isolated R package
versions and aborts before analysis if either environment differs.

Recompute every supported v1 numerical result and figure from the declared
starting inputs:

```bash
snakemake --cores 5 reproduce
```

This runs the primary 5,000-permutation result, the 1,000-permutation
partner-rate and retained sensitivity results, descriptive leave-one-dyad-out
refits, and supported figure renderers. It never copies historical fit or
permutation outputs into the new result tree. Atomic checkpoints and validated
manifests provide safe resumption; rerun the same command after an interruption.
Five permutation workers, batches of five, fixed seeds, and one numerical-
library thread per worker are frozen by the workflow.

Regenerate figures from the cryptographically verified saved results without
fitting models or running permutations:

```bash
snakemake --cores 1 figures_from_saved_results
```

Outputs, state records, and logs are written beneath the configured
`output_root` and `work_root`. Historical results are never an output target.

## What is and is not mapped

The workflow supports the behavioural figure candidate, primary self-rate EEG
figure candidate, Figure 4, and Figures S1-S3. The renderers validate source
hashes, event identity, correction masks, axes, and panel-specific coefficient
scaling. Figure 1's editable source and the exact accepted exports for the two
candidate main figures remain unavailable. They are deliberately labelled as
candidates rather than silently designated accepted assets. See
[docs/accepted_asset_mapping.md](docs/accepted_asset_mapping.md).

## Versions and recovery

- Pre-review v0 candidate: `58558beb1197e339391b06a0eb7a1217f57d7c76`.
- Reviewed numerical-evidence base: `0af0fbbee7ea64fd78bd7abb549feca5a7c7ede0`.
- The pre-review topographic-similarity, variance-partitioning, and nested EEG
  analyses remain recoverable from v0 history; they are not v1 evidence.

No release tag is created by this refactor. Restore instructions, Git bundles,
data checksums, and dirty-state evidence are held in the preservation snapshot
described in `REFACTOR_REPORT.md`.

## Known limitations

- Accepted manuscript and final submitted figure assets were unavailable, so
  exact accepted-asset mapping is unresolved.
- Manual ICA classification and speech annotations are declared inputs.
- Historical manifests retain original absolute paths and dirty-producer
  provenance; relocated snapshot files are accepted only after SHA-256 checks.
- A full expensive recomputation has not been run in this refactor. Parsing,
  input preparation, canonical metadata, Python environment reconstruction,
  tests, and saved-result figure regeneration were validated. The isolated R
  rebuild and publication-result equality remain outstanding gates.

Detailed stage order, resources, validation criteria, and expected baseline
comparisons are in [docs/reproducibility.md](docs/reproducibility.md) and
[docs/result_reproduction_matrix.csv](docs/result_reproduction_matrix.csv).
