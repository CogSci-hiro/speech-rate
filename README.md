# Pre-speech EEG and upcoming speech rate during conversation

This repository contains the paper-specific event selection, behavioural
models, sensor-space EEG inference, sensitivity analyses, and figure assembly
for the post-review manuscript *Pre-speech EEG covaries with upcoming speech
rate during conversation*.

## Versions

- `v0.0.0` is reserved for the pre-review submitted analysis at commit
  `58558beb1197e339391b06a0eb7a1217f57d7c76`. The local release-preparation branch does not create this tag unless
  a live remote tag check succeeds.
- `v1.0.0` is reserved for the reviewed manuscript and is not created by this
  local preparation.
- Historical topographic-similarity, variance-partitioning, nested EEG, and
  related workflow code remains available through the v0 history. Those
  analyses are not evidence for the v1 manuscript.

## v1 analysis surface

The retained v1 analyses are:

1. Build and audit the conversational event table.
2. Fit the behavioural adjacent-rate model and conditional lag-2 model.
3. Extract the primary, early-baseline, and pre-onset-detrended EEG variants.
4. Run the primary self-rate EEG model with 5,000 permutations.
5. Run the partner-rate EEG model with 1,000 permutations.
6. Run the retained self-rate checks with 1,000 permutations each: early
   baseline, pre-onset detrending, duration omission, within/between
   decomposition, previous-self-speech controls, and partner-speech overlap.
7. Inspect descriptive leave-one-dyad-out refits.
8. Render the manuscript figures from validated saved outputs.

The frozen release targets and correction families are recorded in
`config/cercor_release_v1_2026.yaml` and the dated decision record in
`docs/cercor_release_permutation_decision_2026-10-12.md`. The older
`config/cercor_self_rate_5000_extension_2026.yaml` is retained as historical
provenance but does not select v1 release evidence.

## Inputs and configuration

The analyses require external DUET BIDS EEG, ICA/preprocessing products, and
speech annotations. They are not stored in this repository. Machine-specific
locations are configured in:

- `config/config.yaml`
- `config/cercor_revision_2026.yaml`
- `config/cercor_self_rate_production_followups_2026.yaml`
- `config/cercor_self_rate_partner_occupancy_sensitivity_2026.yaml`

Before running anything, replace the absolute input and output paths with local
paths. Use a new output root. The protected saved results named by the v1
evidence index must not be overwritten.

The primary analysis contains 4,747 events from 30 participants in 15 dyads.
EEG inference uses 64 channels sampled at 64 Hz and is restricted to
`−2 ≤ t < 0 s`. The primary self-rate model is:

```text
EEG ~ self_rate + latency + duration_s + time_within_run + run + (1 | subject_id)
```

Continuous EEG predictors except run are pooled population-z scores (`ddof=0`).
Saved coefficient maps are in volts per one saved predictor SD; release figures
convert each panel using its actual tested-predictor SD.

## Environment

The Python package is defined by `pyproject.toml` and supports Python 3.10 or
newer. Create a clean environment rather than relying on an editable install
from another checkout:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
python -c 'import inspect, rate; print(inspect.getfile(rate))'
```

The final command must resolve inside the intended release checkout. Recorded
historical and release-validation versions are listed in
`docs/cercor_release_environment_2026-10-12.md`.

## Validation and figure generation

The v1 figure command performs no model fitting and no permutations. It requires
the exact saved 5,000-permutation primary result and exact 1,000-permutation
milestones for all Figure 4/S2 panels, validates hashes, schedules, checkpoint
prefixes, axes, masks, correction families, and predictor scaling, then writes
to a new directory:

```bash
PYTHONPATH="$PWD/src" \
MPLCONFIGDIR=/tmp/speech-rate-mpl \
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1 BLIS_NUM_THREADS=1 \
python -m rate.cli.main cercor-figure-release-v1 \
  --config config/cercor_revision_2026.yaml \
  --release-config config/cercor_release_v1_2026.yaml \
  --viz-config config/viz.yaml \
  --output-dir /new/path/speech-rate-v1-figures
```

The command refuses to overwrite an existing output directory. It creates
Figure 4 and Figures S1–S3 plus source arrays, plotting tables, captions,
alt text, hashes, and provenance metadata. Figure S3 remains a descriptive
influence diagnostic; it is not a permutation analysis.

Run focused validation without launching the scientific pipeline:

```bash
PYTHONPATH="$PWD/src" pytest -p no:cacheprovider \
  tests/unit/test_figure_2_preprocessing_comparison.py \
  tests/unit/test_cercor_self_rate_partner_occupancy_sensitivity.py
```

## Evidence and outputs

`release/v1/evidence_index.json` is the machine-readable index of the selected
configurations, saved summaries/maps/checkpoints, correction families,
permutation counts, source commits, and checksums. Saved analysis results live
outside the repository under the configured revision output root. Generated
release figures should likewise be written to a new, immutable directory and
distributed with their generated manifest.

The main code entry points are:

- `src/rate/cli/main.py`
- `src/rate/cli/commands/cercor_run_behavioural.py`
- `src/rate/cli/commands/cercor_run_self_rate_eeg.py`
- `src/rate/cli/commands/cercor_run_partner_rate_eeg.py`
- `src/rate/cli/commands/cercor_run_self_rate_production_followup.py`
- `src/rate/cli/commands/cercor_run_self_rate_partner_occupancy_sensitivity.py`
- `src/rate/cli/commands/cercor_figure_release_v1.py`

The Snakemake workflow and historical CLI commands remain available for v0
recovery. They are not the recommended v1 release execution order.

## Safety

- Never run a release command against a historical output directory.
- Never infer a release result from the newest milestone; select the exact
  authorized permutation count.
- Do not treat non-significance as evidence of absence or compare significance
  status across models as a formal test.
- Preserve the original computation commit and any later compatibility or
  finalization commit as distinct provenance facts.
