# Cerebral Cortex revision infrastructure

This page documents the safety and provenance API for future revision commands. Scientific choices remain defined only in the [frozen analysis protocol](cercor_revision_analysis_protocol_2026-09-03.md) and its companion `config/cercor_revision_2026.yaml`.

## Load the frozen configuration

Future Python commands must use the dedicated API rather than the legacy modular loader:

```python
from rate.revision import load_cercor_revision_config

config = load_cercor_revision_config("config/cercor_revision_2026.yaml")
```

The loader checks the complete frozen field/type structure, applies semantic validation to sample counts, event rules, time windows, correction variants, permutation design, seeds, and direct-contrast settings, and verifies one fingerprint covering all frozen scientific settings. Operational implementation-status fields and the machine-specific revision output root are excluded from that scientific fingerprint. Missing, unknown, mistyped, contradictory, or scientifically changed settings raise `RevisionConfigError` before an analysis can start.

The configuration SHA-256 is computed from deterministic canonical JSON. The complete configuration snapshot and hash belong in every run manifest.

## Plan protected paths

Construct a `RevisionRunSpec` and call `plan_revision_run` before reading scientific arrays or fitting a model:

```python
from pathlib import Path

from rate.revision import RevisionRunSpec, RunLevel, plan_revision_run

spec = RevisionRunSpec(
    analysis_name="eeg_primary",
    preprocessing_variant="primary_no_epoch_correction",
    sample_id="common_case",
    model_or_contrast_id="self_rate",
    permutation_level=RunLevel.DEVELOPMENT,
)
plan = plan_revision_run(
    config=config,
    spec=spec,
    repository_root=Path.cwd(),
    input_paths=[config.source_path],
    output_names=["sensor_time_statistics.npy"],
)
plan.require_safe()
```

The run identity includes analysis, preprocessing variant, sample/subset, model or contrast, reporting level, configuration hash, and a hash of those dimensions. Planned filenames repeat that identity. Paths are normalized beneath the configured `cercor_revision_2026` root; absolute substitution, `..`, symlink escape, generic output names, and existing destinations are rejected. There is no force-overwrite bypass.

Development outputs live beneath `development_only/`; intermediate and definitive outputs have separate directories. A smoke/development artifact therefore cannot occupy a reportable path.

## Initialise and finalise a manifest

After a safe plan, build the initial payload with `base_manifest_payload`, supplying `ScientificRunMetadata`, the exact command/arguments, and the plan’s validations. Start `RevisionManifestSession` immediately before scientific execution:

```python
from rate.revision import (
    RevisionManifestSession,
    ScientificRunMetadata,
    base_manifest_payload,
)

scientific = ScientificRunMetadata(
    ordered_event_ids_sha256="...",
    total_trials=4747,
    participants=30,
    dyads=15,
    model_formula="~ self_rate + latency + duration_s + time_within_run + run",
    null_or_reduced_formula="~ latency + duration_s + time_within_run + run",
    fixed_effects=("self_rate", "latency", "duration_s", "time_within_run", "run"),
    random_effects=("subject_id random intercept approximation",),
    predictor_scaling={"method": "pooled_z_score", "ddof": 0},
    permutation_method="circular_shift_reduced_model_residuals",
    exchangeability_blocks=("subject_id", "run"),
    permutation_count=25,
    random_seed=2026090311,
    sensor_adjacency_identity="pending-development-verification",
)
payload = base_manifest_payload(
    config=config,
    run_spec=spec,
    run_identity=plan.run_identity,
    git_state=plan.git_state,
    input_identities=plan.input_identities,
    planned_outputs=plan.output_paths,
    command="rate future-command",
    arguments=[],
    working_directory=Path.cwd(),
    scientific=scientific,
    validation_checks=plan.validation_checks,
    validation_failures=plan.failures,
    warnings=plan.warnings,
)

with RevisionManifestSession(plan.manifest_path, payload):
    # The future command writes every plan.output_paths artifact here.
    # Completion fails if any planned output is absent.
    pass
```

The initial `running` manifest is written atomically and remains visibly incomplete if the process is killed. Normal completion first identifies every planned output, then atomically replaces the manifest with `status: success` and `complete: true`. Completion fails if a planned output is absent. Exceptions produce `failure`; keyboard interruption and process-exit exceptions produce `interrupted`. Both remain `complete: false`.

A definitive session refuses to start unless the worktree is clean, the branch is `revision/cercor-major-2026`, required inputs exist, scientific fields are populated, at least 5,000 permutations are planned for inference, and all validations pass. An existing manifest or scientific output also blocks execution.

Large inputs up to 512 MiB are SHA-256 hashed automatically, as are critical text/tabular/configuration formats regardless of size. Larger binary EEG inputs use an explicitly labelled `metadata_only` identity containing canonical path, size, and nanosecond modification time. Call `identify_input(path, force_hash=True)` when a streaming cryptographic hash is required for a large input.

## Behavioural gatekeeper

Step 6 is implemented by a protected, sequential mixed-model runner. Its default
invocation is a read-only plan that validates the canonical table hashes, reconstructs
the lag-2 within/between columns, proves compatibility between the metadata producer
and current configuration, and resolves every protected output without fitting a
model:

```bash
PYTHONPATH=src .venv/bin/python -m rate.cli.main cercor-run-behavioural
```

The definitive study run requires a clean `revision/cercor-major-2026` worktree and
an explicit execution flag:

```bash
PYTHONPATH=src .venv/bin/python -m rate.cli.main cercor-run-behavioural --execute-study
```

The backend launches one R process and performs every fit and leave-one-participant-
out diagnostic sequentially. It does not load EEG, create worker processes, fit a
standalone lag-2 model, or overwrite an existing run. The protected run contains the
derived analysis table, compatibility and row-identity proofs, R model objects,
coefficient/LRT/R2/CI tables, residual and participant-influence diagnostics, the
decision summary, session information, and a lifecycle manifest with hashes for all
inputs and outputs.

## Dry-run validation

This command validates and prints the resolved plan without creating a manifest, directory, or scientific output:

```bash
PYTHONPATH=src python -m rate.cli.main cercor-revision-dry-run \
  --config config/cercor_revision_2026.yaml \
  --analysis-name eeg-primary \
  --variant primary_no_epoch_correction \
  --sample-id common_case \
  --model-id self_rate \
  --level development \
  --input config/cercor_revision_2026.yaml \
  --output-name sensor_time_statistics.npy
```

The JSON display includes the complete resolved configuration, configuration hash, Git state, deterministic identity, input identities, protected outputs, manifest path, reporting level, warnings, and failures. Development mode permits a dirty tree but records a conspicuous warning. Definitive mode fails closed on a dirty/wrong-branch state or while the constrained permutation backend remains unverified.

This infrastructure does not register a Snakemake scientific target, extract epochs, generate an event table, or write beneath the legacy output namespace.

## Build canonical revision metadata

The dedicated metadata command reads only the submitted event selection, speech-event
metadata, and source IPU annotations. It does not read EEG samples, generate epochs,
fit models, run permutations, inspect scientific outcomes, or make figures. First
inspect the complete plan without creating directories or files:

```bash
PYTHONPATH=src python -m rate.cli.main cercor-build-metadata \
  --config config/cercor_revision_2026.yaml \
  --level development \
  --dry-run
```

After the plan qualifies, omit `--dry-run` to create one non-reportable development
bundle. The command reconstructs the submitted common-case sequence, adds the frozen
within-between partner-rate decomposition, the amended sequence-relative lag-2
control, and partner-speech occupancy in `[self_onset-2.0, self_onset)`. It validates
all counts and identities before writing a Parquet table, deterministic CSV,
validation summary, trial-count table, data dictionary, and atomic provenance
manifest. Existing destinations are never overwritten. The current command refuses
non-development execution; promotion requires a later, separately reviewed step.

## Extract protected development epochs

The epoch implementation and its traced legacy behavior are documented in
`cercor_revision_epoch_trace_2026-09-03.md`. Plan one frozen variant without loading
EEG samples or creating outputs:

```bash
PYTHONPATH=src python -m rate.cli.main cercor-build-epochs \
  --config config/cercor_revision_2026.yaml \
  --variant primary_no_epoch_correction \
  --level development \
  --dry-run
```

Omitting `--dry-run` loads only one recording and retains only one participant's
epochs at a time. Each variant receives a separate protected run identity and
manifest. The command fails closed on canonical hashes, event coverage, boundaries,
source identity, sampling frequency, channel order, bad annotations/channels,
transformation masks, and serialization/reload differences. It does not filter,
resample, reject, interpolate, run ICA, fit a model, calculate an inferential
statistic, or inspect a rate-related EEG effect. Execution is currently restricted to
the non-reportable development level.

## Validate the constrained permutation backend

The existing implementation trace is in
`cercor_revision_permutation_trace_2026-09-03.md`; the verified wrapper and schedule
format are described in `cercor_revision_permutation_backend.md`. A planning-only
check is:

```bash
PYTHONPATH=src python -m rate.cli.main cercor-validate-permutations \
  --config config/cercor_revision_2026.yaml \
  --level development \
  --dry-run
```

Execution is synthetic-only and restricted to the protected development namespace.
It uses the frozen 25-permutation count and seed, serializes the explicit schedule and
participant-run block table, exercises actual reduced and full mixed-model fits, and
records logical and file hashes in provenance. It never accepts a study-data path.

## Self-rate EEG gatekeeper

Step 7 exposes the frozen 1,000-permutation intermediate and 5,000-permutation
definitive self-rate models. Its dry-run verifies the Step 3/4 row, epoch, channel,
and time hashes; maps MNE's
packaged `biosemi64` graph; constructs the complete deterministic schedule; resolves
protected outputs; and prints the exact formulas without loading EEG samples or
fitting a model:

```bash
MNE_DONTWRITE_HOME=true MPLCONFIGDIR=/tmp/cercor_mpl NUMBA_DISABLE_JIT=1 \
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONPATH=src \
.venv/bin/python -m rate.cli.main cercor-run-self-rate-eeg \
  --config config/cercor_revision_2026.yaml \
  --level intermediate --batch-size 5 --dry-run
```

After a clean-branch and resource-safety audit, replace `--dry-run` with
`--execute-study`. The runner
loads only the primary no-epoch-correction files, fits the exact full and reduced
participant-random-intercept models, calculates separate positive/negative TFCE,
and stores channel-by-time beta, SE, partial-t, signed-TFCE, and corrected-p maps.
At the production fit boundary it converts the immutable volt-scale response to
microvolts by exactly `1e6` and routes the public lmeEEG API through the controlled
Statsmodels optimizer sequence `lbfgs`, `bfgs`, then `cg`, with deterministic warm
starts and complete per-feature diagnostics. External beta, SE, fitted-value, and
residual contracts remain in volts; t, TFCE, and corrected p remain unscaled.
Reduced and observed fits receive complete feature-level optimizer, warning,
variance, ICC, covariance, and Hessian audit files. Permutation checkpoints retain
batch-aligned aggregate optimizer diagnostics and hashes without coefficient or
statistic values.
Each completed batch atomically records its null maxima; it never retains all
permutation maps. Resume an interrupted run with the identical command plus
`--execute-study --resume`. Resume verifies the configuration, schedule,
run identity, implementation commit, and completed-prefix mask before continuing.

The prospective 2026-09-11 execution amendment initially permitted three and, after
resource calibration at checkpoint 445, permits at most five permutation worker
processes for the definitive run. Use `--permutation-workers 5` only after a
resource check. Five workers match the unchanged five-permutation checkpoint batch;
higher counts are prohibited. Workers consume the already frozen schedule and
return results in permutation-index order; only the parent writes diagnostics and
the atomic checkpoint. A failed worker batch therefore preserves the previous valid
prefix.
The worker count is recorded in the manifest but leaves the scientific
configuration hash and run identity unchanged. A checkpoint created by the earlier
serial implementation may be resumed only with the explicit
`--resume-from-implementation-commit` value recorded in its manifest; the runner
records the controlled implementation handoff in provenance.
