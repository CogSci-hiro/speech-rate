"""Dependency-only orchestration for the accepted v1 analyses."""

from pathlib import Path
import sys


LOCAL_CONFIG = "config/reproducibility.local.yaml"
REPRO = config.get("reproducibility", {})
WORK = Path(REPRO["work_root"])
OUTPUT = Path(REPRO["output_root"])
REVISION = OUTPUT / "cercor_revision_2026"
STATE = WORK / "state"
LOGS = WORK / "logs"
START = WORK / "starting_inputs"
PYTHON = sys.executable
BASE_CONFIG = "config/cercor_revision_2026.yaml"
RELEASE_CONFIG = "config/cercor_release_v1_2026.yaml"
FOLLOWUP_CONFIG = "config/cercor_self_rate_production_followups_2026.yaml"
OCCUPANCY_CONFIG = "config/cercor_self_rate_partner_occupancy_sensitivity_2026.yaml"
EXTENSION_CONFIG = "config/cercor_self_rate_5000_extension_2026.yaml"
VIZ_CONFIG = "config/viz.yaml"

WORKERS = int(REPRO.get("resources", {}).get("permutation_workers", 5))
BATCH = int(REPRO.get("resources", {}).get("permutation_batch_size", 5))
if WORKERS != 5 or BATCH != 5:
    raise ValueError("The accepted v1 workflow requires five workers and batch size 5.")

META_ID = (
    "canonical-metadata__primary-no-epoch-correction__common-case__"
    "predictor-metadata-only__development__cfg-026bab8f4550__run-c2f428486cf4"
)
EPOCH_IDS = {
    "primary_no_epoch_correction": (
        "epoch-extraction__primary-no-epoch-correction__common-case__"
        "result-independent-epochs__development__cfg-026bab8f4550__run-85ec230b25a6"
    ),
    "sensitivity_early_baseline": (
        "epoch-extraction__sensitivity-early-baseline__common-case__"
        "result-independent-epochs__development__cfg-026bab8f4550__run-2844ee2b001b"
    ),
    "sensitivity_preonset_detrend": (
        "epoch-extraction__sensitivity-preonset-detrend__common-case__"
        "result-independent-epochs__development__cfg-026bab8f4550__run-ba59dc422a50"
    ),
}
PRIMARY_INTERMEDIATE_ID = (
    "self-rate-eeg-gatekeeper__primary-no-epoch-correction__"
    "common-case-4747-negative-time-64x128__self-rate-partial-t-two-sided-tfce__"
    "intermediate__cfg-026bab8f4550__run-8c6b3c7010e4"
)
PRIMARY_DEFINITIVE_ID = (
    "self-rate-eeg-gatekeeper__primary-no-epoch-correction__"
    "common-case-4747-negative-time-64x128__self-rate-partial-t-two-sided-tfce__"
    "definitive__cfg-026bab8f4550__run-34cc33786094"
)
BEHAVIOURAL_ID = (
    "behavioural-gatekeeper__primary-no-epoch-correction__"
    "primary-4747-and-joint-lag2-4642__adjacent-within-and-conditional-lag2__"
    "definitive__cfg-026bab8f4550__run-e514e35b1dbb"
)


def metadata_path(name):
    root = REVISION / "development_only" / META_ID
    if name == "manifest":
        return root / "manifests" / f"{META_ID}__run_provenance_manifest.json"
    return root / "outputs" / f"{META_ID}__{name}"


def epoch_path(variant, name):
    identity = EPOCH_IDS[variant]
    root = REVISION / "development_only" / identity
    if name == "manifest":
        return root / "manifests" / f"{identity}__run_provenance_manifest.json"
    return root / "outputs" / f"{identity}__{name}"


def analysis_path(level, identity, name):
    root = REVISION / level / identity
    if name == "manifest":
        return root / "manifests" / f"{identity}__run_provenance_manifest.json"
    return root / "outputs" / f"{identity}__{name}"


def run_stage(
    stage, state, log, command, resume_glob=None, no_override=False,
    completed_manifest=None
):
    options = []
    if resume_glob:
        options.extend(["--resume-manifest-glob", resume_glob])
    if no_override:
        options.append("--no-output-override")
    if completed_manifest:
        options.extend(["--completed-manifest", str(completed_manifest)])
    quoted_options = " ".join(repr(value) for value in options)
    return (
        f"PYTHONPATH=src {PYTHON!r} -m rate.reproducibility run-stage "
        f"--config {LOCAL_CONFIG!r} --stage {stage!r} --state {str(state)!r} "
        f"--log {str(log)!r} {quoted_options} -- {command}"
    )


rule reproduce:
    input:
        STATE / "figures_recomputed.json"


rule figures_from_saved_results:
    input:
        STATE / "figures_saved.json"


rule environment_preflight:
    input:
        LOCAL_CONFIG,
        "environment/requirements-reproducibility.lock.txt",
        "environment/r-packages-reproducibility.lock.tsv",
        "environment/verify_environment.py",
        "environment/verify_r_environment.R"
    output:
        state=STATE / "environment.json"
    log:
        LOGS / "environment.log"
    shell:
        "PYTHONPATH=src {PYTHON:q} -m rate.reproducibility verify-environment "
        "--config {LOCAL_CONFIG:q} --state {output.state:q} --log {log:q}"


rule prepare_inputs:
    input:
        LOCAL_CONFIG,
        "config/reproducibility.example.yaml",
        "release/v1/evidence_index.json"
    output:
        manifest=START / "manifest.json",
        events=START / "events.csv",
        dataset=START / "dataset_index.parquet",
        selection=START / "selection.parquet",
        saved_config=WORK / "runtime_configs" / "saved_results.yaml"
    log:
        LOGS / "prepare_inputs.log"
    shell:
        "PYTHONPATH=src {PYTHON:q} -m rate.reproducibility prepare-inputs "
        "--config {LOCAL_CONFIG:q} --manifest {output.manifest:q} > {log:q} 2>&1"


rule canonical_metadata:
    input:
        environment=rules.environment_preflight.output.state,
        prepared=rules.prepare_inputs.output.manifest,
        events=rules.prepare_inputs.output.events,
        selection=rules.prepare_inputs.output.selection,
        base=BASE_CONFIG
    output:
        state=STATE / "metadata.json",
        canonical=metadata_path("canonical_metadata.parquet"),
        manifest=metadata_path("manifest")
    log:
        LOGS / "metadata.log"
    params:
        command=lambda wildcards, input: (
            f"{PYTHON!r} -m rate.cli.main cercor-build-metadata --config {BASE_CONFIG!r} "
            f"--events {str(input.events)!r} --selection {str(input.selection)!r} "
            "--level development"
        )
    run:
        shell(run_stage(
            "canonical_metadata", output.state, log[0], params.command
        ))


rule primary_epochs:
    input:
        previous=rules.canonical_metadata.output.state,
        canonical=rules.canonical_metadata.output.canonical,
        dataset=rules.prepare_inputs.output.dataset,
        base=BASE_CONFIG
    output:
        state=STATE / "epochs_primary.json",
        index=epoch_path("primary_no_epoch_correction", "ordered_epoch_index.parquet"),
        validation=epoch_path("primary_no_epoch_correction", "transformation_validation.json"),
        inventory=epoch_path("primary_no_epoch_correction", "source_continuous_inventory.json"),
        manifest=epoch_path("primary_no_epoch_correction", "manifest")
    log:
        LOGS / "epochs_primary.log"
    params:
        command=lambda wildcards, input: (
            f"{PYTHON!r} -m rate.cli.main cercor-build-epochs --config {BASE_CONFIG!r} "
            "--variant primary_no_epoch_correction "
            f"--canonical-metadata {str(input.canonical)!r} --dataset-index {str(input.dataset)!r} "
            "--level development"
        )
    run:
        shell(run_stage(
            "primary_epochs", output.state, log[0], params.command
        ))


rule early_baseline_epochs:
    input:
        previous=rules.primary_epochs.output.state,
        canonical=rules.canonical_metadata.output.canonical,
        dataset=rules.prepare_inputs.output.dataset,
        base=BASE_CONFIG
    output:
        state=STATE / "epochs_early_baseline.json",
        index=epoch_path("sensitivity_early_baseline", "ordered_epoch_index.parquet"),
        validation=epoch_path("sensitivity_early_baseline", "transformation_validation.json"),
        manifest=epoch_path("sensitivity_early_baseline", "manifest")
    log:
        LOGS / "epochs_early_baseline.log"
    params:
        command=lambda wildcards, input: (
            f"{PYTHON!r} -m rate.cli.main cercor-build-epochs --config {BASE_CONFIG!r} "
            "--variant sensitivity_early_baseline "
            f"--canonical-metadata {str(input.canonical)!r} --dataset-index {str(input.dataset)!r} "
            "--level development"
        )
    run:
        shell(run_stage(
            "early_baseline_epochs", output.state, log[0], params.command
        ))


rule detrended_epochs:
    input:
        previous=rules.early_baseline_epochs.output.state,
        canonical=rules.canonical_metadata.output.canonical,
        dataset=rules.prepare_inputs.output.dataset,
        base=BASE_CONFIG
    output:
        state=STATE / "epochs_detrended.json",
        index=epoch_path("sensitivity_preonset_detrend", "ordered_epoch_index.parquet"),
        validation=epoch_path("sensitivity_preonset_detrend", "transformation_validation.json"),
        manifest=epoch_path("sensitivity_preonset_detrend", "manifest")
    log:
        LOGS / "epochs_detrended.log"
    params:
        command=lambda wildcards, input: (
            f"{PYTHON!r} -m rate.cli.main cercor-build-epochs --config {BASE_CONFIG!r} "
            "--variant sensitivity_preonset_detrend "
            f"--canonical-metadata {str(input.canonical)!r} --dataset-index {str(input.dataset)!r} "
            "--level development"
        )
    run:
        shell(run_stage(
            "detrended_epochs", output.state, log[0], params.command
        ))


rule behavioural:
    input:
        previous=rules.detrended_epochs.output.state,
        canonical=rules.canonical_metadata.output.canonical,
        producer=rules.canonical_metadata.output.manifest,
        script="workflow/scripts/cercor_behavioural_gatekeeper.R",
        base=BASE_CONFIG
    output:
        state=STATE / "behavioural.json"
    log:
        LOGS / "behavioural.log"
    params:
        command=lambda wildcards, input: (
            f"{PYTHON!r} -m rate.cli.main cercor-run-behavioural --config {BASE_CONFIG!r} "
            f"--canonical-metadata {str(input.canonical)!r} --producer-manifest {str(input.producer)!r} "
            "--execute-study"
        )
    run:
        shell(run_stage(
            "behavioural", output.state, log[0], params.command
        ))


def eeg_command(
    subcommand, level, index, validation, manifest, extra="", workers=WORKERS
):
    return (
        f"{PYTHON!r} -m rate.cli.main {subcommand} --config {BASE_CONFIG!r} "
        f"--canonical-metadata {str(metadata_path('canonical_metadata.parquet'))!r} "
        f"--epoch-index {str(index)!r} --epoch-validation {str(validation)!r} "
        f"--epoch-manifest {str(manifest)!r} --level {level} --batch-size {BATCH} "
        f"--permutation-workers {workers} {extra} --execute-study"
    )


rule primary_intermediate:
    input:
        previous=rules.behavioural.output.state,
        epoch_state=rules.primary_epochs.output.state,
        canonical=rules.canonical_metadata.output.canonical,
        index=rules.primary_epochs.output.index,
        validation=rules.primary_epochs.output.validation,
        manifest=rules.primary_epochs.output.manifest,
        base=BASE_CONFIG
    output:
        state=STATE / "primary_intermediate.json"
    log:
        LOGS / "primary_intermediate.log"
    threads: 1
    params:
        command=lambda wildcards, input: eeg_command(
            "cercor-run-self-rate-eeg", "intermediate", input.index,
            input.validation, input.manifest, workers=1
        ),
        resume=(
            f"intermediate/{PRIMARY_INTERMEDIATE_ID}/manifests/"
            f"{PRIMARY_INTERMEDIATE_ID}__run_provenance_manifest.json"
        )
    run:
        shell(run_stage(
            "primary_intermediate", output.state, log[0], params.command, params.resume
        ))


rule primary_definitive:
    input:
        previous=rules.primary_intermediate.output.state,
        index=rules.primary_epochs.output.index,
        validation=rules.primary_epochs.output.validation,
        manifest=rules.primary_epochs.output.manifest,
        base=BASE_CONFIG
    output:
        state=STATE / "primary_definitive.json"
    log:
        LOGS / "primary_definitive.log"
    threads: 5
    params:
        command=lambda wildcards, input: eeg_command(
            "cercor-run-self-rate-eeg", "definitive", input.index,
            input.validation, input.manifest
        ),
        resume=(
            f"definitive/{PRIMARY_DEFINITIVE_ID}/manifests/"
            f"{PRIMARY_DEFINITIVE_ID}__run_provenance_manifest.json"
        )
    run:
        shell(run_stage(
            "primary_definitive", output.state, log[0], params.command, params.resume
        ))


rule partner_rate:
    input:
        previous=rules.primary_definitive.output.state,
        index=rules.primary_epochs.output.index,
        validation=rules.primary_epochs.output.validation,
        manifest=rules.primary_epochs.output.manifest,
        base=BASE_CONFIG
    output:
        state=STATE / "partner_rate.json"
    log:
        LOGS / "partner_rate.log"
    threads: 5
    params:
        command=lambda wildcards, input: eeg_command(
            "cercor-run-partner-rate-eeg", "intermediate", input.index,
            input.validation, input.manifest
        ),
        resume="intermediate/*partner-rate*/manifests/*run_provenance_manifest.json"
    run:
        shell(run_stage(
            "partner_rate", output.state, log[0], params.command, params.resume
        ))


def sensitivity_command(variant, target, index, validation, manifest):
    resume = " --resume" if target > 500 else ""
    return eeg_command(
        "cercor-run-self-rate-eeg", "intermediate", index, validation, manifest,
        extra=(
            f"--preprocessing-variant {variant} --execution-target {target} "
            f"--extension-config {EXTENSION_CONFIG!r}{resume}"
        ),
    )


rule early_baseline_500:
    input:
        previous=rules.partner_rate.output.state,
        index=rules.early_baseline_epochs.output.index,
        validation=rules.early_baseline_epochs.output.validation,
        manifest=rules.early_baseline_epochs.output.manifest
    output:
        state=STATE / "early_baseline_500.json"
    log: LOGS / "early_baseline_500.log"
    threads: 5
    params:
        command=lambda wildcards, input: sensitivity_command(
            "sensitivity_early_baseline", 500, input.index, input.validation, input.manifest
        ),
        resume="intermediate/*sensitivity-early-baseline*/manifests/*run_provenance_manifest.json"
    run:
        shell(run_stage(
            "early_baseline_500", output.state, log[0], params.command, params.resume
        ))


rule early_baseline_1000:
    input: rules.early_baseline_500.output.state
    output: state=STATE / "early_baseline_1000.json"
    log: LOGS / "early_baseline_1000.log"
    threads: 5
    params:
        command=lambda wildcards: sensitivity_command(
            "sensitivity_early_baseline", 1000,
            epoch_path("sensitivity_early_baseline", "ordered_epoch_index.parquet"),
            epoch_path("sensitivity_early_baseline", "transformation_validation.json"),
            epoch_path("sensitivity_early_baseline", "manifest"),
        )
    run:
        shell(run_stage(
            "early_baseline_1000", output.state, log[0], params.command
        ))


rule detrended_500:
    input:
        previous=rules.early_baseline_1000.output.state,
        index=rules.detrended_epochs.output.index,
        validation=rules.detrended_epochs.output.validation,
        manifest=rules.detrended_epochs.output.manifest
    output: state=STATE / "detrended_500.json"
    log: LOGS / "detrended_500.log"
    threads: 5
    params:
        command=lambda wildcards, input: sensitivity_command(
            "sensitivity_preonset_detrend", 500, input.index, input.validation, input.manifest
        ),
        resume="intermediate/*sensitivity-preonset-detrend*/manifests/*run_provenance_manifest.json"
    run:
        shell(run_stage(
            "detrended_500", output.state, log[0], params.command, params.resume
        ))


rule detrended_1000:
    input: rules.detrended_500.output.state
    output: state=STATE / "detrended_1000.json"
    log: LOGS / "detrended_1000.log"
    threads: 5
    params:
        command=lambda wildcards: sensitivity_command(
            "sensitivity_preonset_detrend", 1000,
            epoch_path("sensitivity_preonset_detrend", "ordered_epoch_index.parquet"),
            epoch_path("sensitivity_preonset_detrend", "transformation_validation.json"),
            epoch_path("sensitivity_preonset_detrend", "manifest"),
        )
    run:
        shell(run_stage(
            "detrended_1000", output.state, log[0], params.command
        ))


rule prepare_followups:
    input:
        previous=rules.detrended_1000.output.state,
        canonical=rules.canonical_metadata.output.canonical,
        epoch_state=rules.primary_epochs.output.state,
        followup=FOLLOWUP_CONFIG
    output: state=STATE / "prepare_followups.json"
    log: LOGS / "prepare_followups.log"
    params:
        command=(
            f"{PYTHON!r} -m rate.cli.main cercor-prepare-self-rate-production-followups "
            f"--config {FOLLOWUP_CONFIG!r} --base-config {BASE_CONFIG!r} --execute"
        )
    run:
        shell(run_stage(
            "prepare_followups", output.state, log[0], params.command
        ))


def followup_command(analysis, target):
    resume = " --resume" if target > 500 else ""
    return (
        f"{PYTHON!r} -m rate.cli.main cercor-run-self-rate-production-followup "
        f"--config {FOLLOWUP_CONFIG!r} --base-config {BASE_CONFIG!r} "
        f"--analysis {analysis} --target {target} --extension-config {EXTENSION_CONFIG!r} "
        f"--batch-size {BATCH} --permutation-workers {WORKERS}{resume} --execute-study"
    )


FOLLOWUPS = ["duration_omitted", "within_between", "prospective_specificity"]
PREVIOUS_500 = {
    "duration_omitted": rules.prepare_followups.output.state,
    "within_between": STATE / "duration_omitted_1000.json",
    "prospective_specificity": STATE / "within_between_1000.json",
}


rule followup_500:
    input:
        previous=lambda wildcards: PREVIOUS_500[wildcards.analysis]
    output:
        state=STATE / "{analysis}_500.json"
    wildcard_constraints:
        analysis="duration_omitted|within_between|prospective_specificity"
    log:
        LOGS / "{analysis}_500.log"
    threads: 5
    params:
        command=lambda wildcards: followup_command(wildcards.analysis, 500),
        resume=lambda wildcards: (
            f"intermediate/*followup-{wildcards.analysis.replace('_', '-')}*/"
            "manifests/*run_provenance_manifest.json"
        )
    run:
        shell(run_stage(
            f"{wildcards.analysis}_500", output.state, log[0], params.command, params.resume
        ))


rule followup_1000:
    input:
        previous=STATE / "{analysis}_500.json"
    output:
        state=STATE / "{analysis}_1000.json"
    wildcard_constraints:
        analysis="duration_omitted|within_between|prospective_specificity"
    log:
        LOGS / "{analysis}_1000.log"
    threads: 5
    params:
        command=lambda wildcards: followup_command(wildcards.analysis, 1000)
    run:
        shell(run_stage(
            f"{wildcards.analysis}_1000", output.state, log[0], params.command
        ))


def occupancy_command(target):
    resume = " --resume" if target > 500 else ""
    return (
        f"{PYTHON!r} -m rate.cli.main cercor-run-self-rate-partner-occupancy-sensitivity "
        f"--config {OCCUPANCY_CONFIG!r} --base-config {BASE_CONFIG!r} --target {target} "
        f"--batch-size {BATCH} --permutation-workers {WORKERS}{resume} --execute-study"
    )


rule occupancy_500:
    input:
        previous=STATE / "prospective_specificity_1000.json"
    output: state=STATE / "occupancy_500.json"
    log: LOGS / "occupancy_500.log"
    threads: 5
    params:
        command=lambda wildcards: occupancy_command(500),
        resume=(
            "post_review_sensitivities/partner_speech_occupancy/*/"
            "manifests/*run_provenance_manifest.json"
        )
    run:
        shell(run_stage(
            "occupancy_500", output.state, log[0], params.command, params.resume
        ))


rule occupancy_1000:
    input: rules.occupancy_500.output.state
    output: state=STATE / "occupancy_1000.json"
    log: LOGS / "occupancy_1000.log"
    threads: 5
    params:
        command=lambda wildcards: occupancy_command(1000)
    run:
        shell(run_stage(
            "occupancy_1000", output.state, log[0], params.command
        ))


rule figure_2_behavioural:
    input:
        previous=rules.behavioural.output.state
    output:
        state=STATE / "figure_2_behavioural.json"
    log: LOGS / "figure_2_behavioural.log"
    params:
        command=(
            f"{PYTHON!r} -m rate.cli.main cercor-figure-1-behavioural "
            f"--config {BASE_CONFIG!r} --viz-config {VIZ_CONFIG!r} "
            f"--analysis-table {str(analysis_path('definitive', BEHAVIOURAL_ID, 'behavioural_analysis_table.csv'))!r} "
            f"--model-objects {str(analysis_path('definitive', BEHAVIOURAL_ID, 'behavioural_model_objects.rds'))!r} "
            f"--coefficients {str(analysis_path('definitive', BEHAVIOURAL_ID, 'behavioural_coefficients.csv'))!r} "
            f"--confidence-intervals {str(analysis_path('definitive', BEHAVIOURAL_ID, 'behavioural_confidence_intervals.csv'))!r} "
            f"--likelihood-ratio-tests {str(analysis_path('definitive', BEHAVIOURAL_ID, 'behavioural_likelihood_ratio_tests.csv'))!r} "
            f"--source-manifest {str(analysis_path('definitive', BEHAVIOURAL_ID, 'manifest'))!r} "
            f"--output-dir {str(OUTPUT / 'figures' / 'figure_2_behavioural')!r}"
        )
    run:
        shell(run_stage(
            "figure_2_behavioural", output.state, log[0], params.command,
            completed_manifest=(
                OUTPUT / "figures" / "figure_2_behavioural" /
                "behavioural_figure_1_provenance_manifest.json"
            )
        ))


rule figure_3_primary:
    input:
        previous=rules.primary_definitive.output.state
    output:
        state=STATE / "figure_3_primary.json"
    log: LOGS / "figure_3_primary.log"
    params:
        command=(
            f"{PYTHON!r} -m rate.cli.main cercor-figure-2-self-rate "
            f"--config {BASE_CONFIG!r} --viz-config {VIZ_CONFIG!r} "
            f"--maps {str(analysis_path('definitive', PRIMARY_DEFINITIVE_ID, 'self_rate_sensor_time_maps.npz'))!r} "
            f"--summary {str(analysis_path('definitive', PRIMARY_DEFINITIVE_ID, 'self_rate_gatekeeper_summary.json'))!r} "
            f"--source-manifest {str(analysis_path('definitive', PRIMARY_DEFINITIVE_ID, 'manifest'))!r} "
            f"--compatibility {str(analysis_path('definitive', PRIMARY_DEFINITIVE_ID, 'self_rate_compatibility_proof.json'))!r} "
            f"--permutation-schedule-metadata {str(analysis_path('definitive', PRIMARY_DEFINITIVE_ID, 'self_rate_permutation_schedule_metadata.json'))!r} "
            f"--output-dir {str(OUTPUT / 'figures' / 'figure_3_primary')!r}"
        )
    run:
        shell(run_stage(
            "figure_3_primary", output.state, log[0], params.command,
            completed_manifest=(
                OUTPUT / "figures" / "figure_3_primary" /
                "figure_2_self_rate_provenance_manifest.json"
            )
        ))


rule figures_recomputed:
    input:
        occupancy=rules.occupancy_1000.output.state,
        behavioural=rules.behavioural.output.state,
        primary=rules.primary_definitive.output.state,
        figure_2=rules.figure_2_behavioural.output.state,
        figure_3=rules.figure_3_primary.output.state,
        release=RELEASE_CONFIG,
        viz=VIZ_CONFIG
    output:
        state=STATE / "figures_recomputed.json"
    log: LOGS / "figures_recomputed.log"
    params:
        command=(
            f"{PYTHON!r} -m rate.cli.main cercor-figure-release-v1 --config {BASE_CONFIG!r} "
            f"--release-config {RELEASE_CONFIG!r} --viz-config {VIZ_CONFIG!r} "
            f"--output-dir {str(OUTPUT / 'figures' / 'release_v1')!r} --dpi 200"
        )
    run:
        shell(run_stage(
            "figures_recomputed", output.state, log[0], params.command,
            completed_manifest=OUTPUT / "figures" / "release_v1" / "release_v1_figure_manifest.json"
        ))


rule figures_saved:
    input:
        prepared=rules.prepare_inputs.output.manifest,
        saved_config=rules.prepare_inputs.output.saved_config,
        figure_2=STATE / "figure_2_saved.json",
        figure_3=STATE / "figure_3_saved.json",
        release=RELEASE_CONFIG,
        viz=VIZ_CONFIG
    output:
        state=STATE / "figures_saved.json"
    log: LOGS / "figures_saved.log"
    params:
        command=lambda wildcards, input: (
            f"{PYTHON!r} -m rate.cli.main cercor-figure-release-v1 --config {str(input.saved_config)!r} "
            f"--release-config {RELEASE_CONFIG!r} --viz-config {VIZ_CONFIG!r} "
            f"--output-dir {str(OUTPUT / 'figures_from_saved_results' / 'release_v1')!r} --dpi 200"
        )
    run:
        shell(run_stage(
            "figures_saved", output.state, log[0], params.command, no_override=True,
            completed_manifest=OUTPUT / "figures_from_saved_results" / "release_v1" / "release_v1_figure_manifest.json"
        ))


rule figure_2_saved:
    input:
        prepared=rules.prepare_inputs.output.manifest,
        saved_config=rules.prepare_inputs.output.saved_config
    output:
        state=STATE / "figure_2_saved.json"
    log: LOGS / "figure_2_saved.log"
    params:
        command=lambda wildcards, input: (
            f"{PYTHON!r} -m rate.cli.main cercor-figure-1-behavioural "
            f"--config {str(input.saved_config)!r} --viz-config {VIZ_CONFIG!r} "
            f"--output-dir {str(OUTPUT / 'figures_from_saved_results' / 'figure_2_candidate')!r}"
        )
    run:
        shell(run_stage(
            "figure_2_saved", output.state, log[0], params.command, no_override=True,
            completed_manifest=OUTPUT / "figures_from_saved_results" / "figure_2_candidate" / "behavioural_figure_1_provenance_manifest.json"
        ))


rule figure_3_saved:
    input:
        prepared=STATE / "figure_2_saved.json",
        saved_config=rules.prepare_inputs.output.saved_config
    output:
        state=STATE / "figure_3_saved.json"
    log: LOGS / "figure_3_saved.log"
    params:
        command=lambda wildcards, input: (
            f"{PYTHON!r} -m rate.cli.main cercor-figure-2-self-rate "
            f"--config {str(input.saved_config)!r} --viz-config {VIZ_CONFIG!r} "
            f"--output-dir {str(OUTPUT / 'figures_from_saved_results' / 'figure_3_candidate')!r}"
        )
    run:
        shell(run_stage(
            "figure_3_saved", output.state, log[0], params.command, no_override=True,
            completed_manifest=OUTPUT / "figures_from_saved_results" / "figure_3_candidate" / "figure_2_self_rate_provenance_manifest.json"
        ))
