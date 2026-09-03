"""Validate the constrained Cerebral Cortex permutation backend on synthetic data."""

from __future__ import annotations

import json
import logging
import os
from argparse import ArgumentParser, Namespace
from pathlib import Path
from typing import Any, Mapping

from rate.revision import (
    DEFAULT_REVISION_CONFIG_PATH,
    RevisionConfigError,
    RevisionManifestSession,
    RevisionRunSpec,
    RunLevel,
    ScientificRunMetadata,
    base_manifest_payload,
    load_cercor_revision_config,
    plan_revision_run,
)
from rate.revision.permutation import (
    SCHEDULE_ALGORITHM,
    SCHEDULE_SCHEMA_PATH,
    load_schedule_bundle,
    run_synthetic_backend_validation,
    save_schedule_bundle,
    synthetic_validation_dataset,
)
from rate.revision.metadata import ordered_id_hash
from rate.revision.provenance import sha256_file

LOGGER = logging.getLogger(__name__)
REQUIRES_CONFIG = False
OUTPUT_NAMES = (
    "synthetic_permutation_schedule.npz",
    "synthetic_permutation_schedule_metadata.json",
    "synthetic_validation_summary.json",
    "mathematical_api_validation.md",
)


def add_subparser(subparsers) -> ArgumentParser:
    parser = subparsers.add_parser(
        "cercor-validate-permutations",
        help="Validate the constrained residual-permutation backend on synthetic data.",
    )
    parser.add_argument("--config", default=str(DEFAULT_REVISION_CONFIG_PATH))
    parser.add_argument(
        "--level",
        choices=[level.value for level in RunLevel],
        default=RunLevel.DEVELOPMENT.value,
    )
    parser.add_argument("--dry-run", action="store_true")
    return parser


def register_subparser(subparsers) -> ArgumentParser:
    return add_subparser(subparsers)


def _safe_write(path: Path, content: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.parent / f".{path.name}.building-{os.getpid()}"
    if path.exists() or temporary.exists():
        raise RevisionConfigError(f"Refusing to overwrite validation output: {path}")
    try:
        with temporary.open("xb") as stream:
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        os.link(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _validation_report(summary: Mapping[str, Any]) -> str:
    schedule = summary["schedule"]
    reconstruction = summary["freedman_lane"]
    statistics = summary["statistics"]
    api = summary["api"]
    return "\n".join(
        [
            "# Cerebral Cortex constrained permutation backend validation",
            "",
            "This development-only report was generated exclusively from deterministic synthetic data.",
            "No study EEG sample, study predictor, or revised scientific result was loaded.",
            "",
            "## Mathematical construction",
            "",
            f"- Schedule: `{schedule['algorithm']}`.",
            f"- Schedule SHA-256: `{schedule['schedule_sha256']}`.",
            f"- Seed: `{schedule['seed']}`; effective identity-bound seed: `{schedule['effective_seed']}`.",
            f"- Rows/blocks: {schedule['rows']} rows in {schedule['blocks']} participant-by-run blocks.",
            "- Each schedule is a unique nonidentity element of the direct product of within-block cyclic groups.",
            "- One row map is applied to the complete channel-by-time response.",
            "",
            "## Reduced-model reconstruction and refitting",
            "",
            f"- Residual definition: {reconstruction['residual_definition']}.",
            f"- Observed reconstruction maximum error: {reconstruction['maximum_observed_reconstruction_error']:.17g}.",
            f"- Permuted reconstruction maximum error: {reconstruction['maximum_permuted_reconstruction_error']:.17g}.",
            f"- Nuisance preservation maximum error: {reconstruction['nuisance_preservation_error']:.17g}.",
            f"- Actual mixed-model fits: {reconstruction['mixed_model_fit_count']} (one reduced, one observed full, one full per permutation).",
            "",
            "## API qualification",
            "",
            f"- Engine: `{api['engine']}`.",
            "- The unsupported lmeeeg 0.3.4 permutation API was not used or forced to accept explicit maps.",
            "- The wrapper calls the package's actual mixed-model fit API for reduced and full models.",
            "- Conditional residuals subtract both reduced fixed fitted values and participant random-intercept BLUPs.",
            "",
            "## Statistic validation",
            "",
            f"- Correction/tail: `{statistics['correction']}`, tail `{statistics['tail']}`.",
            f"- Monte Carlo formula: `{statistics['monte_carlo_formula']}`.",
            f"- Synthetic null-feature corrected p: {statistics['null_feature_corrected_p']:.17g}.",
            f"- Synthetic positive-feature corrected p: {statistics['positive_feature_corrected_p']:.17g}.",
            f"- Positive feature exceeded every null maximum: `{statistics['positive_feature_exceeds_every_null_maximum']}`.",
            "",
        ]
    )


def run(args: Namespace, config: Mapping[str, Any] | None = None) -> int:
    del config
    created: list[Path] = []
    try:
        revision_config = load_cercor_revision_config(Path(args.config))
        level = RunLevel(args.level)
        if level is not RunLevel.DEVELOPMENT:
            raise RevisionConfigError(
                "Permutation backend validation is restricted to development-only output."
            )
        stage = revision_config.revision["inference"]["permutation_stages"]["smoke"]
        n_permutations = int(stage["n_permutations"])
        seed = int(stage["seeds"]["self_rate"])
        synthetic_metadata, _ = synthetic_validation_dataset()
        synthetic_event_hash = ordered_id_hash(
            synthetic_metadata["event_id"].astype(str).tolist()
        )
        spec = RevisionRunSpec(
            analysis_name="permutation_backend_validation",
            preprocessing_variant="primary_no_epoch_correction",
            sample_id="synthetic_only",
            model_or_contrast_id="self_rate_backend",
            permutation_level=level,
        )
        plan = plan_revision_run(
            config=revision_config,
            spec=spec,
            repository_root=Path.cwd(),
            input_paths=[revision_config.source_path, SCHEDULE_SCHEMA_PATH],
            output_names=OUTPUT_NAMES,
        )
        display = plan.as_dict()
        display["backend_assertions"] = {
            "synthetic_only": True,
            "study_eeg_loaded": False,
            "study_predictors_loaded": False,
            "development_permutations": n_permutations,
            "seed": seed,
            "schedule_algorithm": SCHEDULE_ALGORITHM,
        }
        if args.dry_run:
            print(json.dumps(display, indent=2, sort_keys=True))
            return 0 if plan.qualifies else 1
        plan.require_safe()
        outputs = dict(zip(OUTPUT_NAMES, plan.output_paths, strict=True))
        payload = base_manifest_payload(
            config=revision_config,
            run_spec=spec,
            run_identity=plan.run_identity,
            git_state=plan.git_state,
            input_identities=plan.input_identities,
            planned_outputs=plan.output_paths,
            command="rate cercor-validate-permutations",
            arguments=["--config", str(args.config), "--level", level.value],
            working_directory=Path.cwd(),
            scientific=ScientificRunMetadata(
                ordered_event_ids_sha256=synthetic_event_hash,
                total_trials=len(synthetic_metadata),
                participants=int(synthetic_metadata["subject_id"].nunique()),
                dyads=0,
                model_formula="y ~ nuisance + target + (1|subject_id)",
                null_or_reduced_formula="y ~ nuisance + (1|subject_id)",
                fixed_effects=("nuisance", "target"),
                random_effects=("participant_random_intercept",),
                predictor_scaling={"source": "deterministic_synthetic_generator"},
                permutation_method=SCHEDULE_ALGORITHM,
                exchangeability_blocks=("subject_id", "run"),
                permutation_count=n_permutations,
                random_seed=seed,
                sensor_adjacency_identity="synthetic_grid_no_sensor_adjacency",
            ),
            validation_checks=plan.validation_checks,
            validation_failures=plan.failures,
            warnings=[
                *plan.warnings,
                "Development-only synthetic backend validation; never report scientifically.",
                "No study EEG, study predictor, behavioural model, or scientific EEG model was loaded or fit.",
            ],
        )
        payload["permutation_backend"] = {
            "synthetic_only": True,
            "algorithm": SCHEDULE_ALGORITHM,
            "seed": seed,
            "schedule_sha256": None,
            "ordered_event_ids_sha256": synthetic_event_hash,
            "block_identity_sha256": None,
            "residual_definition": (
                "conditional response residual: observed response minus reduced-model "
                "fixed fitted value and participant random-intercept BLUP"
            ),
            "full_model_refit_each_permutation": True,
            "explicit_schedule_supported_by_local_wrapper": True,
            "installed_lmeeeg_permutation_api_used": False,
        }
        with RevisionManifestSession(plan.manifest_path, payload) as session:
            summary, schedule = run_synthetic_backend_validation(
                n_permutations=n_permutations, seed=seed
            )
            schedule_payload = save_schedule_bundle(
                schedule,
                schedule_path=outputs["synthetic_permutation_schedule.npz"],
                metadata_path=outputs["synthetic_permutation_schedule_metadata.json"],
            )
            created.extend(
                [
                    outputs["synthetic_permutation_schedule.npz"],
                    outputs["synthetic_permutation_schedule_metadata.json"],
                ]
            )
            reloaded_schedule = load_schedule_bundle(
                schedule_path=outputs["synthetic_permutation_schedule.npz"],
                metadata_path=outputs["synthetic_permutation_schedule_metadata.json"],
                metadata=synthetic_metadata,
            )
            _safe_write(
                outputs["synthetic_validation_summary.json"],
                (json.dumps(summary, indent=2, sort_keys=True) + "\n").encode(),
            )
            created.append(outputs["synthetic_validation_summary.json"])
            _safe_write(
                outputs["mathematical_api_validation.md"],
                _validation_report(summary).encode(),
            )
            created.append(outputs["mathematical_api_validation.md"])
            session.payload["permutation_backend"].update(
                schedule_sha256=schedule.schedule_sha256,
                block_identity_sha256=schedule.blocks.block_identity_sha256,
                serialized_schedule_file_sha256=sha256_file(
                    outputs["synthetic_permutation_schedule.npz"]
                ),
                schedule_schema_validated=True,
                schedule_roundtrip_validated=bool(
                    schedule_payload["schedule_sha256"]
                    == reloaded_schedule.schedule_sha256
                    == schedule.schedule_sha256
                ),
            )
            session.record_validated_metadata(
                ordered_event_ids_sha256=synthetic_event_hash,
                total_trials=len(synthetic_metadata),
                participants=int(synthetic_metadata["subject_id"].nunique()),
                dyads=0,
                validation_checks=[
                    "uniform_direct_product_schedule",
                    "nonidentity_unique_bijections",
                    "within_participant_run_circular_shifts",
                    "shared_channel_time_row_map",
                    "conditional_reduced_model_reconstruction",
                    "actual_mixed_model_refits",
                    "temporal_autocorrelation_preservation",
                    "tfce_maximum_statistic_and_plus_one_p_values",
                    "schedule_schema_and_roundtrip_hashes",
                ],
            )
    except (OSError, ValueError, RuntimeError, RevisionConfigError) as exc:
        for path in created:
            path.unlink(missing_ok=True)
        LOGGER.error("%s", exc)
        return 1

    print(
        json.dumps(
            {
                "status": "success",
                "run_identity": plan.run_identity,
                "manifest": str(plan.manifest_path),
                "schedule_sha256": schedule.schedule_sha256,
                "outputs": {key: str(value) for key, value in outputs.items()},
                "validation": summary,
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0
