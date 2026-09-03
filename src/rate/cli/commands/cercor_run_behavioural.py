"""Run the protected definitive Cerebral Cortex behavioural gatekeeper."""

from __future__ import annotations

import json
import logging
import sys
from argparse import ArgumentParser, Namespace
from pathlib import Path
from typing import Any, Mapping

import pandas as pd

from rate.revision import (
    DEFAULT_REVISION_CONFIG_PATH,
    RevisionConfigError,
    RevisionRunSpec,
    RunLevel,
    identify_input,
    load_cercor_revision_config,
    plan_revision_run,
)
from rate.revision.behavioural import (
    build_compatibility_proof,
    finish_manifest,
    load_json,
    prepare_behavioural_data,
    run_r_backend,
    write_json_atomic,
    write_running_manifest,
    write_text_atomic,
)
from rate.util import read_parquet_dataframe

LOGGER = logging.getLogger(__name__)
REQUIRES_CONFIG = False

PRODUCER_RUN_ID = (
    "canonical-metadata__primary-no-epoch-correction__common-case__"
    "predictor-metadata-only__development__cfg-d7082225dc85__run-411971317192"
)
OUTPUT_NAMES = (
    "behavioural_analysis_table.csv",
    "behavioural_compatibility_proof.json",
    "behavioural_row_identities.json",
    "behavioural_backend_log.txt",
    "behavioural_model_objects.rds",
    "behavioural_coefficients.csv",
    "behavioural_likelihood_ratio_tests.csv",
    "behavioural_r2.csv",
    "behavioural_confidence_intervals.csv",
    "behavioural_model_diagnostics.json",
    "behavioural_residual_diagnostics.csv",
    "behavioural_participant_influence.csv",
    "behavioural_decision_summary.json",
    "behavioural_session_info.txt",
)


def add_subparser(subparsers) -> ArgumentParser:
    parser = subparsers.add_parser(
        "cercor-run-behavioural",
        help="Plan or run the protected Step 6 behavioural gatekeeper.",
    )
    parser.add_argument("--config", default=str(DEFAULT_REVISION_CONFIG_PATH))
    parser.add_argument("--canonical-metadata")
    parser.add_argument("--producer-manifest")
    parser.add_argument(
        "--r-script", default="workflow/scripts/cercor_behavioural_gatekeeper.R"
    )
    parser.add_argument(
        "--execute-study",
        action="store_true",
        help="Explicitly authorize the frozen definitive study-data fit.",
    )
    return parser


def register_subparser(subparsers) -> ArgumentParser:
    return add_subparser(subparsers)


def _default_paths(revision_root: Path) -> tuple[Path, Path]:
    run_root = revision_root / "development_only" / PRODUCER_RUN_ID
    canonical = run_root / "outputs" / f"{PRODUCER_RUN_ID}__canonical_metadata.parquet"
    manifest = run_root / "manifests" / f"{PRODUCER_RUN_ID}__run_provenance_manifest.json"
    return canonical, manifest


def _output_mapping(paths: tuple[Path, ...]) -> dict[str, Path]:
    return dict(zip(OUTPUT_NAMES, paths, strict=True))


def _model_specification(config) -> dict[str, Any]:
    behavioural = config.revision["behavioural"]
    primary = behavioural["primary"]
    local = behavioural["local_specificity"]
    return {
        "primary_formula": primary["formula"],
        "primary_rows": behavioural["common_case_observations"],
        "primary_reduced_model": primary["reduced_model"],
        "duration_adjusted_sensitivity": behavioural[
            "duration_adjusted_sensitivity"
        ],
        "joint_formula": local["joint_formula"],
        "joint_rows": local["comparison_sample_observations"],
        "joint_focal_test": local["focal_test"],
        "standalone_models_permitted": local[
            "standalone_adjacent_or_lag2_models"
        ],
        "optimiser": behavioural["optimiser"],
        "convergence": behavioural["convergence"],
        "singularity": behavioural["singularity"],
        "random_effect_simplification_sequence": behavioural[
            "random_effect_simplification_sequence"
        ],
        "reporting": behavioural["reporting"],
    }


def run(args: Namespace, config: Mapping[str, Any] | None = None) -> int:
    del config
    manifest_payload: dict[str, Any] | None = None
    manifest_path: Path | None = None
    plan = None
    try:
        revision_config = load_cercor_revision_config(Path(args.config))
        revision_root = Path(
            revision_config.revision["paths"]["revised_output_root"]
        )
        default_canonical, default_manifest = _default_paths(revision_root)
        canonical_path = (
            Path(args.canonical_metadata)
            if args.canonical_metadata
            else default_canonical
        )
        producer_manifest_path = (
            Path(args.producer_manifest)
            if args.producer_manifest
            else default_manifest
        )
        r_script = Path(args.r_script)
        producer_manifest = load_json(producer_manifest_path)
        compatibility = build_compatibility_proof(
            producer_manifest, revision_config
        )
        canonical = read_parquet_dataframe(canonical_path)
        prepared = prepare_behavioural_data(canonical, revision_config)

        spec = RevisionRunSpec(
            analysis_name="behavioural_gatekeeper",
            preprocessing_variant="primary_no_epoch_correction",
            sample_id="primary-4747-and-joint-lag2-4642",
            model_or_contrast_id="adjacent-within-and-conditional-lag2",
            permutation_level=RunLevel.DEFINITIVE,
        )
        plan = plan_revision_run(
            config=revision_config,
            spec=spec,
            repository_root=Path.cwd(),
            input_paths=[
                revision_config.source_path,
                canonical_path,
                producer_manifest_path,
                r_script,
            ],
            output_names=OUTPUT_NAMES,
            require_permutation_backend=False,
        )
        display = plan.as_dict()
        display["compatibility_proof"] = compatibility
        display["row_identities"] = prepared.row_identities
        display["model_specification"] = _model_specification(revision_config)
        display["execution_scope"] = {
            "loads_eeg": False,
            "fits_behavioural_models": bool(args.execute_study),
            "fits_eeg_models": False,
            "runs_parallel_workers": False,
        }
        if not args.execute_study:
            print(json.dumps(display, indent=2, sort_keys=True))
            return 0 if plan.qualifies else 1

        plan.require_safe()
        outputs = _output_mapping(plan.output_paths)
        manifest_path = plan.manifest_path
        manifest_payload = write_running_manifest(
            manifest_path,
            config=revision_config,
            run_identity=plan.run_identity,
            git=plan.git_state.as_dict(),
            inputs=[item.as_dict() for item in plan.input_identities],
            outputs=plan.output_paths,
            compatibility=compatibility,
            row_identities=prepared.row_identities,
            model_specification=_model_specification(revision_config),
            command=[sys.executable, "-m", "rate.cli.main", *sys.argv[1:]],
        )
        outputs["behavioural_analysis_table.csv"].parent.mkdir(
            parents=True, exist_ok=False
        )
        prepared.table.to_csv(
            outputs["behavioural_analysis_table.csv"],
            index=False,
            lineterminator="\n",
            float_format="%.17g",
            na_rep="<NA>",
        )
        write_json_atomic(
            outputs["behavioural_compatibility_proof.json"], compatibility
        )
        write_json_atomic(
            outputs["behavioural_row_identities.json"], prepared.row_identities
        )
        python_outputs = {
            "behavioural_analysis_table.csv",
            "behavioural_compatibility_proof.json",
            "behavioural_row_identities.json",
            "behavioural_backend_log.txt",
        }
        r_outputs = [
            outputs[name]
            for name in OUTPUT_NAMES
            if name not in python_outputs
        ]
        backend_log = run_r_backend(
            r_script, [outputs["behavioural_analysis_table.csv"], *r_outputs]
        )
        write_text_atomic(
            outputs["behavioural_backend_log.txt"],
            "STDOUT\n"
            + backend_log["stdout"]
            + "\nSTDERR\n"
            + backend_log["stderr"],
        )
        identities = [identify_input(path, force_hash=True) for path in plan.output_paths]
        missing = [item.canonical_path for item in identities if not item.exists]
        if missing:
            raise RevisionConfigError(
                f"Behavioural backend omitted planned outputs: {missing}"
            )
        finish_manifest(
            manifest_path,
            manifest_payload,
            output_identities=[item.as_dict() for item in identities],
            success=True,
        )
    except (OSError, ValueError, RuntimeError, RevisionConfigError) as exc:
        if manifest_payload is not None and manifest_path is not None:
            existing = []
            if plan is not None:
                existing = [
                    identify_input(path, force_hash=True).as_dict()
                    for path in plan.output_paths
                    if path.exists()
                ]
            finish_manifest(
                manifest_path,
                manifest_payload,
                output_identities=existing,
                success=False,
                error=f"{type(exc).__name__}: {exc}",
            )
        LOGGER.error("%s", exc)
        return 1

    print(
        json.dumps(
            {
                "status": "success",
                "run_identity": plan.run_identity,
                "manifest": str(manifest_path),
                "outputs": {
                    key: str(value)
                    for key, value in _output_mapping(plan.output_paths).items()
                },
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0
