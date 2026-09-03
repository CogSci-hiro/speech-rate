"""Build protected canonical metadata for the Cerebral Cortex revision."""

from __future__ import annotations

import json
import logging
from argparse import ArgumentParser, Namespace
from pathlib import Path
from typing import Any, Mapping

import pandas as pd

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
from rate.revision.metadata import (
    PAUSE_PROVENANCE_WARNING,
    build_canonical_metadata,
    load_shifted_annotation_intervals,
    write_canonical_outputs,
)
from rate.util import read_parquet_dataframe

LOGGER = logging.getLogger(__name__)
REQUIRES_CONFIG = False
OUTPUT_NAMES = (
    "canonical_metadata.parquet",
    "canonical_metadata.csv",
    "validation_summary.json",
    "trial_counts.csv",
    "data_dictionary.json",
)


def add_subparser(subparsers) -> ArgumentParser:
    parser = subparsers.add_parser(
        "cercor-build-metadata",
        help="Build result-free canonical metadata in the protected revision namespace.",
    )
    parser.add_argument("--config", default=str(DEFAULT_REVISION_CONFIG_PATH))
    parser.add_argument("--events", help="Submitted canonical events CSV.")
    parser.add_argument("--selection", help="Submitted common-case selection parquet.")
    parser.add_argument(
        "--level",
        choices=[level.value for level in RunLevel],
        default=RunLevel.DEVELOPMENT.value,
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the complete plan without creating outputs or a manifest.",
    )
    return parser


def register_subparser(subparsers) -> ArgumentParser:
    return add_subparser(subparsers)


def _input_paths(
    events_path: Path, selection_path: Path, config_path: Path
) -> list[Path]:
    if not events_path.is_file():
        return [config_path, events_path, selection_path]
    header = pd.read_csv(events_path, usecols=["annotations_path"])
    annotation_paths = sorted(
        {Path(value) for value in header["annotations_path"].dropna().astype(str)}
    )
    return [config_path, events_path, selection_path, *annotation_paths]


def _sample_assertions(config) -> dict[str, Any]:
    population = config.revision["population"]
    return {
        "common_case": dict(population["common_case"]),
        "latency_subsets": {
            key: dict(value) for key, value in population["latency_subsets"].items()
        },
        "lag2": {
            "definition": config.revision["behavioural"]["local_specificity"][
                "selection"
            ],
            "strictly_before_self_onset": True,
        },
    }


def run(args: Namespace, config: Mapping[str, Any] | None = None) -> int:
    """Plan or execute the protected metadata-only development run."""
    del config
    try:
        revision_config = load_cercor_revision_config(Path(args.config))
        legacy_root = Path(
            revision_config.revision["paths"]["revised_output_root"]
        ).parent
        events_path = (
            Path(args.events) if args.events else legacy_root / "events/events.csv"
        )
        selection_path = (
            Path(args.selection)
            if args.selection
            else legacy_root / "lmeeeg/both_effect/selection.parquet"
        )
        level = RunLevel(args.level)
        spec = RevisionRunSpec(
            analysis_name="canonical_metadata",
            preprocessing_variant="primary_no_epoch_correction",
            sample_id="common_case",
            model_or_contrast_id="predictor_metadata_only",
            permutation_level=level,
        )
        plan = plan_revision_run(
            config=revision_config,
            spec=spec,
            repository_root=Path.cwd(),
            input_paths=_input_paths(
                events_path, selection_path, revision_config.source_path
            ),
            output_names=OUTPUT_NAMES,
        )
        display = plan.as_dict()
        display["sample_assertions"] = _sample_assertions(revision_config)
        display["execution_scope"] = {
            "reads_eeg_samples": False,
            "generates_epochs": False,
            "fits_models": False,
            "computes_inferential_statistics": False,
            "generates_scientific_figures": False,
        }
        if args.dry_run:
            print(json.dumps(display, indent=2, sort_keys=True))
            return 0 if plan.qualifies else 1
        if level is not RunLevel.DEVELOPMENT:
            raise RevisionConfigError(
                "This implementation is restricted to a non-reportable development run."
            )
        plan.require_safe()

        payload = base_manifest_payload(
            config=revision_config,
            run_spec=spec,
            run_identity=plan.run_identity,
            git_state=plan.git_state,
            input_identities=plan.input_identities,
            planned_outputs=plan.output_paths,
            command="rate cercor-build-metadata",
            arguments=[
                "--config",
                str(args.config),
                "--events",
                str(events_path),
                "--selection",
                str(selection_path),
                "--level",
                level.value,
            ],
            working_directory=Path.cwd(),
            scientific=ScientificRunMetadata(),
            validation_checks=plan.validation_checks,
            validation_failures=plan.failures,
            warnings=[*plan.warnings, PAUSE_PROVENANCE_WARNING],
        )
        output_paths = dict(zip(OUTPUT_NAMES, plan.output_paths, strict=True))
        with RevisionManifestSession(plan.manifest_path, payload) as session:
            events = pd.read_csv(events_path)
            submitted_selection = read_parquet_dataframe(selection_path)
            annotations = load_shifted_annotation_intervals(events)
            result = build_canonical_metadata(
                events, submitted_selection, annotations, revision_config
            )
            summary = result.validation_summary
            session.record_validated_metadata(
                ordered_event_ids_sha256=summary["hashes"]["ordered_event_ids_sha256"],
                total_trials=summary["counts"]["observations"],
                participants=summary["counts"]["participants"],
                dyads=summary["counts"]["dyads"],
                validation_checks=summary["validation_checks"],
            )
            write_canonical_outputs(result, output_paths)
    except (OSError, ValueError, RuntimeError, RevisionConfigError) as exc:
        LOGGER.error("%s", exc)
        return 1

    print(
        json.dumps(
            {
                "status": "success",
                "reporting_level": level.value,
                "run_identity": plan.run_identity,
                "manifest": str(plan.manifest_path),
                "outputs": {key: str(value) for key, value in output_paths.items()},
                "validation_summary": result.validation_summary,
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0
