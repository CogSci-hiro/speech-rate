"""Build one protected development-only Cerebral Cortex epoch variant."""

from __future__ import annotations

import json
import logging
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
from rate.revision.epochs import (
    EXPECTED_ORDERED_EVENT_IDS_SHA256,
    VARIANT_ORDER,
    build_time_geometry,
    extract_epoch_variant,
    load_and_validate_canonical_metadata,
    resolve_source_inventory,
    variant_output_names,
)
from rate.util import read_parquet_dataframe

LOGGER = logging.getLogger(__name__)
REQUIRES_CONFIG = False
METADATA_RUN_ID = (
    "canonical-metadata__primary-no-epoch-correction__common-case__"
    "predictor-metadata-only__development__cfg-d7082225dc85__run-411971317192"
)


def add_subparser(subparsers) -> ArgumentParser:
    parser = subparsers.add_parser(
        "cercor-build-epochs",
        help="Extract one protected result-independent revision epoch variant.",
    )
    parser.add_argument("--config", default=str(DEFAULT_REVISION_CONFIG_PATH))
    parser.add_argument("--variant", choices=VARIANT_ORDER, required=True)
    parser.add_argument(
        "--canonical-metadata", help="Step 3 canonical metadata parquet."
    )
    parser.add_argument("--dataset-index", help="Legacy dataset index parquet.")
    parser.add_argument(
        "--legacy-epochs-root", help="Submitted legacy epoch directory."
    )
    parser.add_argument(
        "--level",
        choices=[level.value for level in RunLevel],
        default=RunLevel.DEVELOPMENT.value,
    )
    parser.add_argument("--dry-run", action="store_true")
    return parser


def register_subparser(subparsers) -> ArgumentParser:
    return add_subparser(subparsers)


def _default_canonical_metadata(revision_root: Path) -> Path:
    return (
        revision_root
        / "development_only"
        / METADATA_RUN_ID
        / "outputs"
        / f"{METADATA_RUN_ID}__canonical_metadata.parquet"
    )


def run(args: Namespace, config: Mapping[str, Any] | None = None) -> int:
    """Plan or execute one complete non-reportable epoch variant."""
    del config
    try:
        revision_config = load_cercor_revision_config(Path(args.config))
        revision_root = Path(revision_config.revision["paths"]["revised_output_root"])
        legacy_root = revision_root.parent
        canonical_path = (
            Path(args.canonical_metadata)
            if args.canonical_metadata
            else _default_canonical_metadata(revision_root)
        )
        dataset_index_path = (
            Path(args.dataset_index)
            if args.dataset_index
            else legacy_root / "dataset/index.parquet"
        )
        legacy_epochs_root = (
            Path(args.legacy_epochs_root)
            if args.legacy_epochs_root
            else legacy_root / "epochs"
        )
        canonical = load_and_validate_canonical_metadata(canonical_path)
        dataset_index = read_parquet_dataframe(dataset_index_path)
        inventory = resolve_source_inventory(canonical, dataset_index)
        level = RunLevel(args.level)
        spec = RevisionRunSpec(
            analysis_name="epoch_extraction",
            preprocessing_variant=args.variant,
            sample_id="common_case",
            model_or_contrast_id="result_independent_epochs",
            permutation_level=level,
        )
        input_paths = [
            revision_config.source_path,
            canonical_path,
            dataset_index_path,
            *inventory.source_paths,
        ]
        if args.variant == "legacy_whole_epoch_correction":
            input_paths.extend(
                legacy_epochs_root / subject / "epochs-self_ipu_onset.fif"
                for subject in inventory.participants
            )
        output_names = variant_output_names(inventory.participants)
        plan = plan_revision_run(
            config=revision_config,
            spec=spec,
            repository_root=Path.cwd(),
            input_paths=input_paths,
            output_names=output_names,
        )
        geometry = build_time_geometry(revision_config)
        display = plan.as_dict()
        display["epoch_assertions"] = {
            "variant": args.variant,
            "canonical_epochs": len(canonical),
            "participants": len(inventory.participants),
            "dyads": int(canonical["dyad_id"].nunique()),
            "source_recordings": len(inventory.source_paths),
            "sfreq_hz": geometry.sfreq_hz,
            "time_bounds_s": [geometry.tmin_s, geometry.tmax_s],
            "samples": len(geometry.times_s),
            "negative_confirmatory_samples": int(geometry.confirmatory_mask.sum()),
            "ordered_event_ids_sha256": EXPECTED_ORDERED_EVENT_IDS_SHA256,
            "loads_eeg_samples_during_dry_run": False,
            "fits_models": False,
            "computes_rate_eeg_associations": False,
        }
        if args.dry_run:
            print(json.dumps(display, indent=2, sort_keys=True))
            return 0 if plan.qualifies else 1
        if level is not RunLevel.DEVELOPMENT:
            raise RevisionConfigError(
                "Epoch extraction is restricted to non-reportable development output."
            )
        plan.require_safe()
        output_paths = dict(zip(output_names, plan.output_paths, strict=True))
        payload = base_manifest_payload(
            config=revision_config,
            run_spec=spec,
            run_identity=plan.run_identity,
            git_state=plan.git_state,
            input_identities=plan.input_identities,
            planned_outputs=plan.output_paths,
            command="rate cercor-build-epochs",
            arguments=[
                "--config",
                str(args.config),
                "--variant",
                args.variant,
                "--canonical-metadata",
                str(canonical_path),
                "--dataset-index",
                str(dataset_index_path),
                "--legacy-epochs-root",
                str(legacy_epochs_root),
                "--level",
                level.value,
            ],
            working_directory=Path.cwd(),
            scientific=ScientificRunMetadata(
                ordered_event_ids_sha256=EXPECTED_ORDERED_EVENT_IDS_SHA256,
                total_trials=len(canonical),
                participants=len(inventory.participants),
                dyads=int(canonical["dyad_id"].nunique()),
                sensor_adjacency_identity="not_applicable_epoch_extraction",
            ),
            validation_checks=plan.validation_checks,
            validation_failures=plan.failures,
            warnings=[
                *plan.warnings,
                "No scientific model, inferential statistic, or rate-related EEG effect was computed.",
                *(
                    [
                        "Legacy whole-epoch output is replication-only and never confirmatory."
                    ]
                    if args.variant == "legacy_whole_epoch_correction"
                    else []
                ),
            ],
        )
        source_identities = {
            item.canonical_path: item.as_dict() for item in plan.input_identities
        }
        with RevisionManifestSession(plan.manifest_path, payload) as session:
            summary = extract_epoch_variant(
                canonical=canonical,
                inventory=inventory,
                config=revision_config,
                variant=args.variant,
                output_paths=output_paths,
                source_identities=source_identities,
                legacy_epochs_root=legacy_epochs_root,
            )
            session.record_validated_metadata(
                ordered_event_ids_sha256=EXPECTED_ORDERED_EVENT_IDS_SHA256,
                total_trials=len(canonical),
                participants=len(inventory.participants),
                dyads=int(canonical["dyad_id"].nunique()),
                validation_checks=[
                    "canonical_input_hashes",
                    "complete_event_coverage",
                    "recording_bounds",
                    "sampling_frequency",
                    "channel_order",
                    "negative_time_masks",
                    "variant_transformation",
                    "serialization_reload_integrity",
                    "legacy_reproduction_when_applicable",
                ],
            )
    except (OSError, ValueError, RuntimeError, RevisionConfigError) as exc:
        LOGGER.error("%s", exc)
        return 1

    print(
        json.dumps(
            {
                "status": "success",
                "run_identity": plan.run_identity,
                "variant": args.variant,
                "manifest": str(plan.manifest_path),
                "outputs": {key: str(value) for key, value in output_paths.items()},
                "validation": summary,
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0
