"""Run the protected Step 7 self-rate EEG gatekeeper."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from dataclasses import replace
import json
import logging
import multiprocessing as mp
import os
import time
from argparse import ArgumentParser, Namespace
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Callable, Iterator, Mapping

import numpy as np
import pandas as pd

from rate.revision import (
    DEFAULT_REVISION_CONFIG_PATH,
    RevisionConfigError,
    RevisionRunSpec,
    RunLevel,
    ScientificRunMetadata,
    base_manifest_payload,
    build_permutation_blocks,
    configuration_hash,
    generate_permutation_schedule,
    load_cercor_revision_config,
    plan_revision_run,
)
from rate.revision.eeg_gatekeeper import (
    EXPECTED_ORDERED_EVENT_IDS_SHA256,
    atomic_save_npz,
    build_biosemi64_adjacency,
    corrected_p_from_null_maxima,
    fit_full_model_maps,
    fit_full_t_only,
    gate_outcome,
    load_primary_negative_epoch_cube,
    load_negative_epoch_cube,
    null_maximum,
    prepare_partner_rate_metadata,
    prepare_self_rate_metadata,
    run_resumable_null_batches,
    signed_two_sided_tfce,
    stationarity_diagnostics,
    summarize_significant_components,
    to_lmeeeg_formula,
    validate_primary_epoch_inputs,
    validate_epoch_inputs,
    write_json,
)
from rate.revision.epochs import (
    build_time_geometry,
    load_and_validate_canonical_metadata,
    numeric_array_hash,
)
from rate.revision.mixed_model import feature_diagnostics_records
from rate.revision.paths import RevisionOutputGuard, atomic_write_bytes
from rate.revision.permutation import (
    SCHEDULE_ALGORITHM,
    fit_reduced_model_state,
    load_schedule_bundle,
    reconstruct_permuted_response,
    save_schedule_bundle,
)
from rate.revision.provenance import (
    identify_input,
    sha256_file,
    utc_now,
    validate_manifest_payload,
)
from rate.revision.self_rate_permutation_extension import (
    EXTENSION_CONFIG_PATH,
    EXTENSION_CONFIG_SHA256,
    extension_manifest_path,
    load_extension_config,
    qualify_parent_checkpoint,
    snapshot_historical_run,
)
from rate.revision.identity import build_run_identity

LOGGER = logging.getLogger(__name__)
REQUIRES_CONFIG = False

METADATA_RUN_ID = (
    "canonical-metadata__primary-no-epoch-correction__common-case__"
    "predictor-metadata-only__development__cfg-d7082225dc85__run-411971317192"
)
EPOCH_RUN_ID = (
    "epoch-extraction__primary-no-epoch-correction__common-case__"
    "result-independent-epochs__development__cfg-d7082225dc85__run-fce7535c0e34"
)
SENSITIVITY_EPOCH_RUNS = {
    "sensitivity_early_baseline": (
        "epoch-extraction__sensitivity-early-baseline__common-case__"
        "result-independent-epochs__development__cfg-d7082225dc85__run-f50870d902a0"
    ),
    "sensitivity_preonset_detrend": (
        "epoch-extraction__sensitivity-preonset-detrend__common-case__"
        "result-independent-epochs__development__cfg-d7082225dc85__run-35969aaf49d7"
    ),
}
SENSITIVITY_EPOCH_IDENTITIES = {
    "sensitivity_early_baseline": {
        "epoch_index_sha256": "954d29385b599c761579e50f86a9d3f70348d191a6b16f7109b6afbaa284e67b",
        "epoch_index_scientific_sha256": "12e42a3f666e9219e8b6e18ad5765ac47bd7a7cde72874c21e571d342b9ed2ae",
        "epoch_data_sha256": "ff90ad0709ef3d98f9b5353b904993b2408aed4259c6744fa562e8854ce715f6",
    },
    "sensitivity_preonset_detrend": {
        "epoch_index_sha256": "9358dd341ece04c3917f1153bb52105f4c4b93e1247d78b72fec183ecfa34f5f",
        "epoch_index_scientific_sha256": "4ab18a114289d6930f25091c94c8c86517aeeea45e12c7278a8d4465ac134e58",
        "epoch_data_sha256": "2549a8760b32187fc76fadda1b3b3c98597ce4ac5901477ca78efe12a7619321",
    },
}
SENSITIVITY_VARIANTS = tuple(SENSITIVITY_EPOCH_RUNS)
SENSITIVITY_TARGETS = (500, 1000, 5000)
SENSITIVITY_SCHEDULE_CAPACITY = 5000
SENSITIVITY_SCHEDULE_SEED = 2026090321
SENSITIVITY_PRODUCER_CONFIG_SHA256 = (
    "d7082225dc85c8b88b59e2d33a392efb2e8380634d4860215876752706b27759"
)
SENSITIVITY_PRODUCER_DIRTY_COMMIT = "d9c0ff8477c56fd30ac8a4ea61603ba78adc09a0"
SENSITIVITY_PRODUCER_RECONCILIATION_COMMIT = "d350f3c839457f7da257cf6df50fbaff3ff89284"
SENSITIVITY_PRODUCER_DIRTY_FILES = (
    "docs/cercor_revision_developer.md",
    "src/rate/cli/main.py",
    "src/rate/revision/__init__.py",
    "docs/cercor_revision_epoch_trace_2026-09-03.md",
    "src/rate/cli/commands/cercor_build_epochs.py",
    "src/rate/revision/epochs.py",
    "tests/unit/test_cercor_revision_epochs.py",
)
HISTORICAL_STEP7_INTERMEDIATE_RUN_ID = (
    "self-rate-eeg-gatekeeper__primary-no-epoch-correction__"
    "common-case-4747-negative-time-64x128__self-rate-partial-t-two-sided-tfce__"
    "intermediate__cfg-e4af4a5a352e__run-213d39a8f9dc"
)
OUTPUT_NAMES = (
    "self_rate_permutation_schedule.npz",
    "self_rate_permutation_schedule_metadata.json",
    "self_rate_compatibility_proof.json",
    "self_rate_adjacency_audit.json",
    "self_rate_reduced_fit_diagnostics.json",
    "self_rate_observed_fit_diagnostics.json",
    "self_rate_permutation_fit_diagnostics.json",
    "self_rate_permutation_checkpoint.npz",
    "self_rate_stationarity_diagnostics.json",
    "self_rate_sensor_time_maps.npz",
    "self_rate_gatekeeper_summary.json",
)
PARTNER_OUTPUT_NAMES = tuple(
    name.replace("self_rate", "partner_rate") for name in OUTPUT_NAMES
)

STEP7_DEFINITIVE_RUN_ID = (
    "self-rate-eeg-gatekeeper__primary-no-epoch-correction__"
    "common-case-4747-negative-time-64x128__self-rate-partial-t-two-sided-tfce__"
    "definitive__cfg-e4af4a5a352e__run-1f345c1b9030"
)
STEP7_DEFINITIVE_CONFIG_SHA256 = (
    "e4af4a5a352e322488a882e86d9636d5d0dfaf37e98b959311829f14a174d009"
)

STEP7_LEVELS = frozenset((RunLevel.INTERMEDIATE, RunLevel.DEFINITIVE))
MAX_PERMUTATION_WORKERS = 5
AUTHORIZED_PARALLEL_RESUME_SOURCE_COMMIT = "cf74a06a7230fb2f83853fb2a1c5cc6c07a942fc"
AUTHORIZED_STEP8_RESUME_SOURCE_COMMIT = "4a2a17920552b05744fafacae23ff198e3016470"
_PARALLEL_WORKER_STATE: dict[str, Any] | None = None


def step7_run_identity(revision_config, level: RunLevel) -> str:
    """Return the Step-7 identity for the supplied frozen config snapshot."""
    if (
        level is RunLevel.DEFINITIVE
        and os.environ.get("RATE_REPRO_EXECUTION") != "1"
    ):
        return STEP7_DEFINITIVE_RUN_ID
    return build_run_identity(
        revision_config,
        RevisionRunSpec(
            analysis_name="self_rate_eeg_gatekeeper",
            preprocessing_variant="primary_no_epoch_correction",
            sample_id="common_case_4747_negative_time_64x128",
            model_or_contrast_id="self_rate_partial_t_two_sided_tfce",
            permutation_level=level,
        ),
    )


def add_subparser(subparsers) -> ArgumentParser:
    parser = subparsers.add_parser(
        "cercor-run-self-rate-eeg",
        help="Plan, start, or resume the protected self-rate EEG gatekeeper.",
    )
    parser.add_argument("--config", default=str(DEFAULT_REVISION_CONFIG_PATH))
    parser.add_argument("--canonical-metadata")
    parser.add_argument("--epoch-index")
    parser.add_argument("--epoch-validation")
    parser.add_argument("--epoch-manifest")
    parser.add_argument(
        "--preprocessing-variant",
        choices=("primary_no_epoch_correction", *SENSITIVITY_VARIANTS),
        default="primary_no_epoch_correction",
    )
    parser.add_argument(
        "--execution-target",
        type=int,
        choices=SENSITIVITY_TARGETS,
        help="Extendable sensitivity prefix target; required only for sensitivities.",
    )
    parser.add_argument("--extension-config", default=str(EXTENSION_CONFIG_PATH))
    parser.add_argument(
        "--level", choices=[level.value for level in RunLevel], default="intermediate"
    )
    parser.add_argument("--batch-size", type=int, default=5)
    parser.add_argument("--permutation-workers", type=int, default=1)
    parser.add_argument("--resume-from-implementation-commit")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--execute-study",
        action="store_true",
        help="Explicitly authorize loading study EEG and fitting the frozen model.",
    )
    return parser


def register_subparser(subparsers) -> ArgumentParser:
    return add_subparser(subparsers)


def _default_paths(
    revision_root: Path, variant: str = "primary_no_epoch_correction"
) -> tuple[Path, Path, Path, Path]:
    development = revision_root / "development_only"
    canonical = (
        development
        / METADATA_RUN_ID
        / "outputs"
        / f"{METADATA_RUN_ID}__canonical_metadata.parquet"
    )
    epoch_run_id = (
        EPOCH_RUN_ID
        if variant == "primary_no_epoch_correction"
        else SENSITIVITY_EPOCH_RUNS[variant]
    )
    epoch_root = development / epoch_run_id
    epoch_index = (
        epoch_root / "outputs" / f"{epoch_run_id}__ordered_epoch_index.parquet"
    )
    validation = (
        epoch_root / "outputs" / f"{epoch_run_id}__transformation_validation.json"
    )
    producer_manifest = (
        epoch_root / "manifests" / f"{epoch_run_id}__run_provenance_manifest.json"
    )
    return canonical, epoch_index, validation, producer_manifest


def _output_mapping(
    paths: tuple[Path, ...], output_names: tuple[str, ...] = OUTPUT_NAMES
) -> dict[str, Path]:
    return dict(zip(output_names, paths, strict=True))


def _sensitivity_output_names(target: int) -> tuple[str, ...]:
    return (
        *tuple(
            name for name in OUTPUT_NAMES if name != "self_rate_gatekeeper_summary.json"
        ),
        f"self_rate_gatekeeper_summary_{target}.json",
    )


def _target_specific_sensitivity_plan(plan, output_names: tuple[str, ...], target: int):
    """Keep completed milestone maps immutable while sharing the live checkpoint."""
    if target == 500:
        return plan
    paths = list(plan.output_paths)
    index = output_names.index("self_rate_sensor_time_maps.npz")
    original = paths[index]
    paths[index] = original.with_name(f"{original.stem}_{target}{original.suffix}")
    return replace(plan, output_paths=tuple(paths))


def _validate_sensitivity_producer(
    *,
    variant: str,
    producer_manifest_path: Path,
    revision_config,
    epoch_index_path: Path,
    validation_path: Path,
    epoch_index: pd.DataFrame,
) -> Mapping[str, Any]:
    """Validate the historical transformed-epoch producer and retain its caveat."""
    payload = json.loads(producer_manifest_path.read_text(encoding="utf-8"))
    validate_manifest_payload(payload)
    expected_run_id = SENSITIVITY_EPOCH_RUNS[variant]
    reproduced_run_id = build_run_identity(
        revision_config,
        RevisionRunSpec(
            analysis_name="epoch_extraction",
            preprocessing_variant=variant,
            sample_id="common_case",
            model_or_contrast_id="result_independent_epochs",
            permutation_level=RunLevel.DEVELOPMENT,
        ),
    )
    historical_identity = (
        payload.get("run_identity") == expected_run_id
        and payload.get("configuration", {}).get("sha256")
        == SENSITIVITY_PRODUCER_CONFIG_SHA256
    )
    reproduced_identity = (
        payload.get("run_identity") == reproduced_run_id
        and payload.get("configuration", {}).get("sha256")
        == revision_config.config_hash
        and os.environ.get("RATE_REPRO_EXECUTION") == "1"
    )
    if (
        not (historical_identity or reproduced_identity)
        or payload.get("lifecycle", {}).get("status") != "success"
        or not payload.get("lifecycle", {}).get("complete")
    ):
        raise RevisionConfigError(
            f"Historical {variant} producer identity or completion changed."
        )
    producer_git = payload.get("git", {})
    historical_dirty_producer = (
        producer_git.get("commit_hash") == SENSITIVITY_PRODUCER_DIRTY_COMMIT
        and producer_git.get("dirty") is True
        and tuple(producer_git.get("dirty_files", ()))
        == SENSITIVITY_PRODUCER_DIRTY_FILES
    )
    clean_reproduction_producer = (
        producer_git.get("dirty") is False
        and os.environ.get("RATE_REPRO_EXECUTION") == "1"
    )
    if not historical_dirty_producer and not clean_reproduction_producer:
        raise RevisionConfigError(
            f"{variant} producer is neither the qualified historical artifact nor "
            "a clean isolated reproduction artifact."
        )
    old_revision = payload["configuration"]["snapshot"]["cercor_revision_2026"]
    current = revision_config.revision
    relevant = {
        "events": current["events"],
        "eeg_time": current["eeg_time"],
        "epoch_variants": current["epoch_variants"],
        "input_path_settings": {
            key: current["paths"][key]
            for key in (
                "continuous_input_kind",
                "continuous_input_filter_hz",
                "continuous_input_sampling_hz",
                "revision_namespace",
            )
        },
    }
    historical_relevant = {
        "events": old_revision["events"],
        "eeg_time": old_revision["eeg_time"],
        "epoch_variants": old_revision["epoch_variants"],
        "input_path_settings": {
            key: old_revision["paths"][key] for key in relevant["input_path_settings"]
        },
    }
    if historical_relevant != relevant:
        raise RevisionConfigError(
            f"Historical {variant} producer settings differ from current requirements."
        )
    required_paths = {
        str(epoch_index_path.resolve()),
        str(validation_path.resolve()),
        *(
            str(Path(value).resolve())
            for value in epoch_index["epoch_file"].astype(str)
        ),
    }
    recorded = {
        str(Path(str(item.get("canonical_path", ""))).resolve()): item
        for item in payload.get("outputs", [])
    }
    missing = sorted(required_paths.difference(recorded))
    if missing:
        raise RevisionConfigError(
            f"Historical {variant} producer manifest omits {missing[0]}."
        )
    checked = 0
    for path_string in sorted(required_paths):
        current_identity = identify_input(Path(path_string), force_hash=True).as_dict()
        record = recorded[path_string]
        if (
            not current_identity["exists"]
            or current_identity["sha256"] != record.get("sha256")
            or current_identity["size_bytes"] != record.get("size_bytes")
        ):
            raise RevisionConfigError(
                f"Historical {variant} output identity changed: {path_string}."
            )
        checked += 1
    geometry = build_time_geometry(revision_config)
    if (
        variant == "sensitivity_early_baseline"
        and int(geometry.early_baseline_mask.sum()) != 33
    ):
        raise RevisionConfigError("Frozen early baseline is not exactly 33 samples.")
    return {
        "status": (
            "qualified_with_recorded_dirty_producer_limitation"
            if historical_dirty_producer
            else "qualified_clean_reproduction_producer"
        ),
        "producer_manifest": str(producer_manifest_path),
        "producer_configuration_sha256": SENSITIVITY_PRODUCER_CONFIG_SHA256,
        "producer_git_commit": SENSITIVITY_PRODUCER_DIRTY_COMMIT,
        "producer_git_dirty": bool(producer_git.get("dirty")),
        "producer_dirty_files": list(producer_git.get("dirty_files", ())),
        "producer_dirty_state_reconciled_in_later_commit": (
            SENSITIVITY_PRODUCER_RECONCILIATION_COMMIT
        ),
        "residual_provenance_limitation": (
            "The transformed epochs were produced from a recorded dirty worktree; "
            "actual artifacts and all relevant frozen settings qualify, but upstream "
            "production provenance is not relabelled clean."
            if historical_dirty_producer
            else "none; exact frozen transformed-array hashes were reproduced by a clean v1 descendant"
        ),
        "relevant_configuration_sha256": configuration_hash(relevant),
        "verified_output_count": checked,
        "all_required_output_hashes_match": True,
        "regeneration_required": False,
    }


def _historical_schedule_compatibility(
    *, revision_root: Path, model_metadata: pd.DataFrame, master_schedule
) -> Mapping[str, Any]:
    output_root = (
        revision_root
        / RunLevel.INTERMEDIATE.directory_name
        / HISTORICAL_STEP7_INTERMEDIATE_RUN_ID
        / "outputs"
    )
    base = f"{HISTORICAL_STEP7_INTERMEDIATE_RUN_ID}__self_rate_permutation_schedule"
    historical = load_schedule_bundle(
        schedule_path=output_root / f"{base}.npz",
        metadata_path=output_root / f"{base}_metadata.json",
        metadata=model_metadata,
    )
    regenerated_1000 = generate_permutation_schedule(
        master_schedule.blocks,
        n_permutations=1000,
        seed=SENSITIVITY_SCHEDULE_SEED,
    )
    if (
        historical.schedule_sha256 != regenerated_1000.schedule_sha256
        or not np.array_equal(historical.row_maps, master_schedule.row_maps[:1000])
        or not np.array_equal(historical.offsets, master_schedule.offsets[:1000])
    ):
        raise RevisionConfigError(
            "Extendable sensitivity schedule is not compatible with historical Step 7."
        )
    return {
        "status": "ok",
        "seed": SENSITIVITY_SCHEDULE_SEED,
        "master_capacity": SENSITIVITY_SCHEDULE_CAPACITY,
        "master_schedule_sha256": master_schedule.schedule_sha256,
        "historical_1000_schedule_sha256": historical.schedule_sha256,
        "regenerated_1000_schedule_sha256": regenerated_1000.schedule_sha256,
        "first_1000_row_maps_and_offsets_equal": True,
    }


def _step7_stage(revision_config, level: RunLevel) -> Mapping[str, Any]:
    """Resolve the validated intermediate or definitive permutation stage."""
    if level not in STEP7_LEVELS:
        raise RevisionConfigError(
            "Step 7 permits only the intermediate and definitive levels."
        )
    return revision_config.revision["inference"]["permutation_stages"][level.value]


def _reporting_status(level: RunLevel, *, sensitivity_target: int | None = None) -> str:
    """Keep intermediate reporting provisional and label definitive output final."""
    if sensitivity_target is not None:
        return {
            500: "preliminary_priority_guiding_not_manuscript_final",
            1000: "authorized_extension_reporting_milestone_not_stopping_gate",
            5000: "authorized_extension_final_5000_permutations",
        }[sensitivity_target]
    if level is RunLevel.INTERMEDIATE:
        return "intermediate_provisional_not_manuscript_final"
    if level is RunLevel.DEFINITIVE:
        return "definitive_reported"
    raise RevisionConfigError(
        "Step 7 reporting is defined only for intermediate and definitive levels."
    )


def _validate_execution_amendment(
    args: Namespace,
    level: RunLevel,
    *,
    partner_rate: bool = False,
    sensitivity: bool = False,
) -> None:
    workers = int(args.permutation_workers)
    if workers < 1 or workers > MAX_PERMUTATION_WORKERS:
        raise RevisionConfigError(
            f"Step 7 permits 1-{MAX_PERMUTATION_WORKERS} permutation workers."
        )
    if partner_rate:
        if level is not RunLevel.INTERMEDIATE:
            raise RevisionConfigError(
                "Step 8 permits only the 1,000-permutation intermediate level."
            )
        source_commit = getattr(args, "resume_from_implementation_commit", None)
        if source_commit is not None and (
            not args.resume or source_commit != AUTHORIZED_STEP8_RESUME_SOURCE_COMMIT
        ):
            raise RevisionConfigError(
                "Step 8 implementation handoff requires --resume and the exact "
                "authorized pre-fix commit."
            )
        return
    if workers > 1 and level is not RunLevel.DEFINITIVE and not sensitivity:
        raise RevisionConfigError(
            "Concurrent permutation workers are authorized only for definitive Step 7."
        )
    source_commit = getattr(args, "resume_from_implementation_commit", None)
    if source_commit is not None:
        if not args.resume:
            raise RevisionConfigError(
                "An implementation-commit handoff is valid only with --resume."
            )
        if sensitivity and getattr(args, "extension_config", None) is not None:
            return
        if source_commit != AUTHORIZED_PARALLEL_RESUME_SOURCE_COMMIT:
            raise RevisionConfigError(
                "Implementation-commit handoff does not match the authorized source."
            )


def _sensitivity_execution_settings(
    args: Namespace, *, partner_rate: bool
) -> tuple[str, int | None]:
    variant = str(getattr(args, "preprocessing_variant", "primary_no_epoch_correction"))
    target = getattr(args, "execution_target", None)
    if partner_rate and (
        variant != "primary_no_epoch_correction" or target is not None
    ):
        raise RevisionConfigError("Step 8 cannot route to self-rate sensitivities.")
    if variant == "primary_no_epoch_correction":
        if target is not None:
            raise RevisionConfigError(
                "--execution-target is reserved for preprocessing sensitivities."
            )
        return variant, None
    if target is None:
        raise RevisionConfigError(
            "A preprocessing sensitivity requires --execution-target."
        )
    if int(target) not in SENSITIVITY_TARGETS:
        raise RevisionConfigError("Unsupported sensitivity execution target.")
    if str(args.level) != RunLevel.INTERMEDIATE.value:
        raise RevisionConfigError(
            "Sensitivity scientific identity uses the intermediate protected namespace."
        )
    return variant, int(target)


def _initialize_parallel_permutation_worker(
    fitted_values_path: str,
    residuals_path: str,
    model_metadata: pd.DataFrame,
    formula: str,
    effect: str,
    expected_design: np.ndarray,
    expected_columns: tuple[str, ...],
    numerical_fitting: Mapping[str, Any],
    adjacency,
    tfce_parameters: Mapping[str, float],
) -> None:
    """Attach one spawned worker to read-only reduced-state arrays."""
    global _PARALLEL_WORKER_STATE
    _PARALLEL_WORKER_STATE = {
        "fitted_values": np.load(fitted_values_path, mmap_mode="r", allow_pickle=False),
        "residuals": np.load(residuals_path, mmap_mode="r", allow_pickle=False),
        "model_metadata": model_metadata,
        "formula": formula,
        "effect": effect,
        "expected_design": expected_design,
        "expected_columns": expected_columns,
        "numerical_fitting": numerical_fitting,
        "adjacency": adjacency,
        "tfce_parameters": tfce_parameters,
    }


def _evaluate_parallel_permutation(
    task: tuple[int, np.ndarray],
) -> tuple[int, float, Mapping[str, Any]]:
    """Fit and transform one predetermined permutation in an isolated worker."""
    if _PARALLEL_WORKER_STATE is None:
        raise RevisionConfigError("Parallel permutation worker was not initialized.")
    permutation_index, row_map = task
    state = _PARALLEL_WORKER_STATE
    diagnostics: list[Mapping[str, Any]] = []
    permuted = reconstruct_permuted_response(
        state["fitted_values"], state["residuals"], row_map
    )
    statistic = fit_full_t_only(
        permuted,
        state["model_metadata"],
        formula=state["formula"],
        effect=state["effect"],
        expected_design=state["expected_design"],
        expected_columns=state["expected_columns"],
        numerical_fitting=state["numerical_fitting"],
        diagnostics_callback=diagnostics.append,
    )
    if len(diagnostics) != 1:
        raise RevisionConfigError(
            "Parallel permutation did not return exactly one optimizer summary."
        )
    transformed = signed_two_sided_tfce(
        statistic,
        adjacency=state["adjacency"],
        parameters=state["tfce_parameters"],
    )
    return permutation_index, null_maximum(transformed), dict(diagnostics[0])


@contextmanager
def _parallel_batch_evaluator(
    *,
    workers: int,
    fitted_values: np.ndarray,
    residuals: np.ndarray,
    model_metadata: pd.DataFrame,
    formula: str,
    effect: str,
    expected_design: np.ndarray,
    expected_columns: tuple[str, ...],
    numerical_fitting: Mapping[str, Any],
    adjacency,
    tfce_parameters: Mapping[str, float],
    diagnostics_callback: Callable[[Mapping[str, Any]], None],
) -> Iterator[Callable[[int, np.ndarray], np.ndarray] | None]:
    """Provide an ordered batch evaluator while keeping one checkpoint writer."""
    if workers == 1:
        yield None
        return
    with TemporaryDirectory(prefix="cercor_step7_parallel_", dir="/tmp") as directory:
        fitted_values_path = Path(directory) / "reduced_fitted_values.npy"
        residuals_path = Path(directory) / "reduced_residuals.npy"
        np.save(fitted_values_path, fitted_values, allow_pickle=False)
        np.save(residuals_path, residuals, allow_pickle=False)
        context = mp.get_context("spawn")
        with ProcessPoolExecutor(
            max_workers=workers,
            mp_context=context,
            initializer=_initialize_parallel_permutation_worker,
            initargs=(
                str(fitted_values_path),
                str(residuals_path),
                model_metadata,
                formula,
                effect,
                expected_design,
                expected_columns,
                numerical_fitting,
                adjacency,
                tfce_parameters,
            ),
        ) as executor:

            def evaluate(batch_start: int, row_maps: np.ndarray) -> np.ndarray:
                tasks = [
                    (batch_start + offset, np.asarray(row_map, dtype=np.int64))
                    for offset, row_map in enumerate(row_maps)
                ]
                results = list(
                    executor.map(_evaluate_parallel_permutation, tasks, chunksize=1)
                )
                expected_indices = list(range(batch_start, batch_start + len(row_maps)))
                actual_indices = [index for index, _, _ in results]
                if actual_indices != expected_indices:
                    raise RevisionConfigError(
                        "Parallel permutation results changed schedule-index order."
                    )
                for _, _, diagnostics in results:
                    diagnostics_callback(diagnostics)
                return np.asarray([maximum for _, maximum, _ in results], dtype=float)

            yield evaluate


def _gate_outcome_for_level(
    minimum_corrected_p: float, *, level: RunLevel, alpha: float
) -> str:
    """Apply the frozen intermediate or definitive decision label."""
    if level is RunLevel.INTERMEDIATE:
        return gate_outcome(minimum_corrected_p)
    if level is RunLevel.DEFINITIVE:
        return "passed" if minimum_corrected_p <= alpha else "failed"
    raise RevisionConfigError(
        "Step 7 gate outcomes are defined only for intermediate and definitive levels."
    )


def _validate_completed_intermediate_manifest(
    revision_config, revision_root: Path
) -> Mapping[str, Any]:
    """Require the successful frozen intermediate run before definitive inference."""
    run_identity = step7_run_identity(revision_config, RunLevel.INTERMEDIATE)
    manifest_path = (
        revision_root
        / RunLevel.INTERMEDIATE.directory_name
        / run_identity
        / "manifests"
        / f"{run_identity}__run_provenance_manifest.json"
    )
    if not manifest_path.is_file():
        raise RevisionConfigError(
            "Definitive Step 7 requires the completed intermediate manifest."
        )
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    validate_manifest_payload(payload)
    stage = _step7_stage(revision_config, RunLevel.INTERMEDIATE)
    expected = {
        "run_identity": run_identity,
        "configuration_sha256": revision_config.config_hash,
        "permutation_count": int(stage["n_permutations"]),
        "random_seed": int(stage["seeds"]["self_rate"]),
    }
    actual = {
        "run_identity": payload.get("run_identity"),
        "configuration_sha256": payload.get("configuration", {}).get("sha256"),
        "permutation_count": payload.get("scientific_design", {}).get(
            "permutation_count"
        ),
        "random_seed": payload.get("scientific_design", {}).get("random_seed"),
    }
    lifecycle = payload.get("lifecycle", {})
    if (
        actual != expected
        or lifecycle.get("status") != "success"
        or not lifecycle.get("complete")
    ):
        raise RevisionConfigError(
            "Definitive Step 7 intermediate-manifest identity or completion changed."
        )
    recorded_outputs = payload.get("outputs", [])
    if not recorded_outputs or any(
        not item.get("exists") or not Path(item.get("canonical_path", "")).is_file()
        for item in recorded_outputs
    ):
        raise RevisionConfigError(
            "Definitive Step 7 requires all recorded intermediate outputs."
        )
    return {
        "status": "ok",
        "manifest_path": str(manifest_path),
        **expected,
    }


def _validate_completed_step7_definitive_manifest(
    revision_config, revision_root: Path
) -> Mapping[str, Any]:
    """Prove the completed Step 7 run remains intact and scientifically compatible."""
    run_identity = step7_run_identity(revision_config, RunLevel.DEFINITIVE)
    manifest_path = (
        revision_root
        / RunLevel.DEFINITIVE.directory_name
        / run_identity
        / "manifests"
        / f"{run_identity}__run_provenance_manifest.json"
    )
    if not manifest_path.is_file():
        raise RevisionConfigError(
            "Step 8 requires the completed definitive Step 7 provenance manifest."
        )
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    validate_manifest_payload(payload)
    if (
        payload.get("run_identity") != run_identity
        or payload.get("configuration", {}).get("sha256")
        != (
            revision_config.config_hash
            if os.environ.get("RATE_REPRO_EXECUTION") == "1"
            else STEP7_DEFINITIVE_CONFIG_SHA256
        )
        or payload.get("scientific_design", {}).get("permutation_count") != 5000
        or payload.get("lifecycle", {}).get("status") != "success"
        or not payload.get("lifecycle", {}).get("complete")
    ):
        raise RevisionConfigError(
            "Completed Step 7 manifest identity, configuration, count, or status changed."
        )
    recorded_outputs = payload.get("outputs", [])
    if not recorded_outputs:
        raise RevisionConfigError("Completed Step 7 manifest records no outputs.")
    for item in recorded_outputs:
        path = Path(str(item.get("canonical_path", "")))
        if not item.get("exists") or not path.is_file():
            raise RevisionConfigError(f"Completed Step 7 output is missing: {path}.")
        current = identify_input(path, force_hash=True).as_dict()
        if current.get("sha256") != item.get("sha256"):
            raise RevisionConfigError(f"Completed Step 7 output hash changed: {path}.")

    old_revision = payload["configuration"]["snapshot"]["cercor_revision_2026"]
    current_revision = revision_config.revision
    protected_paths = (
        ("population", "common_case"),
        ("eeg_time",),
        ("epoch_variants", "variants", "primary_no_epoch_correction"),
        ("inference", "permutation_scheme"),
        ("inference", "tfce"),
        ("inference", "permutation_stages"),
        ("eeg_models", "scaling"),
        ("eeg_models", "self_rate_primary"),
    )

    def resolve(mapping: Mapping[str, Any], path: tuple[str, ...]) -> Any:
        value: Any = mapping
        for key in path:
            value = value[key]
        return value

    changed = [
        ".".join(path)
        for path in protected_paths
        if resolve(old_revision, path) != resolve(current_revision, path)
    ]
    if changed:
        raise RevisionConfigError(
            f"Step 7 scientific configuration changed in protected paths: {changed}."
        )
    return {
        "status": "ok",
        "manifest_path": str(manifest_path),
        "run_identity": run_identity,
        "configuration_sha256": (
            revision_config.config_hash
            if os.environ.get("RATE_REPRO_EXECUTION") == "1"
            else STEP7_DEFINITIVE_CONFIG_SHA256
        ),
        "permutation_count": 5000,
        "recorded_output_count": len(recorded_outputs),
        "all_recorded_output_hashes_match": True,
        "step7_scientific_configuration_resolves_identically": True,
        "protected_configuration_paths": [".".join(path) for path in protected_paths],
        "current_configuration_additions_do_not_change_step7_protected_paths": True,
    }


def _write_manifest(path: Path, payload: Mapping[str, Any]) -> None:
    validate_manifest_payload(payload)
    atomic_write_bytes(
        path, (json.dumps(payload, indent=2, sort_keys=True) + "\n").encode("utf-8")
    )


def _bootstrap_sensitivity_extension_manifest(
    *,
    path: Path,
    parent_manifest: Path,
    plan,
    qualification: Mapping[str, Any],
) -> None:
    """Create an extension lifecycle without reopening the successful 500 manifest."""
    if path.exists():
        return
    payload = json.loads(parent_manifest.read_text(encoding="utf-8"))
    payload["git"] = plan.git_state.as_dict()
    payload["lifecycle"] = {
        **payload["lifecycle"],
        "status": "success",
        "complete": True,
    }
    payload["extension_authorization"] = {
        "configuration_path": str(EXTENSION_CONFIG_PATH),
        "configuration_sha256": EXTENSION_CONFIG_SHA256,
        "fixed_final_target": 5000,
        "milestone_targets": [500, 1000, 5000],
        "automatic_continue_after_1000": True,
        "scientific_specifications_changed": False,
    }
    payload.setdefault("execution_control", {}).update(
        {
            "allowed_prefix_targets": [500, 1000, 5000],
            "automatic_extension_authorized": True,
            "automatic_continue_after_1000": True,
            "fixed_final_target_permutations": 5000,
            "preserve_target_specific_summaries": True,
        }
    )
    payload["parent_checkpoint_lineage"] = dict(qualification)
    payload["warnings"] = [
        *payload.get("warnings", []),
        "The successful 500-permutation manifest remains immutable; this separate manifest owns the authorized extension lifecycle.",
    ]
    _write_manifest(path, payload)


def _write_feature_diagnostics(
    path: Path,
    *,
    role: str,
    summary: Mapping[str, Any],
    table: pd.DataFrame,
) -> None:
    """Persist complete numerical diagnostics without coefficient estimates."""
    write_json(
        path,
        {
            "schema_version": "step7-mixedlm-feature-diagnostics-1.0.0",
            "role": role,
            "contains_scientific_coefficient_or_statistic_values": False,
            "summary": dict(summary),
            "features": feature_diagnostics_records(table),
        },
    )


def _finish_manifest(
    path: Path,
    payload: dict[str, Any],
    *,
    outputs: tuple[Path, ...],
    started: float,
    success: bool,
    error: BaseException | None = None,
) -> None:
    payload["lifecycle"] = {
        "status": (
            "success"
            if success
            else "interrupted" if isinstance(error, KeyboardInterrupt) else "failure"
        ),
        "complete": bool(success),
        "started_at_utc": payload["lifecycle"]["started_at_utc"],
        "completed_at_utc": utc_now(),
    }
    payload["runtime_seconds"] = max(0.0, time.monotonic() - started)
    current_outputs = [
        identify_input(output, force_hash=True).as_dict()
        for output in outputs
        if output.exists()
    ]
    merged_outputs = {
        str(item.get("canonical_path")): item for item in payload.get("outputs", [])
    }
    merged_outputs.update(
        {str(item.get("canonical_path")): item for item in current_outputs}
    )
    payload["outputs"] = [merged_outputs[key] for key in sorted(merged_outputs)]
    if error is not None:
        payload["warnings"].append(f"{type(error).__name__}: {error}")
    _write_manifest(path, payload)


def _load_or_create_manifest(
    *,
    args: Namespace,
    plan,
    scientific: ScientificRunMetadata,
    command_name: str = "cercor-run-self-rate-eeg",
    partner_rate: bool = False,
) -> tuple[dict[str, Any], float]:
    started = time.monotonic()
    variant = str(getattr(args, "preprocessing_variant", "primary_no_epoch_correction"))
    target = getattr(args, "execution_target", None)
    sensitivity = variant in SENSITIVITY_VARIANTS
    if args.resume:
        if not plan.manifest_path.exists():
            raise RevisionConfigError("--resume requested but no run manifest exists.")
        payload = json.loads(plan.manifest_path.read_text(encoding="utf-8"))
        if payload["configuration"]["sha256"] != plan.config.config_hash:
            raise RevisionConfigError("Resume manifest configuration hash changed.")
        if payload["run_identity"] != plan.run_identity:
            raise RevisionConfigError("Resume manifest identity is invalid.")
        if payload["lifecycle"]["complete"]:
            history = payload.get("execution_target_history", [])
            completed_targets = [
                int(item["target_permutations"])
                for item in history
                if item.get("status") == "success"
            ]
            if (
                not sensitivity
                or target is None
                or not completed_targets
                or int(target) <= max(completed_targets)
            ):
                raise RevisionConfigError(
                    "Completed manifest can reopen only for a larger sensitivity target."
                )
        original_commit = str(payload["git"]["commit_hash"])
        current_commit = str(plan.git_state.commit_hash)
        if original_commit != current_commit:
            supplied_source = getattr(args, "resume_from_implementation_commit", None)
            is_extension = "extension_authorization" in payload
            authorized_source = original_commit if is_extension else (
                AUTHORIZED_STEP8_RESUME_SOURCE_COMMIT
                if partner_rate
                else AUTHORIZED_PARALLEL_RESUME_SOURCE_COMMIT
            )
            if (
                supplied_source != original_commit
                or original_commit != authorized_source
            ):
                raise RevisionConfigError(
                    "Resume across an implementation change requires the exact "
                    "authorized source commit."
                )
            handoff = {
                "authorized_source_commit": original_commit,
                "resumed_implementation_commit": current_commit,
                "reason": (
                    "authorized permutation-extension implementation handoff"
                    if is_extension
                    else "2026-09-14 short atomic temporary-name implementation fix"
                    if partner_rate
                    else "2026-09-11 controlled parallel-execution amendment"
                ),
                "scientific_configuration_changed": False,
                "permutation_workers": int(args.permutation_workers),
            }
            history = payload.setdefault("implementation_resume_history", [])
            if not history or history[-1] != handoff:
                history.append(handoff)
        elif getattr(args, "resume_from_implementation_commit", None) is not None:
            raise RevisionConfigError(
                "Implementation-commit handoff was supplied without a commit change."
            )
        payload["lifecycle"]["status"] = "running"
        payload["lifecycle"]["complete"] = False
        payload["lifecycle"]["completed_at_utc"] = None
        if "extension_authorization" in payload:
            payload["lifecycle"]["started_at_utc"] = utc_now()
        if sensitivity:
            payload["scientific_design"]["permutation_count"] = int(target)
            payload["execution_control"]["current_target_permutations"] = int(target)
        payload["execution_backend"] = {
            "permutation_workers": int(args.permutation_workers),
            "worker_start_method": (
                "spawn" if int(args.permutation_workers) > 1 else "serial"
            ),
            "parent_is_only_checkpoint_writer": True,
            "ordered_permutation_index_aggregation": True,
        }
        payload["warnings"].append("Deterministic run resumed from atomic checkpoint.")
        _write_manifest(plan.manifest_path, payload)
        return payload, started
    if sensitivity:
        stage_warning = (
            f"Self-rate preprocessing sensitivity target {int(target)} is an "
            "execution prefix; the 500-permutation stage is preliminary and "
            "does not inherit the Step 7 intermediate gate thresholds."
        )
    elif partner_rate:
        stage_warning = (
            "Step 8 is an intermediate 1,000-permutation gate; no definitive "
            "partner-rate run is authorized here."
        )
    elif plan.spec.permutation_level is RunLevel.INTERMEDIATE:
        stage_warning = "Intermediate 1,000-permutation result is provisional and not manuscript-final."
    else:
        stage_warning = (
            "Definitive permutation result uses the frozen reportable Step 7 stage."
        )
    payload = base_manifest_payload(
        config=plan.config,
        run_spec=plan.spec,
        run_identity=plan.run_identity,
        git_state=plan.git_state,
        input_identities=plan.input_identities,
        planned_outputs=plan.output_paths,
        command=f"rate {command_name}",
        arguments=[
            "--config",
            str(args.config),
            "--level",
            args.level,
            "--batch-size",
            str(args.batch_size),
            "--permutation-workers",
            str(args.permutation_workers),
            *(
                [
                    "--preprocessing-variant",
                    variant,
                    "--execution-target",
                    str(target),
                ]
                if sensitivity
                else []
            ),
            "--execute-study",
        ],
        working_directory=Path.cwd(),
        scientific=scientific,
        validation_checks=plan.validation_checks,
        validation_failures=plan.failures,
        warnings=[
            *plan.warnings,
            stage_warning,
            "Stationarity diagnostics are warnings only and do not change the frozen model.",
        ],
    )
    payload["execution_backend"] = {
        "permutation_workers": int(args.permutation_workers),
        "worker_start_method": (
            "spawn" if int(args.permutation_workers) > 1 else "serial"
        ),
        "parent_is_only_checkpoint_writer": True,
        "ordered_permutation_index_aggregation": True,
    }
    if sensitivity:
        payload["execution_control"] = {
            "scientific_run_identity_independent_of_execution_target": True,
            "current_target_permutations": int(target),
            "schedule_capacity_permutations": SENSITIVITY_SCHEDULE_CAPACITY,
            "allowed_prefix_targets": list(SENSITIVITY_TARGETS),
            "preliminary_at_500": True,
            "automatic_extension_authorized": False,
            "preserve_target_specific_summaries": True,
        }
        payload["execution_target_history"] = []
        payload["warnings"].append(
            "Sensitivity epoch producer provenance remains explicitly dirty; "
            "downstream qualification verifies recorded artifact hashes."
        )
    _write_manifest(plan.manifest_path, payload)
    return payload, started


def _resume_plan(
    config,
    spec,
    repository_root: Path,
    input_paths: list[Path],
    output_names: tuple[str, ...] = OUTPUT_NAMES,
):
    """Rebuild the deterministic plan while allowing only same-run existing paths."""
    from rate.revision.identity import build_run_identity
    from rate.revision.planning import RevisionRunPlan
    from rate.revision.provenance import capture_git_state

    state = capture_git_state(repository_root)
    run_identity = build_run_identity(config, spec)
    guard = RevisionOutputGuard.from_config(config)
    outputs = tuple(
        guard.resolve_run_output(
            run_identity=run_identity,
            level=spec.permutation_level,
            logical_name=name,
            must_not_exist=False,
        )
        for name in output_names
    )
    manifest = guard.manifest_path(
        run_identity=run_identity, level=spec.permutation_level, must_not_exist=False
    )
    identities = tuple(identify_input(path) for path in input_paths)
    failures = tuple(
        [
            f"Missing input paths: {[item.canonical_path for item in identities if not item.exists]}"
        ]
        if any(not item.exists for item in identities)
        else []
    )
    return RevisionRunPlan(
        config=config,
        spec=spec,
        run_identity=run_identity,
        git_state=state,
        input_identities=identities,
        output_paths=outputs,
        manifest_path=manifest,
        validation_checks=(
            "deterministic_resume_identity",
            "protected_existing_run_paths",
            "input_identities_resolved",
        ),
        warnings=(),
        failures=failures,
    )


def _historical_partner_comparison(
    components: list[Mapping[str, Any]], *, interval_s: tuple[float, float]
) -> Mapping[str, Any]:
    """Classify only temporal overlap with the historical descriptive window."""
    start, end = map(float, interval_s)
    overlapping = [
        index
        for index, component in enumerate(components)
        if float(component["time_range_s"][1]) >= start
        and float(component["time_range_s"][0]) <= end
    ]
    if overlapping:
        label = "reproduces_historical_time_window_at_corrected_level"
        reason = (
            "At least one corrected component overlaps the historical -0.8 to "
            "-0.4 s window; its listed channels provide the descriptive spatial comparison."
        )
    else:
        label = "weakens_historical_corrected_spatiotemporal_claim"
        reason = "No corrected component overlaps the historical -0.8 to -0.4 s window."
    return {
        "label": label,
        "reason": reason,
        "overlapping_component_indices": overlapping,
        "contradiction_not_inferred_without_a_frozen_historical_sign_map": True,
    }


def run(args: Namespace, config: Mapping[str, Any] | None = None) -> int:
    return run_rate_eeg_gatekeeper(args, config, partner_rate=False)


def run_rate_eeg_gatekeeper(
    args: Namespace,
    config: Mapping[str, Any] | None = None,
    *,
    partner_rate: bool,
) -> int:
    """Run the shared protected EEG gatekeeper for Step 7 or Step 8."""
    del config
    plan = None
    manifest_payload: dict[str, Any] | None = None
    manifest_started = time.monotonic()
    try:
        revision_config = load_cercor_revision_config(Path(args.config))
        if args.dry_run and args.execute_study:
            raise RevisionConfigError(
                "--dry-run and --execute-study are mutually exclusive."
            )
        level = RunLevel(args.level)
        preprocessing_variant, sensitivity_target = _sensitivity_execution_settings(
            args, partner_rate=partner_rate
        )
        sensitivity = sensitivity_target is not None
        _validate_execution_amendment(
            args, level, partner_rate=partner_rate, sensitivity=sensitivity
        )
        extension = (
            load_extension_config(args.extension_config)
            if sensitivity and int(sensitivity_target) > 500
            else None
        )
        if extension is not None and (
            extension["parent_configurations"]["base_revision_sha256"]
            != revision_config.config_hash
        ):
            raise RevisionConfigError(
                "Extension authorization does not match the base revision configuration."
            )
        if extension is not None:
            frozen_extension = extension["analyses"][preprocessing_variant]
            if (
                int(frozen_extension["seed"]) != SENSITIVITY_SCHEDULE_SEED
                or int(frozen_extension["rows"]) != 4747
            ):
                raise RevisionConfigError(
                    "Preprocessing extension seed or cohort authorization changed."
                )
        stage = _step7_stage(revision_config, level)
        output_names = (
            PARTNER_OUTPUT_NAMES
            if partner_rate
            else (
                _sensitivity_output_names(sensitivity_target)
                if sensitivity_target is not None
                else OUTPUT_NAMES
            )
        )
        output_prefix = "partner_rate" if partner_rate else "self_rate"
        command_name = (
            "cercor-run-partner-rate-eeg"
            if partner_rate
            else "cercor-run-self-rate-eeg"
        )
        revision_root = Path(revision_config.revision["paths"]["revised_output_root"])
        intermediate_proof = (
            _validate_completed_intermediate_manifest(revision_config, revision_root)
            if level is RunLevel.DEFINITIVE
            else None
        )
        step7_compatibility = (
            _validate_completed_step7_definitive_manifest(
                revision_config, revision_root
            )
            if partner_rate
            else None
        )
        default_canonical, default_index, default_validation, producer_manifest = (
            _default_paths(revision_root)
            if preprocessing_variant == "primary_no_epoch_correction"
            else _default_paths(revision_root, preprocessing_variant)
        )
        canonical_path = (
            Path(args.canonical_metadata)
            if args.canonical_metadata
            else default_canonical
        )
        epoch_index_path = Path(args.epoch_index) if args.epoch_index else default_index
        validation_path = (
            Path(args.epoch_validation) if args.epoch_validation else default_validation
        )
        supplied_epoch_manifest = getattr(args, "epoch_manifest", None)
        producer_manifest = (
            Path(supplied_epoch_manifest)
            if supplied_epoch_manifest
            else producer_manifest
        )
        canonical = load_and_validate_canonical_metadata(canonical_path)
        epoch_index = pd.read_parquet(epoch_index_path)
        transformation = json.loads(validation_path.read_text(encoding="utf-8"))
        if sensitivity:
            identities = SENSITIVITY_EPOCH_IDENTITIES[preprocessing_variant]
            compatibility = validate_epoch_inputs(
                canonical=canonical,
                epoch_index=epoch_index,
                transformation_validation=transformation,
                variant=preprocessing_variant,
                expected_epoch_index_sha256=identities["epoch_index_sha256"],
                expected_epoch_index_scientific_sha256=identities[
                    "epoch_index_scientific_sha256"
                ],
                expected_epoch_data_sha256=identities["epoch_data_sha256"],
            )
            producer_qualification = _validate_sensitivity_producer(
                variant=preprocessing_variant,
                producer_manifest_path=producer_manifest,
                revision_config=revision_config,
                epoch_index_path=epoch_index_path,
                validation_path=validation_path,
                epoch_index=epoch_index,
            )
            compatibility = {
                **compatibility,
                "producer_qualification": producer_qualification,
            }
        else:
            compatibility = validate_primary_epoch_inputs(
                canonical=canonical,
                epoch_index=epoch_index,
                transformation_validation=transformation,
            )
        if partner_rate:
            model_metadata, scaling = prepare_partner_rate_metadata(
                canonical, config=revision_config
            )
        else:
            model_metadata, scaling = prepare_self_rate_metadata(
                canonical, config=revision_config
            )
        channels = tuple(str(value) for value in compatibility["channels"])
        adjacency = build_biosemi64_adjacency(
            channels,
            n_times=int(compatibility["negative_samples"]),
            config=revision_config,
        )
        blocks = build_permutation_blocks(
            model_metadata,
            expected_event_ids=model_metadata["event_id"].astype(str).tolist(),
        )
        execution_target = (
            int(sensitivity_target)
            if sensitivity_target is not None
            else int(stage["n_permutations"])
        )
        schedule_capacity = (
            SENSITIVITY_SCHEDULE_CAPACITY if sensitivity else execution_target
        )
        seed_contrast = "other_rate" if partner_rate else "self_rate"
        seed = (
            SENSITIVITY_SCHEDULE_SEED
            if sensitivity
            else int(stage["seeds"][seed_contrast])
        )
        schedule = generate_permutation_schedule(
            blocks, n_permutations=schedule_capacity, seed=seed
        )
        schedule_compatibility = (
            _historical_schedule_compatibility(
                revision_root=revision_root,
                model_metadata=model_metadata,
                master_schedule=schedule,
            )
            if sensitivity
            else None
        )
        input_paths = [
            revision_config.source_path,
            canonical_path,
            epoch_index_path,
            validation_path,
            producer_manifest,
            *(
                Path(value)
                for value in dict.fromkeys(epoch_index["epoch_file"].astype(str))
            ),
        ]
        if step7_compatibility is not None:
            input_paths.append(Path(step7_compatibility["manifest_path"]))
        if extension is not None:
            input_paths.append(Path(args.extension_config))
        spec = RevisionRunSpec(
            analysis_name=(
                "partner_rate_eeg_gatekeeper"
                if partner_rate
                else (
                    "self_rate_eeg_preprocessing_sensitivity"
                    if sensitivity
                    else "self_rate_eeg_gatekeeper"
                )
            ),
            preprocessing_variant=preprocessing_variant,
            sample_id="common_case_4747_negative_time_64x128",
            model_or_contrast_id=(
                "adjacent_partner_rate_partial_t_two_sided_tfce"
                if partner_rate
                else "self_rate_partial_t_two_sided_tfce"
            ),
            permutation_level=level,
        )
        plan = (
            _resume_plan(
                revision_config,
                spec,
                Path.cwd(),
                input_paths,
                output_names,
            )
            if args.resume
            else plan_revision_run(
                config=revision_config,
                spec=spec,
                repository_root=Path.cwd(),
                input_paths=input_paths,
                output_names=output_names,
                require_permutation_backend=level is not RunLevel.DEFINITIVE,
            )
        )
        if extension is not None:
            historical_manifest_path = plan.manifest_path
            plan = _target_specific_sensitivity_plan(
                plan, output_names, int(sensitivity_target)
            )
            plan = replace(
                plan,
                manifest_path=extension_manifest_path(historical_manifest_path),
            )
            extension_outputs = _output_mapping(plan.output_paths, output_names)
            extension_qualification = qualify_parent_checkpoint(
                analysis=preprocessing_variant,
                extension=extension,
                parent_manifest=historical_manifest_path,
                checkpoint=extension_outputs["self_rate_permutation_checkpoint.npz"],
            )
        else:
            historical_manifest_path = None
            extension_qualification = None
        if level is RunLevel.DEFINITIVE:
            plan = replace(
                plan,
                validation_checks=(
                    *plan.validation_checks,
                    "step7_backend_proven_by_completed_intermediate_run",
                ),
            )
        model_key = "partner_rate_primary" if partner_rate else "self_rate_primary"
        primary = revision_config.revision["eeg_models"][model_key]
        self_primary = revision_config.revision["eeg_models"]["self_rate_primary"]
        numerical_fitting = self_primary["numerical_fitting"]
        map_representation = dict(self_primary["map_representation"])
        if partner_rate:
            map_representation["beta_units"] = primary["beta_units"]
        stationarity_settings = self_primary["stationarity_diagnostics"]
        full_engine_formula = to_lmeeeg_formula(primary["full_formula"])
        reduced_engine_formula = to_lmeeeg_formula(primary["reduced_formula"])
        compatibility = dict(compatibility)
        compatibility["lmeeeg_formula_adapter"] = {
            "reason": "installed_lmeeeg_requires_symbolic_response_named_y",
            "scientific_full_formula": primary["full_formula"],
            "engine_full_formula": full_engine_formula,
            "scientific_reduced_formula": primary["reduced_formula"],
            "engine_reduced_formula": reduced_engine_formula,
            "only_symbolic_outcome_name_changed": True,
        }
        compatibility["response_numerical_fitting"] = numerical_fitting
        if intermediate_proof is not None:
            compatibility["definitive_entry_gate"] = intermediate_proof
        if step7_compatibility is not None:
            compatibility["completed_step7_compatibility"] = step7_compatibility
        display = plan.as_dict()
        display["step8_assertions" if partner_rate else "step7_assertions"] = {
            "study_eeg_loaded": False,
            "model_fitted": False,
            "reporting_level": level.value,
            "reporting_status": _reporting_status(
                level, sensitivity_target=sensitivity_target
            ),
            "rows": len(model_metadata),
            "map_shape": map_representation["shape"],
            "full_formula": primary["full_formula"],
            "reduced_formula": primary["reduced_formula"],
            "execution_target_permutations": execution_target,
            "schedule_capacity_permutations": schedule_capacity,
            "n_permutations": execution_target,
            "seed": seed,
            "schedule_sha256": schedule.schedule_sha256,
            "schedule_compatibility": schedule_compatibility,
            "adjacency": adjacency.audit,
            "tfce": revision_config.revision["inference"]["tfce"],
            "upstream_compatibility": compatibility,
            "response_numerical_fitting": numerical_fitting,
            "permutation_workers": int(args.permutation_workers),
            "estimated_peak_array_memory_gib": (
                3.0 + 2.0 * (int(args.permutation_workers) - 1)
            ),
            "execution_requires_explicit_execute_study": True,
        }
        if extension_qualification is not None:
            display["extension_qualification"] = extension_qualification
        if args.dry_run or not args.execute_study:
            print(json.dumps(display, indent=2, sort_keys=True))
            return 0 if plan.qualifies else 1
        plan.require_safe()
        if plan.git_state.dirty:
            raise RevisionConfigError(
                "Study EEG execution requires a clean checkout."
            )
        if plan.git_state.branch != "revision/cercor-major-2026":
            if os.environ.get("RATE_REPRO_EXECUTION") != "1":
                raise RevisionConfigError(
                    "Study EEG execution outside the historical revision branch "
                    "requires the isolated reproduction workflow."
                )
            from rate.reproducibility import assert_isolated_v1_checkout

            assert_isolated_v1_checkout(Path.cwd())
        outputs = _output_mapping(plan.output_paths, output_names)
        tested_predictor = str(primary["tested_predictor"])
        fixed_effects = (
            (
                "partner_rate",
                "latency",
                "partner_duration_s",
                "time_within_run",
                "run",
            )
            if partner_rate
            else (
                "self_rate",
                "latency",
                "duration_s",
                "time_within_run",
                "run",
            )
        )
        scientific = ScientificRunMetadata(
            ordered_event_ids_sha256=EXPECTED_ORDERED_EVENT_IDS_SHA256,
            total_trials=len(model_metadata),
            participants=int(model_metadata["subject_id"].nunique()),
            dyads=int(canonical["dyad_id"].nunique()),
            model_formula=primary["full_formula"],
            null_or_reduced_formula=primary["reduced_formula"],
            fixed_effects=fixed_effects,
            random_effects=("participant_random_intercept_lmeeeg_approximation",),
            predictor_scaling={
                **scaling,
                "response_numerical_fitting": numerical_fitting,
            },
            permutation_method=SCHEDULE_ALGORITHM,
            exchangeability_blocks=("subject_id", "run"),
            permutation_count=execution_target,
            random_seed=seed,
            sensor_adjacency_identity=str(adjacency.audit["sensor_matrix_sha256"]),
        )
        if extension_qualification is not None:
            run_root = historical_manifest_path.parent.parent
            snapshot_historical_run(
                run_root=run_root,
                analysis=preprocessing_variant,
                parent_manifest=historical_manifest_path,
            )
            snapshot_inventory = (
                run_root / "historical_targets" / "500" / "snapshot_inventory.json"
            )
            extension_lineage = {
                **extension_qualification,
                "historical_snapshot_inventory": str(snapshot_inventory),
                "historical_snapshot_inventory_sha256": sha256_file(
                    snapshot_inventory
                ),
            }
            _bootstrap_sensitivity_extension_manifest(
                path=plan.manifest_path,
                parent_manifest=historical_manifest_path,
                plan=plan,
                qualification=extension_lineage,
            )
        manifest_payload, manifest_started = _load_or_create_manifest(
            args=args,
            plan=plan,
            scientific=scientific,
            command_name=command_name,
            partner_rate=partner_rate,
        )
        write_json(outputs[f"{output_prefix}_compatibility_proof.json"], compatibility)
        write_json(outputs[f"{output_prefix}_adjacency_audit.json"], adjacency.audit)
        schedule_path = outputs[f"{output_prefix}_permutation_schedule.npz"]
        schedule_metadata_path = outputs[
            f"{output_prefix}_permutation_schedule_metadata.json"
        ]
        if schedule_path.exists() or schedule_metadata_path.exists():
            if not args.resume or not (
                schedule_path.exists() and schedule_metadata_path.exists()
            ):
                raise RevisionConfigError(
                    "Incomplete or unapproved existing schedule bundle."
                )
            schedule = load_schedule_bundle(
                schedule_path=schedule_path,
                metadata_path=schedule_metadata_path,
                metadata=model_metadata,
            )
        else:
            save_schedule_bundle(
                schedule,
                schedule_path=schedule_path,
                metadata_path=schedule_metadata_path,
            )

        if sensitivity:
            response, times_s, time_hash = load_negative_epoch_cube(
                epoch_index=epoch_index,
                expected_channels=channels,
                expected_epoch_data_sha256=SENSITIVITY_EPOCH_IDENTITIES[
                    preprocessing_variant
                ]["epoch_data_sha256"],
                variant=preprocessing_variant,
            )
        else:
            response, times_s, time_hash = load_primary_negative_epoch_cube(
                epoch_index=epoch_index, expected_channels=channels
            )
        reduced = fit_reduced_model_state(
            response,
            model_metadata,
            reduced_formula=reduced_engine_formula,
            group_column="subject_id",
            numerical_fitting=numerical_fitting,
        )
        _write_feature_diagnostics(
            outputs[f"{output_prefix}_reduced_fit_diagnostics.json"],
            role="reduced_model",
            summary=reduced.diagnostics,
            table=reduced.feature_diagnostics,
        )
        stationarity = stationarity_diagnostics(
            reduced.residuals,
            blocks=blocks.blocks,
            thresholds=stationarity_settings["thresholds"],
            severe_fraction=float(stationarity_settings["severe_warning_fraction"]),
        )
        write_json(
            outputs[f"{output_prefix}_stationarity_diagnostics.json"], stationarity
        )
        observed = fit_full_model_maps(
            response,
            model_metadata,
            formula=full_engine_formula,
            effect=tested_predictor,
            numerical_fitting=numerical_fitting,
        )
        _write_feature_diagnostics(
            outputs[f"{output_prefix}_observed_fit_diagnostics.json"],
            role="observed_full_model",
            summary=observed.diagnostics,
            table=observed.feature_diagnostics,
        )
        expected_reduced_columns = tuple(
            name for name in observed.column_names if name != tested_predictor
        )
        if reduced.fixed_column_names != expected_reduced_columns:
            raise RevisionConfigError(
                f"Reduced design does not remove only {tested_predictor}."
            )
        nuisance_indices = [
            observed.column_names.index(name) for name in expected_reduced_columns
        ]
        if not np.array_equal(
            reduced.fixed_design_matrix, observed.design_matrix[:, nuisance_indices]
        ):
            raise RevisionConfigError("Full and reduced nuisance design rows differ.")
        tfce_cfg = revision_config.revision["inference"]["tfce"]
        tfce_parameters = {
            "start": float(tfce_cfg["start"]),
            "step": float(tfce_cfg["step"]),
            "h_power": float(tfce_cfg["height_power"]),
            "e_power": float(tfce_cfg["extent_power"]),
        }
        observed_tfce = signed_two_sided_tfce(
            observed.t, adjacency=adjacency.combined, parameters=tfce_parameters
        )

        permutation_diagnostics_path = outputs[
            f"{output_prefix}_permutation_fit_diagnostics.json"
        ]
        permutation_fit_summaries: list[Mapping[str, Any]] = []
        if args.resume and permutation_diagnostics_path.exists():
            saved_permutation_diagnostics = json.loads(
                permutation_diagnostics_path.read_text(encoding="utf-8")
            )
            permutation_fit_summaries = list(
                saved_permutation_diagnostics["permutation_fit_summaries"]
            )
            checkpoint_path = outputs[f"{output_prefix}_permutation_checkpoint.npz"]
            completed = 0
            if checkpoint_path.exists():
                with np.load(checkpoint_path, allow_pickle=False) as stored:
                    completed = int(stored["completed_permutations"].item())
            if len(permutation_fit_summaries) < completed:
                raise RevisionConfigError(
                    "Permutation optimizer diagnostics trail the atomic checkpoint."
                )
            permutation_fit_summaries = permutation_fit_summaries[:completed]

        def record_permutation_diagnostics(summary: Mapping[str, Any]) -> None:
            permutation_fit_summaries.append(dict(summary))

        def statistic_for_row_map(row_map: np.ndarray) -> np.ndarray:
            permuted = reconstruct_permuted_response(
                reduced.fitted_values, reduced.residuals, row_map
            )
            return fit_full_t_only(
                permuted,
                model_metadata,
                formula=full_engine_formula,
                effect=tested_predictor,
                expected_design=observed.design_matrix,
                expected_columns=observed.column_names,
                numerical_fitting=numerical_fitting,
                diagnostics_callback=record_permutation_diagnostics,
            )

        def tfce_for_statistic(statistic: np.ndarray):
            return signed_two_sided_tfce(
                statistic, adjacency=adjacency.combined, parameters=tfce_parameters
            )

        def save_permutation_diagnostics(completed: int) -> None:
            if len(permutation_fit_summaries) != completed:
                raise RevisionConfigError(
                    "Permutation optimizer diagnostics do not match batch completion."
                )
            write_json(
                permutation_diagnostics_path,
                {
                    "schema_version": "step7-permutation-fit-diagnostics-1.0.0",
                    "completed_permutations": completed,
                    "contains_scientific_coefficient_or_statistic_values": False,
                    "permutation_fit_summaries": permutation_fit_summaries,
                },
            )

        checkpoint_metadata = (
            {
                "schema_version": "step7-sensitivity-checkpoint-1.0.0",
                "preprocessing_variant": preprocessing_variant,
                "configuration_sha256": revision_config.config_hash,
                "ordered_event_ids_sha256": EXPECTED_ORDERED_EVENT_IDS_SHA256,
                "ordered_epoch_index_sha256": compatibility[
                    "ordered_epoch_index_sha256"
                ],
                "epoch_data_sha256": compatibility["epoch_data_sha256"],
                "full_formula": primary["full_formula"],
                "reduced_formula": primary["reduced_formula"],
                "scaling_sha256": configuration_hash(scaling),
                "numerical_fitting_sha256": configuration_hash(numerical_fitting),
                "tfce_sha256": configuration_hash(tfce_parameters),
                "adjacency_sha256": adjacency.audit["combined_sparse_sha256"],
                "schedule_algorithm": SCHEDULE_ALGORITHM,
                "schedule_seed": seed,
                "schedule_capacity": schedule_capacity,
                "backend": "verified_lmeeeg_reduced_freedman_lane_tfce_v1",
            }
            if sensitivity
            else None
        )

        with _parallel_batch_evaluator(
            workers=int(args.permutation_workers),
            fitted_values=reduced.fitted_values,
            residuals=reduced.residuals,
            model_metadata=model_metadata,
            formula=full_engine_formula,
            effect=primary["tested_predictor"],
            expected_design=observed.design_matrix,
            expected_columns=observed.column_names,
            numerical_fitting=numerical_fitting,
            adjacency=adjacency.combined,
            tfce_parameters=tfce_parameters,
            diagnostics_callback=record_permutation_diagnostics,
        ) as batch_evaluator:
            null_maxima = run_resumable_null_batches(
                schedule=schedule,
                statistic_for_row_map=statistic_for_row_map,
                tfce_for_statistic=tfce_for_statistic,
                checkpoint_path=outputs[f"{output_prefix}_permutation_checkpoint.npz"],
                batch_size=args.batch_size,
                resume=args.resume,
                before_checkpoint=save_permutation_diagnostics,
                batch_evaluator=batch_evaluator,
                target_permutations=execution_target,
                checkpoint_metadata=checkpoint_metadata,
                allow_completed_prefix_report=bool(
                    extension is not None and execution_target == 1000
                ),
            )
        if extension_qualification is not None:
            completed_extension_qualification = qualify_parent_checkpoint(
                analysis=preprocessing_variant,
                extension=extension,
                parent_manifest=historical_manifest_path,
                checkpoint=outputs[f"{output_prefix}_permutation_checkpoint.npz"],
            )
        else:
            completed_extension_qualification = None
        corrected_p = corrected_p_from_null_maxima(observed_tfce, null_maxima)
        signed_tfce = observed_tfce.signed_by_observed_t
        components = summarize_significant_components(
            t_map=observed.t,
            tfce_map=signed_tfce,
            corrected_p=corrected_p,
            adjacency=adjacency.combined,
            channel_names=channels,
            times_s=times_s,
            alpha=float(tfce_cfg["alpha"]),
        )
        minimum_p = float(np.min(corrected_p))
        atomic_save_npz(
            outputs[f"{output_prefix}_sensor_time_maps.npz"],
            beta_v=observed.beta,
            standard_error_v=observed.standard_error,
            partial_t=observed.t,
            tfce_signed=signed_tfce,
            corrected_p=corrected_p,
            channel_names=np.asarray(channels),
            times_s=times_s,
        )
        summary = {
            "status": "success",
            "reporting_level": level.value,
            "reporting_status": _reporting_status(
                level, sensitivity_target=sensitivity_target
            ),
            "preprocessing_variant": preprocessing_variant,
            "execution_target_permutations": execution_target,
            "schedule_capacity_permutations": schedule_capacity,
            "stage_is_preliminary": bool(sensitivity_target == 500),
            "stage_does_not_inherit_intermediate_gate_thresholds": bool(sensitivity),
            "automatic_extension_authorized": bool(extension is not None),
            "configuration_sha256": revision_config.config_hash,
            "git_commit": plan.git_state.commit_hash,
            "full_formula": primary["full_formula"],
            "reduced_formula": primary["reduced_formula"],
            "rows": len(model_metadata),
            "channels": len(channels),
            "negative_time_samples": len(times_s),
            "time_vector_sha256": time_hash,
            "map_shape": list(observed.t.shape),
            "map_axis_order": ["channel", "time"],
            "map_hashes": {
                "beta_v": numeric_array_hash(observed.beta),
                "standard_error_v": numeric_array_hash(observed.standard_error),
                "partial_t": numeric_array_hash(observed.t),
                "tfce_signed": numeric_array_hash(signed_tfce),
                "corrected_p": numeric_array_hash(corrected_p),
                "null_maxima": numeric_array_hash(null_maxima),
            },
            "units": map_representation,
            "response_numerical_fitting": numerical_fitting,
            "execution_backend": {
                "permutation_workers": int(args.permutation_workers),
                "worker_start_method": (
                    "spawn" if int(args.permutation_workers) > 1 else "serial"
                ),
                "parent_is_only_checkpoint_writer": True,
                "ordered_permutation_index_aggregation": True,
            },
            "permutations": {
                "count": len(null_maxima),
                "seed": seed,
                "master_schedule_sha256": schedule.schedule_sha256,
                "execution_prefix_schedule_sha256": generate_permutation_schedule(
                    blocks, n_permutations=execution_target, seed=seed
                ).schedule_sha256,
                "schedule_compatibility": schedule_compatibility,
                "minimum_possible_p": 1 / (len(null_maxima) + 1),
                "monte_carlo_formula": tfce_cfg["p_value_formula"],
            },
            "tfce": tfce_parameters,
            "adjacency": adjacency.audit,
            "minimum_corrected_p": minimum_p,
            "significant_node_count": int(
                np.sum(corrected_p <= float(tfce_cfg["alpha"]))
            ),
            "components": components,
            "gate_outcome": (
                "preliminary_no_gate_decision"
                if sensitivity
                else _gate_outcome_for_level(
                    minimum_p, level=level, alpha=float(tfce_cfg["alpha"])
                )
            ),
            "observed_fit_diagnostics": observed.diagnostics,
            "reduced_fit_diagnostics": reduced.diagnostics,
            "stationarity": stationarity,
            "scaling": scaling,
        }
        if sensitivity:
            summary["producer_qualification"] = compatibility["producer_qualification"]
            summary["checkpoint_identity"] = checkpoint_metadata
            if completed_extension_qualification is not None:
                summary["extension_qualification"] = (
                    completed_extension_qualification
                )
                summary["automatic_continue_after_1000"] = True
                summary["fixed_final_target_permutations"] = 5000
        if partner_rate:
            outcome = summary["gate_outcome"]
            recommendation_key = (
                "inconclusive_boundary"
                if outcome == "inconclusive_boundary_zone"
                else outcome
            )
            recommendation = primary["intermediate_gate"]["escalation_recommendation"][
                recommendation_key
            ]
            summary["selected_partner_ipu_validation"] = {
                "rate_reconstructed_from_selected_ipu": True,
                "duration_from_same_selected_ipu": True,
                "latency_from_same_selected_ipu_offset": True,
                "latency_class_counts": scaling["latency_class_counts"],
            }
            summary["historical_comparison"] = {
                **primary["historical_comparison"],
                "classification_is_descriptive": True,
                "classification": _historical_partner_comparison(
                    components,
                    interval_s=tuple(primary["historical_comparison"]["interval_s"]),
                ),
            }
            summary["escalation_recommendation"] = {
                "gate_classification": outcome,
                "recommendation": recommendation,
                "recommendation_only_no_escalation_executed": True,
            }
        summary_logical_name = (
            f"self_rate_gatekeeper_summary_{execution_target}.json"
            if sensitivity
            else f"{output_prefix}_gatekeeper_summary.json"
        )
        write_json(outputs[summary_logical_name], summary)
        if sensitivity:
            summary_identity = identify_input(
                outputs[summary_logical_name], force_hash=True
            ).as_dict()
            history = manifest_payload.setdefault("execution_target_history", [])
            if any(
                int(item.get("target_permutations", -1)) == execution_target
                for item in history
            ):
                raise RevisionConfigError(
                    "Sensitivity execution target already has a preserved summary."
                )
            history.append(
                {
                    "target_permutations": execution_target,
                    "status": "success",
                    "reporting_status": summary["reporting_status"],
                    "completed_at_utc": utc_now(),
                    "summary": summary_identity,
                    "checkpoint_completed_permutations": len(null_maxima),
                    "execution_prefix_schedule_sha256": summary["permutations"][
                        "execution_prefix_schedule_sha256"
                    ],
                    "minimum_possible_p": 1 / (len(null_maxima) + 1),
                }
            )
        _finish_manifest(
            plan.manifest_path,
            manifest_payload,
            outputs=plan.output_paths,
            started=manifest_started,
            success=True,
        )
    except (
        OSError,
        ValueError,
        RuntimeError,
        RevisionConfigError,
        KeyboardInterrupt,
    ) as exc:
        if manifest_payload is not None and plan is not None:
            _finish_manifest(
                plan.manifest_path,
                manifest_payload,
                outputs=plan.output_paths,
                started=manifest_started,
                success=False,
                error=exc,
            )
        LOGGER.error("%s", exc)
        return 130 if isinstance(exc, KeyboardInterrupt) else 1

    print(
        json.dumps(
            {
                "status": "success",
                "run_identity": plan.run_identity,
                "manifest": str(plan.manifest_path),
                "summary": str(
                    _output_mapping(plan.output_paths, output_names)[
                        (
                            f"{output_prefix}_gatekeeper_summary.json"
                            if not sensitivity
                            else f"self_rate_gatekeeper_summary_{execution_target}.json"
                        )
                    ]
                ),
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0
