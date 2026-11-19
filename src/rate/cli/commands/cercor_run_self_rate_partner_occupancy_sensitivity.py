"""Run the protected post-review partner-speech-occupancy self-rate sensitivity."""

from __future__ import annotations

from argparse import ArgumentParser, Namespace
from contextlib import nullcontext
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import socket
import subprocess
import sys
import time
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from rate.cli.commands.cercor_run_crossed_eeg import _write_diagnostics
from rate.cli.commands.cercor_run_self_rate_eeg import (
    _parallel_batch_evaluator,
    step7_run_identity,
)
from rate.cli.commands.cercor_run_self_rate_production_followup import (
    _run_paths as production_followup_paths,
)
from rate.revision import build_permutation_blocks, generate_permutation_schedule
from rate.revision.config import (
    RevisionConfigError,
    configuration_hash,
    load_cercor_revision_config,
)
from rate.revision.crossed_alignment import default_input_paths
from rate.revision.eeg_gatekeeper import (
    SignedTfceMaps,
    atomic_save_npz,
    build_biosemi64_adjacency,
    corrected_p_from_null_maxima,
    fit_full_model_maps,
    fit_full_t_only,
    load_primary_negative_epoch_cube,
    run_resumable_null_batches,
    signed_two_sided_tfce,
    stationarity_diagnostics,
    summarize_significant_components,
    to_lmeeeg_formula,
    validate_primary_epoch_inputs,
    write_json,
)
from rate.revision.epochs import load_and_validate_canonical_metadata, numeric_array_hash
from rate.revision.metadata import event_id_set_hash, ordered_id_hash
from rate.revision.provenance import execution_branch_allowed
from rate.revision.paths import RevisionOutputGuard
from rate.revision.identity import RunLevel
from rate.revision.permutation import (
    SCHEDULE_ALGORITHM,
    fit_reduced_model_state,
    load_schedule_bundle,
    reconstruct_permuted_response,
    save_schedule_bundle,
)
from rate.revision.provenance import capture_git_state, sha256_file, utc_now
from rate.revision.self_rate_partner_occupancy_sensitivity import (
    CONFIG_PATH,
    CONFIG_SHA256,
    EXPECTED_ORDERED_IDS_SHA256,
    load_sensitivity_config,
    prepare_partner_occupancy_metadata,
    run_identity,
)

REQUIRES_CONFIG = False
OUTPUT_NAMES = (
    "compatibility.json",
    "model_design_audit.json",
    "permutation_schedule.npz",
    "permutation_schedule_metadata.json",
    "reduced_fit_diagnostics.json",
    "observed_fit_diagnostics.json",
    "permutation_fit_diagnostics.json",
    "stationarity_diagnostics.json",
    "permutation_checkpoint.npz",
    "sensor_time_maps.npz",
    "primary_map_comparison.json",
    "summary.json",
    "results_report.md",
)
THREAD_ENVIRONMENT_VARIABLES = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "BLIS_NUM_THREADS",
)


def add_subparser(subparsers) -> ArgumentParser:
    parser = subparsers.add_parser(
        "cercor-run-self-rate-partner-occupancy-sensitivity",
        help="Run the protected partner-speech-occupancy self-rate sensitivity.",
    )
    _add_arguments(parser)
    return parser


def _add_arguments(parser: ArgumentParser) -> None:
    parser.add_argument("--config", default=str(CONFIG_PATH))
    parser.add_argument("--base-config", default="config/cercor_revision_2026.yaml")
    parser.add_argument("--target", type=int, choices=(500, 1000, 5000), default=500)
    parser.add_argument("--batch-size", type=int, choices=(5,), default=5)
    parser.add_argument("--permutation-workers", type=int, choices=range(1, 6), default=5)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--execute-study", action="store_true")


def register_subparser(subparsers) -> ArgumentParser:
    return add_subparser(subparsers)


def _parser() -> ArgumentParser:
    parser = ArgumentParser(description=__doc__)
    _add_arguments(parser)
    return parser


def _run_paths(base, *, target: int) -> tuple[str, dict[str, Path], Path]:
    identity = run_identity()
    root = RevisionOutputGuard.from_config(base).resolve_relative(
        Path("post_review_sensitivities") / "partner_speech_occupancy" / identity,
        must_not_exist=False,
    )
    outputs = {
        name: root / "outputs" / f"{identity}__{name}" for name in OUTPUT_NAMES
    }
    parent_manifest = root / "manifests" / f"{identity}__run_provenance_manifest.json"
    if target > 500:
        for name in ("sensor_time_maps.npz", "summary.json", "results_report.md"):
            path = outputs[name]
            outputs[name] = path.with_name(f"{path.stem}_{target}{path.suffix}")
        outputs["manifest"] = root / "manifests" / f"extension_{target}_manifest.json"
    else:
        outputs["manifest"] = parent_manifest
    return identity, outputs, parent_manifest


def _tfce_parameters(spec: Mapping[str, Any]) -> dict[str, float]:
    values = spec["inference"]["tfce"]
    return {name: float(values[name]) for name in ("start", "step", "h_power", "e_power")}


def _configured_tfce(
    statistic: np.ndarray, *, adjacency, spec: Mapping[str, Any]
) -> SignedTfceMaps:
    return signed_two_sided_tfce(
        statistic, adjacency=adjacency, parameters=_tfce_parameters(spec)
    )


def _finalize_maps(
    *,
    t_map: np.ndarray,
    observed_tfce: SignedTfceMaps,
    null_maxima: np.ndarray,
    channels: Sequence[str],
    times: np.ndarray,
    adjacency,
) -> Mapping[str, Any]:
    p_map = corrected_p_from_null_maxima(observed_tfce, null_maxima)
    components = summarize_significant_components(
        t_map=t_map,
        tfce_map=observed_tfce.signed_by_observed_t,
        corrected_p=p_map,
        channel_names=channels,
        times_s=times,
        adjacency=adjacency,
        alpha=0.05,
    )
    return {
        "p_map": p_map,
        "components": components,
        "nodes": int(np.sum(p_map <= 0.05)),
    }


def _pearson(left: np.ndarray, right: np.ndarray) -> float | None:
    x = np.asarray(left, dtype=float).ravel()
    y = np.asarray(right, dtype=float).ravel()
    if len(x) < 2 or np.std(x) == 0.0 or np.std(y) == 0.0:
        return None
    return float(np.corrcoef(x, y)[0, 1])


def _primary_paths(base) -> tuple[Path, Path]:
    primary_run_id = step7_run_identity(base, RunLevel.DEFINITIVE)
    root = (
        Path(base.revision["paths"]["revised_output_root"])
        / "definitive"
        / primary_run_id
        / "outputs"
    )
    return (
        root / f"{primary_run_id}__self_rate_sensor_time_maps.npz",
        root / f"{primary_run_id}__self_rate_gatekeeper_summary.json",
    )


def _compare_primary(
    *, sensitivity_t: np.ndarray, sensitivity_p: np.ndarray, base
) -> Mapping[str, Any]:
    maps_path, summary_path = _primary_paths(base)
    if not maps_path.is_file() or not summary_path.is_file():
        raise RevisionConfigError("Definitive primary Step-7 maps or summary are missing.")
    with np.load(maps_path, allow_pickle=False) as stored:
        primary_t = np.asarray(stored["partial_t"], dtype=float)
        primary_p_key = "corrected_p" if "corrected_p" in stored.files else "p_map"
        primary_p = np.asarray(stored[primary_p_key], dtype=float)
    if primary_t.shape != sensitivity_t.shape or primary_p.shape != sensitivity_p.shape:
        raise RevisionConfigError("Primary and sensitivity maps have incompatible shapes.")
    primary_mask = primary_p <= 0.05
    sensitivity_mask = sensitivity_p <= 0.05
    union = primary_mask | sensitivity_mask
    intersection = primary_mask & sensitivity_mask
    selected_correlation = (
        _pearson(primary_t[primary_mask], sensitivity_t[primary_mask])
        if np.any(primary_mask)
        else None
    )
    sign_agreement = (
        float(np.mean(np.sign(primary_t[primary_mask]) == np.sign(sensitivity_t[primary_mask])))
        if np.any(primary_mask)
        else None
    )
    return {
        "role": "descriptive_only_not_a_formal_model_difference_test",
        "primary_maps": str(maps_path),
        "primary_maps_sha256": sha256_file(maps_path),
        "primary_summary": str(summary_path),
        "primary_summary_sha256": sha256_file(summary_path),
        "whole_map_partial_t_correlation": _pearson(primary_t, sensitivity_t),
        "primary_corrected_region_partial_t_correlation": selected_correlation,
        "primary_corrected_region_sign_agreement_fraction": sign_agreement,
        "primary_significant_nodes": int(primary_mask.sum()),
        "sensitivity_significant_nodes": int(sensitivity_mask.sum()),
        "corrected_mask_intersection_nodes": int(intersection.sum()),
        "corrected_mask_union_nodes": int(union.sum()),
        "corrected_mask_jaccard": (
            float(intersection.sum() / union.sum()) if np.any(union) else None
        ),
    }


def _software_versions() -> Mapping[str, Any]:
    packages: dict[str, str | None] = {}
    for name in ("numpy", "pandas", "scipy", "statsmodels", "mne", "lmeeeg"):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    return {
        "python": sys.version,
        "platform": platform.platform(),
        "hostname": socket.gethostname(),
        "packages": packages,
        "numerical_thread_environment": {
            name: os.environ.get(name) for name in THREAD_ENVIRONMENT_VARIABLES
        },
    }


def _require_single_thread_environment() -> None:
    invalid = {
        name: os.environ.get(name)
        for name in THREAD_ENVIRONMENT_VARIABLES
        if os.environ.get(name) != "1"
    }
    if invalid:
        raise RevisionConfigError(
            f"Scientific execution requires all numerical thread counts fixed at one: {invalid}."
        )


def _require_clean_revision_commit(git, repository: Path) -> None:
    if git.dirty:
        raise RevisionConfigError("Study execution requires a clean runtime checkout.")
    if execution_branch_allowed(git):
        return
    if not git.detached:
        raise RevisionConfigError("Study execution requires revision/cercor-major-2026.")
    reachable = subprocess.run(
        [
            "git",
            "merge-base",
            "--is-ancestor",
            git.commit_hash,
            "revision/cercor-major-2026",
        ],
        cwd=repository,
        check=False,
        capture_output=True,
        text=True,
    )
    if reachable.returncode != 0:
        raise RevisionConfigError(
            "Detached runtime commit is not reachable from revision/cercor-major-2026."
        )


def _write_results_report(
    path: Path,
    *,
    summary: Mapping[str, Any],
    design_audit: Mapping[str, Any],
    comparison: Mapping[str, Any],
    extension_command: str,
) -> None:
    components = summary["components_p_map"]
    lines = [
        "# Partner-speech-occupancy self-rate sensitivity",
        "",
        "This additional post-review sensitivity retains all primary events and adds only pooled-z-scored partner-speech occupancy over `[self onset - 2 s, self onset)` to the duration-adjusted primary self-rate model. It is a single map-corrected exploratory test and is not inserted into the existing two-test production family.",
        "",
        f"- Events: {summary['rows']:,}; participants: {summary['participants']}; dyads: {summary['dyads']}.",
        f"- Permutations: {summary['completed_permutations']:,}; workers: {summary['permutation_workers']}; runtime: {summary['runtime_seconds']:.1f} s.",
        f"- Minimum map-corrected p: {summary['minimum_p_map']:.12g}; corrected nodes: {summary['nodes_p_map_at_0_05']}.",
        "- Self-rate beta units: volts per one pooled-SD increase in upcoming self-rate, adjusted for partner-speech occupancy.",
        f"- Occupancy raw mean (SD): {design_audit['occupancy_distribution']['mean']:.6g} ({design_audit['occupancy_distribution']['standard_deviation']:.6g}); range [{design_audit['occupancy_distribution']['minimum']:.6g}, {design_audit['occupancy_distribution']['maximum']:.6g}].",
        f"- Whole-map partial-t correspondence with the primary model: r = {comparison['whole_map_partial_t_correlation']}.",
        "",
        "## Corrected components",
        "",
    ]
    if not components:
        lines.append("No sensor-time nodes survived map-wise correction at alpha = .05.")
    else:
        for index, component in enumerate(components, start=1):
            sign = 1.0 if component["direction"] == "positive" else -1.0
            start, end = component["time_range_s"]
            lines.append(
                f"{index}. {component['direction'].capitalize()} component from {start:.6f} to {end:.6f} s; minimum corrected p = {component['minimum_corrected_p']:.12g}; peak {component['peak_channel']} at {component['peak_time_s']:.6f} s (t = {sign * component['peak_absolute_t']:.6g}); {component['node_count']} nodes across {len(component['channel_union'])} channels."
            )
    lines.extend(
        [
            "",
            "## Diagnostics and interpretation",
            "",
            f"Observed full-model convergence summary: `{json.dumps(summary['observed_fit_diagnostics'], sort_keys=True)}`",
            "",
            f"Reduced-model convergence summary: `{json.dumps(summary['reduced_fit_diagnostics'], sort_keys=True)}`",
            "",
            f"Stationarity warning status (diagnostic only): `{json.dumps(summary['stationarity'].get('warnings', summary['stationarity'].get('warning')), sort_keys=True)}`",
            "",
            "A change in significance is not a formal difference between models. A null result would not establish absence, and a positive result would not exclude acoustic or movement confounding. Zero annotated occupancy is not interpreted as independently verified silence.",
            "",
            "## Manual extension command (not launched)",
            "",
            "```bash",
            extension_command,
            "```",
            "",
        ]
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def _master_schedule(base, metadata: pd.DataFrame):
    _, master_outputs, _ = production_followup_paths(
        base,
        "duration_omitted",
        EXPECTED_ORDERED_IDS_SHA256,
        len(metadata),
        target=500,
    )
    schedule_path = master_outputs["permutation_schedule.npz"]
    metadata_path = master_outputs["permutation_schedule_metadata.json"]
    if not schedule_path.is_file() or not metadata_path.is_file():
        raise RevisionConfigError(
            "The compatible duration-omitted production master schedule is missing."
        )
    schedule = load_schedule_bundle(
        schedule_path=schedule_path,
        metadata_path=metadata_path,
        metadata=metadata,
    )
    return schedule, {
        "source_schedule": str(schedule_path),
        "source_schedule_sha256": sha256_file(schedule_path),
        "source_metadata": str(metadata_path),
        "source_metadata_sha256": sha256_file(metadata_path),
        "schedule_sha256": schedule.schedule_sha256,
        "reused_seed": 2026090328,
        "compatibility_basis": "identical ordered events and participant-by-run blocks",
    }


def run(args: Namespace, config: Mapping[str, Any] | None = None) -> int:
    del config
    started = time.monotonic()
    spec = load_sensitivity_config(args.config)
    base = load_cercor_revision_config(args.base_config)
    if base.config_hash != spec["base_revision"]["configuration_sha256"]:
        raise RevisionConfigError("Base revision configuration changed.")
    if int(args.batch_size) != int(spec["execution"]["batch_size"]):
        raise RevisionConfigError("Batch size differs from the frozen sensitivity specification.")
    if int(args.target) > 500 and not args.resume:
        raise RevisionConfigError("Manual extension targets require --resume from the 500 checkpoint.")

    inputs = default_input_paths(args.base_config)
    canonical = load_and_validate_canonical_metadata(inputs.canonical)
    index = pd.read_parquet(inputs.epoch_index)
    transformation = json.loads(inputs.epoch_validation.read_text(encoding="utf-8"))
    compatibility = validate_primary_epoch_inputs(
        canonical=canonical,
        epoch_index=index,
        transformation_validation=transformation,
    )
    metadata, design_audit = prepare_partner_occupancy_metadata(canonical, config=base)
    ordered_hash = ordered_id_hash(metadata["event_id"].astype(str))
    if ordered_hash != EXPECTED_ORDERED_IDS_SHA256:
        raise RevisionConfigError("Sensitivity event order changed after metadata preparation.")
    channels = tuple(str(value) for value in compatibility["channels"])
    adjacency = build_biosemi64_adjacency(channels, n_times=128, config=base)
    blocks = build_permutation_blocks(
        metadata, expected_event_ids=metadata["event_id"].astype(str).tolist()
    )
    schedule, schedule_lineage = _master_schedule(base, metadata)
    expected_schedule = generate_permutation_schedule(
        blocks, n_permutations=5000, seed=int(spec["execution"]["seed"])
    )
    if schedule.schedule_sha256 != expected_schedule.schedule_sha256:
        raise RevisionConfigError("Production master schedule is incompatible with this cohort.")

    identity, outputs, parent_manifest = _run_paths(base, target=int(args.target))
    if args.resume:
        if not outputs["permutation_checkpoint.npz"].is_file():
            raise RevisionConfigError("Resume requires the protected permutation checkpoint.")
    else:
        existing = [path for path in outputs.values() if path.exists()]
        if existing:
            raise RevisionConfigError(f"Refusing to overwrite sensitivity output: {existing[0]}.")

    model = spec["model"]
    plan = {
        "status": "resume_ready" if args.resume else "ready",
        "scientific_role": spec["status"]["scientific_role"],
        "analysis": "self_rate_partner_speech_occupancy",
        "run_identity": identity,
        "configuration_sha256": CONFIG_SHA256,
        "base_configuration_sha256": base.config_hash,
        "rows": len(metadata),
        "participants": int(metadata["subject_id"].nunique()),
        "dyads": int(canonical["dyad_id"].nunique()),
        "channels": 64,
        "negative_time_samples": 128,
        "window_s": [-2.0, 0.0],
        "t_zero_included": False,
        "full_formula": model["full_formula"],
        "reduced_formula": model["reduced_formula"],
        "tested_predictor": model["tested_predictor"],
        "target": int(args.target),
        "schedule_capacity": 5000,
        "seed": int(spec["execution"]["seed"]),
        "schedule_sha256": schedule.schedule_sha256,
        "schedule_lineage": schedule_lineage,
        "permutation_workers": int(args.permutation_workers),
        "batch_size": int(args.batch_size),
        "multiplicity": "single_map_sensor_time_fwer_only",
        "existing_production_family_membership": False,
        "automatic_extension": False,
        "study_eeg_loaded": False,
        "protected_outputs": {name: str(path) for name, path in outputs.items()},
        "design_audit": design_audit,
        "upstream_compatibility": compatibility,
    }
    if args.dry_run or not args.execute_study:
        print(json.dumps(plan, indent=2, sort_keys=True))
        return 0

    _require_single_thread_environment()
    git = capture_git_state(Path.cwd())
    _require_clean_revision_commit(git, Path.cwd())

    outputs["manifest"].parent.mkdir(parents=True, exist_ok=True)
    outputs["compatibility.json"].parent.mkdir(parents=True, exist_ok=True)
    if int(args.target) > 500:
        if not parent_manifest.is_file():
            raise RevisionConfigError("The completed 500-permutation parent manifest is missing.")
        if not outputs["manifest"].exists():
            parent = json.loads(parent_manifest.read_text(encoding="utf-8"))
            if parent.get("status") != "success" or not parent.get("lifecycle", {}).get("complete"):
                raise RevisionConfigError("The 500-permutation parent run is not complete.")
            manifest = {
                **plan,
                "git": git.as_dict(),
                "parent_manifest": str(parent_manifest),
                "parent_manifest_sha256": sha256_file(parent_manifest),
                "lifecycle": {
                    "status": "running",
                    "complete": False,
                    "started_at_utc": utc_now(),
                },
                "manual_extension": True,
                "automatic_extension": False,
                "software": _software_versions(),
            }
            write_json(outputs["manifest"], manifest)
        schedule = load_schedule_bundle(
            schedule_path=outputs["permutation_schedule.npz"],
            metadata_path=outputs["permutation_schedule_metadata.json"],
            metadata=metadata,
        )
    elif not args.resume:
        manifest = {
            **plan,
            "git": git.as_dict(),
            "lifecycle": {
                "status": "running",
                "complete": False,
                "started_at_utc": utc_now(),
            },
            "qualified_epoch_manifest": str(inputs.epoch_manifest),
            "software": _software_versions(),
            "inputs": [
                {"path": str(path), "sha256": sha256_file(path), "size_bytes": path.stat().st_size}
                for path in (
                    Path(args.config),
                    Path(args.base_config),
                    inputs.canonical,
                    inputs.epoch_index,
                    inputs.epoch_validation,
                    inputs.epoch_manifest,
                    Path(schedule_lineage["source_schedule"]),
                    Path(schedule_lineage["source_metadata"]),
                )
            ],
        }
        write_json(outputs["manifest"], manifest)
        write_json(outputs["compatibility.json"], plan)
        write_json(outputs["model_design_audit.json"], design_audit)
        save_schedule_bundle(
            schedule,
            schedule_path=outputs["permutation_schedule.npz"],
            metadata_path=outputs["permutation_schedule_metadata.json"],
        )
    else:
        schedule = load_schedule_bundle(
            schedule_path=outputs["permutation_schedule.npz"],
            metadata_path=outputs["permutation_schedule_metadata.json"],
            metadata=metadata,
        )
    if schedule.schedule_sha256 != plan["schedule_sha256"]:
        raise RevisionConfigError("Saved sensitivity schedule changed.")

    try:
        response, times, time_hash = load_primary_negative_epoch_cube(
            epoch_index=index, expected_channels=channels
        )
        if response.shape != (4747, 64, 128):
            raise RevisionConfigError("Primary response geometry changed.")
        numerical = base.revision["eeg_models"]["self_rate_primary"]["numerical_fitting"]
        full_engine = to_lmeeeg_formula(model["full_formula"])
        reduced_engine = to_lmeeeg_formula(model["reduced_formula"])
        reduced = fit_reduced_model_state(
            response,
            metadata,
            reduced_formula=reduced_engine,
            numerical_fitting=numerical,
        )
        _write_diagnostics(outputs["reduced_fit_diagnostics.json"], "reduced_model", reduced)
        stationarity_settings = base.revision["eeg_models"]["self_rate_primary"][
            "stationarity_diagnostics"
        ]
        stationarity = stationarity_diagnostics(
            reduced.residuals,
            blocks=blocks.blocks,
            thresholds=stationarity_settings["thresholds"],
            severe_fraction=float(stationarity_settings["severe_warning_fraction"]),
        )
        write_json(outputs["stationarity_diagnostics.json"], stationarity)
        observed = fit_full_model_maps(
            response,
            metadata,
            formula=full_engine,
            effect=model["tested_predictor"],
            numerical_fitting=numerical,
        )
        _write_diagnostics(outputs["observed_fit_diagnostics.json"], "observed_full_model", observed)
        expected_reduced = tuple(
            name for name in observed.column_names if name != model["tested_predictor"]
        )
        nuisance = [observed.column_names.index(name) for name in expected_reduced]
        if (
            reduced.fixed_column_names != expected_reduced
            or not np.array_equal(reduced.fixed_design_matrix, observed.design_matrix[:, nuisance])
        ):
            raise RevisionConfigError("Full and reduced nuisance designs differ.")

        observed_tfce = _configured_tfce(observed.t, adjacency=adjacency.combined, spec=spec)
        permutation_diagnostics: list[Mapping[str, Any]] = []
        if args.resume and outputs["permutation_fit_diagnostics.json"].is_file():
            saved = json.loads(outputs["permutation_fit_diagnostics.json"].read_text())
            permutation_diagnostics = list(saved.get("summaries", []))
            with np.load(outputs["permutation_checkpoint.npz"], allow_pickle=False) as stored:
                completed = int(stored["completed_permutations"].item())
            if len(permutation_diagnostics) < completed:
                raise RevisionConfigError("Permutation diagnostics trail the checkpoint.")
            permutation_diagnostics = permutation_diagnostics[:completed]

        def statistic(row_map: np.ndarray) -> np.ndarray:
            permuted = reconstruct_permuted_response(
                reduced.fitted_values, reduced.residuals, row_map
            )
            return fit_full_t_only(
                permuted,
                metadata,
                formula=full_engine,
                effect=model["tested_predictor"],
                expected_design=observed.design_matrix,
                expected_columns=observed.column_names,
                numerical_fitting=numerical,
                diagnostics_callback=permutation_diagnostics.append,
            )

        def transform(values: np.ndarray) -> SignedTfceMaps:
            return _configured_tfce(values, adjacency=adjacency.combined, spec=spec)

        def save_diagnostics(completed: int) -> None:
            if len(permutation_diagnostics) != completed:
                raise RevisionConfigError("Permutation diagnostics do not match checkpoint completion.")
            write_json(
                outputs["permutation_fit_diagnostics.json"],
                {
                    "completed_permutations": completed,
                    "contains_scientific_statistics": False,
                    "summaries": permutation_diagnostics,
                },
            )

        checkpoint_identity = {
            "schema_version": "self-rate-partner-occupancy-checkpoint-1.0.0",
            "analysis": "self_rate_partner_speech_occupancy",
            "configuration_sha256": CONFIG_SHA256,
            "ordered_event_ids_sha256": ordered_hash,
            "event_id_set_sha256": event_id_set_hash(metadata["event_id"].astype(str)),
            "epoch_data_sha256": compatibility["epoch_data_sha256"],
            "adjacency_sha256": adjacency.audit["combined_sparse_sha256"],
            "full_formula": model["full_formula"],
            "reduced_formula": model["reduced_formula"],
            "tested_predictor": model["tested_predictor"],
            "scaling_sha256": configuration_hash(design_audit["scaling"]),
            "numerical_fitting_sha256": configuration_hash(numerical),
            "tfce_sha256": configuration_hash(_tfce_parameters(spec)),
            "schedule_sha256": schedule.schedule_sha256,
            "schedule_algorithm": SCHEDULE_ALGORITHM,
            "backend": "verified_lmeeeg_reduced_freedman_lane_tfce_v1",
        }
        parallel_context = nullcontext(None)
        if int(args.permutation_workers) > 1:
            parallel_context = _parallel_batch_evaluator(
                workers=int(args.permutation_workers),
                fitted_values=reduced.fitted_values,
                residuals=reduced.residuals,
                model_metadata=metadata,
                formula=full_engine,
                effect=model["tested_predictor"],
                expected_design=observed.design_matrix,
                expected_columns=observed.column_names,
                numerical_fitting=numerical,
                adjacency=adjacency.combined,
                tfce_parameters=_tfce_parameters(spec),
                diagnostics_callback=permutation_diagnostics.append,
            )
        with parallel_context as batch_evaluator:
            maxima = run_resumable_null_batches(
                schedule=schedule,
                statistic_for_row_map=statistic,
                tfce_for_statistic=transform,
                checkpoint_path=outputs["permutation_checkpoint.npz"],
                batch_size=int(args.batch_size),
                resume=bool(args.resume),
                before_checkpoint=save_diagnostics,
                batch_evaluator=batch_evaluator,
                target_permutations=int(args.target),
                checkpoint_metadata=checkpoint_identity,
            )
        finalized = _finalize_maps(
            t_map=observed.t,
            observed_tfce=observed_tfce,
            null_maxima=maxima,
            channels=channels,
            times=times,
            adjacency=adjacency.combined,
        )
        atomic_save_npz(
            outputs["sensor_time_maps.npz"],
            beta_v=observed.beta,
            standard_error_v=observed.standard_error,
            partial_t=observed.t,
            tfce_signed=observed_tfce.signed_by_observed_t,
            p_map=finalized["p_map"],
            channel_names=np.asarray(channels),
            times_s=times,
            null_maxima=maxima,
        )
        comparison = _compare_primary(
            sensitivity_t=observed.t, sensitivity_p=finalized["p_map"], base=base
        )
        write_json(outputs["primary_map_comparison.json"], comparison)
        extension_command = (
            "OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 "
            "VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1 BLIS_NUM_THREADS=1 "
            "PYTHONPATH=src .venv/bin/python -m "
            "rate.cli.commands.cercor_run_self_rate_partner_occupancy_sensitivity "
            "--config config/cercor_self_rate_partner_occupancy_sensitivity_2026.yaml "
            "--base-config config/cercor_revision_2026.yaml --target 1000 "
            f"--batch-size 5 --permutation-workers {int(args.permutation_workers)} "
            "--resume --execute-study"
        )
        summary = {
            **plan,
            "status": "success",
            "study_eeg_loaded": True,
            "reporting_status": "additional_exploratory_500_permutation_sensitivity"
            if int(args.target) == 500
            else f"manually_authorized_{int(args.target)}_permutation_extension",
            "completed_permutations": len(maxima),
            "schedule_algorithm": SCHEDULE_ALGORITHM,
            "schedule_prefix_sha256": generate_permutation_schedule(
                blocks,
                n_permutations=int(args.target),
                seed=int(spec["execution"]["seed"]),
            ).schedule_sha256,
            "time_vector_sha256": time_hash,
            "map_hashes": {
                "beta_v": numeric_array_hash(observed.beta),
                "standard_error_v": numeric_array_hash(observed.standard_error),
                "partial_t": numeric_array_hash(observed.t),
                "p_map": numeric_array_hash(finalized["p_map"]),
                "null_maxima": numeric_array_hash(maxima),
            },
            "minimum_p_map": float(np.min(finalized["p_map"])),
            "nodes_p_map_at_0_05": finalized["nodes"],
            "components_p_map": finalized["components"],
            "beta_units": model["beta_units"],
            "occupancy_distribution": design_audit["occupancy_distribution"],
            "design_diagnostics": design_audit["design"],
            "observed_fit_diagnostics": observed.diagnostics,
            "reduced_fit_diagnostics": reduced.diagnostics,
            "stationarity_diagnostic_only": True,
            "stationarity": stationarity,
            "primary_map_comparison": comparison,
            "checkpoint_identity": checkpoint_identity,
            "runtime_seconds": time.monotonic() - started,
            "manual_extension_command_not_launched": extension_command,
            "interpretation_constraints": [
                "no_formal_difference_between_models",
                "null_does_not_establish_absence",
                "positive_does_not_exclude_acoustic_or_movement_confounding",
                "zero_occupancy_is_not_independently_verified_silence",
            ],
            "scope_exclusions": [
                "partner_rate",
                "existing_results",
                "manuscript_figures",
                "automatic_extension",
            ],
        }
        write_json(outputs["summary.json"], summary)
        _write_results_report(
            outputs["results_report.md"],
            summary=summary,
            design_audit=design_audit,
            comparison=comparison,
            extension_command=extension_command,
        )
        manifest = json.loads(outputs["manifest"].read_text(encoding="utf-8"))
        manifest["status"] = "success"
        manifest["lifecycle"] |= {
            "status": "success",
            "complete": True,
            "completed_at_utc": utc_now(),
        }
        manifest["runtime_seconds"] = time.monotonic() - started
        manifest["outputs"] = [
            {
                "path": str(path),
                "sha256": sha256_file(path),
                "size_bytes": path.stat().st_size,
            }
            for name, path in outputs.items()
            if name != "manifest" and path.exists()
        ]
        write_json(outputs["manifest"], manifest)
        print(
            json.dumps(
                {
                    "status": "success",
                    "run_identity": identity,
                    "summary": str(outputs["summary.json"]),
                    "report": str(outputs["results_report.md"]),
                    "manifest": str(outputs["manifest"]),
                },
                indent=2,
                sort_keys=True,
            )
        )
        return 0
    except Exception as exc:
        if outputs["manifest"].exists():
            manifest = json.loads(outputs["manifest"].read_text(encoding="utf-8"))
            manifest["lifecycle"] |= {
                "status": "failed",
                "complete": False,
                "failed_at_utc": utc_now(),
            }
            manifest["failure"] = {
                "type": type(exc).__name__,
                "message": str(exc),
                "checkpoint_exists": outputs["permutation_checkpoint.npz"].exists(),
            }
            write_json(outputs["manifest"], manifest)
        raise


def main() -> int:
    return run(_parser().parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
