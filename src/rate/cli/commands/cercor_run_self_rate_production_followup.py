"""Run one frozen self-rate production follow-up with protected checkpoints."""

from __future__ import annotations

from contextlib import nullcontext
import hashlib
import json
import os
import time
from argparse import ArgumentParser, Namespace
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from rate.cli.commands.cercor_run_crossed_eeg import _write_diagnostics
from rate.cli.commands.cercor_run_self_rate_eeg import (
    _parallel_batch_evaluator,
    step7_run_identity,
)
from rate.revision import build_permutation_blocks, generate_permutation_schedule
from rate.revision.config import RevisionConfigError, configuration_hash, load_cercor_revision_config
from rate.revision.crossed_alignment import default_input_paths
from rate.revision.eeg_gatekeeper import (
    SignedTfceMaps,
    atomic_save_npz,
    build_biosemi64_adjacency,
    corrected_p_from_null_maxima,
    fit_full_model_maps,
    fit_full_t_only,
    load_primary_negative_epoch_cube,
    prepare_self_rate_metadata,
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
from rate.revision.paths import RevisionOutputGuard
from rate.revision.provenance import execution_branch_allowed
from rate.revision.identity import RunLevel
from rate.revision.permutation import (
    SCHEDULE_ALGORITHM,
    fit_reduced_model_state,
    load_schedule_bundle,
    reconstruct_permuted_response,
    save_schedule_bundle,
)
from rate.revision.provenance import capture_git_state, sha256_file, utc_now
from rate.revision.self_rate_permutation_extension import (
    EXTENSION_CONFIG_PATH,
    EXTENSION_CONFIG_SHA256,
    extension_manifest_path,
    load_extension_config,
    qualify_parent_checkpoint,
    snapshot_historical_run,
)
from rate.revision.self_rate_production_followups import (
    CONFIG_PATH,
    CONFIG_SHA256,
    EXPECTED_ORDERED_IDS_SHA256,
    load_followup_config,
    preparation_outputs,
    preparation_root,
)

REQUIRES_CONFIG = False
ANALYSES = ("duration_omitted", "within_between", "prospective_specificity")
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
    "influence_diagnostics.json",
    "summary.json",
)


def add_subparser(subparsers) -> ArgumentParser:
    parser = subparsers.add_parser(
        "cercor-run-self-rate-production-followup",
        help="Run or extend one frozen self-rate production follow-up.",
    )
    parser.add_argument("--config", default=str(CONFIG_PATH))
    parser.add_argument("--base-config", default="config/cercor_revision_2026.yaml")
    parser.add_argument("--analysis", choices=ANALYSES, required=True)
    parser.add_argument("--target", type=int, choices=(500, 1000, 5000), default=500)
    parser.add_argument("--extension-config", default=str(EXTENSION_CONFIG_PATH))
    parser.add_argument("--batch-size", type=int, choices=(5,), default=5)
    parser.add_argument("--permutation-workers", type=int, choices=range(1, 6), default=1)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--execute-study", action="store_true")
    return parser


def register_subparser(subparsers) -> ArgumentParser:
    return add_subparser(subparsers)


def bonferroni_two(p_map: np.ndarray) -> np.ndarray:
    values = np.asarray(p_map, dtype=float)
    if not np.isfinite(values).all() or np.any((values < 0.0) | (values > 1.0)):
        raise RevisionConfigError("Within-map corrected probabilities are outside [0, 1].")
    return np.minimum(1.0, 2.0 * values)


def _write_completed_manifest(path: Path, manifest: Mapping[str, Any]) -> None:
    """Atomically publish a completed manifest with a NAME_MAX-safe temp path."""
    write_json(path, manifest)


def _analysis_identity(analysis: str, ordered_ids_sha256: str, rows: int) -> str:
    payload = {
        "analysis": analysis,
        "configuration_sha256": CONFIG_SHA256,
        "ordered_event_ids_sha256": ordered_ids_sha256,
        "schedule_capacity": 5000,
    }
    digest = hashlib.sha256(
        json.dumps(payload, separators=(",", ":"), sort_keys=True).encode()
    ).hexdigest()[:12]
    return (
        f"self-rate-production-followup-{analysis.replace('_', '-')}__"
        "primary-no-epoch-correction__"
        f"complete-case-{rows}-negative-time-64x128__self-rate-partial-t-two-sided-tfce__"
        f"preliminary-500__cfg-{CONFIG_SHA256[:12]}__run-{digest}"
    )


def _run_paths(
    base, analysis: str, ordered_ids_sha256: str, rows: int, target: int = 500
) -> tuple[str, dict[str, Path], Path]:
    identity = _analysis_identity(analysis, ordered_ids_sha256, rows)
    root = RevisionOutputGuard.from_config(base).resolve_relative(
        Path("intermediate") / identity, must_not_exist=False
    )
    outputs = {
        name: root / "outputs" / f"{identity}__{name}" for name in OUTPUT_NAMES
    }
    parent_manifest = root / "manifests" / f"{identity}__run_provenance_manifest.json"
    if target > 500:
        for name in ("sensor_time_maps.npz", "summary.json"):
            path = outputs[name]
            outputs[name] = path.with_name(
                f"{path.stem}_{target}{path.suffix}"
            )
        outputs["manifest"] = extension_manifest_path(parent_manifest)
    else:
        outputs["manifest"] = parent_manifest
    return identity, outputs, parent_manifest


def _preparation_manifest(base_config: str) -> tuple[Mapping[str, Any], dict[str, Path]]:
    outputs = preparation_outputs(preparation_root(base_config))
    path = outputs["manifest"]
    if not path.is_file():
        raise RevisionConfigError("Follow-up metadata preparation manifest is missing.")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if (
        payload.get("status") != "success"
        or not payload.get("lifecycle", {}).get("complete")
        or payload.get("configuration_sha256") != CONFIG_SHA256
    ):
        raise RevisionConfigError("Follow-up metadata preparation is not qualified.")
    recorded = {Path(item["path"]).resolve(): item for item in payload.get("outputs", [])}
    for name, file_path in outputs.items():
        if name == "manifest":
            continue
        record = recorded.get(file_path.resolve())
        if record is None or sha256_file(file_path) != record.get("sha256"):
            raise RevisionConfigError(f"Prepared follow-up artifact changed: {file_path}.")
    return payload, outputs


def _metadata_for_analysis(
    analysis: str,
    *,
    canonical: pd.DataFrame,
    base,
    prepared: Mapping[str, Path],
) -> tuple[pd.DataFrame, Mapping[str, Any]]:
    if analysis == "duration_omitted":
        metadata, scaling = prepare_self_rate_metadata(canonical, config=base)
        keep = ["event_id", "subject_id", "run", "self_ipu_onset", "self_rate", "latency", "time_within_run"]
        return metadata[keep].copy(), {
            "rows": len(metadata),
            "participants": int(metadata["subject_id"].nunique()),
            "dyads": int(canonical["dyad_id"].nunique()),
            "ordered_event_ids_sha256": ordered_id_hash(metadata["event_id"].astype(str)),
            "event_id_set_sha256": event_id_set_hash(metadata["event_id"].astype(str)),
            "scaling": scaling,
            "retained_original_step7_scaling_constants": True,
        }
    filename = (
        "within_between_metadata.parquet"
        if analysis == "within_between"
        else "prospective_metadata.parquet"
    )
    metadata = pd.read_parquet(prepared[filename])
    audit = json.loads(prepared["metadata_audit.json"].read_text(encoding="utf-8"))[analysis]
    if len(metadata) != int(audit["rows"] if analysis == "within_between" else audit["complete_case_rows"]):
        raise RevisionConfigError("Prepared follow-up row count changed.")
    if ordered_id_hash(metadata["event_id"].astype(str)) != audit["ordered_event_ids_sha256"]:
        raise RevisionConfigError("Prepared follow-up event order changed.")
    return metadata, audit


def _tfce_parameters(spec: Mapping[str, Any]) -> dict[str, float]:
    values = spec["common"]["inference"]["tfce"]
    return {name: float(values[name]) for name in ("start", "step", "h_power", "e_power")}


def _configured_tfce(
    statistic: np.ndarray, *, adjacency, spec: Mapping[str, Any]
) -> SignedTfceMaps:
    return signed_two_sided_tfce(
        statistic, adjacency=adjacency, parameters=_tfce_parameters(spec)
    )


def finalize_maps(
    *,
    analysis: str,
    t_map: np.ndarray,
    observed_tfce: SignedTfceMaps,
    null_maxima: np.ndarray,
    channels: Sequence[str],
    times: np.ndarray,
    adjacency,
) -> Mapping[str, Any]:
    p_map = corrected_p_from_null_maxima(observed_tfce, null_maxima)
    p_family = p_map if analysis == "duration_omitted" else bonferroni_two(p_map)
    common = dict(
        t_map=t_map,
        tfce_map=observed_tfce.signed_by_observed_t,
        channel_names=channels,
        times_s=times,
        adjacency=adjacency,
        alpha=0.05,
    )
    return {
        "p_map": p_map,
        "p_family": p_family,
        "components_p_map": summarize_significant_components(corrected_p=p_map, **common),
        "components_p_family": summarize_significant_components(corrected_p=p_family, **common),
        "nodes_p_map": int(np.sum(p_map <= 0.05)),
        "nodes_p_family": int(np.sum(p_family <= 0.05)),
    }


def _ensure_output_state(outputs: Mapping[str, Path], *, resume: bool) -> None:
    existing = [path for path in outputs.values() if path.exists()]
    if not resume and existing:
        raise RevisionConfigError(f"Refusing to overwrite follow-up output: {existing[0]}.")
    if resume and not outputs["permutation_checkpoint.npz"].is_file():
        raise RevisionConfigError("Resume requires the protected permutation checkpoint.")


def _load_or_bootstrap_extension_manifest(
    *,
    path: Path,
    parent_manifest: Path,
    identity: str,
    target: int,
    git,
    qualification: Mapping[str, Any],
) -> dict[str, Any]:
    if path.exists():
        manifest = json.loads(path.read_text(encoding="utf-8"))
    else:
        manifest = json.loads(parent_manifest.read_text(encoding="utf-8"))
        root = parent_manifest.parent.parent
        parent_summary = root / "outputs" / f"{identity}__summary.json"
        parent_maps = root / "outputs" / f"{identity}__sensor_time_maps.npz"
        manifest["git"] = git.as_dict()
        manifest["extension_authorization"] = {
            "configuration_path": str(EXTENSION_CONFIG_PATH),
            "configuration_sha256": EXTENSION_CONFIG_SHA256,
            "fixed_final_target": 5000,
            "milestone_targets": [500, 1000, 5000],
            "automatic_continue_after_1000": True,
            "scientific_specifications_changed": False,
        }
        manifest["parent_checkpoint_lineage"] = dict(qualification)
        manifest["execution_target_history"] = [
            {
                "target_permutations": 500,
                "status": "success",
                "summary": str(parent_summary),
                "summary_sha256": sha256_file(parent_summary),
                "maps": str(parent_maps),
                "maps_sha256": sha256_file(parent_maps),
                "prefix_500_null_maxima_sha256": qualification[
                    "prefix_500_null_maxima_sha256"
                ],
            }
        ]
        manifest["warnings"] = [
            "The successful 500-permutation manifest remains immutable; this separate manifest owns the authorized extension lifecycle."
        ]
    completed_targets = [
        int(item["target_permutations"])
        for item in manifest.get("execution_target_history", [])
        if item.get("status") == "success"
    ]
    if completed_targets and target <= max(completed_targets):
        raise RevisionConfigError("Extension target is not larger than the completed milestone.")
    manifest["git"] = git.as_dict()
    manifest["target"] = target
    manifest["lifecycle"] = {
        "status": "running",
        "complete": False,
        "started_at_utc": utc_now(),
        "completed_at_utc": None,
    }
    manifest.pop("failure", None)
    write_json(path, manifest)
    return manifest


def _pearson(left: np.ndarray, right: np.ndarray) -> float | None:
    x, y = np.asarray(left, dtype=float).ravel(), np.asarray(right, dtype=float).ravel()
    if x.size < 2 or np.std(x) == 0.0 or np.std(y) == 0.0:
        return None
    return float(np.corrcoef(x, y)[0, 1])


def _map_comparison(reference: np.ndarray, candidate: np.ndarray, mask: np.ndarray) -> Mapping[str, Any]:
    delta = np.asarray(candidate) - np.asarray(reference)
    valid_sign = (reference != 0.0) & (candidate != 0.0)
    region = np.asarray(mask, dtype=bool)
    return {
        "whole_map_correlation": _pearson(reference, candidate),
        "whole_map_mean_absolute_change": float(np.mean(np.abs(delta))),
        "whole_map_maximum_absolute_change": float(np.max(np.abs(delta))),
        "whole_map_sign_flip_nodes": int(np.sum(valid_sign & (np.sign(reference) != np.sign(candidate)))),
        "primary_component_nodes": int(np.sum(region)),
        "primary_component_correlation": _pearson(reference[region], candidate[region]),
        "primary_component_reference_mean_beta_v": float(np.mean(reference[region])),
        "primary_component_candidate_mean_beta_v": float(np.mean(candidate[region])),
        "primary_component_mean_absolute_change": float(np.mean(np.abs(delta[region]))),
        "primary_component_sign_flip_nodes": int(np.sum(valid_sign & region & (np.sign(reference) != np.sign(candidate)))),
    }


def _run_influence_diagnostics(
    *,
    base,
    canonical: pd.DataFrame,
    response: np.ndarray,
    primary_root: Path,
    numerical: Mapping[str, Any],
) -> Mapping[str, Any]:
    primary_run_id = primary_root.name
    maps_path = primary_root / "outputs" / f"{primary_run_id}__self_rate_sensor_time_maps.npz"
    summary_path = primary_root / "outputs" / f"{primary_run_id}__self_rate_gatekeeper_summary.json"
    if not maps_path.is_file() or not summary_path.is_file():
        raise RevisionConfigError("Completed definitive Step 7 maps are unavailable.")
    with np.load(maps_path, allow_pickle=False) as stored:
        reference_beta = np.asarray(stored["beta_v"], dtype=float)
        reference_p = np.asarray(stored["corrected_p"], dtype=float)
    component_mask = reference_p <= 0.05
    if int(component_mask.sum()) == 0:
        raise RevisionConfigError("Definitive Step 7 corrected component is absent.")
    metadata, scaling = prepare_self_rate_metadata(canonical, config=base)
    primary = base.revision["eeg_models"]["self_rate_primary"]
    formula = to_lmeeeg_formula(primary["full_formula"])
    records: list[Mapping[str, Any]] = []
    for dyad in sorted(canonical["dyad_id"].astype(str).unique()):
        keep = canonical["dyad_id"].astype(str).to_numpy() != dyad
        try:
            fitted = fit_full_model_maps(
                response[keep],
                metadata.loc[keep].reset_index(drop=True),
                formula=formula,
                effect="self_rate",
                numerical_fitting=numerical,
            )
            records.append({
                "dyad_omitted": dyad,
                "status": "success",
                "retained_rows": int(np.sum(keep)),
                "comparison": _map_comparison(reference_beta, fitted.beta, component_mask),
                "fit_diagnostics": fitted.diagnostics,
            })
        except (RevisionConfigError, RuntimeError, ValueError) as exc:
            records.append({
                "dyad_omitted": dyad,
                "status": "unavailable_numerical_failure",
                "retained_rows": int(np.sum(keep)),
                "failure_type": type(exc).__name__,
                "failure_message": str(exc),
            })
    return {
        "schema_version": "self-rate-lodo-influence-1.0.0",
        "inferential_test": False,
        "permutations_run": 0,
        "model": primary["full_formula"],
        "scaling_constants_fixed_to_original_step7": True,
        "scaling": scaling,
        "comparison_maps": str(maps_path),
        "comparison_maps_sha256": sha256_file(maps_path),
        "comparison_summary": str(summary_path),
        "primary_component_definition": "definitive_step7_nodewise_corrected_p_le_0.05",
        "primary_component_nodes": int(component_mask.sum()),
        "dyads_requested": 15,
        "dyads_successful": sum(record["status"] == "success" for record in records),
        "exclusion_or_model_selection_prohibited": True,
        "records": records,
    }


def run(args: Namespace, config: Mapping[str, Any] | None = None) -> int:
    del config
    started = time.monotonic()
    spec = load_followup_config(args.config)
    base = load_cercor_revision_config(args.base_config)
    extension = (
        load_extension_config(args.extension_config) if int(args.target) > 500 else None
    )
    if extension is not None:
        parents = extension["parent_configurations"]
        if (
            parents["base_revision_sha256"] != base.config_hash
            or parents["production_followups_sha256"] != CONFIG_SHA256
        ):
            raise RevisionConfigError(
                "Extension authorization does not match the frozen parent configurations."
            )
    analysis_spec = spec["analyses"][args.analysis]
    prepared_manifest, prepared = _preparation_manifest(args.base_config)
    inputs = default_input_paths(args.base_config)
    canonical = load_and_validate_canonical_metadata(inputs.canonical)
    index = pd.read_parquet(inputs.epoch_index)
    transformation = json.loads(inputs.epoch_validation.read_text(encoding="utf-8"))
    compatibility = validate_primary_epoch_inputs(
        canonical=canonical,
        epoch_index=index,
        transformation_validation=transformation,
    )
    metadata, design_audit = _metadata_for_analysis(
        args.analysis, canonical=canonical, base=base, prepared=prepared
    )
    if extension is not None:
        frozen_extension = extension["analyses"][args.analysis]
        if (
            int(frozen_extension["seed"]) != int(analysis_spec["seed"])
            or int(frozen_extension["rows"]) != len(metadata)
        ):
            raise RevisionConfigError(
                "Production extension seed or cohort authorization changed."
            )
    ordered_hash = ordered_id_hash(metadata["event_id"].astype(str))
    identity, outputs, parent_manifest = _run_paths(
        base, args.analysis, ordered_hash, len(metadata), int(args.target)
    )
    _ensure_output_state(outputs, resume=bool(args.resume))
    extension_qualification = (
        qualify_parent_checkpoint(
            analysis=args.analysis,
            extension=extension,
            parent_manifest=parent_manifest,
            checkpoint=outputs["permutation_checkpoint.npz"],
        )
        if extension is not None
        else None
    )
    channels = tuple(str(value) for value in compatibility["channels"])
    adjacency = build_biosemi64_adjacency(channels, n_times=128, config=base)
    blocks = build_permutation_blocks(
        metadata, expected_event_ids=metadata["event_id"].astype(str).tolist()
    )
    schedule = generate_permutation_schedule(blocks, n_permutations=5000, seed=int(analysis_spec["seed"]))
    plan = {
        "status": "resume_ready" if args.resume else "ready",
        "scientific_role": analysis_spec["role"],
        "analysis": args.analysis,
        "order": int(analysis_spec["order"]),
        "run_identity": identity,
        "configuration_sha256": CONFIG_SHA256,
        "base_configuration_sha256": base.config_hash,
        "rows": len(metadata),
        "participants": int(metadata["subject_id"].nunique()),
        "dyads": int(canonical.loc[canonical["event_id"].astype(str).isin(metadata["event_id"].astype(str)), "dyad_id"].nunique()),
        "channels": 64,
        "negative_time_samples": 128,
        "window_s": [-2.0, 0.0],
        "t_zero_included": False,
        "full_formula": analysis_spec["full_formula"],
        "reduced_formula": analysis_spec["reduced_formula"],
        "tested_predictor": analysis_spec["tested_predictor"],
        "target": int(args.target),
        "schedule_capacity": 5000,
        "seed": int(analysis_spec["seed"]),
        "schedule_sha256": schedule.schedule_sha256,
        "permutation_workers": int(args.permutation_workers),
        "p_map": "within_map_sensor_time_fwer",
        "p_family": "same_as_p_map" if args.analysis == "duration_omitted" else "min(1, 2 * p_map)",
        "study_eeg_loaded": False,
        "protected_outputs": {name: str(path) for name, path in outputs.items()},
        "design_audit": design_audit,
        "upstream_compatibility": compatibility,
    }
    if extension_qualification is not None:
        plan["extension_qualification"] = extension_qualification
        plan["extension_configuration_sha256"] = EXTENSION_CONFIG_SHA256
        plan["automatic_continue_after_1000"] = True
        plan["fixed_final_target"] = 5000
    if args.dry_run or not args.execute_study:
        print(json.dumps(plan, indent=2, sort_keys=True))
        return 0
    git = capture_git_state(Path.cwd())
    if git.dirty or not execution_branch_allowed(git):
        raise RevisionConfigError("Study execution requires a clean authorized execution branch.")
    outputs["manifest"].parent.mkdir(parents=True, exist_ok=True)
    outputs["compatibility.json"].parent.mkdir(parents=True, exist_ok=True)
    if extension_qualification is not None:
        run_root = parent_manifest.parent.parent
        snapshot_historical_run(
            run_root=run_root,
            analysis=args.analysis,
            parent_manifest=parent_manifest,
        )
        snapshot_inventory = (
            run_root / "historical_targets" / "500" / "snapshot_inventory.json"
        )
        extension_lineage = {
            **extension_qualification,
            "historical_snapshot_inventory": str(snapshot_inventory),
            "historical_snapshot_inventory_sha256": sha256_file(snapshot_inventory),
        }
        _load_or_bootstrap_extension_manifest(
            path=outputs["manifest"],
            parent_manifest=parent_manifest,
            identity=identity,
            target=int(args.target),
            git=git,
            qualification=extension_lineage,
        )
        schedule = load_schedule_bundle(
            schedule_path=outputs["permutation_schedule.npz"],
            metadata_path=outputs["permutation_schedule_metadata.json"],
            metadata=metadata,
        )
        if schedule.schedule_sha256 != plan["schedule_sha256"]:
            raise RevisionConfigError("Resume schedule changed.")
    elif not args.resume:
        write_json(outputs["manifest"], {
            **plan,
            "git": git.as_dict(),
            "lifecycle": {"status": "running", "complete": False, "started_at_utc": utc_now()},
            "preparation_manifest": str(prepared["manifest"]),
            "preparation_manifest_sha256": sha256_file(prepared["manifest"]),
            "qualified_epoch_manifest": str(inputs.epoch_manifest),
            "inputs": [
                {"path": str(path), "sha256": sha256_file(path)}
                for path in (Path(args.config), Path(args.base_config), inputs.canonical, inputs.epoch_index, inputs.epoch_validation, inputs.epoch_manifest, prepared["manifest"])
            ],
        })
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
            raise RevisionConfigError("Resume schedule changed.")
    try:
        response_full, times, time_hash = load_primary_negative_epoch_cube(
            epoch_index=index, expected_channels=channels
        )
        if response_full.shape != (4747, 64, 128):
            raise RevisionConfigError("Primary response geometry changed.")
        if args.analysis == "prospective_specificity":
            positions = pd.Series(np.arange(len(canonical)), index=canonical["event_id"].astype(str))
            subset = positions.loc[metadata["event_id"].astype(str)].to_numpy(dtype=int)
            response = response_full[subset]
        else:
            response = response_full
        numerical = base.revision["eeg_models"]["self_rate_primary"]["numerical_fitting"]
        full_engine = to_lmeeeg_formula(analysis_spec["full_formula"])
        reduced_engine = to_lmeeeg_formula(analysis_spec["reduced_formula"])
        reduced = fit_reduced_model_state(
            response,
            metadata,
            reduced_formula=reduced_engine,
            numerical_fitting=numerical,
        )
        _write_diagnostics(outputs["reduced_fit_diagnostics.json"], "reduced_model", reduced)
        stationarity_settings = base.revision["eeg_models"]["self_rate_primary"]["stationarity_diagnostics"]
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
            effect=analysis_spec["tested_predictor"],
            numerical_fitting=numerical,
        )
        _write_diagnostics(outputs["observed_fit_diagnostics.json"], "observed_full_model", observed)
        expected_reduced = tuple(
            name for name in observed.column_names if name != analysis_spec["tested_predictor"]
        )
        nuisance = [observed.column_names.index(name) for name in expected_reduced]
        if (
            reduced.fixed_column_names != expected_reduced
            or not np.array_equal(reduced.fixed_design_matrix, observed.design_matrix[:, nuisance])
        ):
            raise RevisionConfigError("Full and reduced nuisance designs differ.")
        tfce_parameters = _tfce_parameters(spec)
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
            permuted = reconstruct_permuted_response(reduced.fitted_values, reduced.residuals, row_map)
            return fit_full_t_only(
                permuted,
                metadata,
                formula=full_engine,
                effect=analysis_spec["tested_predictor"],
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
            write_json(outputs["permutation_fit_diagnostics.json"], {
                "completed_permutations": completed,
                "contains_scientific_statistics": False,
                "summaries": permutation_diagnostics,
            })

        checkpoint_identity = {
            "schema_version": "self-rate-production-followup-checkpoint-1.0.0",
            "analysis": args.analysis,
            "configuration_sha256": CONFIG_SHA256,
            "ordered_event_ids_sha256": ordered_hash,
            "event_id_set_sha256": event_id_set_hash(metadata["event_id"].astype(str)),
            "epoch_data_sha256": compatibility["epoch_data_sha256"],
            "adjacency_sha256": adjacency.audit["combined_sparse_sha256"],
            "full_formula": analysis_spec["full_formula"],
            "reduced_formula": analysis_spec["reduced_formula"],
            "tested_predictor": analysis_spec["tested_predictor"],
            "scaling_sha256": configuration_hash(design_audit.get("scaling", {})),
            "numerical_fitting_sha256": configuration_hash(numerical),
            "tfce_sha256": configuration_hash(tfce_parameters),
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
                effect=analysis_spec["tested_predictor"],
                expected_design=observed.design_matrix,
                expected_columns=observed.column_names,
                numerical_fitting=numerical,
                adjacency=adjacency.combined,
                tfce_parameters=tfce_parameters,
                diagnostics_callback=permutation_diagnostics.append,
            )
        with parallel_context as batch_evaluator:
            maxima = run_resumable_null_batches(
                schedule=schedule,
                statistic_for_row_map=statistic,
                tfce_for_statistic=transform,
                checkpoint_path=outputs["permutation_checkpoint.npz"],
                batch_size=5,
                resume=bool(args.resume),
                before_checkpoint=save_diagnostics,
                batch_evaluator=batch_evaluator,
                target_permutations=int(args.target),
                checkpoint_metadata=checkpoint_identity,
            )
        if extension_qualification is not None:
            completed_extension_qualification = qualify_parent_checkpoint(
                analysis=args.analysis,
                extension=extension,
                parent_manifest=parent_manifest,
                checkpoint=outputs["permutation_checkpoint.npz"],
            )
        else:
            completed_extension_qualification = None
        finalized = finalize_maps(
            analysis=args.analysis,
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
            p_family=finalized["p_family"],
            channel_names=np.asarray(channels),
            times_s=times,
            null_maxima=maxima,
        )
        influence: Mapping[str, Any] | None = None
        if args.analysis == "duration_omitted":
            if int(args.target) > 500:
                influence_path = (
                    parent_manifest.parent.parent
                    / "outputs"
                    / f"{identity}__influence_diagnostics.json"
                )
                if not influence_path.is_file():
                    raise RevisionConfigError(
                        "Completed leave-one-dyad-out diagnostics are missing."
                    )
                influence = json.loads(influence_path.read_text(encoding="utf-8"))
            else:
                primary_run_id = step7_run_identity(base, RunLevel.DEFINITIVE)
                primary_root = (
                    Path(base.revision["paths"]["revised_output_root"])
                    / "definitive"
                    / primary_run_id
                )
                influence = _run_influence_diagnostics(
                    base=base,
                    canonical=canonical,
                    response=response_full,
                    primary_root=primary_root,
                    numerical=numerical,
                )
                write_json(outputs["influence_diagnostics.json"], influence)
        summary = {
            **plan,
            "status": "success",
            "study_eeg_loaded": True,
            "reporting_status": {
                500: "preliminary_500_permutations",
                1000: "authorized_extension_reporting_milestone_not_stopping_gate",
                5000: "authorized_extension_final_5000_permutations",
            }[int(args.target)],
            "completed_permutations": len(maxima),
            "schedule_algorithm": SCHEDULE_ALGORITHM,
            "schedule_prefix_sha256": generate_permutation_schedule(
                blocks,
                n_permutations=int(args.target),
                seed=int(analysis_spec["seed"]),
            ).schedule_sha256,
            "time_vector_sha256": time_hash,
            "map_hashes": {
                "beta_v": numeric_array_hash(observed.beta),
                "partial_t": numeric_array_hash(observed.t),
                "p_map": numeric_array_hash(finalized["p_map"]),
                "p_family": numeric_array_hash(finalized["p_family"]),
                "null_maxima": numeric_array_hash(maxima),
            },
            "minimum_p_map": float(np.min(finalized["p_map"])),
            "minimum_p_family": float(np.min(finalized["p_family"])),
            "nodes_p_map_at_0_05": finalized["nodes_p_map"],
            "nodes_p_family_at_0_05": finalized["nodes_p_family"],
            "components_p_map": finalized["components_p_map"],
            "components_p_family": finalized["components_p_family"],
            "observed_fit_diagnostics": observed.diagnostics,
            "reduced_fit_diagnostics": reduced.diagnostics,
            "stationarity_diagnostic_only": True,
            "stationarity": stationarity,
            "checkpoint_identity": checkpoint_identity,
            "influence_diagnostics": None if influence is None else {
                "path": str(outputs["influence_diagnostics.json"]),
                "dyads_successful": influence["dyads_successful"],
                "dyads_requested": influence["dyads_requested"],
            },
            "runtime_seconds": time.monotonic() - started,
            "scope_exclusions": [
                "partner_rate",
                "crossed_alignment",
                "exclusion_sensitivity",
                "direct_contrast",
                "variance_partitioning",
                "manuscript_figures",
            ],
        }
        if completed_extension_qualification is not None:
            summary["extension_qualification"] = completed_extension_qualification
            summary["automatic_continue_after_1000"] = True
            summary["fixed_final_target_permutations"] = 5000
        write_json(outputs["summary.json"], summary)
        manifest = json.loads(outputs["manifest"].read_text())
        manifest["status"] = "success"
        manifest["lifecycle"] |= {
            "status": "success",
            "complete": True,
            "completed_at_utc": utc_now(),
        }
        manifest.pop("failure", None)
        manifest["runtime_seconds"] = time.monotonic() - started
        current_outputs = [
            {"path": str(path), "sha256": sha256_file(path), "size_bytes": path.stat().st_size}
            for name, path in outputs.items()
            if name != "manifest" and path.exists()
        ]
        if completed_extension_qualification is not None:
            merged_outputs = {
                str(item["path"]): item for item in manifest.get("outputs", [])
            }
            merged_outputs.update({str(item["path"]): item for item in current_outputs})
            manifest["outputs"] = [
                merged_outputs[path] for path in sorted(merged_outputs)
            ]
            history = manifest.setdefault("execution_target_history", [])
            if any(
                int(item.get("target_permutations", -1)) == int(args.target)
                for item in history
            ):
                raise RevisionConfigError(
                    "Extension target already has a preserved successful summary."
                )
            history.append(
                {
                    "target_permutations": int(args.target),
                    "status": "success",
                    "completed_at_utc": utc_now(),
                    "summary": str(outputs["summary.json"]),
                    "summary_sha256": sha256_file(outputs["summary.json"]),
                    "maps": str(outputs["sensor_time_maps.npz"]),
                    "maps_sha256": sha256_file(outputs["sensor_time_maps.npz"]),
                    "schedule_prefix_sha256": summary["schedule_prefix_sha256"],
                    "checkpoint_completed_permutations": len(maxima),
                    "prefix_500_null_maxima_sha256": (
                        completed_extension_qualification[
                            "prefix_500_null_maxima_sha256"
                        ]
                    ),
                }
            )
        else:
            manifest["outputs"] = current_outputs
        _write_completed_manifest(outputs["manifest"], manifest)
        print(json.dumps({
            "status": "success",
            "run_identity": identity,
            "summary": str(outputs["summary.json"]),
            "manifest": str(outputs["manifest"]),
        }, indent=2, sort_keys=True))
        return 0
    except Exception as exc:
        if outputs["manifest"].exists():
            manifest = json.loads(outputs["manifest"].read_text())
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
