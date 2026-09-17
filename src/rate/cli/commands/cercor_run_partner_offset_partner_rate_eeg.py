"""Run the protected exploratory partner-rate model at partner-IPU offset."""

from __future__ import annotations

import hashlib
import json
import os
import time
from argparse import ArgumentParser, Namespace
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from rate.config import load_yaml_config
from rate.cli.commands.cercor_run_crossed_eeg import _load_response, _write_diagnostics
from rate.revision.config import RevisionConfigError, configuration_hash, load_cercor_revision_config
from rate.revision.crossed_alignment import (
    EXPECTED_ORDERED_IDS_SHA256,
    EXPECTED_ROWS,
    load_prepared_manifest,
    preparation_outputs,
    preparation_root,
)
from rate.revision.eeg_gatekeeper import (
    SignedTfceMaps,
    atomic_save_npz,
    build_biosemi64_adjacency,
    corrected_p_from_null_maxima,
    fit_full_model_maps,
    fit_full_t_only,
    run_resumable_null_batches,
    signed_two_sided_tfce,
    stationarity_diagnostics,
    summarize_significant_components,
    to_lmeeeg_formula,
    write_json,
)
from rate.revision.epochs import numeric_array_hash
from rate.revision.metadata import event_id_set_hash, ordered_id_hash
from rate.revision.paths import RevisionOutputGuard
from rate.revision.permutation import fit_reduced_model_state, load_schedule_bundle, reconstruct_permuted_response
from rate.revision.provenance import capture_git_state, sha256_file, utc_now

REQUIRES_CONFIG = False
CONFIG_PATH = Path("config/cercor_partner_offset_partner_rate_2026.yaml")
CONFIG_SHA256 = "fa4df0b65050d1ddb76da037f889c9958949a9d755ae4b0c03729e6426994d0a"
EXPECTED_EVENT_SET_SHA256 = "f4097f5a2f45c9b552bf412a87384630dec8452fdeed4b9ba618156cfa137389"
EXPECTED_RESPONSE_SHA256 = "c52a28c8b56261c4e697452ab31977a60e2282ae0be397870e96f4565e8ce654"
EXPECTED_ADJACENCY_SHA256 = "e76503436859b5d508ef875594fe97eb3ec416e8041d60e6ed0497eb4cf03aeb"
EXPECTED_SCHEDULE_SHA256 = "86fa9ee51f8276e9007f69ac13273aafc7643c6fee013dac9cdd2d5dd29231e6"
OUTPUT_NAMES = (
    "compatibility.json",
    "model_design_audit.json",
    "reduced_fit_diagnostics.json",
    "observed_fit_diagnostics.json",
    "permutation_fit_diagnostics.json",
    "stationarity_diagnostics.json",
    "permutation_checkpoint.npz",
    "sensor_time_maps.npz",
    "summary.json",
)


def add_subparser(subparsers) -> ArgumentParser:
    parser = subparsers.add_parser(
        "cercor-run-partner-offset-partner-rate-eeg",
        help="Run the fifth exploratory partner-rate EEG extension.",
    )
    parser.add_argument("--config", default=str(CONFIG_PATH))
    parser.add_argument("--base-config", default="config/cercor_revision_2026.yaml")
    parser.add_argument("--target", type=int, choices=(500,), default=500)
    parser.add_argument("--batch-size", type=int, default=5)
    parser.add_argument("--permutation-workers", type=int, choices=range(1, 6), default=1)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--execute-study", action="store_true")
    return parser


def register_subparser(subparsers) -> ArgumentParser:
    return add_subparser(subparsers)


def load_extension_config(path: Path | str = CONFIG_PATH) -> Mapping[str, Any]:
    payload = load_yaml_config(Path(path).resolve())
    if set(payload) != {"cercor_partner_offset_partner_rate_2026"}:
        raise RevisionConfigError("Partner-offset extension configuration root changed.")
    actual = configuration_hash(payload)
    if actual != CONFIG_SHA256:
        raise RevisionConfigError(f"Partner-offset extension configuration hash changed: {actual}.")
    return payload["cercor_partner_offset_partner_rate_2026"]


def bonferroni_five(p_map: np.ndarray) -> np.ndarray:
    values = np.asarray(p_map, dtype=float)
    if not np.isfinite(values).all() or np.any((values < 0.0) | (values > 1.0)):
        raise RevisionConfigError("Within-map corrected probabilities are outside [0, 1].")
    return np.minimum(1.0, 5.0 * values)


def _run_identity() -> str:
    payload = {
        "analysis": "exploratory_partner_offset_partner_rate_eeg",
        "config": CONFIG_SHA256,
        "sample": EXPECTED_ORDERED_IDS_SHA256,
        "schedule_capacity": 5000,
    }
    digest = hashlib.sha256(json.dumps(payload, separators=(",", ":"), sort_keys=True).encode()).hexdigest()[:12]
    return (
        "exploratory-partner-offset-partner-rate-eeg__primary-no-epoch-correction__"
        "positive-latency-deduplicated-3660__partner-rate-single-rate-partial-t__"
        f"preliminary-500__cfg-{CONFIG_SHA256[:12]}__run-{digest}"
    )


def _run_paths(base_config) -> tuple[Path, dict[str, Path]]:
    identity = _run_identity()
    guard = RevisionOutputGuard.from_config(base_config)
    root = guard.resolve_relative(Path("intermediate") / identity, must_not_exist=False)
    outputs = {name: root / "outputs" / f"{identity}__{name}" for name in OUTPUT_NAMES}
    outputs["manifest"] = root / "manifests" / f"{identity}__run_provenance_manifest.json"
    return root, outputs


def prepare_model_metadata(table: pd.DataFrame, prepared_manifest: Mapping[str, Any]) -> tuple[pd.DataFrame, Mapping[str, Any]]:
    required = {"event_id", "subject_id", "partner_rate", "latency", "partner_duration_s", "time_within_run", "run", "self_ipu_onset", "source_recording"}
    missing = sorted(required.difference(table.columns))
    if missing:
        raise RevisionConfigError(f"Prepared partner-offset metadata lacks columns: {missing}")
    result = table[list(required)].copy()
    result["event_id"] = result["event_id"].astype(str)
    result["subject_id"] = result["subject_id"].astype(str)
    if len(result) != EXPECTED_ROWS or result["subject_id"].nunique() != 30:
        raise RevisionConfigError("Partner-offset extension cohort dimensions changed.")
    ids = result["event_id"].tolist()
    if ordered_id_hash(ids) != EXPECTED_ORDERED_IDS_SHA256 or event_id_set_hash(ids) != EXPECTED_EVENT_SET_SHA256:
        raise RevisionConfigError("Partner-offset extension event identities changed.")
    scaled = ("partner_rate", "latency", "partner_duration_s", "time_within_run")
    scaling = prepared_manifest["design"]["shared"]
    for name in scaled:
        values = result[name].to_numpy(float)
        if not np.isfinite(values).all() or not np.isclose(values.mean(), 0.0, atol=1e-12) or not np.isclose(values.std(ddof=0), 1.0, atol=1e-12):
            raise RevisionConfigError(f"Prepared scaled predictor {name} changed.")
        if not np.isfinite(float(scaling[name]["standard_deviation"])) or float(scaling[name]["standard_deviation"]) <= 0:
            raise RevisionConfigError(f"Prepared scaling constant for {name} is invalid.")
    numeric = result[[*scaled, "run", "self_ipu_onset"]].to_numpy(float)
    if not np.isfinite(numeric).all():
        raise RevisionConfigError("Partner-offset extension metadata is non-finite.")
    full = np.column_stack([np.ones(len(result)), *[result[name].to_numpy(float) for name in (*scaled, "run")]])
    reduced = np.column_stack([np.ones(len(result)), *[result[name].to_numpy(float) for name in ("latency", "partner_duration_s", "time_within_run", "run")]])
    if np.linalg.matrix_rank(full) != full.shape[1] or np.linalg.matrix_rank(reduced) != reduced.shape[1]:
        raise RevisionConfigError("Partner-offset extension fixed design is rank deficient.")
    audit = {
        "rows": len(result),
        "participants": int(result["subject_id"].nunique()),
        "recording_blocks": int(result[["subject_id", "source_recording"]].drop_duplicates().shape[0]),
        "scaling_method": "pooled_population_z_score",
        "ddof": 0,
        "scaling": {name: scaling[name] for name in scaled},
        "run_standardized": False,
        "full_columns": ["Intercept", *scaled, "run"],
        "full_rank": int(np.linalg.matrix_rank(full)),
        "full_condition_number": float(np.linalg.cond(full)),
        "reduced_columns": ["Intercept", "latency", "partner_duration_s", "time_within_run", "run"],
        "reduced_rank": int(np.linalg.matrix_rank(reduced)),
        "reduced_condition_number": float(np.linalg.cond(reduced)),
        "removed_only": "partner_rate",
    }
    return result.reset_index(drop=True), audit


def _tfce_parameters(spec: Mapping[str, Any]) -> dict[str, float]:
    values = spec["inference"]["tfce"]
    return {key: float(values[key]) for key in ("start", "step", "h_power", "e_power")}


def _configured_tfce(statistic: np.ndarray, *, adjacency, spec: Mapping[str, Any]) -> SignedTfceMaps:
    return signed_two_sided_tfce(statistic, adjacency=adjacency, parameters=_tfce_parameters(spec))


def finalize_maps(*, t_map: np.ndarray, observed_tfce: SignedTfceMaps, null_maxima: np.ndarray, channels: Sequence[str], times: np.ndarray, adjacency) -> Mapping[str, Any]:
    p_map = corrected_p_from_null_maxima(observed_tfce, null_maxima)
    p_family5 = bonferroni_five(p_map)
    common = dict(t_map=t_map, tfce_map=observed_tfce.signed_by_observed_t, channel_names=channels, times_s=times, adjacency=adjacency, alpha=0.05)
    return {
        "p_map": p_map,
        "p_family5": p_family5,
        "components_p_map": summarize_significant_components(corrected_p=p_map, **common),
        "components_p_family5": summarize_significant_components(corrected_p=p_family5, **common),
        "nodes_p_map": int(np.sum(p_map <= 0.05)),
        "nodes_p_family5": int(np.sum(p_family5 <= 0.05)),
    }


def _ensure_output_state(outputs: Mapping[str, Path], *, resume: bool) -> None:
    existing = [str(path) for path in outputs.values() if path.exists()]
    if not resume and existing:
        raise RevisionConfigError(f"Refusing to overwrite partner-offset extension output: {existing[0]}")
    if resume and not outputs["permutation_checkpoint.npz"].exists():
        raise RevisionConfigError("Partner-offset extension resume requires its checkpoint.")


def run(args: Namespace, config: Mapping[str, Any] | None = None) -> int:
    del config
    started = time.monotonic()
    spec = load_extension_config(args.config)
    base = load_cercor_revision_config(args.base_config)
    prepared_manifest = load_prepared_manifest(args.base_config)
    prep = preparation_outputs(preparation_root(args.base_config))
    metadata_raw = pd.read_parquet(prep["model_metadata_partner_offset.parquet"])
    index = pd.read_parquet(prep["partner_offset_epoch_index.parquet"])
    metadata, design_audit = prepare_model_metadata(metadata_raw, prepared_manifest)
    if metadata["event_id"].tolist() != index["event_id"].astype(str).tolist():
        raise RevisionConfigError("Partner-offset metadata and epoch rows differ.")
    validation = json.loads(prep["partner_offset_extraction_validation.json"].read_text())
    adjacency_record = json.loads(prep["adjacency_partner_offset.json"].read_text())
    if validation["reloaded_ordered_data_sha256"] != EXPECTED_RESPONSE_SHA256 or adjacency_record["combined_sparse_sha256"] != EXPECTED_ADJACENCY_SHA256:
        raise RevisionConfigError("Qualified response or adjacency identity changed.")
    channels = tuple(prepared_manifest["validation"]["base_epoch_compatibility"]["channels"])
    adjacency = build_biosemi64_adjacency(channels, n_times=64, config=base)
    if adjacency.audit["combined_sparse_sha256"] != EXPECTED_ADJACENCY_SHA256:
        raise RevisionConfigError("Rebuilt partner-offset adjacency changed.")
    schedule = load_schedule_bundle(schedule_path=prep["permutation_schedule.npz"], metadata_path=prep["permutation_schedule_metadata.json"], metadata=metadata)
    if schedule.seed != 2026091601 or schedule.n_permutations != 5000 or schedule.schedule_sha256 != EXPECTED_SCHEDULE_SHA256:
        raise RevisionConfigError("Prepared permutation schedule identity changed.")
    root, outputs = _run_paths(base)
    _ensure_output_state(outputs, resume=bool(args.resume))
    model = spec["model"]
    plan = {
        "status": "ready" if not args.resume else "resume_ready",
        "scientific_role": "exploratory_posthoc_preliminary",
        "run_identity": _run_identity(),
        "configuration_sha256": CONFIG_SHA256,
        "rows": len(metadata), "participants": 30, "dyads": 15, "recording_blocks": 238,
        "channels": 64, "negative_time_samples": 64, "window_s": [-1.0, 0.0], "t_zero_included": False,
        "full_formula": model["full_formula"], "reduced_formula": model["reduced_formula"],
        "target": 500, "schedule_capacity": 5000, "seed": schedule.seed, "schedule_sha256": schedule.schedule_sha256,
        "p_map": "within_map_sensor_time_fwer", "p_family5": "min(1, 5 * p_map)",
        "permutation_workers": int(args.permutation_workers), "study_eeg_loaded": False,
        "protected_outputs": {key: str(value) for key, value in outputs.items()},
        "design_audit": design_audit,
    }
    if args.dry_run or not args.execute_study:
        print(json.dumps(plan, indent=2, sort_keys=True)); return 0
    git = capture_git_state(Path.cwd())
    if git.dirty or git.branch != "revision/cercor-major-2026":
        raise RevisionConfigError("Study execution requires a clean revision branch.")
    outputs["manifest"].parent.mkdir(parents=True, exist_ok=True)
    outputs["compatibility.json"].parent.mkdir(parents=True, exist_ok=True)
    if not args.resume:
        write_json(outputs["manifest"], {**plan, "git": git.as_dict(), "lifecycle": {"status": "running", "complete": False, "started_at_utc": utc_now()}, "preparation_manifest": str(prep["preparation_manifest.json"])})
        write_json(outputs["compatibility.json"], plan)
        write_json(outputs["model_design_audit.json"], design_audit)
    try:
        response, times, time_hash = _load_response(alignment="partner_offset", index=index, expected_channels=channels)
        if response.shape != (3660, 64, 64) or numeric_array_hash(times) != validation["time_vector_sha256"]:
            raise RevisionConfigError("Loaded partner-offset response geometry changed.")
        numerical = base.revision["eeg_models"]["self_rate_primary"]["numerical_fitting"]
        full_engine, reduced_engine = to_lmeeeg_formula(model["full_formula"]), to_lmeeeg_formula(model["reduced_formula"])
        reduced = fit_reduced_model_state(response, metadata, reduced_formula=reduced_engine, numerical_fitting=numerical)
        _write_diagnostics(outputs["reduced_fit_diagnostics.json"], "reduced_model", reduced)
        stationarity = stationarity_diagnostics(reduced.residuals, blocks=schedule.blocks.blocks, thresholds=base.revision["eeg_models"]["self_rate_primary"]["stationarity_diagnostics"]["thresholds"], severe_fraction=float(base.revision["eeg_models"]["self_rate_primary"]["stationarity_diagnostics"]["severe_warning_fraction"]))
        write_json(outputs["stationarity_diagnostics.json"], stationarity)
        observed = fit_full_model_maps(response, metadata, formula=full_engine, effect="partner_rate", numerical_fitting=numerical)
        _write_diagnostics(outputs["observed_fit_diagnostics.json"], "observed_full_model", observed)
        expected_reduced = tuple(name for name in observed.column_names if name != "partner_rate")
        nuisance = [observed.column_names.index(name) for name in expected_reduced]
        if reduced.fixed_column_names != expected_reduced or not np.array_equal(reduced.fixed_design_matrix, observed.design_matrix[:, nuisance]):
            raise RevisionConfigError("Full and reduced nuisance designs differ.")
        observed_tfce = _configured_tfce(observed.t, adjacency=adjacency.combined, spec=spec)
        permutation_diagnostics: list[Mapping[str, Any]] = []
        def statistic(row_map: np.ndarray) -> np.ndarray:
            permuted = reconstruct_permuted_response(reduced.fitted_values, reduced.residuals, row_map)
            return fit_full_t_only(permuted, metadata, formula=full_engine, effect="partner_rate", expected_design=observed.design_matrix, expected_columns=observed.column_names, numerical_fitting=numerical, diagnostics_callback=permutation_diagnostics.append)
        def transform(values: np.ndarray) -> SignedTfceMaps:
            return _configured_tfce(values, adjacency=adjacency.combined, spec=spec)
        parallel_context = nullcontext(None)
        if int(args.permutation_workers) > 1:
            from rate.cli.commands.cercor_run_self_rate_eeg import _parallel_batch_evaluator
            parallel_context = _parallel_batch_evaluator(workers=int(args.permutation_workers), fitted_values=reduced.fitted_values, residuals=reduced.residuals, model_metadata=metadata, formula=full_engine, effect="partner_rate", expected_design=observed.design_matrix, expected_columns=observed.column_names, numerical_fitting=numerical, adjacency=adjacency.combined, tfce_parameters=_tfce_parameters(spec), diagnostics_callback=permutation_diagnostics.append)
        checkpoint_identity = {
            "schema_version": "partner-offset-partner-rate-checkpoint-1.0.0", "analysis_name": spec["protected_outputs"]["analysis_name"],
            "configuration_sha256": CONFIG_SHA256, "ordered_event_ids_sha256": EXPECTED_ORDERED_IDS_SHA256,
            "response_sha256": EXPECTED_RESPONSE_SHA256, "adjacency_sha256": EXPECTED_ADJACENCY_SHA256,
            "full_formula": model["full_formula"], "reduced_formula": model["reduced_formula"], "schedule_sha256": schedule.schedule_sha256,
            "preprocessing_variant": "primary_no_epoch_correction", "backend": "verified_lmeeeg_reduced_freedman_lane_tfce_v1",
        }
        with parallel_context as batch_evaluator:
            maxima = run_resumable_null_batches(schedule=schedule, statistic_for_row_map=statistic, tfce_for_statistic=transform, checkpoint_path=outputs["permutation_checkpoint.npz"], batch_size=int(args.batch_size), resume=bool(args.resume), batch_evaluator=batch_evaluator, target_permutations=500, checkpoint_metadata=checkpoint_identity)
        finalized = finalize_maps(t_map=observed.t, observed_tfce=observed_tfce, null_maxima=maxima, channels=channels, times=times, adjacency=adjacency.combined)
        atomic_save_npz(outputs["sensor_time_maps.npz"], beta=observed.beta, standard_error=observed.standard_error, partial_t=observed.t, tfce_signed=observed_tfce.signed_by_observed_t, p_map=finalized["p_map"], p_family5=finalized["p_family5"], channel_names=np.asarray(channels), times_s=times, null_maxima=maxima)
        write_json(outputs["permutation_fit_diagnostics.json"], {"completed_permutations": len(maxima), "summaries": permutation_diagnostics})
        summary = {**plan, "status": "success", "study_eeg_loaded": True, "completed_permutations": len(maxima), "minimum_p_map": float(np.min(finalized["p_map"])), "minimum_p_family5": float(np.min(finalized["p_family5"])), "nodes_p_map_at_0_05": finalized["nodes_p_map"], "nodes_p_family5_at_0_05": finalized["nodes_p_family5"], "components_p_map": finalized["components_p_map"], "components_p_family5": finalized["components_p_family5"], "stationarity_diagnostic_only": True, "runtime_seconds": time.monotonic() - started, "reporting_status": "preliminary_exploratory_posthoc"}
        write_json(outputs["summary.json"], summary)
        manifest = json.loads(outputs["manifest"].read_text()); manifest["lifecycle"] |= {"status": "success", "complete": True, "completed_at_utc": utc_now()}; manifest["runtime_seconds"] = time.monotonic() - started
        manifest["outputs"] = [{"path": str(path), "sha256": sha256_file(path), "size_bytes": path.stat().st_size} for key, path in outputs.items() if key != "manifest" and path.exists()]
        temporary = outputs["manifest"].with_name(f".{outputs['manifest'].name}.complete-{os.getpid()}"); temporary.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n"); os.replace(temporary, outputs["manifest"])
        print(json.dumps(summary, indent=2, sort_keys=True)); return 0
    except Exception as exc:
        if outputs["manifest"].exists():
            manifest = json.loads(outputs["manifest"].read_text()); manifest["lifecycle"] |= {"status": "failed", "complete": False, "failed_at_utc": utc_now()}; manifest["failure"] = {"type": type(exc).__name__, "message": str(exc), "checkpoint_exists": outputs["permutation_checkpoint.npz"].exists()}; write_json(outputs["manifest"], manifest)
        raise
