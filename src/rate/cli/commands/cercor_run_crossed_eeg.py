"""Run one protected exploratory crossed-alignment conditional EEG test."""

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

from rate.revision.config import RevisionConfigError, load_cercor_revision_config
from rate.revision.crossed_alignment import (
    CROSSED_CONFIG_PATH,
    CROSSED_CONFIG_SHA256,
    EXPECTED_ORDERED_IDS_SHA256,
    EXPECTED_ROWS,
    bonferroni_four,
    load_crossed_config,
    load_prepared_manifest,
    preparation_outputs,
    preparation_root,
)
from rate.revision.eeg_gatekeeper import (
    atomic_save_npz,
    build_biosemi64_adjacency,
    corrected_p_from_null_maxima,
    fit_full_model_maps,
    fit_full_t_only,
    null_maximum,
    run_resumable_null_batches,
    signed_two_sided_tfce,
    stationarity_diagnostics,
    summarize_significant_components,
    to_lmeeeg_formula,
    write_json,
)
from rate.revision.epochs import numeric_array_hash
from rate.revision.metadata import ordered_id_hash
from rate.revision.paths import RevisionOutputGuard
from rate.revision.permutation import (
    fit_reduced_model_state,
    load_schedule_bundle,
    reconstruct_permuted_response,
)
from rate.revision.provenance import capture_git_state, sha256_file, utc_now

REQUIRES_CONFIG = False
TARGETS = (500, 1000, 5000)
OUTPUT_NAMES = (
    "compatibility.json",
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
        "cercor-run-crossed-eeg",
        help="Dry-run or execute one exploratory crossed-alignment conditional test.",
    )
    parser.add_argument("--config", default=str(CROSSED_CONFIG_PATH))
    parser.add_argument("--base-config", default="config/cercor_revision_2026.yaml")
    parser.add_argument("--alignment", choices=("self_onset", "partner_offset"), required=True)
    parser.add_argument("--effect", choices=("self_rate", "partner_rate"), required=True)
    parser.add_argument("--target", type=int, choices=TARGETS, default=500)
    parser.add_argument("--batch-size", type=int, default=5)
    parser.add_argument("--permutation-workers", type=int, choices=range(1, 6), default=1)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--execute-study", action="store_true")
    return parser


def register_subparser(subparsers) -> ArgumentParser:
    return add_subparser(subparsers)


def _run_identity(alignment: str, effect: str) -> str:
    payload = {
        "analysis": "exploratory_crossed_alignment_eeg",
        "alignment": alignment,
        "effect": effect,
        "config": CROSSED_CONFIG_SHA256,
        "sample": EXPECTED_ORDERED_IDS_SHA256,
        "schedule_capacity": 5000,
    }
    digest = hashlib.sha256(
        json.dumps(payload, separators=(",", ":"), sort_keys=True).encode()
    ).hexdigest()[:12]
    return (
        "exploratory-crossed-alignment-eeg__primary-no-epoch-correction__"
        "positive-latency-deduplicated-3660__"
        f"{alignment.replace('_', '-')}-{effect.replace('_', '-')}-conditional-partial-t__"
        f"intermediate__cfg-{CROSSED_CONFIG_SHA256[:12]}__run-{digest}"
    )


def _run_paths(base_config, alignment: str, effect: str) -> tuple[Path, dict[str, Path]]:
    guard = RevisionOutputGuard.from_config(base_config)
    identity = _run_identity(alignment, effect)
    root = guard.resolve_relative(Path("intermediate") / identity, must_not_exist=False)
    outputs = {
        name: root / "outputs" / f"{identity}__{name}" for name in OUTPUT_NAMES
    }
    outputs["manifest"] = root / "manifests" / f"{identity}__run_provenance_manifest.json"
    return root, outputs


def _load_response(
    *,
    alignment: str,
    index: pd.DataFrame,
    expected_channels: Sequence[str],
) -> tuple[np.ndarray, np.ndarray, str]:
    import mne

    n_times = 128 if alignment == "self_onset" else 64
    start = -2.0 if alignment == "self_onset" else -1.0
    expected_times = start + np.arange(n_times, dtype=float) / 64.0
    response = np.empty((len(index), 64, n_times), dtype=np.float64)
    for epoch_file, rows in index.groupby("epoch_file", sort=False):
        epochs = mne.read_epochs(str(epoch_file), preload=True, verbose="ERROR")
        if tuple(epochs.ch_names) != tuple(expected_channels):
            raise RevisionConfigError(f"Crossed epoch channel order changed: {epoch_file}")
        data = epochs.get_data(copy=True).astype(np.float64, copy=False)
        if alignment == "self_onset":
            selected = rows["subject_epoch_index"].to_numpy(int)
            mask = (epochs.times >= -2.0) & (epochs.times < 0.0)
            current = data[selected][:, :, mask]
            embedded = epochs.metadata.iloc[selected]["event_id"].astype(str).tolist()
        else:
            current = data
            embedded = epochs.metadata["event_id"].astype(str).tolist()
        ordered_rows = rows.sort_values("subject_epoch_index", kind="mergesort")
        expected_ids = ordered_rows["event_id"].astype(str).tolist()
        if embedded != expected_ids or current.shape[1:] != (64, n_times):
            raise RevisionConfigError(f"Crossed epoch row or shape changed: {epoch_file}")
        if not np.array_equal(epochs.times[(epochs.times >= start) & (epochs.times < 0.0)], expected_times):
            raise RevisionConfigError(f"Crossed epoch time vector changed: {epoch_file}")
        response[ordered_rows["global_epoch_index"].to_numpy(int)] = current
        del data, current, epochs
    if not np.isfinite(response).all():
        raise RevisionConfigError("Crossed response contains non-finite samples.")
    return response, expected_times, numeric_array_hash(expected_times)


def _write_diagnostics(path: Path, role: str, fitted) -> None:
    write_json(
        path,
        {
            "role": role,
            "summary": fitted.diagnostics,
            "features": fitted.feature_diagnostics.to_dict(orient="records"),
        },
    )


def _tfce_parameters(base_config) -> dict[str, float]:
    """Translate the frozen public TFCE names to the verified backend contract."""
    configured = base_config.revision["inference"]["tfce"]
    return {
        "start": float(configured["start"]),
        "step": float(configured["step"]),
        "h_power": float(configured["height_power"]),
        "e_power": float(configured["extent_power"]),
    }


def _configured_tfce(statistic: np.ndarray, *, adjacency, base_config):
    """Evaluate TFCE through the real runner-to-backend interface."""
    return signed_two_sided_tfce(
        statistic,
        adjacency=adjacency,
        parameters=_tfce_parameters(base_config),
    )


def _ensure_output_state(outputs: Mapping[str, Path], *, resume: bool) -> None:
    existing = [str(path) for path in outputs.values() if path.exists()]
    if not resume and existing:
        raise RevisionConfigError(f"Refusing to overwrite crossed outputs: {existing[0]}")
    if resume and not outputs["permutation_checkpoint.npz"].exists():
        raise RevisionConfigError("Crossed resume requires an existing checkpoint.")


def run(args: Namespace, config: Mapping[str, Any] | None = None) -> int:
    del config
    started = time.monotonic()
    spec = load_crossed_config(Path(args.config))
    base = load_cercor_revision_config(Path(args.base_config))
    prepared = load_prepared_manifest(Path(args.base_config))
    if args.dry_run and args.execute_study:
        raise RevisionConfigError("--dry-run and --execute-study are mutually exclusive.")
    if not args.resume and int(args.target) != 500:
        raise RevisionConfigError("Every initial crossed run must target 500 permutations.")
    if args.resume and int(args.target) not in TARGETS:
        raise RevisionConfigError("Unsupported crossed resume target.")
    prep_root = preparation_root(args.base_config)
    prep = preparation_outputs(prep_root)
    model_path = prep[f"model_metadata_{args.alignment}.parquet"]
    index_path = prep[f"{args.alignment}_epoch_index.parquet"]
    metadata = pd.read_parquet(model_path)
    index = pd.read_parquet(index_path)
    if len(metadata) != EXPECTED_ROWS or len(index) != EXPECTED_ROWS:
        raise RevisionConfigError("Prepared crossed rows changed.")
    ids = metadata["event_id"].astype(str).tolist()
    if ids != index["event_id"].astype(str).tolist() or ordered_id_hash(ids) != EXPECTED_ORDERED_IDS_SHA256:
        raise RevisionConfigError("Prepared crossed event alignment changed.")
    full_formula = str(spec["models"]["full_formula"])
    reduced_formula = str(spec["models"]["reduced_formulas"][args.effect])
    full_engine = to_lmeeeg_formula(full_formula)
    reduced_engine = to_lmeeeg_formula(reduced_formula)
    channels = tuple(prepared["validation"]["base_epoch_compatibility"]["channels"])
    n_times = 128 if args.alignment == "self_onset" else 64
    adjacency = build_biosemi64_adjacency(channels, n_times=n_times, config=base)
    schedule = load_schedule_bundle(
        schedule_path=prep["permutation_schedule.npz"],
        metadata_path=prep["permutation_schedule_metadata.json"],
        metadata=metadata,
    )
    if schedule.n_permutations != 5000 or schedule.seed != 2026091601:
        raise RevisionConfigError("Crossed schedule capacity or seed changed.")
    root, outputs = _run_paths(base, args.alignment, args.effect)
    _ensure_output_state(outputs, resume=bool(args.resume))
    plan = {
        "status": "ready" if not root.exists() else "resume_ready",
        "scientific_role": "exploratory_preliminary",
        "run_identity": _run_identity(args.alignment, args.effect),
        "alignment": args.alignment,
        "effect": args.effect,
        "rows": len(metadata),
        "participants": int(metadata["subject_id"].nunique()),
        "window_samples": n_times,
        "full_formula": full_formula,
        "reduced_formula": reduced_formula,
        "target": int(args.target),
        "schedule_capacity": schedule.n_permutations,
        "schedule_sha256": schedule.schedule_sha256,
        "schedule_shared_across_four_tests": True,
        "seed": schedule.seed,
        "adjacency": adjacency.audit,
        "p_map": "within_test_sensor_time_fwer",
        "p_family": "min(1, 4 * p_map)",
        "study_eeg_loaded": False,
        "study_model_fitted": False,
        "study_permutations_generated": False,
        "execution_requires_explicit_execute_study": True,
        "protected_outputs": {key: str(value) for key, value in outputs.items()},
        "estimated_response_bytes_float64": len(metadata) * 64 * n_times * 8,
        "permutation_workers": int(args.permutation_workers),
    }
    if args.dry_run or not args.execute_study:
        print(json.dumps(plan, indent=2, sort_keys=True))
        return 0
    git = capture_git_state(Path.cwd())
    if git.dirty or git.branch != "revision/cercor-major-2026":
        raise RevisionConfigError("Crossed study execution requires a clean revision branch.")
    outputs["manifest"].parent.mkdir(parents=True, exist_ok=True)
    outputs["compatibility.json"].parent.mkdir(parents=True, exist_ok=True)
    if not args.resume:
        write_json(
            outputs["manifest"],
            {
                **plan,
                "configuration_sha256": CROSSED_CONFIG_SHA256,
                "git": git.as_dict(),
                "lifecycle": {"status": "running", "complete": False, "started_at_utc": utc_now()},
                "preparation_manifest": str(prep["preparation_manifest.json"]),
            },
        )
        write_json(outputs["compatibility.json"], plan)
    response, times, time_hash = _load_response(
        alignment=args.alignment, index=index, expected_channels=channels
    )
    numerical = base.revision["eeg_models"]["self_rate_primary"]["numerical_fitting"]
    reduced = fit_reduced_model_state(
        response,
        metadata,
        reduced_formula=reduced_engine,
        numerical_fitting=numerical,
    )
    _write_diagnostics(outputs["reduced_fit_diagnostics.json"], "reduced_model", reduced)
    stationarity = stationarity_diagnostics(
        reduced.residuals,
        blocks=schedule.blocks.blocks,
        thresholds=base.revision["eeg_models"]["self_rate_primary"]["stationarity_diagnostics"]["thresholds"],
        severe_fraction=float(base.revision["eeg_models"]["self_rate_primary"]["stationarity_diagnostics"]["severe_warning_fraction"]),
    )
    write_json(outputs["stationarity_diagnostics.json"], stationarity)
    observed = fit_full_model_maps(
        response,
        metadata,
        formula=full_engine,
        effect=args.effect,
        numerical_fitting=numerical,
    )
    _write_diagnostics(outputs["observed_fit_diagnostics.json"], "observed_full_model", observed)
    expected_reduced = tuple(name for name in observed.column_names if name != args.effect)
    if reduced.fixed_column_names != expected_reduced:
        raise RevisionConfigError(f"Reduced model does not remove only {args.effect}.")
    nuisance = [observed.column_names.index(name) for name in expected_reduced]
    if not np.array_equal(reduced.fixed_design_matrix, observed.design_matrix[:, nuisance]):
        raise RevisionConfigError("Full and reduced nuisance design rows differ.")
    tfce_parameters = _tfce_parameters(base)
    observed_tfce = _configured_tfce(
        observed.t, adjacency=adjacency.combined, base_config=base
    )
    permutation_diagnostics: list[Mapping[str, Any]] = []

    def statistic(row_map: np.ndarray) -> np.ndarray:
        permuted = reconstruct_permuted_response(reduced.fitted_values, reduced.residuals, row_map)
        return fit_full_t_only(
            permuted,
            metadata,
            formula=full_engine,
            effect=args.effect,
            expected_design=observed.design_matrix,
            expected_columns=observed.column_names,
            numerical_fitting=numerical,
            diagnostics_callback=permutation_diagnostics.append,
        )

    def transform(values: np.ndarray):
        return _configured_tfce(
            values, adjacency=adjacency.combined, base_config=base
        )

    parallel_context = nullcontext(None)
    if int(args.permutation_workers) > 1:
        from rate.cli.commands.cercor_run_self_rate_eeg import _parallel_batch_evaluator

        parallel_context = _parallel_batch_evaluator(
            workers=int(args.permutation_workers),
            fitted_values=reduced.fitted_values,
            residuals=reduced.residuals,
            model_metadata=metadata,
            formula=full_engine,
            effect=args.effect,
            expected_design=observed.design_matrix,
            expected_columns=observed.column_names,
            numerical_fitting=numerical,
            adjacency=adjacency.combined,
            tfce_parameters=tfce_parameters,
            diagnostics_callback=permutation_diagnostics.append,
        )
    checkpoint_identity = {
        "configuration_sha256": CROSSED_CONFIG_SHA256,
        "alignment": args.alignment,
        "effect": args.effect,
        "full_formula": full_formula,
        "reduced_formula": reduced_formula,
        "ordered_event_ids_sha256": EXPECTED_ORDERED_IDS_SHA256,
        "response_time_sha256": time_hash,
        "schedule_sha256": schedule.schedule_sha256,
        "preprocessing_variant": "primary_no_epoch_correction",
    }
    with parallel_context as batch_evaluator:
        maxima = run_resumable_null_batches(
            schedule=schedule,
            statistic_for_row_map=statistic,
            tfce_for_statistic=transform,
            checkpoint_path=outputs["permutation_checkpoint.npz"],
            batch_size=int(args.batch_size),
            resume=bool(args.resume),
            batch_evaluator=batch_evaluator,
            target_permutations=int(args.target),
            checkpoint_metadata=checkpoint_identity,
        )
    p_map = corrected_p_from_null_maxima(observed_tfce.signed_by_observed_t, maxima)
    p_family = bonferroni_four(p_map)
    components = summarize_significant_components(
        t_map=observed.t,
        tfce_map=observed_tfce.signed_by_observed_t,
        corrected_p=p_family,
        channel_names=channels,
        times_s=times,
        adjacency=adjacency.combined,
        alpha=0.05,
    )
    atomic_save_npz(
        outputs["sensor_time_maps.npz"],
        beta=observed.beta,
        standard_error=observed.standard_error,
        t=observed.t,
        tfce=observed_tfce.signed_by_observed_t,
        p_map=p_map,
        p_family=p_family,
        times_s=times,
        null_maxima=maxima,
    )
    write_json(
        outputs["permutation_fit_diagnostics.json"],
        {"permutations": len(permutation_diagnostics), "summaries": permutation_diagnostics},
    )
    summary = {
        **plan,
        "study_eeg_loaded": True,
        "study_model_fitted": True,
        "study_permutations_generated": True,
        "completed_permutations": len(maxima),
        "minimum_p_map": float(np.min(p_map)),
        "minimum_p_family": float(np.min(p_family)),
        "family_significant": bool(np.min(p_family) <= 0.05),
        "components_at_family_alpha": components,
        "runtime_seconds": time.monotonic() - started,
        "reporting_status": "preliminary" if int(args.target) == 500 else "extension_not_automatically_authorized",
    }
    write_json(outputs["summary.json"], summary)
    manifest = json.loads(outputs["manifest"].read_text())
    manifest["lifecycle"] |= {"status": "success", "complete": True, "completed_at_utc": utc_now()}
    manifest["runtime_seconds"] = time.monotonic() - started
    manifest["outputs"] = [
        {"path": str(path), "sha256": sha256_file(path), "size_bytes": path.stat().st_size}
        for key, path in outputs.items()
        if key != "manifest" and path.exists()
    ]
    temporary = outputs["manifest"].with_name(f".{outputs['manifest'].name}.complete-{os.getpid()}")
    temporary.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, outputs["manifest"])
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0
