"""Protected revised Figure 2 from definitive self-rate EEG results."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import platform
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from rate.revision.epochs import channel_order_hash, numeric_array_hash
from rate.viz.joint_weights import plot_tfce_coefficient_joint
from rate.viz.theme import apply_theme, get_theme_color

EXPECTED_RUN_ID = (
    "self-rate-eeg-gatekeeper__primary-no-epoch-correction__"
    "common-case-4747-negative-time-64x128__self-rate-partial-t-two-sided-tfce__"
    "definitive__cfg-e4af4a5a352e__run-1f345c1b9030"
)
EXPECTED_FORMULA = (
    "EEG ~ self_rate + latency + duration_s + time_within_run + run + "
    "(1 | subject_id)"
)
EXPECTED_ROWS = 4_747
EXPECTED_PARTICIPANTS = 30
EXPECTED_DYADS = 15
EXPECTED_CHANNELS = 64
EXPECTED_TIMES = 128
EXPECTED_PERMUTATIONS = 5_000
EXPECTED_SIGNIFICANT_NODES = 286
EXPECTED_SELF_RATE_SD = 1.5327869097645777


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_text_new(path: Path, text: str) -> None:
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite figure output: {path}")
    path.write_text(text, encoding="utf-8")


def _write_json_new(path: Path, payload: Mapping[str, Any]) -> None:
    _write_text_new(
        path,
        json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
    )


def convert_beta_v_per_sd_to_uv_per_rate(
    beta_v: np.ndarray, *, self_rate_sd: float
) -> np.ndarray:
    """Convert volts per pooled-SD to µV per one syllable/s."""
    if not np.isfinite(self_rate_sd) or float(self_rate_sd) <= 0.0:
        raise ValueError("self_rate_sd must be finite and positive")
    return np.asarray(beta_v, dtype=float) * 1e6 / float(self_rate_sd)


def select_nearest_time_indices(
    times_s: np.ndarray, requested_times_s: Sequence[float]
) -> np.ndarray:
    """Resolve requested topography times to unique nearest saved samples."""
    time_array = np.asarray(times_s, dtype=float)
    requested = np.asarray(requested_times_s, dtype=float)
    if time_array.ndim != 1 or time_array.size == 0:
        raise ValueError("times_s must be a non-empty one-dimensional array")
    if requested.ndim != 1 or requested.size == 0:
        raise ValueError("requested_times_s must be a non-empty sequence")
    if not np.isfinite(time_array).all() or not np.all(np.diff(time_array) > 0.0):
        raise ValueError("times_s must be finite and strictly increasing")
    indices = np.asarray(
        [int(np.argmin(np.abs(time_array - value))) for value in requested],
        dtype=int,
    )
    if np.unique(indices).size != indices.size:
        raise ValueError("Requested topography times resolve to duplicate samples")
    return indices


def _compare_previous_plotting_arrays(
    *,
    previous_path: Path,
    coefficient_uv: np.ndarray,
    beta_v: np.ndarray,
    corrected_p: np.ndarray,
    partial_t: np.ndarray,
    significance_mask: np.ndarray,
    times_s: np.ndarray,
    channel_names: Sequence[str],
    selected_indices: np.ndarray,
    selected_times_s: np.ndarray,
) -> dict[str, Any]:
    """Require exact numerical identity with the preceding Figure 2 export."""
    with np.load(previous_path, allow_pickle=False) as archive:
        previous = {name: np.asarray(archive[name]) for name in archive.files}
    expected = {
        "coefficient_uv_per_syllable_per_second": np.asarray(
            coefficient_uv, dtype=float
        ),
        "saved_beta_v_per_pooled_sd": np.asarray(beta_v, dtype=float),
        "corrected_p": np.asarray(corrected_p, dtype=float),
        "partial_t": np.asarray(partial_t, dtype=float),
        "significance_mask": np.asarray(significance_mask, dtype=bool),
        "times_s": np.asarray(times_s, dtype=float),
        "channel_names": np.asarray(channel_names, dtype="U"),
        "selected_topomap_indices": np.asarray(selected_indices, dtype=int),
        "selected_topomap_times_s": np.asarray(selected_times_s, dtype=float),
    }
    missing = sorted(set(expected).difference(previous))
    if missing:
        raise ValueError(f"Previous Figure 2 plotting archive lacks arrays: {missing}")
    comparisons = {
        name: bool(np.array_equal(previous[name], values))
        for name, values in expected.items()
    }
    mismatches = sorted(name for name, equal in comparisons.items() if not equal)
    if mismatches:
        raise ValueError(
            "Presentation-only revision differs numerically from the previous Figure 2: "
            f"{mismatches}"
        )
    return {
        "previous_plotting_arrays_path": str(previous_path),
        "previous_plotting_arrays_sha256": _sha256(previous_path),
        "comparison_method": "numpy.array_equal",
        "arrays_exactly_unchanged": comparisons,
        "all_compared_arrays_exactly_unchanged": True,
    }


def _validate_source_manifest(
    *,
    source_manifest_path: Path,
    source_output_paths: Sequence[Path],
) -> dict[str, Any]:
    manifest = json.loads(source_manifest_path.read_text(encoding="utf-8"))
    lifecycle = manifest.get("lifecycle") or {}
    if lifecycle.get("status") != "success" or not bool(lifecycle.get("complete")):
        raise ValueError("Authoritative Step 7 manifest is not complete and successful")
    if manifest.get("run_identity") != EXPECTED_RUN_ID:
        raise ValueError("Step 7 manifest has an unexpected run identity")
    if manifest.get("reporting_level") != "definitive":
        raise ValueError("Step 7 manifest is not definitive")
    if manifest.get("analysis_identifier") != "self_rate_eeg_gatekeeper":
        raise ValueError("Step 7 manifest is not the self-rate EEG gatekeeper")

    selected = manifest.get("selected_events") or {}
    selected_checks = {
        "total_trials": EXPECTED_ROWS,
        "participants": EXPECTED_PARTICIPANTS,
        "dyads": EXPECTED_DYADS,
    }
    mismatched_selected = {
        key: {"observed": selected.get(key), "expected": expected}
        for key, expected in selected_checks.items()
        if selected.get(key) != expected
    }
    if mismatched_selected:
        raise ValueError(
            f"Step 7 manifest sample identity mismatch: {mismatched_selected}"
        )

    scientific_design = manifest.get("scientific_design") or {}
    design_checks = {
        "preprocessing_variant": "primary_no_epoch_correction",
        "model_formula": EXPECTED_FORMULA,
        "permutation_count": EXPECTED_PERMUTATIONS,
        "permutation_method": (
            "uniform_direct_product_cyclic_shifts_excluding_global_identity"
        ),
        "exchangeability_blocks": ["subject_id", "run"],
    }
    mismatched_design = {
        key: {"observed": scientific_design.get(key), "expected": expected}
        for key, expected in design_checks.items()
        if scientific_design.get(key) != expected
    }
    if mismatched_design:
        raise ValueError(f"Step 7 scientific design mismatch: {mismatched_design}")
    interval = scientific_design.get("confirmatory_interval_s") or {}
    if interval != {"start": -2.0, "end": 0.0, "end_inclusive": False}:
        raise ValueError(f"Unexpected Step 7 confirmatory interval: {interval}")

    output_hashes = {
        Path(str(item["canonical_path"])).resolve(): str(item["sha256"])
        for item in manifest.get("outputs", [])
        if item.get("canonical_path") and item.get("sha256")
    }
    missing = [str(path) for path in source_output_paths if path.resolve() not in output_hashes]
    if missing:
        raise ValueError(f"Step 7 manifest does not identify required outputs: {missing}")
    hash_mismatches = {
        str(path): {
            "manifest": output_hashes[path.resolve()],
            "observed": _sha256(path),
        }
        for path in source_output_paths
        if output_hashes[path.resolve()] != _sha256(path)
    }
    if hash_mismatches:
        raise ValueError(f"Step 7 source artifact hash mismatch: {hash_mismatches}")
    return {
        "run_identity": EXPECTED_RUN_ID,
        "lifecycle_status": "success",
        "reporting_level": "definitive",
        "sample_identity": selected_checks,
        "source_output_hashes_verified": True,
        "preprocessing_variant": scientific_design["preprocessing_variant"],
        "permutation_method": scientific_design["permutation_method"],
        "exchangeability_blocks": scientific_design["exchangeability_blocks"],
    }


def _validate_authoritative_maps(
    *,
    arrays: Mapping[str, np.ndarray],
    summary: Mapping[str, Any],
    compatibility: Mapping[str, Any],
    schedule: Mapping[str, Any],
    significance_threshold: float,
) -> dict[str, Any]:
    required_arrays = {
        "beta_v",
        "standard_error_v",
        "partial_t",
        "tfce_signed",
        "corrected_p",
        "channel_names",
        "times_s",
    }
    missing = sorted(required_arrays.difference(arrays))
    if missing:
        raise ValueError(f"Coefficient archive is missing arrays: {missing}")

    channel_names = [str(value) for value in np.asarray(arrays["channel_names"]).tolist()]
    times_s = np.asarray(arrays["times_s"], dtype=float)
    map_names = ("beta_v", "standard_error_v", "partial_t", "tfce_signed", "corrected_p")
    expected_shape = (EXPECTED_CHANNELS, EXPECTED_TIMES)
    for name in map_names:
        values = np.asarray(arrays[name], dtype=float)
        if values.shape != expected_shape:
            raise ValueError(f"{name} has shape {values.shape}, expected {expected_shape}")
        if not np.isfinite(values).all():
            raise ValueError(f"{name} contains non-finite values")
    if len(channel_names) != EXPECTED_CHANNELS or len(set(channel_names)) != EXPECTED_CHANNELS:
        raise ValueError("Coefficient archive does not contain 64 unique channels")
    if times_s.shape != (EXPECTED_TIMES,):
        raise ValueError("Coefficient archive does not contain 128 time samples")
    expected_times = -2.0 + (np.arange(EXPECTED_TIMES, dtype=float) / 64.0)
    if not np.array_equal(times_s, expected_times):
        raise ValueError("Coefficient archive time vector is not the frozen −2 ≤ t < 0 grid")

    summary_checks = {
        "status": "success",
        "reporting_level": "definitive",
        "reporting_status": "definitive_reported",
        "gate_outcome": "passed",
        "rows": EXPECTED_ROWS,
        "channels": EXPECTED_CHANNELS,
        "negative_time_samples": EXPECTED_TIMES,
        "map_shape": [EXPECTED_CHANNELS, EXPECTED_TIMES],
        "map_axis_order": ["channel", "time"],
        "full_formula": EXPECTED_FORMULA,
        "significant_node_count": EXPECTED_SIGNIFICANT_NODES,
    }
    mismatched_summary = {
        key: {"observed": summary.get(key), "expected": expected}
        for key, expected in summary_checks.items()
        if summary.get(key) != expected
    }
    if mismatched_summary:
        raise ValueError(f"Step 7 summary identity mismatch: {mismatched_summary}")
    if (summary.get("permutations") or {}).get("count") != EXPECTED_PERMUTATIONS:
        raise ValueError("Step 7 summary does not record 5,000 permutations")
    if schedule.get("n_permutations") != EXPECTED_PERMUTATIONS:
        raise ValueError("Permutation schedule does not contain 5,000 permutations")
    if schedule.get("algorithm") != (
        "uniform_direct_product_cyclic_shifts_excluding_global_identity"
    ):
        raise ValueError("Permutation schedule algorithm is not the frozen circular shift")
    if schedule.get("n_rows") != EXPECTED_ROWS:
        raise ValueError("Permutation schedule row count differs from the model sample")

    units = summary.get("units") or {}
    if units.get("beta_units") != "volts_per_one_pooled_sd_increase_in_self_rate":
        raise ValueError(f"Unexpected saved beta units: {units.get('beta_units')}")
    self_rate_scaling = (
        ((summary.get("scaling") or {}).get("variables") or {}).get("self_rate") or {}
    )
    self_rate_sd = float(self_rate_scaling.get("standard_deviation", np.nan))
    if self_rate_scaling.get("source_units") != "syllables_per_second":
        raise ValueError("Self-rate source units are not syllables per second")
    if self_rate_sd != EXPECTED_SELF_RATE_SD:
        raise ValueError(
            f"Unexpected fitted self-rate SD: {self_rate_sd}; expected {EXPECTED_SELF_RATE_SD}"
        )

    response_scaling = (
        ((summary.get("response_numerical_fitting") or {}).get("response_scaling"))
        or {}
    )
    expected_response_scaling = {
        "input_unit": "volts",
        "fitting_unit": "microvolts",
        "output_unit": "volts",
        "scale_factor": 1e6,
    }
    for key, expected in expected_response_scaling.items():
        if response_scaling.get(key) != expected:
            raise ValueError(
                f"Unexpected response scaling for {key}: {response_scaling.get(key)}"
            )

    if compatibility.get("status") != "ok":
        raise ValueError("Step 7 compatibility proof is not successful")
    if compatibility.get("rows") != EXPECTED_ROWS:
        raise ValueError("Compatibility proof row count differs from 4,747")
    if compatibility.get("channels") != channel_names:
        raise ValueError("Compatibility proof channel order differs from coefficient archive")
    if compatibility.get("channel_order_sha256") != channel_order_hash(channel_names):
        raise ValueError("Compatibility proof channel-order hash mismatch")

    adjacency = summary.get("adjacency") or {}
    if adjacency.get("template_identity") != "mne.channels.read_ch_adjacency('biosemi64')":
        raise ValueError("Step 7 adjacency is not the BioSemi-64 template")
    if not bool(adjacency.get("exact_order_equal_before_reordering")):
        raise ValueError("Step 7 channels were not in exact BioSemi-64 template order")
    mapping = sorted(adjacency.get("mapping") or [], key=lambda item: item["epoch_index"])
    mapped_names = [str(item["epoch_name"]) for item in mapping]
    template_names = [str(item["template_name"]) for item in mapping]
    if mapped_names != channel_names or template_names != channel_names:
        raise ValueError("Step 7 adjacency mapping differs from the coefficient channel order")

    map_hashes = summary.get("map_hashes") or {}
    map_hash_mismatches = {
        name: {
            "summary": map_hashes.get(name),
            "observed": numeric_array_hash(np.asarray(arrays[name], dtype=float)),
        }
        for name in map_names
        if map_hashes.get(name) != numeric_array_hash(np.asarray(arrays[name], dtype=float))
    }
    if map_hash_mismatches:
        raise ValueError(f"Saved map hash mismatch: {map_hash_mismatches}")
    if summary.get("time_vector_sha256") != numeric_array_hash(times_s):
        raise ValueError("Saved time-vector hash mismatch")

    corrected_p = np.asarray(arrays["corrected_p"], dtype=float)
    if np.any((corrected_p < 0.0) | (corrected_p > 1.0)):
        raise ValueError("Corrected probabilities fall outside [0, 1]")
    significance_mask = corrected_p <= float(significance_threshold)
    if int(significance_mask.sum()) != EXPECTED_SIGNIFICANT_NODES:
        raise ValueError(
            "Corrected significance mask does not contain the expected 286 nodes"
        )
    minimum_corrected_p = float(corrected_p.min())
    if not np.isclose(
        minimum_corrected_p,
        float(summary.get("minimum_corrected_p", np.nan)),
        rtol=0.0,
        atol=1e-15,
    ):
        raise ValueError("Minimum corrected p differs between map and summary")

    component = (summary.get("components") or [None])[0]
    if not isinstance(component, Mapping) or len(summary.get("components") or []) != 1:
        raise ValueError("Expected exactly one corrected component in Step 7 summary")
    significant_times = np.flatnonzero(np.any(significance_mask, axis=0))
    observed_time_range = [
        float(times_s[significant_times[0]]),
        float(times_s[significant_times[-1]]),
    ]
    if component.get("direction") != "positive":
        raise ValueError("The definitive corrected component is not positive")
    if component.get("node_count") != int(significance_mask.sum()):
        raise ValueError("Component node count differs from the corrected mask")
    if component.get("time_range_s") != observed_time_range:
        raise ValueError("Component time range differs from the corrected mask")

    partial_t = np.asarray(arrays["partial_t"], dtype=float)
    peak_flat = int(np.argmax(np.where(significance_mask, np.abs(partial_t), -np.inf)))
    peak_channel_index, peak_time_index = np.unravel_index(peak_flat, partial_t.shape)
    peak = {
        "channel": channel_names[peak_channel_index],
        "time_s": float(times_s[peak_time_index]),
        "partial_t": float(partial_t[peak_channel_index, peak_time_index]),
    }
    if peak["channel"] != component.get("peak_channel"):
        raise ValueError("Corrected component peak channel differs from saved summary")
    if not np.isclose(peak["time_s"], component.get("peak_time_s"), atol=0.0):
        raise ValueError("Corrected component peak time differs from saved summary")
    if not np.isclose(
        abs(peak["partial_t"]), component.get("peak_absolute_t"), rtol=0.0, atol=1e-14
    ):
        raise ValueError("Corrected component peak t differs from saved summary")

    return {
        "shape": [EXPECTED_CHANNELS, EXPECTED_TIMES],
        "axis_order": ["channel", "time"],
        "channel_order_sha256": channel_order_hash(channel_names),
        "time_vector_sha256": numeric_array_hash(times_s),
        "time_window_s": {
            "start": float(times_s[0]),
            "last_sample": float(times_s[-1]),
            "end_exclusive": 0.0,
            "sampling_frequency_hz": 64.0,
        },
        "self_rate_sd_syllables_per_second": self_rate_sd,
        "minimum_corrected_p": minimum_corrected_p,
        "significant_node_count": int(significance_mask.sum()),
        "component": {
            "direction": str(component["direction"]),
            "time_range_s": observed_time_range,
            "peak": peak,
            "channel_union": list(component["channel_union"]),
        },
        "map_hashes_verified": True,
        "channel_and_time_identity_verified": True,
        "biosemi64_geometry_identity_verified": True,
    }


def _git_state(repository_root: Path) -> dict[str, Any]:
    def run(*args: str) -> str:
        result = subprocess.run(
            ["git", *args],
            cwd=repository_root,
            check=True,
            capture_output=True,
            text=True,
        )
        return result.stdout.strip()

    status = run("status", "--short").splitlines()
    return {
        "commit": run("rev-parse", "HEAD"),
        "branch": run("branch", "--show-current"),
        "dirty": bool(status),
        "status_short": status,
    }


def _software_versions() -> dict[str, str]:
    packages = ("matplotlib", "mne", "numpy", "pandas", "scipy")
    versions = {name: importlib.metadata.version(name) for name in packages}
    versions["python"] = platform.python_version()
    return versions


def build_revised_self_rate_figure(
    *,
    maps_path: Path,
    summary_path: Path,
    source_manifest_path: Path,
    compatibility_path: Path,
    permutation_schedule_metadata_path: Path,
    previous_plotting_arrays_path: Path | None,
    output_dir: Path,
    repository_root: Path,
    requested_topomap_times_s: Sequence[float] = (-0.900, -0.650, -0.422),
    significance_threshold: float = 0.05,
    montage: str = "biosemi64",
    cmap: str = "RdBu_r",
    formats: Sequence[str] = ("png", "pdf"),
    dpi: int = 300,
    thin_line_width: float = 0.65,
    background_trace_alpha: float = 0.25,
    significant_line_width: float = 1.5,
    isolated_marker_size: float = 3.0,
    topomap_contours: int = 3,
    connector_color: str = "#B8BDC5",
    connector_line_width: float = 0.8,
    connector_alpha: float = 0.8,
    theme_config: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Validate, render, and document revised behavioural-neural Figure 2."""
    output_dir.mkdir(parents=True, exist_ok=True)
    source_output_paths = [
        maps_path,
        summary_path,
        compatibility_path,
        permutation_schedule_metadata_path,
    ]
    source_manifest_validation = _validate_source_manifest(
        source_manifest_path=source_manifest_path,
        source_output_paths=source_output_paths,
    )
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    compatibility = json.loads(compatibility_path.read_text(encoding="utf-8"))
    schedule = json.loads(
        permutation_schedule_metadata_path.read_text(encoding="utf-8")
    )
    with np.load(maps_path, allow_pickle=False) as archive:
        arrays = {name: np.asarray(archive[name]) for name in archive.files}

    validation = _validate_authoritative_maps(
        arrays=arrays,
        summary=summary,
        compatibility=compatibility,
        schedule=schedule,
        significance_threshold=significance_threshold,
    )
    beta_v = np.asarray(arrays["beta_v"], dtype=float)
    corrected_p = np.asarray(arrays["corrected_p"], dtype=float)
    partial_t = np.asarray(arrays["partial_t"], dtype=float)
    times_s = np.asarray(arrays["times_s"], dtype=float)
    channel_names = [str(value) for value in arrays["channel_names"].tolist()]
    self_rate_sd = float(validation["self_rate_sd_syllables_per_second"])
    coefficient_uv = convert_beta_v_per_sd_to_uv_per_rate(
        beta_v, self_rate_sd=self_rate_sd
    )
    significance_mask = corrected_p <= float(significance_threshold)
    selected_indices = select_nearest_time_indices(
        times_s, requested_topomap_times_s
    )
    selected_times_s = times_s[selected_indices]
    shared_vlim_uv = float(np.max(np.abs(coefficient_uv[:, selected_indices])))
    presentation_only_comparison = None
    if previous_plotting_arrays_path is not None:
        presentation_only_comparison = _compare_previous_plotting_arrays(
            previous_path=previous_plotting_arrays_path,
            coefficient_uv=coefficient_uv,
            beta_v=beta_v,
            corrected_p=corrected_p,
            partial_t=partial_t,
            significance_mask=significance_mask,
            times_s=times_s,
            channel_names=channel_names,
            selected_indices=selected_indices,
            selected_times_s=selected_times_s,
        )

    peak_channel = str(validation["component"]["peak"]["channel"])
    peak_time_s = float(validation["component"]["peak"]["time_s"])
    peak_time_index = int(np.flatnonzero(times_s == peak_time_s)[0])
    representative_indices = (
        (0, 0),
        (channel_names.index(peak_channel), peak_time_index),
        (len(channel_names) - 1, len(times_s) - 1),
    )
    representative_conversions = []
    for channel_index, time_index in representative_indices:
        expected = float(beta_v[channel_index, time_index] * 1e6 / self_rate_sd)
        observed = float(coefficient_uv[channel_index, time_index])
        if not np.isclose(observed, expected, rtol=0.0, atol=1e-15):
            raise RuntimeError("Representative coefficient conversion failed")
        representative_conversions.append(
            {
                "channel_index": channel_index,
                "channel": channel_names[channel_index],
                "time_index": time_index,
                "time_s": float(times_s[time_index]),
                "saved_beta_v_per_pooled_sd": float(beta_v[channel_index, time_index]),
                "display_coefficient_uv_per_syllable_per_second": observed,
            }
        )

    plotting_arrays_path = output_dir / "figure_2_self_rate_plotting_arrays.npz"
    if plotting_arrays_path.exists():
        raise FileExistsError(f"Refusing to overwrite figure output: {plotting_arrays_path}")
    np.savez_compressed(
        plotting_arrays_path,
        coefficient_uv_per_syllable_per_second=coefficient_uv,
        saved_beta_v_per_pooled_sd=beta_v,
        corrected_p=corrected_p,
        partial_t=partial_t,
        significance_mask=significance_mask,
        times_s=times_s,
        channel_names=np.asarray(channel_names, dtype="U"),
        requested_topomap_times_s=np.asarray(requested_topomap_times_s, dtype=float),
        selected_topomap_indices=selected_indices,
        selected_topomap_times_s=selected_times_s,
    )

    topography_rows: list[dict[str, Any]] = []
    for requested_time, selected_index in zip(
        requested_topomap_times_s, selected_indices, strict=True
    ):
        for channel_index, channel_name in enumerate(channel_names):
            topography_rows.append(
                {
                    "requested_time_s": float(requested_time),
                    "selected_time_s": float(times_s[selected_index]),
                    "time_index": int(selected_index),
                    "channel_index": channel_index,
                    "channel_name": channel_name,
                    "coefficient_uv_per_syllable_per_second": float(
                        coefficient_uv[channel_index, selected_index]
                    ),
                    "corrected_p": float(corrected_p[channel_index, selected_index]),
                    "significant_corrected_p_le_0_05": bool(
                        significance_mask[channel_index, selected_index]
                    ),
                }
            )
    topography_table_path = output_dir / "figure_2_self_rate_topography_values.csv"
    if topography_table_path.exists():
        raise FileExistsError(f"Refusing to overwrite figure output: {topography_table_path}")
    pd.DataFrame(topography_rows).to_csv(
        topography_table_path,
        index=False,
        lineterminator="\n",
        float_format="%.17g",
    )

    theme = apply_theme(theme_config)
    figure_paths, render_diagnostics = plot_tfce_coefficient_joint(
        coefficient_uv,
        times=times_s,
        channel_names=channel_names,
        significance_mask=significance_mask,
        joint_times=selected_times_s,
        output_stem=output_dir / "figure_2_self_rate_coefficients_joint",
        title="Self-rate coefficients (64 channels)",
        formats=formats,
        dpi=dpi,
        montage=montage,
        cmap=cmap,
        vlim_uv=shared_vlim_uv,
        thin_line_width=thin_line_width,
        background_trace_alpha=background_trace_alpha,
        significant_line_width=significant_line_width,
        isolated_marker_size=isolated_marker_size,
        topomap_contours=topomap_contours,
        connector_color=connector_color,
        connector_line_width=connector_line_width,
        connector_alpha=connector_alpha,
        reference_color=get_theme_color("reference", theme),
    )
    if render_diagnostics["significant_overlay_node_count"] != int(
        significance_mask.sum()
    ):
        raise RuntimeError("Rendered thick segments differ from the corrected mask")
    expected_marker_counts = [
        int(significance_mask[:, index].sum()) for index in selected_indices
    ]
    if render_diagnostics["topomap_marker_counts"] != expected_marker_counts:
        raise RuntimeError("Rendered topomap sensor markers differ from the corrected mask")

    selected_labels = ", ".join(f"{value:.6f} s" for value in selected_times_s)
    minimum_p = float(validation["minimum_corrected_p"])
    caption = (
        "Figure 2. Primary self-rate EEG regression coefficients, not conventional averaged "
        "ERPs, across the strictly pre-onset −2.000 ≤ t < 0 s window. Each spatially "
        "coloured trace represents one BioSemi-64 sensor. Thin translucent traces show all "
        "channel coefficients; thick opaque segments indicate channel–time samples surviving "
        "TFCE correction. Coefficients are shown in µV per "
        "1 syllable/s increase in self articulation rate. Topographies show the full "
        f"unthresholded coefficient distribution at the recorded samples {selected_labels} "
        "on one symmetric, zero-centred scale; marked sensors pass the corrected threshold "
        "at that displayed sample, without implying significance of interpolated scalp "
        "pixels. The analysis included 4,747 events from 30 participants in 15 dyads and "
        "adjusted for latency, IPU duration, within-run time, and run, with a participant "
        "random intercept. Inference used 5,000 constrained participant × run circular-shift "
        f"permutations and two-sided TFCE correction (minimum map-corrected p = {minimum_p:.5f}). "
        "Topography times were selected descriptively to illustrate the effect and are not "
        "independent tests."
    )
    alt_text = (
        "MNE-style joint plot of self-rate EEG regression coefficients rather than averaged "
        "ERPs. Sixty-four thin, translucent, spatially coloured sensor traces span −2 seconds "
        "to just before self-speech onset at zero; locally thicker opaque same-colour segments identify the "
        "286 channel–time samples passing two-sided TFCE map correction at p ≤ .05. A "
        "horizontal zero-coefficient line and a vertical speech-onset line are shown. Three "
        f"connected scalp maps at {selected_labels} display all signed coefficients on a "
        "shared red–blue scale in µV per syllable/s. Marked sensors indicate significance "
        "only at each sampled time. The data comprise 4,747 events from 30 participants and "
        "15 dyads; the model adjusted for latency, duration, within-run time, and run with a "
        "participant random intercept, and used 5,000 constrained participant-by-run "
        f"circular shifts. The minimum map-corrected p-value is {minimum_p:.5f}; the three "
        "map times are descriptive, not independent tests."
    )
    caption_path = output_dir / "figure_2_self_rate_caption.txt"
    alt_text_path = output_dir / "figure_2_self_rate_alt_text.txt"
    _write_text_new(caption_path, caption + "\n")
    _write_text_new(alt_text_path, alt_text + "\n")

    source_paths = [*source_output_paths, source_manifest_path]
    if previous_plotting_arrays_path is not None:
        source_paths.append(previous_plotting_arrays_path)
    metadata = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "figure": "revised Figure 2: primary self-rate EEG coefficients",
        "source_run_identity": EXPECTED_RUN_ID,
        "source_manifest_validation": source_manifest_validation,
        "authoritative_result_validation": validation,
        "presentation_only_comparison": presentation_only_comparison,
        "sample": {
            "events": EXPECTED_ROWS,
            "participants": EXPECTED_PARTICIPANTS,
            "dyads": EXPECTED_DYADS,
        },
        "model": {
            "formula": EXPECTED_FORMULA,
            "covariates": ["latency", "duration_s", "time_within_run", "run"],
            "random_effect": "participant random intercept",
        },
        "inference": {
            "permutations": EXPECTED_PERMUTATIONS,
            "exchangeability_blocks": ["subject_id", "run"],
            "method": "constrained participant × run circular shifts",
            "tail": "two-sided",
            "correction": "TFCE map correction",
            "decision_rule": f"corrected_p <= {significance_threshold}",
            "minimum_map_corrected_p": minimum_p,
            "significant_channel_time_nodes": int(significance_mask.sum()),
        },
        "coefficient_conversion": {
            "saved_units": "volts per one pooled-SD increase in self_rate",
            "fitted_self_rate_sd_syllables_per_second": self_rate_sd,
            "formula": "beta_display = beta_saved * 1e6 / SD_self_rate",
            "display_units": "microvolts per 1 syllable/s increase in self articulation rate",
            "mne_container_formula": "beta_mne_volts = beta_display_microvolts * 1e-6",
            "representative_checks": representative_conversions,
        },
        "plot": {
            "channel_count": len(channel_names),
            "sample_count": int(times_s.size),
            "channel_order": channel_names,
            "channel_order_sha256": channel_order_hash(channel_names),
            "times_s": times_s.tolist(),
            "time_vector_sha256": numeric_array_hash(times_s),
            "requested_topography_times_s": [
                float(value) for value in requested_topomap_times_s
            ],
            "selected_topography_indices": selected_indices.tolist(),
            "selected_topography_times_s": selected_times_s.tolist(),
            "topography_significant_sensor_counts": expected_marker_counts,
            "topography_values": "full unthresholded converted coefficient maps",
            "montage": montage,
            "cmap": cmap,
            "shared_symmetric_vlim_uv_per_syllable_per_second": [
                -shared_vlim_uv,
                shared_vlim_uv,
            ],
            "thin_line_width": thin_line_width,
            "background_trace_alpha": background_trace_alpha,
            "significant_line_width": significant_line_width,
            "highlight_to_background_width_ratio": (
                significant_line_width / thin_line_width
            ),
            "isolated_marker_size": isolated_marker_size,
            "topomap_contours": topomap_contours,
            "significant_sensor_marker": {
                "shape": "outlined circle",
                "facecolor": "none",
                "edgecolor": "#111827",
                "requested_size": 6.0,
                "requested_edge_width": 1.0,
            },
            "connector_style": {
                "in_axis_vertical_lines": "removed",
                "external_map_links": "retained",
                "color": connector_color,
                "line_width": connector_line_width,
                "alpha": connector_alpha,
                "zorder": 0,
            },
            "render_diagnostics": render_diagnostics,
            "formats": list(formats),
            "dpi": dpi,
            "style_preserved_from": (
                "repository paper theme, MNE spatial colours and joint-plot connectors, "
                "BioSemi-64 topomap interpolation/head outlines, and RdBu_r coefficient maps"
            ),
        },
        "plotting_sources": {
            "arrays_npz": str(plotting_arrays_path),
            "topography_table_csv": str(topography_table_path),
        },
        "source_inputs": [
            {"path": str(path), "sha256": _sha256(path), "bytes": path.stat().st_size}
            for path in source_paths
        ],
        "software": _software_versions(),
        "git": _git_state(repository_root),
    }
    metadata_path = output_dir / "figure_2_self_rate_metadata.json"
    _write_json_new(metadata_path, metadata)

    output_paths = [
        *figure_paths,
        plotting_arrays_path,
        topography_table_path,
        caption_path,
        alt_text_path,
        metadata_path,
    ]
    manifest = {
        "status": "complete",
        "figure": "revised Figure 2: primary self-rate EEG coefficients",
        "source_run_identity": EXPECTED_RUN_ID,
        "source_run_manifest": str(source_manifest_path),
        "outputs": [
            {"path": str(path), "sha256": _sha256(path), "bytes": path.stat().st_size}
            for path in output_paths
        ],
        "validation": {
            "authoritative_run_identity": "passed",
            "source_manifest_output_hashes": "passed",
            "map_dimensions_orientation_hashes": "passed",
            "channel_order_and_biosemi64_geometry": "passed",
            "strictly_pre_onset_time_vector": "passed",
            "coefficient_unit_conversion": "passed",
            "mne_display_scaling": "passed",
            "all_64_channels_and_128_samples_rendered": "passed",
            "significant_segments_equal_saved_corrected_mask": "passed",
            "topomap_markers_equal_selected_time_masks": "passed",
            "topographies_and_butterfly_use_same_converted_coefficients": "passed",
            "shared_symmetric_topography_scale": "passed",
            "previous_figure_arrays_and_conversion_exactly_unchanged": (
                "passed" if presentation_only_comparison is not None else "not_requested"
            ),
            "presentation_settings_only": True,
            "model_refit_or_new_permutation": False,
        },
    }
    manifest_path = output_dir / "figure_2_self_rate_provenance_manifest.json"
    _write_json_new(manifest_path, manifest)
    manifest["manifest_path"] = str(manifest_path)
    return manifest
