"""Preview comparison of the three self-rate EEG preprocessing variants."""

from __future__ import annotations

import hashlib
import importlib.metadata
import io
import json
import platform
import subprocess
import time
import textwrap
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")

from matplotlib import pyplot as plt
from matplotlib.colors import Normalize, to_rgba
from matplotlib.patches import ConnectionPatch

from rate.revision.epochs import channel_order_hash, numeric_array_hash
from rate.viz.figure_2_self_rate import (
    convert_beta_v_per_sd_to_uv_per_rate,
    select_nearest_time_indices,
)
from rate.viz.joint_weights import (
    _ensure_visible_topomap_contours,
    _infer_sfreq,
    _isolated_true_indices,
    _normalise_invalid_collection_linestyles,
)
from rate.viz.theme import apply_theme, get_theme_color

EXPECTED_FORMULA = (
    "EEG ~ self_rate + latency + duration_s + time_within_run + run + (1 | subject_id)"
)
EXPECTED_ROWS = 4_747
EXPECTED_PARTICIPANTS = 30
EXPECTED_DYADS = 15
EXPECTED_CHANNELS = 64
EXPECTED_TIMES = 128
EXPECTED_SELF_RATE_SD = 1.5327869097645777
EXPECTED_TIME_VECTOR = -2.0 + np.arange(EXPECTED_TIMES, dtype=float) / 64.0
EXPECTED_PERMUTATION_METHOD = (
    "uniform_direct_product_cyclic_shifts_excluding_global_identity"
)

VARIANTS = (
    {
        "key": "primary",
        "panel": "A",
        "title": "Primary: no epoch correction",
        "preprocessing_variant": "primary_no_epoch_correction",
    },
    {
        "key": "early_baseline",
        "panel": "B",
        "title": "Early baseline: −2.0 to −1.5 s",
        "preprocessing_variant": "sensitivity_early_baseline",
    },
    {
        "key": "preonset_detrend",
        "panel": "C",
        "title": "Pre-onset linear detrending",
        "preprocessing_variant": "sensitivity_preonset_detrend",
    },
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_text_new(path: Path, text: str) -> None:
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite preview output: {path}")
    path.write_text(text, encoding="utf-8")


def _write_json_new(path: Path, payload: Mapping[str, Any]) -> None:
    _write_text_new(
        path,
        json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
    )


def _manifest_outputs(manifest: Mapping[str, Any]) -> dict[Path, Mapping[str, Any]]:
    outputs: dict[Path, Mapping[str, Any]] = {}
    for item in manifest.get("outputs") or []:
        raw_path = item.get("canonical_path") or item.get("path")
        if raw_path:
            outputs[Path(str(raw_path)).resolve()] = item
    return outputs


def _require_manifest_hash(
    path: Path, manifest_outputs: Mapping[Path, Mapping[str, Any]]
) -> str:
    descriptor = manifest_outputs.get(path.resolve())
    if descriptor is None:
        raise ValueError(f"Successful manifest does not identify output: {path}")
    expected = str(descriptor.get("sha256") or "")
    observed = _sha256(path)
    if not expected or observed != expected:
        raise ValueError(
            f"Manifest hash mismatch for {path}: expected={expected}, observed={observed}"
        )
    return observed


def _candidate_manifests(run_dir: Path) -> list[tuple[Path, dict[str, Any]]]:
    candidates: list[tuple[Path, dict[str, Any]]] = []
    for path in sorted((run_dir / "manifests").glob("*.json")):
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if isinstance(payload, Mapping):
            candidates.append((path.resolve(), payload))
    return candidates


def discover_latest_successful_variant_output(
    run_dir: Path,
    *,
    expected_variant: str,
    target_permutations: int | None = None,
) -> dict[str, Any]:
    """Locate a successfully reported immutable permutation milestone.

    When ``target_permutations`` is given, select that exact milestone rather
    than silently taking a later result.  Release figures use this guard to
    keep their declared permutation counts identical to their saved inputs.
    """
    run_dir = run_dir.resolve()
    successful: list[dict[str, Any]] = []
    for manifest_path, manifest in _candidate_manifests(run_dir):
        design = manifest.get("scientific_design") or {}
        if design.get("preprocessing_variant") != expected_variant:
            continue
        run_identity = str(manifest.get("run_identity") or "")
        if run_identity != run_dir.name:
            continue
        outputs = _manifest_outputs(manifest)
        execution_control = manifest.get("execution_control") or {}
        planned_target = int(
            execution_control.get("fixed_final_target_permutations")
            or design.get("permutation_count")
            or 0
        )
        history = [
            item
            for item in (manifest.get("execution_target_history") or [])
            if item.get("status") == "success"
        ]
        lifecycle = manifest.get("lifecycle") or {}
        manifest_is_successful = lifecycle.get("status") == "success" and bool(
            lifecycle.get("complete")
        )
        if not manifest_is_successful and not history:
            continue
        if history:
            records = history
        else:
            summary_descriptors = [
                item
                for path, item in outputs.items()
                if "__self_rate_gatekeeper_summary" in path.name
            ]
            records = [
                {
                    "target_permutations": int(design.get("permutation_count") or 0),
                    "summary": descriptor,
                    "status": "success",
                }
                for descriptor in summary_descriptors
            ]
        for record in records:
            target = int(record.get("target_permutations") or 0)
            summary_descriptor = record.get("summary") or {}
            summary_raw_path = summary_descriptor.get(
                "canonical_path"
            ) or summary_descriptor.get("path")
            if not summary_raw_path or target <= 0:
                continue
            summary_path = Path(str(summary_raw_path)).resolve()
            if summary_path not in outputs or not summary_path.exists():
                continue
            try:
                _require_manifest_hash(summary_path, outputs)
                summary = json.loads(summary_path.read_text(encoding="utf-8"))
            except (OSError, ValueError, json.JSONDecodeError):
                continue
            if int((summary.get("permutations") or {}).get("count") or 0) != target:
                continue
            map_path = summary_path.with_name(
                summary_path.name.replace(
                    "__self_rate_gatekeeper_summary", "__self_rate_sensor_time_maps"
                ).replace(".json", ".npz")
            )
            checkpoint_paths = [
                path
                for path in outputs
                if path.name.endswith("__self_rate_permutation_checkpoint.npz")
            ]
            if (
                map_path not in outputs
                or not map_path.exists()
                or len(checkpoint_paths) != 1
            ):
                continue
            try:
                _require_manifest_hash(map_path, outputs)
            except ValueError:
                continue
            successful.append(
                {
                    "run_dir": run_dir,
                    "run_identity": run_identity,
                    "manifest_path": manifest_path,
                    "manifest": manifest,
                    "maps_path": map_path,
                    "summary_path": summary_path,
                    "checkpoint_path": checkpoint_paths[0],
                    "permutation_count": target,
                    "planned_permutation_count": planned_target or target,
                    "preliminary": bool(planned_target and target < planned_target),
                    "manifest_lifecycle": {
                        "status": lifecycle.get("status"),
                        "complete": bool(lifecycle.get("complete")),
                    },
                }
            )
    if target_permutations is not None:
        successful = [
            item
            for item in successful
            if int(item["permutation_count"]) == int(target_permutations)
        ]
    if not successful:
        raise FileNotFoundError(
            f"No complete successful output found for {expected_variant}"
            f" at target {target_permutations!r} in {run_dir}"
        )
    return max(
        successful,
        key=lambda item: (
            int(item["permutation_count"]),
            str(
                (item["manifest"].get("lifecycle") or {}).get("completed_at_utc") or ""
            ),
        ),
    )


def _stable_load_npz(
    path: Path, *, attempts: int = 5
) -> tuple[dict[str, np.ndarray], str]:
    """Load a possibly advancing checkpoint from one stable byte snapshot."""
    for attempt in range(attempts):
        before = path.stat()
        payload = path.read_bytes()
        after = path.stat()
        if before.st_size == after.st_size and before.st_mtime_ns == after.st_mtime_ns:
            with np.load(io.BytesIO(payload), allow_pickle=False) as archive:
                arrays = {name: np.asarray(archive[name]) for name in archive.files}
            return arrays, hashlib.sha256(payload).hexdigest()
        if attempt + 1 < attempts:
            time.sleep(0.1)
    raise RuntimeError(f"Could not obtain a stable checkpoint snapshot: {path}")


def load_and_validate_variant(
    source: Mapping[str, Any], *, expected_variant: str, significance_threshold: float
) -> dict[str, Any]:
    """Validate one reportable milestone and return plotting arrays."""
    manifest = source["manifest"]
    design = manifest.get("scientific_design") or {}
    selected = manifest.get("selected_events") or {}
    if design.get("preprocessing_variant") != expected_variant:
        raise ValueError(
            f"Unexpected preprocessing variant: {design.get('preprocessing_variant')}"
        )
    checks = {
        "model_formula": EXPECTED_FORMULA,
        "permutation_method": EXPECTED_PERMUTATION_METHOD,
        "exchangeability_blocks": ["subject_id", "run"],
    }
    mismatches = {
        name: {"observed": design.get(name), "expected": expected}
        for name, expected in checks.items()
        if design.get(name) != expected
    }
    if mismatches:
        raise ValueError(f"Scientific-design mismatch: {mismatches}")
    if design.get("confirmatory_interval_s") != {
        "start": -2.0,
        "end": 0.0,
        "end_inclusive": False,
    }:
        raise ValueError("Unexpected confirmatory interval")
    if selected != {
        **selected,
        "total_trials": EXPECTED_ROWS,
        "participants": EXPECTED_PARTICIPANTS,
        "dyads": EXPECTED_DYADS,
    }:
        raise ValueError("Unexpected sample identity")

    outputs = _manifest_outputs(manifest)
    maps_path = Path(source["maps_path"])
    summary_path = Path(source["summary_path"])
    maps_sha = _require_manifest_hash(maps_path, outputs)
    summary_sha = _require_manifest_hash(summary_path, outputs)
    with np.load(maps_path, allow_pickle=False) as archive:
        arrays = {name: np.asarray(archive[name]) for name in archive.files}
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    required = {
        "beta_v",
        "standard_error_v",
        "partial_t",
        "tfce_signed",
        "corrected_p",
        "channel_names",
        "times_s",
    }
    if not required.issubset(arrays):
        raise ValueError(
            f"Map archive lacks arrays: {sorted(required.difference(arrays))}"
        )
    map_names = (
        "beta_v",
        "standard_error_v",
        "partial_t",
        "tfce_signed",
        "corrected_p",
    )
    for name in map_names:
        values = np.asarray(arrays[name], dtype=float)
        if (
            values.shape != (EXPECTED_CHANNELS, EXPECTED_TIMES)
            or not np.isfinite(values).all()
        ):
            raise ValueError(f"Invalid {name} map")
        if (summary.get("map_hashes") or {}).get(name) != numeric_array_hash(values):
            raise ValueError(f"Numeric hash mismatch for {name}")
    times_s = np.asarray(arrays["times_s"], dtype=float)
    channels = [str(value) for value in np.asarray(arrays["channel_names"]).tolist()]
    if not np.array_equal(times_s, EXPECTED_TIME_VECTOR):
        raise ValueError("Saved time vector is not the exact −2 ≤ t < 0 grid")
    if len(channels) != EXPECTED_CHANNELS or len(set(channels)) != EXPECTED_CHANNELS:
        raise ValueError("Saved maps do not contain 64 unique channels")
    if summary.get("time_vector_sha256") != numeric_array_hash(times_s):
        raise ValueError("Summary time-vector hash mismatch")
    if summary.get("map_axis_order") != ["channel", "time"]:
        raise ValueError("Unexpected map axis order")
    summary_identity = {
        "status": "success",
        "rows": EXPECTED_ROWS,
        "channels": EXPECTED_CHANNELS,
        "negative_time_samples": EXPECTED_TIMES,
        "map_shape": [EXPECTED_CHANNELS, EXPECTED_TIMES],
        "full_formula": EXPECTED_FORMULA,
    }
    mismatches = {
        name: {"observed": summary.get(name), "expected": expected}
        for name, expected in summary_identity.items()
        if summary.get(name) != expected
    }
    if mismatches:
        raise ValueError(f"Summary identity mismatch: {mismatches}")
    summary_variant = summary.get("preprocessing_variant")
    if summary_variant is not None and summary_variant != expected_variant:
        raise ValueError(f"Summary preprocessing variant mismatch: {summary_variant}")
    target = int(source["permutation_count"])
    if int((summary.get("permutations") or {}).get("count") or 0) != target:
        raise ValueError("Summary permutation count differs from selected milestone")
    units = summary.get("units") or {}
    if units.get("beta_units") != "volts_per_one_pooled_sd_increase_in_self_rate":
        raise ValueError(f"Unexpected beta units: {units.get('beta_units')}")
    self_rate_scaling = ((summary.get("scaling") or {}).get("variables") or {}).get(
        "self_rate"
    ) or {}
    self_rate_sd = float(self_rate_scaling.get("standard_deviation", np.nan))
    if (
        self_rate_scaling.get("source_units") != "syllables_per_second"
        or self_rate_sd != EXPECTED_SELF_RATE_SD
    ):
        raise ValueError("Unexpected saved self-rate scaling")

    corrected_p = np.asarray(arrays["corrected_p"], dtype=float)
    if np.any((corrected_p < 0.0) | (corrected_p > 1.0)):
        raise ValueError("Corrected p map is outside [0, 1]")
    minimum_p = float(corrected_p.min())
    if not np.isclose(
        minimum_p, float(summary.get("minimum_corrected_p")), rtol=0.0, atol=1e-15
    ):
        raise ValueError("Minimum corrected p differs from the summary")
    significance_mask = corrected_p <= float(significance_threshold)
    if int(significance_mask.sum()) != int(summary.get("significant_node_count")):
        raise ValueError("Corrected significance mask differs from the summary")

    checkpoint, checkpoint_sha = _stable_load_npz(Path(source["checkpoint_path"]))
    completed = int(np.asarray(checkpoint["completed_permutations"]).item())
    null_maxima = np.asarray(checkpoint["null_maxima"], dtype=float)
    if (
        completed < target
        or null_maxima.size < target
        or not np.isfinite(null_maxima[:target]).all()
    ):
        raise ValueError(
            "Checkpoint does not contain the selected successful milestone"
        )
    null_prefix_hash = numeric_array_hash(null_maxima[:target])
    if null_prefix_hash != (summary.get("map_hashes") or {}).get("null_maxima"):
        raise ValueError("Checkpoint prefix differs from the selected summary")
    checkpoint_schedule = str(np.asarray(checkpoint["schedule_sha256"]).item())
    summary_permutations = summary.get("permutations") or {}
    summary_schedule = str(
        summary_permutations.get("master_schedule_sha256")
        or summary_permutations.get("schedule_sha256")
        or ""
    )
    if checkpoint_schedule != summary_schedule:
        raise ValueError("Checkpoint master schedule differs from selected summary")

    beta_v = np.asarray(arrays["beta_v"], dtype=float)
    coefficient_uv = convert_beta_v_per_sd_to_uv_per_rate(
        beta_v, self_rate_sd=self_rate_sd
    )
    return {
        **dict(source),
        "summary": summary,
        "beta_v": beta_v,
        "coefficient_uv": coefficient_uv,
        "corrected_p": corrected_p,
        "partial_t": np.asarray(arrays["partial_t"], dtype=float),
        "significance_mask": significance_mask,
        "times_s": times_s,
        "channel_names": channels,
        "self_rate_sd": self_rate_sd,
        "minimum_corrected_p": minimum_p,
        "significant_node_count": int(significance_mask.sum()),
        "validation": {
            "selected_milestone_successfully_reported": True,
            "manifest_lifecycle": dict(source.get("manifest_lifecycle") or {}),
            "maps_file_sha256": maps_sha,
            "summary_file_sha256": summary_sha,
            "map_numeric_hashes_verified": True,
            "mask_matches_own_corrected_p_exactly": True,
            "checkpoint_snapshot_sha256": checkpoint_sha,
            "checkpoint_completed_permutations_at_snapshot": completed,
            "checkpoint_selected_prefix_count": target,
            "checkpoint_selected_prefix_numeric_hash": null_prefix_hash,
            "checkpoint_selected_prefix_matches_summary": True,
            "checkpoint_finite_values_beyond_selected_target": int(
                np.isfinite(null_maxima[target:]).sum()
            ),
            "channel_order_sha256": channel_order_hash(channels),
            "time_vector_sha256": numeric_array_hash(times_s),
        },
    }


def _plot_comparison(
    variants: Sequence[Mapping[str, Any]],
    *,
    selected_indices: np.ndarray,
    output_stem: Path,
    formats: Sequence[str],
    dpi: int,
    montage: str,
    cmap: str,
    y_limits: tuple[float, float],
    vlim_uv: float,
    figsize: tuple[float, float],
    thin_line_width: float,
    background_trace_alpha: float,
    significant_line_width: float,
    isolated_marker_size: float,
    topomap_marker_size: float = 12.0,
    topomap_contours: int,
    connector_color: str,
    connector_line_width: float,
    connector_alpha: float,
    reference_color: str,
    axis_label: str = "Coefficient (µV per syllable/s)",
    show_secondary_titles: bool = True,
    topomap_marker_facecolor: str = "none",
    topomap_marker_edgecolor: str = "#111827",
    topomap_marker_edgewidth: float = 1.0,
    show_topomap_time_guides: bool = False,
    waveform_axis_fontsize_scale: float = 1.0,
    panel_title_fontsize_scale: float = 1.0,
    topomap_time_label_fontsize_scale: float = 1.0,
    colorbar_fontsize_scale: float = 1.0,
    colorbar_height_fraction: float = 1.0,
    wrap_panel_titles: bool = True,
    compact_title_to_topomap_spacing: bool = False,
    require_full_waveform_y_range: bool = True,
    stack_panels_vertically: bool = False,
    panel_grid_shape: tuple[int, int] | None = None,
    show_panel_titles: bool = True,
    shared_x_axis_by_row: bool = False,
    time_unit: str = "s",
    title_row_height_ratio_override: float | None = None,
    panel_grid_hspace_override: float | None = None,
) -> tuple[list[Path], dict[str, Any]]:
    import mne

    if not variants:
        raise ValueError("At least one plotting variant is required")
    requested_grid_shape = panel_grid_shape
    if panel_grid_shape is None:
        panel_grid_shape = (
            (len(variants), 1) if stack_panels_vertically else (1, len(variants))
        )
    panel_rows, panel_columns = (int(value) for value in panel_grid_shape)
    if panel_rows <= 0 or panel_columns <= 0:
        raise ValueError("Panel-grid dimensions must be positive")
    if panel_rows * panel_columns < len(variants):
        raise ValueError("Panel grid does not have enough cells for all variants")
    if show_secondary_titles and not show_panel_titles:
        raise ValueError("Secondary titles require panel titles to be visible")
    if not 0.0 <= background_trace_alpha <= 1.0:
        raise ValueError("background_trace_alpha must be within [0, 1]")
    if any(
        scale <= 0.0
        for scale in (
            waveform_axis_fontsize_scale,
            panel_title_fontsize_scale,
            topomap_time_label_fontsize_scale,
            colorbar_fontsize_scale,
            colorbar_height_fraction,
        )
    ):
        raise ValueError("Font-size scales and colour-bar height fraction must be positive")
    if colorbar_height_fraction > 1.0:
        raise ValueError("colour-bar height fraction must not exceed 1")
    if (
        isolated_marker_size <= 0.0
        or topomap_marker_size <= 0.0
        or topomap_marker_edgewidth <= 0.0
    ):
        raise ValueError("Marker sizes must be positive")
    if time_unit not in {"s", "ms"}:
        raise ValueError("time_unit must be either 's' or 'ms'")
    if (
        title_row_height_ratio_override is not None
        and title_row_height_ratio_override <= 0.0
    ):
        raise ValueError("title_row_height_ratio_override must be positive")
    if panel_grid_hspace_override is not None and panel_grid_hspace_override < 0.0:
        raise ValueError("panel_grid_hspace_override must be non-negative")
    ratio = significant_line_width / thin_line_width
    if not 2.0 <= ratio <= 8.0:
        raise ValueError(
            "Significant-line width must be 2–8 times the background width"
        )
    times_s = np.asarray(variants[0]["times_s"], dtype=float)
    selected_times = times_s[selected_indices]
    channel_names = list(variants[0]["channel_names"])
    info = mne.create_info(
        channel_names,
        sfreq=_infer_sfreq(times_s),
        ch_types=["eeg"] * len(channel_names),
    )
    info.set_montage(montage, on_missing="raise")
    positions = np.asarray([channel["loc"][:3] for channel in info["chs"]], dtype=float)
    if not np.isfinite(positions).all() or np.unique(positions, axis=0).shape[0] != 64:
        raise ValueError("Montage does not provide 64 unique finite sensor positions")

    figure = plt.figure(figsize=figsize, constrained_layout=False)
    if requested_grid_shape is not None:
        colorbar_width = 0.028 if panel_columns == 1 else 0.035
        outer = figure.add_gridspec(
            panel_rows,
            panel_columns + 1,
            width_ratios=(*([1.0] * panel_columns), colorbar_width),
            left=0.125 if panel_columns == 1 else 0.05,
            right=0.955 if panel_columns == 1 else 0.97,
            bottom=0.07,
            top=0.985,
            hspace=(
                0.20
                if panel_grid_hspace_override is None
                else float(panel_grid_hspace_override)
            ),
            wspace=0.075 if panel_columns == 1 else 0.14,
        )
        panel_slots = [
            outer[index // panel_columns, index % panel_columns]
            for index in range(len(variants))
        ]
        colorbar_slot = outer[:, panel_columns]
    elif stack_panels_vertically:
        outer = figure.add_gridspec(
            len(variants),
            2,
            width_ratios=(1.0, 0.028),
            left=0.125,
            right=0.955,
            bottom=0.035,
            top=0.985,
            hspace=0.18,
            wspace=0.075,
        )
        panel_slots = [outer[index, 0] for index in range(len(variants))]
        colorbar_slot = outer[:, 1]
    else:
        outer = figure.add_gridspec(
            1,
            len(variants) + 1,
            width_ratios=(*([1.0] * len(variants)), 0.035),
            left=0.045,
            right=0.965,
            bottom=0.12,
            top=0.95,
            wspace=0.17,
        )
        panel_slots = [outer[index] for index in range(len(variants))]
        colorbar_slot = outer[len(variants)]
    panel_diagnostics: list[dict[str, Any]] = []
    channel_color_signatures: list[list[str]] = []
    contour_levels = np.linspace(-float(vlim_uv), float(vlim_uv), int(topomap_contours))
    if contour_levels.size != 3:
        raise ValueError("The comparison preview requires exactly three contour levels")
    mask_params = {
        "marker": "o",
        "markerfacecolor": topomap_marker_facecolor,
        "markeredgecolor": topomap_marker_edgecolor,
        "markeredgewidth": float(topomap_marker_edgewidth),
        "markersize": float(topomap_marker_size),
    }

    for panel_index, variant in enumerate(variants):
        coefficient = np.asarray(variant["coefficient_uv"], dtype=float)
        mask = np.asarray(variant["significance_mask"], dtype=bool)
        if coefficient.shape != (64, 128) or mask.shape != coefficient.shape:
            plt.close(figure)
            raise ValueError("Comparison map or mask has an invalid shape")
        enlarged_compact_titles = (
            compact_title_to_topomap_spacing and panel_title_fontsize_scale > 2.0
        )
        large_grid_titles = (
            (stack_panels_vertically or requested_grid_shape is not None)
            and panel_title_fontsize_scale > 4.0
        )
        title_row_height_ratio = (
            0.62
            if large_grid_titles
            else 0.30
            if enlarged_compact_titles
            else 0.15
            if compact_title_to_topomap_spacing
            else (
                0.46 if wrap_panel_titles and panel_title_fontsize_scale > 1.0 else 0.24
            )
        )
        if title_row_height_ratio_override is not None:
            title_row_height_ratio = float(title_row_height_ratio_override)
        title_to_topomap_hspace = (
            0.32
            if large_grid_titles
            else 0.09
            if enlarged_compact_titles
            else 0.02
            if compact_title_to_topomap_spacing
            else 0.18
        )
        title_position_y = (
            0.98
            if large_grid_titles
            else 0.0
            if enlarged_compact_titles
            else -0.35
            if compact_title_to_topomap_spacing
            else 0.86
        )
        if show_panel_titles:
            subgrid = panel_slots[panel_index].subgridspec(
                3,
                3,
                height_ratios=(title_row_height_ratio, 1.0, 1.35),
                hspace=title_to_topomap_hspace,
                wspace=0.02,
            )
            title_axis = figure.add_subplot(subgrid[0, :])
            title_axis.axis("off")
            panel_title = f"{variant['panel']}. {variant['title']}"
            if wrap_panel_titles and panel_title_fontsize_scale > 1.0:
                panel_title = textwrap.fill(
                    panel_title,
                    width=18,
                    break_long_words=False,
                    break_on_hyphens=False,
                )
            title_axis.text(
                0.0,
                title_position_y,
                panel_title,
                ha="left",
                va="bottom" if compact_title_to_topomap_spacing else "top",
                fontsize=11.5 * float(panel_title_fontsize_scale),
                fontweight="semibold",
                transform=title_axis.transAxes,
            )
            if show_secondary_titles:
                preliminary_label = (
                    " · preliminary" if variant["preliminary"] else ""
                )
                title_axis.text(
                    0.0,
                    0.20,
                    (
                        f"{int(variant['permutation_count']):,} permutations{preliminary_label} · "
                        f"min TFCE-corrected p = {float(variant['minimum_corrected_p']):.4g}"
                    ),
                    ha="left",
                    va="bottom",
                    fontsize=8.7,
                    color="#374151",
                    transform=title_axis.transAxes,
                )
            topomap_row = 1
            waveform_row = 2
        else:
            subgrid = panel_slots[panel_index].subgridspec(
                2,
                3,
                height_ratios=(1.0, 1.35),
                hspace=0.20,
                wspace=0.02,
            )
            topomap_row = 0
            waveform_row = 1

        topomap_axes = [
            figure.add_subplot(subgrid[topomap_row, index]) for index in range(3)
        ]
        wave_axis = figure.add_subplot(subgrid[waveform_row, :])
        axes_before = set(figure.axes)
        evoked = mne.EvokedArray(
            coefficient * 1e-6,
            info,
            tmin=float(times_s[0]),
            nave=1,
            comment="self-rate coefficient",
            verbose=False,
        )
        with mne.utils.use_log_level("ERROR"):
            evoked.plot(
                axes=wave_axis,
                spatial_colors=True,
                gfp=False,
                selectable=False,
                show=False,
                time_unit="s",
                titles={"eeg": ""},
            )
        for added_axis in tuple(set(figure.axes).difference(axes_before)):
            figure.delaxes(added_axis)
        base_lines = [
            line
            for line in wave_axis.lines
            if len(np.asarray(line.get_xdata())) == times_s.size
        ]
        if len(base_lines) != 64:
            plt.close(figure)
            raise RuntimeError(f"Expected 64 MNE traces, found {len(base_lines)}")
        displayed = np.vstack(
            [np.asarray(line.get_ydata(), dtype=float) for line in base_lines]
        )
        scaling_error = float(np.max(np.abs(displayed - coefficient)))
        if not np.allclose(displayed, coefficient, rtol=1e-10, atol=1e-12):
            plt.close(figure)
            raise RuntimeError(f"MNE display scaling error: {scaling_error:.3g}")
        channel_colors: list[str] = []
        isolated_count = 0
        overlay_count = 0
        for channel_index, line in enumerate(base_lines):
            line.set_linewidth(float(thin_line_width))
            line.set_alpha(float(background_trace_alpha))
            line.set_zorder(2)
            color = line.get_color()
            channel_colors.append(
                matplotlib.colors.to_hex(to_rgba(color), keep_alpha=True)
            )
            channel_mask = mask[channel_index]
            if not np.any(channel_mask):
                continue
            wave_axis.plot(
                times_s,
                np.ma.masked_where(~channel_mask, coefficient[channel_index]),
                color=color,
                linewidth=float(significant_line_width),
                alpha=1.0,
                solid_capstyle="round",
                zorder=4,
            )
            overlay_count += int(channel_mask.sum())
            isolated = _isolated_true_indices(channel_mask)
            isolated_count += int(isolated.size)
            if isolated.size:
                wave_axis.plot(
                    times_s[isolated],
                    coefficient[channel_index, isolated],
                    linestyle="none",
                    marker="o",
                    markersize=float(isolated_marker_size),
                    markeredgewidth=0.0,
                    color=color,
                    zorder=5,
                )
        channel_color_signatures.append(channel_colors)
        wave_axis.axhline(
            0.0, color=reference_color, linewidth=0.8, alpha=0.8, zorder=1
        )
        time_guide_count = 0
        if show_topomap_time_guides:
            for sample_time in selected_times:
                wave_axis.axvline(
                    float(sample_time),
                    color=connector_color,
                    linewidth=float(connector_line_width),
                    alpha=float(connector_alpha),
                    zorder=1,
                )
                time_guide_count += 1
        wave_axis.axvline(
            0.0, color=reference_color, linewidth=1.0, alpha=0.9, zorder=3
        )
        wave_axis.set_xlim(float(times_s[0]), 0.0)
        wave_axis.set_ylim(*y_limits)
        panel_row = panel_index // panel_columns
        panel_column = panel_index % panel_columns
        show_waveform_x_axis = not (
            (shared_x_axis_by_row and panel_row < panel_rows - 1)
            or (stack_panels_vertically and panel_index < len(variants) - 1)
        )
        time_axis_label = (
            "Time from self-speech onset (ms)"
            if time_unit == "ms"
            else "Time from self-speech onset (s)"
        )
        wave_axis.set_xlabel(time_axis_label if show_waveform_x_axis else "")
        if time_unit == "ms":
            wave_axis.xaxis.set_major_formatter(
                matplotlib.ticker.FuncFormatter(
                    lambda value, _position: f"{value * 1000.0:.0f}"
                )
            )
        if not show_waveform_x_axis:
            wave_axis.tick_params(axis="x", labelbottom=False)
        wave_axis.set_title("")
        show_waveform_y_axis = (
            panel_column == 0
            if requested_grid_shape is not None
            else panel_index == 0 or stack_panels_vertically
        )
        if show_waveform_y_axis:
            wave_axis.set_ylabel(axis_label)
        else:
            wave_axis.set_ylabel("")
            wave_axis.tick_params(labelleft=False)
        for axis_label_artist in (wave_axis.xaxis.label, wave_axis.yaxis.label):
            axis_label_artist.set_fontsize(
                axis_label_artist.get_fontsize() * float(waveform_axis_fontsize_scale)
            )
        visible_tick_labels = [
            label
            for label in (*wave_axis.get_xticklabels(), *wave_axis.get_yticklabels())
            if label.get_visible()
        ]
        if visible_tick_labels:
            wave_axis.tick_params(
                axis="both",
                labelsize=(
                    visible_tick_labels[0].get_fontsize()
                    * float(waveform_axis_fontsize_scale)
                ),
            )
        for text_artist in tuple(wave_axis.texts):
            if "N" in text_artist.get_text() and "ave" in text_artist.get_text():
                text_artist.remove()

        marker_counts: list[int] = []
        connector_count = 0
        for map_axis, sample_index, sample_time in zip(
            topomap_axes, selected_indices, selected_times, strict=True
        ):
            with mne.utils.use_log_level("ERROR"):
                mne.viz.plot_topomap(
                    coefficient[:, sample_index],
                    info,
                    axes=map_axis,
                    show=False,
                    sensors=False,
                    contours=contour_levels,
                    cmap=cmap,
                    vlim=(-float(vlim_uv), float(vlim_uv)),
                    mask=mask[:, sample_index],
                    mask_params=mask_params,
                )
            topomap_time_label = (
                f"{sample_time * 1000.0:.0f} ms"
                if time_unit == "ms"
                else f"{sample_time:.3f} s"
            )
            map_axis.set_title(
                topomap_time_label,
                fontsize=9.5 * float(topomap_time_label_fontsize_scale),
                pad=2,
            )
            marker_lines = [line for line in map_axis.lines if line.get_marker() == "o"]
            observed_markers = int(
                sum(len(np.asarray(line.get_xdata())) for line in marker_lines)
            )
            expected_markers = int(mask[:, sample_index].sum())
            if observed_markers != expected_markers:
                plt.close(figure)
                raise RuntimeError(
                    f"Topomap marker mismatch at {sample_time:.6f} s: "
                    f"observed={observed_markers}, expected={expected_markers}"
                )
            marker_counts.append(observed_markers)
            connector = ConnectionPatch(
                xyA=(0.5, 0.0),
                coordsA=map_axis.transAxes,
                xyB=(float(sample_time), 1.0),
                coordsB=wave_axis.get_xaxis_transform(),
                color=connector_color,
                linewidth=float(connector_line_width),
                alpha=float(connector_alpha),
                zorder=0,
                clip_on=False,
            )
            figure.add_artist(connector)
            connector_count += 1

        data_range = [float(coefficient.min()), float(coefficient.max())]
        fully_visible = y_limits[0] <= data_range[0] and y_limits[1] >= data_range[1]
        if overlay_count != int(mask.sum()) or (
            require_full_waveform_y_range and not fully_visible
        ):
            plt.close(figure)
            raise RuntimeError(
                "Rendered overlay or waveform limits differ from source maps"
            )
        panel_diagnostics.append(
            {
                "panel": variant["panel"],
                "base_trace_count": len(base_lines),
                "base_trace_samples_each": int(times_s.size),
                "significant_overlay_node_count": overlay_count,
                "isolated_significant_sample_markers": isolated_count,
                "topomap_marker_counts": marker_counts,
                "connector_count": connector_count,
                "connector_zorder": 0,
                "topomap_time_guide_count": time_guide_count,
                "topomap_time_guides_match_connector_times": (
                    time_guide_count == connector_count
                ),
                "title_row_height_ratio": title_row_height_ratio,
                "title_to_topomap_hspace": title_to_topomap_hspace,
                "title_position_y": title_position_y,
                "panel_title_visible": bool(show_panel_titles),
                "waveform_x_axis_visible": show_waveform_x_axis,
                "waveform_y_axis_visible": show_waveform_y_axis,
                "maximum_display_scaling_error_uv_per_syllable_per_second": scaling_error,
                "maximum_display_scaling_error": scaling_error,
                "coefficient_data_range": data_range,
                "coefficient_data_range_fully_visible": fully_visible,
                "statistic_data_range": data_range,
                "statistic_data_range_fully_visible": fully_visible,
            }
        )

    if any(
        colors != channel_color_signatures[0] for colors in channel_color_signatures[1:]
    ):
        plt.close(figure)
        raise RuntimeError("MNE spatial channel colours differ across panels")
    color_axis = figure.add_subplot(colorbar_slot)
    color_axis_position = color_axis.get_position()
    color_axis_height = color_axis_position.height * float(colorbar_height_fraction)
    color_axis.set_position(
        (
            color_axis_position.x0,
            color_axis_position.y0
            + (color_axis_position.height - color_axis_height) / 2.0,
            color_axis_position.width,
            color_axis_height,
        )
    )
    scalar_mappable = matplotlib.cm.ScalarMappable(
        norm=Normalize(vmin=-float(vlim_uv), vmax=float(vlim_uv)), cmap=cmap
    )
    colorbar = figure.colorbar(scalar_mappable, cax=color_axis)
    colorbar.set_ticks([-float(vlim_uv), 0.0, float(vlim_uv)])
    colorbar.set_label(axis_label, fontsize=9 * float(colorbar_fontsize_scale))
    colorbar.ax.tick_params(labelsize=8 * float(colorbar_fontsize_scale))
    _ensure_visible_topomap_contours(figure, line_width=0.55)
    _normalise_invalid_collection_linestyles(figure)

    output_paths: list[Path] = []
    for output_format in formats:
        path = output_stem.with_suffix(f".{str(output_format).lower()}")
        if path.exists():
            plt.close(figure)
            raise FileExistsError(f"Refusing to overwrite preview output: {path}")
        figure.savefig(path, dpi=dpi, bbox_inches="tight")
        output_paths.append(path)
    plt.close(figure)
    return output_paths, {
        "panels": panel_diagnostics,
        "common_waveform_y_limits_uv_per_syllable_per_second": list(y_limits),
        "shared_symmetric_topography_vlim_uv_per_syllable_per_second": [
            -float(vlim_uv),
            float(vlim_uv),
        ],
        "topomap_contour_levels_uv_per_syllable_per_second": contour_levels.tolist(),
        "topomap_contour_levels": contour_levels.tolist(),
        "axis_label": axis_label,
        "channel_colours_identical_across_panels": True,
        "background_trace_alpha": float(background_trace_alpha),
        "significant_trace_alpha": 1.0,
        "highlight_to_background_width_ratio": float(ratio),
        "connector_style": {
            "color": connector_color,
            "line_width": connector_line_width,
            "alpha": connector_alpha,
            "outside_waveform_data_area": True,
        },
        "topomap_time_guides": {
            "enabled": bool(show_topomap_time_guides),
            "color": connector_color,
            "line_width": connector_line_width,
            "alpha": connector_alpha,
            "zorder": 1,
            "behind_waveform_traces": True,
        },
        "secondary_panel_titles_visible": bool(show_secondary_titles),
        "waveform_axis_fontsize_scale": float(waveform_axis_fontsize_scale),
        "panel_title_fontsize_scale": float(panel_title_fontsize_scale),
        "topomap_time_label_fontsize_scale": float(topomap_time_label_fontsize_scale),
        "colorbar_fontsize_scale": float(colorbar_fontsize_scale),
        "colorbar_height_fraction_of_plot": float(colorbar_height_fraction),
        "panel_titles_wrapped": bool(wrap_panel_titles),
        "panel_titles_visible": bool(show_panel_titles),
        "compact_title_to_topomap_spacing": bool(compact_title_to_topomap_spacing),
        "panel_layout": (
            f"grid_{panel_rows}x{panel_columns}"
            if requested_grid_shape is not None
            else "vertical"
            if stack_panels_vertically
            else "horizontal"
        ),
        "panel_grid_shape": [panel_rows, panel_columns],
        "empty_panel_cells": panel_rows * panel_columns - len(variants),
        "shared_x_axis_by_row": bool(shared_x_axis_by_row),
        "title_row_height_ratio_override": (
            None
            if title_row_height_ratio_override is None
            else float(title_row_height_ratio_override)
        ),
        "panel_grid_hspace_override": (
            None
            if panel_grid_hspace_override is None
            else float(panel_grid_hspace_override)
        ),
        "time_display_unit": time_unit,
        "require_full_waveform_y_range": bool(require_full_waveform_y_range),
        "topomap_marker_style": mask_params,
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


def build_preprocessing_comparison_preview(
    *,
    sources: Sequence[Mapping[str, Any]],
    output_dir: Path,
    repository_root: Path,
    requested_topomap_times_s: Sequence[float] = (-0.900, -0.650, -0.422),
    significance_threshold: float = 0.05,
    montage: str = "biosemi64",
    cmap: str = "RdBu_r",
    formats: Sequence[str] = ("png", "pdf"),
    dpi: int = 300,
    figsize: Sequence[float] = (18.0, 6.4),
    thin_line_width: float = 0.65,
    background_trace_alpha: float = 0.25,
    significant_line_width: float = 3.0,
    isolated_marker_size: float = 3.0,
    topomap_contours: int = 3,
    connector_color: str = "#B8BDC5",
    connector_line_width: float = 0.8,
    connector_alpha: float = 0.8,
    theme_config: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Validate source milestones, render Supplementary Figure S1, and write provenance."""
    if len(sources) != len(VARIANTS):
        raise ValueError("Expected one source for each of the three variants")
    output_dir.mkdir(parents=True, exist_ok=True)
    validated = [
        {
            **load_and_validate_variant(
                source,
                expected_variant=spec["preprocessing_variant"],
                significance_threshold=significance_threshold,
            ),
            **spec,
        }
        for source, spec in zip(sources, VARIANTS, strict=True)
    ]
    reference_times = np.asarray(validated[0]["times_s"], dtype=float)
    reference_channels = list(validated[0]["channel_names"])
    for variant in validated[1:]:
        if not np.array_equal(variant["times_s"], reference_times):
            raise ValueError("Variant time vectors differ")
        if variant["channel_names"] != reference_channels:
            raise ValueError("Variant channel orders differ")
        if variant["self_rate_sd"] != validated[0]["self_rate_sd"]:
            raise ValueError("Variant predictor scaling differs")
    selected_indices = select_nearest_time_indices(
        reference_times, requested_topomap_times_s
    )
    selected_times = reference_times[selected_indices]
    coefficient_stack = np.stack(
        [np.asarray(variant["coefficient_uv"], dtype=float) for variant in validated]
    )
    coefficient_min = float(coefficient_stack.min())
    coefficient_max = float(coefficient_stack.max())
    y_padding = max(1e-12, 0.05 * (coefficient_max - coefficient_min))
    y_limits = (coefficient_min - y_padding, coefficient_max + y_padding)
    vlim_uv = float(
        max(
            np.max(np.abs(variant["coefficient_uv"][:, selected_indices]))
            for variant in validated
        )
    )
    theme = apply_theme(theme_config)
    figure_paths, render_diagnostics = _plot_comparison(
        validated,
        selected_indices=selected_indices,
        output_stem=output_dir
        / "figure_s1_self_rate_preprocessing_coefficient_comparison_preview",
        formats=formats,
        dpi=dpi,
        montage=montage,
        cmap=cmap,
        y_limits=y_limits,
        vlim_uv=vlim_uv,
        figsize=(float(figsize[0]), float(figsize[1])),
        thin_line_width=thin_line_width,
        background_trace_alpha=background_trace_alpha,
        significant_line_width=significant_line_width,
        isolated_marker_size=isolated_marker_size,
        topomap_contours=topomap_contours,
        connector_color=connector_color,
        connector_line_width=connector_line_width,
        connector_alpha=connector_alpha,
        reference_color=get_theme_color("reference", theme),
        axis_label="Coefficient (µV per syllable/s)",
        show_secondary_titles=False,
        topomap_marker_facecolor="#E5E7EB",
        show_topomap_time_guides=True,
        waveform_axis_fontsize_scale=3.0,
        panel_title_fontsize_scale=3.0,
        topomap_time_label_fontsize_scale=3.0,
        colorbar_fontsize_scale=3.0,
        colorbar_height_fraction=1.0 / 3.0,
        wrap_panel_titles=False,
        compact_title_to_topomap_spacing=True,
    )
    for variant, panel_render in zip(
        validated, render_diagnostics["panels"], strict=True
    ):
        if (
            panel_render["significant_overlay_node_count"]
            != variant["significant_node_count"]
        ):
            raise RuntimeError(
                "Rendered significant samples differ from saved corrected mask"
            )
        expected_markers = [
            int(variant["significance_mask"][:, index].sum())
            for index in selected_indices
        ]
        if panel_render["topomap_marker_counts"] != expected_markers:
            raise RuntimeError("Rendered markers differ from the saved corrected mask")

    plotting_arrays_path = (
        output_dir
        / "figure_s1_self_rate_preprocessing_coefficient_comparison_arrays.npz"
    )
    if plotting_arrays_path.exists():
        raise FileExistsError(
            f"Refusing to overwrite preview output: {plotting_arrays_path}"
        )
    np.savez_compressed(
        plotting_arrays_path,
        coefficient_uv_per_syllable_per_second=coefficient_stack,
        saved_beta_v_per_pooled_sd=np.stack(
            [variant["beta_v"] for variant in validated]
        ),
        corrected_p=np.stack([variant["corrected_p"] for variant in validated]),
        partial_t=np.stack([variant["partial_t"] for variant in validated]),
        significance_mask=np.stack(
            [variant["significance_mask"] for variant in validated]
        ),
        times_s=reference_times,
        channel_names=np.asarray(reference_channels, dtype="U"),
        variant_keys=np.asarray([variant["key"] for variant in validated], dtype="U"),
        source_run_identities=np.asarray(
            [variant["run_identity"] for variant in validated], dtype="U"
        ),
        permutation_counts=np.asarray(
            [variant["permutation_count"] for variant in validated], dtype=int
        ),
        selected_topomap_indices=selected_indices,
        selected_topomap_times_s=selected_times,
    )
    table_rows: list[dict[str, Any]] = []
    for variant in validated:
        for channel_index, channel in enumerate(reference_channels):
            for time_index, sample_time in enumerate(reference_times):
                table_rows.append(
                    {
                        "panel": variant["panel"],
                        "variant": variant["key"],
                        "run_identity": variant["run_identity"],
                        "permutations": variant["permutation_count"],
                        "channel": channel,
                        "time_s": float(sample_time),
                        "beta_v_per_pooled_sd": float(
                            variant["beta_v"][channel_index, time_index]
                        ),
                        "coefficient_uv_per_syllable_per_second": float(
                            variant["coefficient_uv"][channel_index, time_index]
                        ),
                        "corrected_p": float(
                            variant["corrected_p"][channel_index, time_index]
                        ),
                        "tfce_significant": bool(
                            variant["significance_mask"][channel_index, time_index]
                        ),
                    }
                )
    values_path = (
        output_dir
        / "figure_s1_self_rate_preprocessing_coefficient_comparison_values.csv"
    )
    if values_path.exists():
        raise FileExistsError(f"Refusing to overwrite preview output: {values_path}")
    pd.DataFrame(table_rows).to_csv(
        values_path, index=False, lineterminator="\n", float_format="%.17g"
    )

    preliminary_panels = [
        variant["panel"] for variant in validated if variant["preliminary"]
    ]
    caption = (
        "Figure S1 preprocessing comparison preview. Self-rate EEG regression coefficients "
        "are shown for (A) the primary analysis with no epoch correction, (B) early "
        "baseline correction from −2.0 to −1.5 s, and (C) pre-onset linear detrending. "
        "Coefficients are in µV per 1 syllable/s increase in self articulation rate. Thin "
        "translucent traces show all 64 channel coefficients; thick opaque segments and "
        "light-gray-filled topography markers indicate channel–time samples surviving within-variant "
        "two-sided TFCE correction at p ≤ .05. Topographies show the complete unthresholded "
        "coefficient maps at the same recorded samples (−0.906, −0.656, and −0.422 s) on "
        "one shared symmetric scale. Different significance patterns are not a formal test "
        "of differences between preprocessing methods. Panel C uses the latest successfully "
        "reported 1,000-permutation milestone and remains preliminary because its planned "
        "5,000-permutation extension is incomplete; panels A and B each use 5,000 permutations."
    )
    alt_text = (
        "Three horizontal MNE-style joint plots compare primary uncorrected, early-baseline, "
        "and pre-onset-detrended self-rate EEG coefficients from minus two seconds to speech "
        "onset. Every panel contains 64 translucent spatially coloured traces and three scalp "
        "maps at identical sample times. Opaque trace segments and light-gray-filled sensor markers "
        "show each variant's own TFCE-corrected significant samples. All waveforms share one "
        "y range and all scalp maps share one symmetric coefficient scale. The primary and "
        "early-baseline panels use 5,000 permutations; detrending uses a preliminary 1,000."
    )
    caption_path = (
        output_dir
        / "figure_s1_self_rate_preprocessing_coefficient_comparison_caption.txt"
    )
    alt_text_path = (
        output_dir
        / "figure_s1_self_rate_preprocessing_coefficient_comparison_alt_text.txt"
    )
    _write_text_new(caption_path, caption + "\n")
    _write_text_new(alt_text_path, alt_text + "\n")

    metadata = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "figure": "Supplementary Figure S1 self-rate EEG coefficient preprocessing comparison preview",
        "preview_only": True,
        "no_analysis_computation_performed": True,
        "sources": [
            {
                "panel": variant["panel"],
                "variant": variant["key"],
                "preprocessing_variant": variant["preprocessing_variant"],
                "run_identity": variant["run_identity"],
                "manifest_path": str(variant["manifest_path"]),
                "maps_path": str(variant["maps_path"]),
                "summary_path": str(variant["summary_path"]),
                "checkpoint_path": str(variant["checkpoint_path"]),
                "permutation_count": int(variant["permutation_count"]),
                "planned_permutation_count": int(variant["planned_permutation_count"]),
                "preliminary": bool(variant["preliminary"]),
                "manifest_lifecycle": variant["validation"]["manifest_lifecycle"],
                "minimum_within_map_tfce_corrected_p": variant["minimum_corrected_p"],
                "significant_channel_time_nodes": variant["significant_node_count"],
                "validation": variant["validation"],
            }
            for variant in validated
        ],
        "sample": {
            "events": EXPECTED_ROWS,
            "participants": EXPECTED_PARTICIPANTS,
            "dyads": EXPECTED_DYADS,
        },
        "model_formula": EXPECTED_FORMULA,
        "coefficient_conversion": {
            "source_units": "volts per one pooled-SD increase in self_rate",
            "self_rate_sd_syllables_per_second": EXPECTED_SELF_RATE_SD,
            "formula": "beta_display = beta_saved * 1e6 / SD_self_rate",
            "display_units": "microvolts per 1 syllable/s increase in self articulation rate",
            "identical_predictor_scaling_across_panels": True,
        },
        "plot": {
            "complete_time_window_s": {"start": -2.0, "end_exclusive": 0.0},
            "channel_count_per_panel": 64,
            "selected_topography_indices": selected_indices.tolist(),
            "selected_topography_times_s_exact": selected_times.tolist(),
            "selected_topography_time_labels_s": [
                f"{value:.3f}" for value in selected_times
            ],
            "common_waveform_y_limits_uv_per_syllable_per_second": list(y_limits),
            "shared_symmetric_topography_vlim_uv_per_syllable_per_second": [
                -vlim_uv,
                vlim_uv,
            ],
            "montage": montage,
            "cmap": cmap,
            "thin_line_width": thin_line_width,
            "background_trace_alpha": background_trace_alpha,
            "significant_line_width": significant_line_width,
            "highlight_to_background_width_ratio": significant_line_width
            / thin_line_width,
            "isolated_marker_size": isolated_marker_size,
            "topomap_contours": topomap_contours,
            "connector_color": connector_color,
            "connector_line_width": connector_line_width,
            "connector_alpha": connector_alpha,
            "secondary_panel_titles_visible": False,
            "waveform_axis_fontsize_scale": 3.0,
            "panel_title_fontsize_scale": 3.0,
            "panel_titles_wrapped": False,
            "compact_title_to_topomap_spacing": True,
            "topomap_time_label_fontsize_scale": 3.0,
            "colorbar_fontsize_scale": 3.0,
            "colorbar_height_fraction_of_plot": 1.0 / 3.0,
            "topomap_time_guides": {
                "enabled": True,
                "color": connector_color,
                "line_width": connector_line_width,
                "alpha": connector_alpha,
                "behind_waveform_traces": True,
            },
            "topomap_significance_marker": {
                "facecolor": "#E5E7EB",
                "edgecolor": "#111827",
                "edgewidth": 1.0,
                "size": 6.0,
            },
            "figure_size_inches": [float(figsize[0]), float(figsize[1])],
            "dpi": dpi,
            "no_plotting_time_transformations": [
                "no baseline correction",
                "no centring",
                "no detrending",
                "no smoothing",
                "no normalization",
            ],
        },
        "validation": {
            "plotted_values_match_each_source_map": True,
            "plotted_masks_match_each_source_corrected_p_map": True,
            "common_time_and_channel_axes_verified": True,
            "common_predictor_scaling_verified": True,
            "preliminary_panels": preliminary_panels,
            "render_diagnostics": render_diagnostics,
        },
        "caption": caption,
        "alt_text": alt_text,
        "software_versions": _software_versions(),
        "git": _git_state(repository_root),
        "thread_limits": {
            name: __import__("os").environ.get(name)
            for name in (
                "OMP_NUM_THREADS",
                "OPENBLAS_NUM_THREADS",
                "MKL_NUM_THREADS",
                "VECLIB_MAXIMUM_THREADS",
                "NUMEXPR_NUM_THREADS",
            )
        },
    }
    metadata_path = (
        output_dir
        / "figure_s1_self_rate_preprocessing_coefficient_comparison_metadata.json"
    )
    _write_json_new(metadata_path, metadata)
    all_paths = [
        *figure_paths,
        plotting_arrays_path,
        values_path,
        caption_path,
        alt_text_path,
        metadata_path,
    ]
    return {
        "status": "success",
        "preview_only": True,
        "output_dir": str(output_dir),
        "outputs": [
            {
                "path": str(path),
                "sha256": _sha256(path),
                "size_bytes": path.stat().st_size,
            }
            for path in all_paths
        ],
        "sources": metadata["sources"],
        "plot": metadata["plot"],
        "validation": metadata["validation"],
    }


def build_preprocessing_partial_t_preview(
    *,
    sources: Sequence[Mapping[str, Any]],
    output_dir: Path,
    repository_root: Path,
    requested_topomap_times_s: Sequence[float] = (-0.900, -0.650, -0.422),
    significance_threshold: float = 0.05,
    montage: str = "biosemi64",
    cmap: str = "RdBu_r",
    formats: Sequence[str] = ("png", "pdf"),
    dpi: int = 300,
    figsize: Sequence[float] = (18.0, 6.4),
    thin_line_width: float = 0.65,
    background_trace_alpha: float = 0.25,
    significant_line_width: float = 3.0,
    isolated_marker_size: float = 3.0,
    topomap_contours: int = 3,
    connector_color: str = "#B8BDC5",
    connector_line_width: float = 0.8,
    connector_alpha: float = 0.8,
    font_size_scale: float = 3.0,
    stack_panels_vertically: bool = False,
    theme_config: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Validate and render the three-variant signed partial-t preview."""
    if len(sources) != len(VARIANTS):
        raise ValueError("Expected one source for each of the three variants")
    output_dir.mkdir(parents=True, exist_ok=True)
    validated = [
        {
            **load_and_validate_variant(
                source,
                expected_variant=spec["preprocessing_variant"],
                significance_threshold=significance_threshold,
            ),
            **spec,
        }
        for source, spec in zip(sources, VARIANTS, strict=True)
    ]
    reference_times = np.asarray(validated[0]["times_s"], dtype=float)
    reference_channels = list(validated[0]["channel_names"])
    for variant in validated[1:]:
        if not np.array_equal(variant["times_s"], reference_times):
            raise ValueError("Variant time vectors differ")
        if variant["channel_names"] != reference_channels:
            raise ValueError("Variant channel orders differ")
    selected_indices = select_nearest_time_indices(
        reference_times, requested_topomap_times_s
    )
    selected_times = reference_times[selected_indices]
    partial_t_stack = np.stack(
        [np.asarray(variant["partial_t"], dtype=float) for variant in validated]
    )
    statistic_min = float(partial_t_stack.min())
    statistic_max = float(partial_t_stack.max())
    y_padding = max(1e-12, 0.05 * (statistic_max - statistic_min))
    y_limits = (statistic_min - y_padding, statistic_max + y_padding)
    vlim_t = float(
        max(
            np.max(np.abs(variant["partial_t"][:, selected_indices]))
            for variant in validated
        )
    )
    partial_t_titles = {
        "primary": "Primary: no epoch correction",
        "early_baseline": "Early-baseline correction",
        "preonset_detrend": "Pre-onset detrending",
    }
    plot_variants = [
        {
            **variant,
            "title": partial_t_titles[variant["key"]],
            "coefficient_uv": np.asarray(variant["partial_t"], dtype=float),
        }
        for variant in validated
    ]
    theme = apply_theme(theme_config)
    figure_paths, render_diagnostics = _plot_comparison(
        plot_variants,
        selected_indices=selected_indices,
        output_stem=output_dir / "figure_3_self_rate_preprocessing_partial_t_preview",
        formats=formats,
        dpi=dpi,
        montage=montage,
        cmap=cmap,
        y_limits=y_limits,
        vlim_uv=vlim_t,
        figsize=(float(figsize[0]), float(figsize[1])),
        thin_line_width=thin_line_width,
        background_trace_alpha=background_trace_alpha,
        significant_line_width=significant_line_width,
        isolated_marker_size=isolated_marker_size,
        topomap_contours=topomap_contours,
        connector_color=connector_color,
        connector_line_width=connector_line_width,
        connector_alpha=connector_alpha,
        reference_color=get_theme_color("reference", theme),
        axis_label="Partial t",
        show_secondary_titles=False,
        topomap_marker_facecolor="#E5E7EB",
        show_topomap_time_guides=True,
        waveform_axis_fontsize_scale=font_size_scale,
        panel_title_fontsize_scale=font_size_scale,
        topomap_time_label_fontsize_scale=font_size_scale,
        colorbar_fontsize_scale=font_size_scale,
        colorbar_height_fraction=1.0 / 3.0,
        wrap_panel_titles=False,
        compact_title_to_topomap_spacing=True,
        stack_panels_vertically=stack_panels_vertically,
    )
    for variant, panel_render in zip(
        validated, render_diagnostics["panels"], strict=True
    ):
        if (
            panel_render["significant_overlay_node_count"]
            != variant["significant_node_count"]
        ):
            raise RuntimeError(
                "Rendered significant samples differ from saved corrected mask"
            )
        expected_markers = [
            int(variant["significance_mask"][:, index].sum())
            for index in selected_indices
        ]
        if panel_render["topomap_marker_counts"] != expected_markers:
            raise RuntimeError("Rendered markers differ from the saved corrected mask")

    plotting_arrays_path = (
        output_dir / "figure_3_self_rate_preprocessing_partial_t_arrays.npz"
    )
    if plotting_arrays_path.exists():
        raise FileExistsError(
            f"Refusing to overwrite preview output: {plotting_arrays_path}"
        )
    np.savez_compressed(
        plotting_arrays_path,
        signed_partial_t=partial_t_stack,
        corrected_p=np.stack([variant["corrected_p"] for variant in validated]),
        significance_mask=np.stack(
            [variant["significance_mask"] for variant in validated]
        ),
        times_s=reference_times,
        channel_names=np.asarray(reference_channels, dtype="U"),
        variant_keys=np.asarray([variant["key"] for variant in validated], dtype="U"),
        source_run_identities=np.asarray(
            [variant["run_identity"] for variant in validated], dtype="U"
        ),
        permutation_counts=np.asarray(
            [variant["permutation_count"] for variant in validated], dtype=int
        ),
        selected_topomap_indices=selected_indices,
        selected_topomap_times_s=selected_times,
    )
    table_rows: list[dict[str, Any]] = []
    for variant in validated:
        for channel_index, channel in enumerate(reference_channels):
            for time_index, sample_time in enumerate(reference_times):
                table_rows.append(
                    {
                        "panel": variant["panel"],
                        "variant": variant["key"],
                        "run_identity": variant["run_identity"],
                        "permutations": variant["permutation_count"],
                        "channel": channel,
                        "time_s": float(sample_time),
                        "signed_partial_t": float(
                            variant["partial_t"][channel_index, time_index]
                        ),
                        "corrected_p": float(
                            variant["corrected_p"][channel_index, time_index]
                        ),
                        "tfce_significant": bool(
                            variant["significance_mask"][channel_index, time_index]
                        ),
                    }
                )
    values_path = output_dir / "figure_3_self_rate_preprocessing_partial_t_values.csv"
    if values_path.exists():
        raise FileExistsError(f"Refusing to overwrite preview output: {values_path}")
    pd.DataFrame(table_rows).to_csv(
        values_path, index=False, lineterminator="\n", float_format="%.17g"
    )

    count_phrases = [
        f"Panel {variant['panel']} uses {int(variant['permutation_count']):,} permutations"
        for variant in validated
    ]
    preliminary_panels = [
        variant["panel"] for variant in validated if variant["preliminary"]
    ]
    if preliminary_panels:
        preliminary_sentence = (
            f"Panel{'s' if len(preliminary_panels) > 1 else ''} "
            f"{', '.join(preliminary_panels)} remain"
            if len(preliminary_panels) > 1
            else f"Panel {preliminary_panels[0]} remains"
        )
        preliminary_sentence += (
            " preliminary because the planned permutation extension is incomplete."
        )
    else:
        preliminary_sentence = (
            "No displayed panel is based on an incomplete planned extension."
        )
    caption = (
        "Figure 3 preprocessing signed partial-t preview. Curves and topographies show "
        "signed partial-t statistics for the self-rate effect in (A) the primary analysis "
        "with no epoch correction, (B) early baseline correction from −2.0 to −1.5 s, and "
        "(C) pre-onset linear detrending. Thin translucent traces show all 64 channel "
        "statistics; thick opaque segments and light-grey-filled outlined topography markers indicate "
        "channel–time samples with within-variant two-sided TFCE-corrected p ≤ .05. "
        "Topographies show signed partial t at the same recorded samples (−0.906, −0.656, "
        "and −0.422 s) on one shared symmetric scale. T values express association relative "
        "to uncertainty, not effect magnitude. Differences between panels are descriptive "
        "and are not formal tests of preprocessing differences. "
        f"{'; '.join(count_phrases)}. {preliminary_sentence}"
    )
    alt_text = (
        "Three vertically stacked MNE-style joint plots compare signed partial-t statistics for the "
        "self-rate effect under primary uncorrected, early-baseline, and pre-onset-detrended "
        "EEG preprocessing. Each panel contains 64 translucent spatially coloured t-value "
        "traces and three signed-t scalp maps at identical pre-onset samples. Opaque trace "
        "segments and light-grey-filled outlined sensor markers show each variant's own TFCE-corrected "
        "significant channel-time samples. All waveforms share one y range and all scalp "
        "maps share one symmetric partial-t scale."
    )
    caption_path = output_dir / "figure_3_self_rate_preprocessing_partial_t_caption.txt"
    alt_text_path = (
        output_dir / "figure_3_self_rate_preprocessing_partial_t_alt_text.txt"
    )
    _write_text_new(caption_path, caption + "\n")
    _write_text_new(alt_text_path, alt_text + "\n")

    metadata = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "figure": "Figure 3 self-rate EEG preprocessing signed partial-t preview",
        "preview_only": True,
        "no_analysis_computation_performed": True,
        "sources": [
            {
                "panel": variant["panel"],
                "variant": variant["key"],
                "preprocessing_variant": variant["preprocessing_variant"],
                "run_identity": variant["run_identity"],
                "manifest_path": str(variant["manifest_path"]),
                "maps_path": str(variant["maps_path"]),
                "summary_path": str(variant["summary_path"]),
                "checkpoint_path": str(variant["checkpoint_path"]),
                "permutation_count": int(variant["permutation_count"]),
                "planned_permutation_count": int(variant["planned_permutation_count"]),
                "preliminary": bool(variant["preliminary"]),
                "manifest_lifecycle": variant["validation"]["manifest_lifecycle"],
                "minimum_within_map_tfce_corrected_p": variant["minimum_corrected_p"],
                "significant_channel_time_nodes": variant["significant_node_count"],
                "validation": variant["validation"],
            }
            for variant in validated
        ],
        "sample": {
            "events": EXPECTED_ROWS,
            "participants": EXPECTED_PARTICIPANTS,
            "dyads": EXPECTED_DYADS,
        },
        "model_formula": EXPECTED_FORMULA,
        "displayed_statistic": {
            "source_array": "partial_t",
            "label": "Partial t",
            "units": "dimensionless",
            "signed": True,
            "meaning": "association relative to uncertainty, not effect magnitude",
            "not_plotted": ["TFCE scores", "absolute t", "negative log p"],
        },
        "significance": {
            "source_array": "corrected_p",
            "correction": "within-variant two-sided TFCE",
            "decision_rule": f"corrected_p <= {significance_threshold}",
            "not_an_uncorrected_t_threshold": True,
        },
        "plot": {
            "complete_time_window_s": {"start": -2.0, "end_exclusive": 0.0},
            "channel_count_per_panel": 64,
            "selected_topography_indices": selected_indices.tolist(),
            "selected_topography_times_s_exact": selected_times.tolist(),
            "selected_topography_time_labels_s": [
                f"{value:.3f}" for value in selected_times
            ],
            "common_waveform_y_limits_partial_t": list(y_limits),
            "shared_symmetric_topography_vlim_partial_t": [-vlim_t, vlim_t],
            "montage": montage,
            "cmap": cmap,
            "thin_line_width": thin_line_width,
            "background_trace_alpha": background_trace_alpha,
            "significant_line_width": significant_line_width,
            "highlight_to_background_width_ratio": significant_line_width
            / thin_line_width,
            "isolated_marker_size": isolated_marker_size,
            "topomap_contours": topomap_contours,
            "connector_color": connector_color,
            "connector_line_width": connector_line_width,
            "connector_alpha": connector_alpha,
            "secondary_panel_titles_visible": False,
            "waveform_axis_fontsize_scale": font_size_scale,
            "panel_title_fontsize_scale": font_size_scale,
            "panel_titles_wrapped": False,
            "compact_title_to_topomap_spacing": True,
            "stack_panels_vertically": stack_panels_vertically,
            "topomap_time_label_fontsize_scale": font_size_scale,
            "colorbar_fontsize_scale": font_size_scale,
            "colorbar_height_fraction_of_plot": 1.0 / 3.0,
            "topomap_time_guides": {
                "enabled": True,
                "color": connector_color,
                "line_width": connector_line_width,
                "alpha": connector_alpha,
                "behind_waveform_traces": True,
            },
            "topomap_significance_marker": {
                "facecolor": "#E5E7EB",
                "edgecolor": "#111827",
                "edgewidth": 1.0,
                "size": 12.0,
            },
            "figure_size_inches": [float(figsize[0]), float(figsize[1])],
            "dpi": dpi,
            "no_plotting_time_transformations": [
                "no baseline correction",
                "no centring",
                "no smoothing",
                "no clipping",
                "no normalization",
            ],
        },
        "validation": {
            "plotted_partial_t_matches_each_source_map": True,
            "plotted_masks_match_each_source_corrected_p_map": True,
            "common_time_and_channel_axes_verified": True,
            "preliminary_panels": preliminary_panels,
            "render_diagnostics": render_diagnostics,
        },
        "caption": caption,
        "alt_text": alt_text,
        "software_versions": _software_versions(),
        "git": _git_state(repository_root),
        "thread_limits": {
            name: __import__("os").environ.get(name)
            for name in (
                "OMP_NUM_THREADS",
                "OPENBLAS_NUM_THREADS",
                "MKL_NUM_THREADS",
                "VECLIB_MAXIMUM_THREADS",
                "NUMEXPR_NUM_THREADS",
            )
        },
    }
    metadata_path = (
        output_dir / "figure_3_self_rate_preprocessing_partial_t_metadata.json"
    )
    _write_json_new(metadata_path, metadata)
    all_paths = [
        *figure_paths,
        plotting_arrays_path,
        values_path,
        caption_path,
        alt_text_path,
        metadata_path,
    ]
    return {
        "status": "success",
        "preview_only": True,
        "output_dir": str(output_dir),
        "outputs": [
            {
                "path": str(path),
                "sha256": _sha256(path),
                "size_bytes": path.stat().st_size,
            }
            for path in all_paths
        ],
        "sources": metadata["sources"],
        "plot": metadata["plot"],
        "validation": metadata["validation"],
    }
