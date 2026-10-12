"""Figure 3: self-rate association robustness across model specifications."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from rate.revision.epochs import channel_order_hash, numeric_array_hash
from rate.viz.figure_2_preprocessing_comparison import (
    EXPECTED_CHANNELS,
    EXPECTED_TIME_VECTOR,
    EXPECTED_TIMES,
    _git_state,
    _plot_comparison,
    _stable_load_npz,
    _write_json_new,
    _write_text_new,
)
from rate.viz.figure_2_self_rate import select_nearest_time_indices
from rate.viz.theme import apply_theme, get_theme_color


FIGURE_3_PANELS = (
    {
        "key": "duration_omitted",
        "panel": "A",
        "title": "Duration omitted",
        "purpose": "The association survives removing upcoming utterance duration.",
        "expected_rows": 4_747,
        "expected_predictor": "self_rate",
        "family_adjustment": "within-map TFCE correction",
    },
    {
        "key": "within_between",
        "panel": "B",
        "title": "Within–between decomposition",
        "purpose": "The association reflects trial-to-trial rate variation within speakers.",
        "expected_rows": 4_747,
        "expected_predictor": "self_rate_within",
        "family_adjustment": "within-map TFCE correction plus the saved two-analysis family adjustment",
    },
    {
        "key": "prospective_specificity",
        "panel": "C",
        "title": "Previous-speech controls",
        "purpose": "Upcoming rate remains associated with EEG after accounting for previous self-rate and recent speech context.",
        "expected_rows": 4_657,
        "expected_predictor": "self_rate_within",
        "family_adjustment": "within-map TFCE correction plus the saved two-analysis family adjustment",
    },
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _manifest_output_hashes(manifest: Mapping[str, Any]) -> dict[Path, str]:
    records = manifest.get("outputs") or []
    result: dict[Path, str] = {}
    for record in records:
        path = record.get("path")
        digest = record.get("sha256")
        if path and digest:
            result[Path(str(path)).resolve()] = str(digest)
    return result


def _require_recorded_hash(path: Path, hashes: Mapping[Path, str]) -> str:
    expected = hashes.get(path.resolve())
    if expected is None:
        raise ValueError(f"Source manifest does not record {path.name}")
    observed = _sha256(path)
    if observed != expected:
        raise ValueError(f"Source file hash differs from manifest: {path.name}")
    return observed


def discover_latest_successful_followup_output(
    run_dir: Path,
    *,
    expected_analysis: str,
    target_permutations: int | None = None,
) -> dict[str, Any]:
    """Find a successful follow-up milestone recorded in one run directory.

    An exact target can be required for release figures so that a historical
    or later milestone cannot be selected merely because it is newer.
    """
    run_dir = Path(run_dir).resolve()
    successful: list[dict[str, Any]] = []
    for manifest_path in sorted((run_dir / "manifests").glob("*.json")):
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        lifecycle = manifest.get("lifecycle") or {}
        if (
            lifecycle.get("status") != "success"
            or not bool(lifecycle.get("complete"))
            or manifest.get("analysis") != expected_analysis
        ):
            continue
        protected = manifest.get("protected_outputs") or {}
        try:
            maps_path = Path(str(protected["sensor_time_maps.npz"])).resolve()
            summary_path = Path(str(protected["summary.json"])).resolve()
            checkpoint_path = Path(str(protected["permutation_checkpoint.npz"])).resolve()
        except KeyError:
            continue
        if not all(path.is_file() for path in (maps_path, summary_path, checkpoint_path)):
            continue
        try:
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            target = int(summary.get("completed_permutations") or 0)
        except (OSError, ValueError, json.JSONDecodeError):
            continue
        if summary.get("status") != "success" or summary.get("analysis") != expected_analysis:
            continue
        if target <= 0:
            continue
        successful.append(
            {
                "run_dir": run_dir,
                "run_identity": str(manifest["run_identity"]),
                "manifest_path": manifest_path,
                "manifest": manifest,
                "maps_path": maps_path,
                "summary_path": summary_path,
                "checkpoint_path": checkpoint_path,
                "permutation_count": target,
                "planned_permutation_count": int(
                    summary.get("schedule_capacity") or manifest.get("schedule_capacity") or target
                ),
                "preliminary": target
                < int(summary.get("schedule_capacity") or manifest.get("schedule_capacity") or target),
            }
        )
        # The protected 1,000-permutation extensions predate execution-history
        # records in these manifests.  Their immutable milestone summaries were
        # written alongside the shared validated map and advancing checkpoint.
        # Discover them explicitly; downstream validation still checks every
        # numeric map hash, the checkpoint prefix, and the master schedule.
        for summary_path in sorted((run_dir / "outputs").glob("*__summary_*.json")):
            try:
                extension_summary = json.loads(summary_path.read_text(encoding="utf-8"))
                extension_target = int(extension_summary.get("completed_permutations") or 0)
            except (OSError, ValueError, json.JSONDecodeError):
                continue
            if (
                extension_target <= 0
                or extension_summary.get("status") != "success"
                or extension_summary.get("analysis") != expected_analysis
            ):
                continue
            extension_maps_path = summary_path.with_name(
                summary_path.name.replace("__summary_", "__sensor_time_maps_").replace(
                    ".json", ".npz"
                )
            )
            if not extension_maps_path.is_file():
                continue
            successful.append(
                {
                    "run_dir": run_dir,
                    "run_identity": str(manifest["run_identity"]),
                    "manifest_path": manifest_path,
                    "manifest": manifest,
                    "maps_path": extension_maps_path.resolve(),
                    "summary_path": summary_path.resolve(),
                    "checkpoint_path": checkpoint_path,
                    "permutation_count": extension_target,
                    "planned_permutation_count": int(
                        extension_summary.get("schedule_capacity")
                        or manifest.get("schedule_capacity")
                        or extension_target
                    ),
                    "preliminary": False,
                    "milestone_summary_recorded_in_parent_manifest": False,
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
            f"No completed successful output found for {expected_analysis}"
            f" at target {target_permutations!r}: {run_dir}"
        )
    return max(
        successful,
        key=lambda item: (
            int(item["permutation_count"]),
            str(
                ((item["manifest"].get("lifecycle") or {}).get("completed_at_utc"))
                or ""
            ),
        ),
    )


def load_and_validate_followup(
    source: Mapping[str, Any], *, panel_spec: Mapping[str, Any], significance_threshold: float
) -> dict[str, Any]:
    """Validate the saved signed-t map and family-corrected mask for one panel."""
    manifest = source["manifest"]
    expected_analysis = str(panel_spec["key"])
    if manifest.get("analysis") != expected_analysis:
        raise ValueError("Follow-up manifest analysis does not match its Figure 3 panel")
    if int(manifest.get("rows") or 0) != int(panel_spec["expected_rows"]):
        raise ValueError("Follow-up manifest has an unexpected cohort size")
    if manifest.get("tested_predictor") != panel_spec["expected_predictor"]:
        raise ValueError("Follow-up manifest has an unexpected tested predictor")
    if manifest.get("window_s") != [-2.0, 0.0] or bool(manifest.get("t_zero_included")):
        raise ValueError("Follow-up manifest has an unexpected analysis window")
    lifecycle = manifest.get("lifecycle") or {}
    if lifecycle.get("status") != "success" or not bool(lifecycle.get("complete")):
        raise ValueError("Follow-up manifest is not complete and successful")

    maps_path = Path(source["maps_path"])
    summary_path = Path(source["summary_path"])
    checkpoint_path = Path(source["checkpoint_path"])
    recorded_hashes = _manifest_output_hashes(manifest)
    maps_sha = _sha256(maps_path)
    maps_manifest_sha = recorded_hashes.get(maps_path.resolve())
    if maps_manifest_sha is not None and maps_sha != maps_manifest_sha:
        raise ValueError("Source map file hash differs from manifest")
    summary_sha = _sha256(summary_path)
    summary_manifest_sha = recorded_hashes.get(summary_path.resolve())
    if summary_manifest_sha is not None and summary_sha != summary_manifest_sha:
        raise ValueError("Source summary file hash differs from manifest")
    checkpoint_manifest_sha = recorded_hashes.get(checkpoint_path.resolve())
    with np.load(maps_path, allow_pickle=False) as archive:
        arrays = {name: np.asarray(archive[name]) for name in archive.files}
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    target = int(source["permutation_count"])
    expected_summary = {
        "status": "success",
        "analysis": expected_analysis,
        "rows": int(panel_spec["expected_rows"]),
        "channels": EXPECTED_CHANNELS,
        "negative_time_samples": EXPECTED_TIMES,
        "completed_permutations": target,
    }
    mismatches = {
        name: {"expected": expected, "observed": summary.get(name)}
        for name, expected in expected_summary.items()
        if summary.get(name) != expected
    }
    if mismatches:
        raise ValueError(f"Follow-up summary identity mismatch: {mismatches}")
    required = {
        "beta_v",
        "standard_error_v",
        "partial_t",
        "tfce_signed",
        "p_map",
        "p_family",
        "channel_names",
        "times_s",
        "null_maxima",
    }
    missing = sorted(required.difference(arrays))
    if missing:
        raise ValueError(f"Follow-up map archive lacks arrays: {missing}")
    for name in ("beta_v", "standard_error_v", "partial_t", "tfce_signed", "p_map", "p_family"):
        values = np.asarray(arrays[name], dtype=float)
        if values.shape != (EXPECTED_CHANNELS, EXPECTED_TIMES) or not np.isfinite(values).all():
            raise ValueError(f"Invalid saved {name} map")
        recorded_hash = (summary.get("map_hashes") or {}).get(name)
        if recorded_hash is not None and recorded_hash != numeric_array_hash(values):
            raise ValueError(f"Saved {name} map hash mismatch")
    times_s = np.asarray(arrays["times_s"], dtype=float)
    channels = [str(value) for value in np.asarray(arrays["channel_names"]).tolist()]
    if not np.array_equal(times_s, EXPECTED_TIME_VECTOR):
        raise ValueError("Saved time vector is not the exact −2 ≤ t < 0 grid")
    if len(channels) != EXPECTED_CHANNELS or len(set(channels)) != EXPECTED_CHANNELS:
        raise ValueError("Saved maps do not contain 64 unique channels")
    if summary.get("time_vector_sha256") != numeric_array_hash(times_s):
        raise ValueError("Saved time-vector hash mismatch")
    p_family = np.asarray(arrays["p_family"], dtype=float)
    if np.any((p_family < 0.0) | (p_family > 1.0)):
        raise ValueError("Family-corrected p map is outside [0, 1]")
    minimum_p = float(p_family.min())
    if not np.isclose(minimum_p, float(summary.get("minimum_p_family")), rtol=0.0, atol=1e-15):
        raise ValueError("Minimum family-corrected p differs from the summary")
    significance_mask = p_family <= float(significance_threshold)
    if int(significance_mask.sum()) != int(summary.get("nodes_p_family_at_0_05")):
        raise ValueError("Family-corrected significance mask differs from the summary")

    checkpoint, checkpoint_sha = _stable_load_npz(checkpoint_path)
    completed = int(np.asarray(checkpoint["completed_permutations"]).item())
    null_maxima = np.asarray(checkpoint["null_maxima"], dtype=float)
    if completed < target or null_maxima.size < target or not np.isfinite(null_maxima[:target]).all():
        raise ValueError("Checkpoint does not contain the selected successful milestone")
    prefix_hash = numeric_array_hash(null_maxima[:target])
    if prefix_hash != (summary.get("map_hashes") or {}).get("null_maxima"):
        raise ValueError("Checkpoint prefix differs from the selected summary")
    checkpoint_manifest_hash_matches = checkpoint_sha == checkpoint_manifest_sha
    if (
        bool(source.get("milestone_summary_recorded_in_parent_manifest", True))
        and checkpoint_manifest_sha is not None
        and not checkpoint_manifest_hash_matches
    ):
        raise ValueError("Checkpoint changed while Figure 3 was being prepared")
    if str(np.asarray(checkpoint["schedule_sha256"]).item()) != str(summary.get("schedule_sha256")):
        raise ValueError("Checkpoint schedule differs from the selected summary")

    return {
        **dict(source),
        **dict(panel_spec),
        "summary": summary,
        "beta_v": np.asarray(arrays["beta_v"], dtype=float),
        "partial_t": np.asarray(arrays["partial_t"], dtype=float),
        "p_map": np.asarray(arrays["p_map"], dtype=float),
        "p_family": p_family,
        "significance_mask": significance_mask,
        "times_s": times_s,
        "channel_names": channels,
        "minimum_corrected_p": minimum_p,
        "significant_node_count": int(significance_mask.sum()),
        "validation": {
            "selected_milestone_successfully_reported": True,
            "maps_file_sha256": maps_sha,
            "maps_recorded_in_parent_manifest": maps_manifest_sha is not None,
            "summary_file_sha256": summary_sha,
            "summary_recorded_in_parent_manifest": summary_manifest_sha is not None,
            "checkpoint_manifest_sha256": checkpoint_manifest_sha,
            "checkpoint_snapshot_sha256": checkpoint_sha,
            "checkpoint_manifest_hash_matches_snapshot": checkpoint_manifest_hash_matches,
            "map_numeric_hashes_verified": True,
            "mask_matches_own_family_corrected_p_exactly": True,
            "checkpoint_completed_permutations_at_snapshot": completed,
            "checkpoint_selected_prefix_count": target,
            "checkpoint_selected_prefix_numeric_hash": prefix_hash,
            "checkpoint_selected_prefix_matches_summary": True,
            "channel_order_sha256": channel_order_hash(channels),
            "time_vector_sha256": numeric_array_hash(times_s),
        },
    }


def build_figure_3_model_robustness_preview(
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
    figsize: Sequence[float] = (18.0, 8.6),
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
    """Render Figure 3 from validated saved follow-up partial-t maps only."""
    if len(sources) != len(FIGURE_3_PANELS):
        raise ValueError("Figure 3 requires exactly three follow-up sources")
    output_dir.mkdir(parents=True, exist_ok=True)
    validated = [
        load_and_validate_followup(
            source, panel_spec=panel_spec, significance_threshold=significance_threshold
        )
        for source, panel_spec in zip(sources, FIGURE_3_PANELS, strict=True)
    ]
    reference_times = validated[0]["times_s"]
    reference_channels = validated[0]["channel_names"]
    for variant in validated[1:]:
        if not np.array_equal(variant["times_s"], reference_times):
            raise ValueError("Figure 3 sources have different time vectors")
        if variant["channel_names"] != reference_channels:
            raise ValueError("Figure 3 sources have different channel orders")
    selected_indices = select_nearest_time_indices(
        reference_times, requested_topomap_times_s
    )
    selected_times = reference_times[selected_indices]
    t_stack = np.stack([variant["partial_t"] for variant in validated])
    t_min, t_max = float(t_stack.min()), float(t_stack.max())
    padding = max(1e-12, 0.05 * (t_max - t_min))
    y_limits = (t_min - padding, t_max + padding)
    vlim_t = float(
        max(np.max(np.abs(variant["partial_t"][:, selected_indices])) for variant in validated)
    )
    plot_variants = [
        {**variant, "coefficient_uv": variant["partial_t"]} for variant in validated
    ]
    theme = apply_theme(theme_config)
    figure_paths, render_diagnostics = _plot_comparison(
        plot_variants,
        selected_indices=selected_indices,
        output_stem=output_dir / "figure_4_self_rate_model_robustness_partial_t_preview",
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
    for variant, panel_render in zip(validated, render_diagnostics["panels"], strict=True):
        if panel_render["significant_overlay_node_count"] != variant["significant_node_count"]:
            raise RuntimeError("Rendered highlighted samples differ from the saved mask")
        expected_markers = [
            int(variant["significance_mask"][:, index].sum())
            for index in selected_indices
        ]
        if panel_render["topomap_marker_counts"] != expected_markers:
            raise RuntimeError("Rendered topomap markers differ from the saved mask")

    arrays_path = output_dir / "figure_4_self_rate_model_robustness_partial_t_arrays.npz"
    np.savez_compressed(
        arrays_path,
        partial_t=t_stack,
        beta_v=np.stack([variant["beta_v"] for variant in validated]),
        p_map=np.stack([variant["p_map"] for variant in validated]),
        p_family=np.stack([variant["p_family"] for variant in validated]),
        significance_mask=np.stack([variant["significance_mask"] for variant in validated]),
        times_s=reference_times,
        channel_names=np.asarray(reference_channels, dtype="U"),
        analysis_keys=np.asarray([variant["key"] for variant in validated], dtype="U"),
        source_run_identities=np.asarray(
            [variant["run_identity"] for variant in validated], dtype="U"
        ),
        permutation_counts=np.asarray(
            [variant["permutation_count"] for variant in validated], dtype=int
        ),
        selected_topomap_indices=selected_indices,
        selected_topomap_times_s=selected_times,
    )
    values_path = output_dir / "figure_4_self_rate_model_robustness_partial_t_values.csv"
    rows = [
        {
            "panel": variant["panel"],
            "analysis": variant["key"],
            "channel": channel,
            "time_s": float(time_s),
            "partial_t": float(variant["partial_t"][channel_index, time_index]),
            "p_family": float(variant["p_family"][channel_index, time_index]),
            "tfce_family_significant": bool(
                variant["significance_mask"][channel_index, time_index]
            ),
        }
        for variant in validated
        for channel_index, channel in enumerate(reference_channels)
        for time_index, time_s in enumerate(reference_times)
    ]
    pd.DataFrame(rows).to_csv(values_path, index=False, lineterminator="\n", float_format="%.17g")
    count_text = ", ".join(
        f"panel {item['panel']} uses {int(item['permutation_count']):,} permutations"
        for item in validated
    )
    caption = (
        "Figure 4 model-specification robustness preview. Signed partial-t maps for the "
        "upcoming self-rate association are shown for (A) a model omitting upcoming utterance "
        "duration, (B) the within-speaker self-rate component from the within-between decomposition, "
        "and (C) the within-speaker upcoming-rate component after controls for previous self-rate "
        "and recent self-speech context. Thin translucent traces show all channel t values; thick "
        "opaque segments and light-gray-filled markers show samples surviving the saved family-corrected "
        "TFCE threshold (p ≤ .05) for that analysis. T values express association relative to uncertainty, "
        f"not effect magnitude. {count_text.capitalize()}. These are descriptive robustness checks and do not "
        "formally compare model specifications."
    )
    alt_text = (
        "Three vertically stacked signed partial-t joint plots show the self-rate association after omitting duration, "
        "within-between decomposition, and previous-speech controls. Each panel includes 64 spatially coloured "
        "traces, three topographies at identical pre-onset samples, and family-corrected significant segments "
        "and sensor markers. All panels use the same t scales; exact permutation counts are recorded in metadata."
    )
    caption_path = output_dir / "figure_4_self_rate_model_robustness_partial_t_caption.txt"
    alt_text_path = output_dir / "figure_4_self_rate_model_robustness_partial_t_alt_text.txt"
    _write_text_new(caption_path, caption + "\n")
    _write_text_new(alt_text_path, alt_text + "\n")
    metadata = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "figure": "Figure 4 self-rate model-specification robustness signed partial-t preview",
        "preview_only": True,
        "no_analysis_computation_performed": True,
        "sources": [
            {
                "panel": variant["panel"],
                "analysis": variant["key"],
                "purpose": variant["purpose"],
                "run_identity": variant["run_identity"],
                "manifest_path": str(variant["manifest_path"]),
                "maps_path": str(variant["maps_path"]),
                "summary_path": str(variant["summary_path"]),
                "checkpoint_path": str(variant["checkpoint_path"]),
                "tested_predictor": variant["expected_predictor"],
                "full_formula": variant["summary"]["full_formula"],
                "reduced_formula": variant["summary"]["reduced_formula"],
                "permutation_count": int(variant["permutation_count"]),
                "planned_permutation_count": int(variant["planned_permutation_count"]),
                "preliminary": bool(variant["preliminary"]),
                "minimum_within_map_tfce_family_corrected_p": variant["minimum_corrected_p"],
                "family_adjustment": variant["family_adjustment"],
                "significant_channel_time_nodes": variant["significant_node_count"],
                "validation": variant["validation"],
            }
            for variant in validated
        ],
        "plot": {
            "statistic": "signed partial t",
            "complete_time_window_s": {"start": -2.0, "end_exclusive": 0.0},
            "channel_count_per_panel": 64,
            "selected_topography_indices": selected_indices.tolist(),
            "selected_topography_times_s_exact": selected_times.tolist(),
            "selected_topography_time_labels_s": [f"{value:.3f}" for value in selected_times],
            "common_waveform_y_limits_partial_t": list(y_limits),
            "shared_symmetric_topography_vlim_partial_t": [-vlim_t, vlim_t],
            "montage": montage,
            "cmap": cmap,
            "thin_line_width": thin_line_width,
            "background_trace_alpha": background_trace_alpha,
            "significant_line_width": significant_line_width,
            "highlight_to_background_width_ratio": significant_line_width / thin_line_width,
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
                "no detrending",
                "no smoothing",
                "no clipping",
                "no normalization",
            ],
        },
        "validation": {
            "plotted_partial_t_matches_each_source_map": True,
            "plotted_masks_match_each_source_family_corrected_p_map": True,
            "common_time_and_channel_axes_verified": True,
            "render_diagnostics": render_diagnostics,
        },
        "caption": caption,
        "alt_text": alt_text,
        "git": _git_state(repository_root),
    }
    metadata_path = output_dir / "figure_4_self_rate_model_robustness_partial_t_metadata.json"
    _write_json_new(metadata_path, metadata)
    all_paths = [*figure_paths, arrays_path, values_path, caption_path, alt_text_path, metadata_path]
    return {
        "status": "success",
        "output_dir": str(output_dir),
        "outputs": [
            {"path": str(path), "sha256": _sha256(path), "size_bytes": path.stat().st_size}
            for path in all_paths
        ],
        "plot": metadata["plot"],
        "sources": metadata["sources"],
        "validation": metadata["validation"],
    }


def build_figure_s2_model_robustness_coefficient_preview(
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
    figsize: Sequence[float] = (18.0, 8.6),
    thin_line_width: float = 0.65,
    background_trace_alpha: float = 0.25,
    significant_line_width: float = 3.0,
    isolated_marker_size: float = 3.0,
    topomap_contours: int = 3,
    connector_color: str = "#B8BDC5",
    connector_line_width: float = 0.8,
    connector_alpha: float = 0.8,
    waveform_y_min_uv_per_sd: float = -1.0,
    theme_config: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Render Supplementary Figure S2 from saved beta maps without rescaling predictors."""
    if len(sources) != len(FIGURE_3_PANELS):
        raise ValueError("Supplementary Figure S2 requires exactly three follow-up sources")
    output_dir.mkdir(parents=True, exist_ok=True)
    validated = [
        load_and_validate_followup(
            source, panel_spec=panel_spec, significance_threshold=significance_threshold
        )
        for source, panel_spec in zip(sources, FIGURE_3_PANELS, strict=True)
    ]
    reference_times = validated[0]["times_s"]
    reference_channels = validated[0]["channel_names"]
    for variant in validated[1:]:
        if not np.array_equal(variant["times_s"], reference_times):
            raise ValueError("Supplementary Figure S2 sources have different time vectors")
        if variant["channel_names"] != reference_channels:
            raise ValueError("Supplementary Figure S2 sources have different channel orders")
    selected_indices = select_nearest_time_indices(
        reference_times, requested_topomap_times_s
    )
    selected_times = reference_times[selected_indices]
    coefficient_uv_per_sd = [variant["beta_v"] * 1e6 for variant in validated]
    coefficient_stack = np.stack(coefficient_uv_per_sd)
    coefficient_min, coefficient_max = (
        float(coefficient_stack.min()),
        float(coefficient_stack.max()),
    )
    padding = max(1e-12, 0.05 * (coefficient_max - coefficient_min))
    if float(waveform_y_min_uv_per_sd) >= coefficient_max:
        raise ValueError("S2 waveform lower limit must be below the largest coefficient")
    y_limits = (float(waveform_y_min_uv_per_sd), coefficient_max + padding)
    vlim_uv_per_sd = float(
        max(np.max(np.abs(values[:, selected_indices])) for values in coefficient_uv_per_sd)
    )
    plot_variants = [
        {**variant, "coefficient_uv": values}
        for variant, values in zip(validated, coefficient_uv_per_sd, strict=True)
    ]
    theme = apply_theme(theme_config)
    figure_paths, render_diagnostics = _plot_comparison(
        plot_variants,
        selected_indices=selected_indices,
        output_stem=output_dir / "figure_s2_self_rate_model_robustness_coefficient_preview",
        formats=formats,
        dpi=dpi,
        montage=montage,
        cmap=cmap,
        y_limits=y_limits,
        vlim_uv=vlim_uv_per_sd,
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
        axis_label="Coefficient (µV per SD)",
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
        require_full_waveform_y_range=False,
    )
    for variant, panel_render in zip(validated, render_diagnostics["panels"], strict=True):
        if panel_render["significant_overlay_node_count"] != variant["significant_node_count"]:
            raise RuntimeError("Rendered highlighted samples differ from the saved mask")
        expected_markers = [
            int(variant["significance_mask"][:, index].sum())
            for index in selected_indices
        ]
        if panel_render["topomap_marker_counts"] != expected_markers:
            raise RuntimeError("Rendered topomap markers differ from the saved mask")

    arrays_path = output_dir / "figure_s2_self_rate_model_robustness_coefficient_arrays.npz"
    np.savez_compressed(
        arrays_path,
        coefficient_uv_per_sd=coefficient_stack,
        saved_beta_v=np.stack([variant["beta_v"] for variant in validated]),
        partial_t=np.stack([variant["partial_t"] for variant in validated]),
        p_map=np.stack([variant["p_map"] for variant in validated]),
        p_family=np.stack([variant["p_family"] for variant in validated]),
        significance_mask=np.stack([variant["significance_mask"] for variant in validated]),
        times_s=reference_times,
        channel_names=np.asarray(reference_channels, dtype="U"),
        analysis_keys=np.asarray([variant["key"] for variant in validated], dtype="U"),
        source_run_identities=np.asarray(
            [variant["run_identity"] for variant in validated], dtype="U"
        ),
        permutation_counts=np.asarray(
            [variant["permutation_count"] for variant in validated], dtype=int
        ),
        selected_topomap_indices=selected_indices,
        selected_topomap_times_s=selected_times,
    )
    values_path = output_dir / "figure_s2_self_rate_model_robustness_coefficient_values.csv"
    rows = [
        {
            "panel": variant["panel"],
            "analysis": variant["key"],
            "channel": channel,
            "time_s": float(time_s),
            "saved_beta_v_per_sd": float(variant["beta_v"][channel_index, time_index]),
            "coefficient_uv_per_sd": float(values[channel_index, time_index]),
            "p_family": float(variant["p_family"][channel_index, time_index]),
            "tfce_family_significant": bool(
                variant["significance_mask"][channel_index, time_index]
            ),
        }
        for variant, values in zip(validated, coefficient_uv_per_sd, strict=True)
        for channel_index, channel in enumerate(reference_channels)
        for time_index, time_s in enumerate(reference_times)
    ]
    pd.DataFrame(rows).to_csv(values_path, index=False, lineterminator="\n", float_format="%.17g")
    count_text = ", ".join(
        f"panel {item['panel']} uses {int(item['permutation_count']):,} permutations"
        for item in validated
    )
    caption = (
        "Figure S2 model-specification robustness preview. Regression coefficients for the "
        "upcoming self-rate association are shown for (A) duration omitted, (B) the within-speaker "
        "rate component, and (C) the within-speaker upcoming-rate component after previous-speech "
        "controls. Coefficients are in µV per one saved pooled-SD increase in the tested predictor; "
        "the conversion is V to µV only, with no cross-model predictor rescaling. Thin translucent "
        "traces show all channel coefficients; thick opaque segments and light-gray-filled markers "
        "show samples surviving the saved family-corrected TFCE threshold (p ≤ .05) for that analysis. "
        f"{count_text.capitalize()}. These are descriptive robustness checks, not formal comparisons among model specifications."
    )
    alt_text = (
        "Three horizontal coefficient joint plots show the self-rate association after omitting duration, "
        "within-between decomposition, and previous-speech controls. Coefficients retain each model's "
        "saved pooled-SD predictor scaling and are displayed in microvolts. Each panel contains 64 traces, "
        "three pre-onset topographies, and family-corrected significant segments and sensor markers."
    )
    caption_path = output_dir / "figure_s2_self_rate_model_robustness_coefficient_caption.txt"
    alt_text_path = output_dir / "figure_s2_self_rate_model_robustness_coefficient_alt_text.txt"
    _write_text_new(caption_path, caption + "\n")
    _write_text_new(alt_text_path, alt_text + "\n")
    metadata = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "figure": "Supplementary Figure S2 self-rate model-specification robustness coefficient preview",
        "preview_only": True,
        "no_analysis_computation_performed": True,
        "coefficient_conversion": {
            "source_units": "volts per one saved pooled-SD increase in the tested predictor",
            "formula": "coefficient_display = beta_saved * 1e6",
            "display_units": "microvolts per one saved pooled-SD increase in the tested predictor",
            "predictor_scaling_unchanged": True,
        },
        "sources": [
            {
                "panel": variant["panel"],
                "analysis": variant["key"],
                "purpose": variant["purpose"],
                "run_identity": variant["run_identity"],
                "manifest_path": str(variant["manifest_path"]),
                "maps_path": str(variant["maps_path"]),
                "summary_path": str(variant["summary_path"]),
                "checkpoint_path": str(variant["checkpoint_path"]),
                "tested_predictor": variant["expected_predictor"],
                "full_formula": variant["summary"]["full_formula"],
                "reduced_formula": variant["summary"]["reduced_formula"],
                "permutation_count": int(variant["permutation_count"]),
                "planned_permutation_count": int(variant["planned_permutation_count"]),
                "preliminary": bool(variant["preliminary"]),
                "minimum_within_map_tfce_family_corrected_p": variant["minimum_corrected_p"],
                "family_adjustment": variant["family_adjustment"],
                "significant_channel_time_nodes": variant["significant_node_count"],
                "validation": variant["validation"],
            }
            for variant in validated
        ],
        "plot": {
            "statistic": "beta coefficient",
            "complete_time_window_s": {"start": -2.0, "end_exclusive": 0.0},
            "channel_count_per_panel": 64,
            "selected_topography_indices": selected_indices.tolist(),
            "selected_topography_times_s_exact": selected_times.tolist(),
            "selected_topography_time_labels_s": [f"{value:.3f}" for value in selected_times],
            "common_waveform_y_limits_uv_per_sd": list(y_limits),
            "complete_coefficient_data_range_uv_per_sd": [
                coefficient_min,
                coefficient_max,
            ],
            "waveform_display_y_min_uv_per_sd": float(waveform_y_min_uv_per_sd),
            "waveform_negative_range_display_cropped": True,
            "shared_symmetric_topography_vlim_uv_per_sd": [-vlim_uv_per_sd, vlim_uv_per_sd],
            "montage": montage,
            "cmap": cmap,
            "thin_line_width": thin_line_width,
            "background_trace_alpha": background_trace_alpha,
            "significant_line_width": significant_line_width,
            "highlight_to_background_width_ratio": significant_line_width / thin_line_width,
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
            "plotted_beta_matches_each_source_map": True,
            "plotted_masks_match_each_source_family_corrected_p_map": True,
            "common_time_and_channel_axes_verified": True,
            "render_diagnostics": render_diagnostics,
        },
        "caption": caption,
        "alt_text": alt_text,
        "git": _git_state(repository_root),
    }
    metadata_path = output_dir / "figure_s2_self_rate_model_robustness_coefficient_metadata.json"
    _write_json_new(metadata_path, metadata)
    all_paths = [*figure_paths, arrays_path, values_path, caption_path, alt_text_path, metadata_path]
    return {
        "status": "success",
        "output_dir": str(output_dir),
        "outputs": [
            {"path": str(path), "sha256": _sha256(path), "size_bytes": path.stat().st_size}
            for path in all_paths
        ],
        "plot": metadata["plot"],
        "sources": metadata["sources"],
        "validation": metadata["validation"],
    }
