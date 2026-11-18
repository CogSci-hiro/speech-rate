"""Release-v1 EEG figures assembled from validated saved results only."""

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
    VARIANTS,
    _git_state,
    _plot_comparison,
    _stable_load_npz,
    load_and_validate_variant,
)
from rate.viz.figure_2_self_rate import select_nearest_time_indices
from rate.viz.figure_3_model_robustness import (
    FIGURE_3_PANELS,
    load_and_validate_followup,
)
from rate.viz.theme import apply_theme, get_theme_color


FIGURE_4_TITLES = (
    "Early-baseline correction",
    "Pre-onset detrending",
    "Duration omitted",
    "Within–between decomposition",
    "Previous-speech controls",
    "Partner-speech-overlap adjusted",
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _recorded_outputs(manifest: Mapping[str, Any]) -> dict[Path, str]:
    records: dict[Path, str] = {}
    for item in manifest.get("outputs") or []:
        raw = item.get("canonical_path") or item.get("path")
        digest = item.get("sha256")
        if raw and digest:
            records[Path(str(raw)).resolve()] = str(digest)
    return records


def _require_hash(path: Path, records: Mapping[Path, str]) -> str:
    observed = _sha256(path)
    expected = records.get(path.resolve())
    if expected is None:
        relocated = [digest for recorded, digest in records.items() if recorded.name == path.name]
        if len(relocated) == 1:
            expected = relocated[0]
    if expected is None or observed != expected:
        raise ValueError(f"Saved-output hash mismatch or missing record: {path}")
    return observed


def _scaling_from_manifest(
    manifest: Mapping[str, Any], *, tested_predictor: str
) -> tuple[float, str]:
    audit = manifest.get("design_audit") or {}
    scaling = audit.get("scaling") or {}
    variables = scaling.get("variables") or scaling
    record = variables.get(tested_predictor) or {}
    sd = float(record.get("standard_deviation", np.nan))
    units = str(record.get("source_units") or "syllables_per_second")
    if not np.isfinite(sd) or sd <= 0.0 or units != "syllables_per_second":
        raise ValueError(
            f"Missing syllables/s scaling for tested predictor {tested_predictor}"
        )
    return sd, units


def load_and_validate_occupancy(source: Mapping[str, Any]) -> dict[str, Any]:
    """Validate the exact 1,000-permutation occupancy sensitivity milestone."""
    manifest_path = Path(source["manifest_path"]).resolve()
    maps_path = Path(source["maps_path"]).resolve()
    summary_path = Path(source["summary_path"]).resolve()
    checkpoint_path = Path(source["checkpoint_path"]).resolve()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    lifecycle = manifest.get("lifecycle") or {}
    if lifecycle.get("status") != "success" or not bool(lifecycle.get("complete")):
        raise ValueError("Occupancy extension manifest is not complete and successful")
    if manifest.get("analysis") != "self_rate_partner_speech_occupancy":
        raise ValueError("Unexpected occupancy analysis identity")
    if int(summary.get("completed_permutations") or 0) != 1_000:
        raise ValueError("Occupancy release source is not exactly 1,000 permutations")
    records = _recorded_outputs(manifest)
    maps_sha = _require_hash(maps_path, records)
    summary_sha = _require_hash(summary_path, records)
    checkpoint_sha_manifest = _require_hash(checkpoint_path, records)
    with np.load(maps_path, allow_pickle=False) as archive:
        arrays = {name: np.asarray(archive[name]) for name in archive.files}
    required = {
        "beta_v",
        "partial_t",
        "p_map",
        "times_s",
        "channel_names",
    }
    if not required.issubset(arrays):
        raise ValueError(f"Occupancy map arrays missing: {sorted(required - arrays.keys())}")
    for name in ("beta_v", "partial_t", "p_map"):
        values = np.asarray(arrays[name], dtype=float)
        if values.shape != (EXPECTED_CHANNELS, EXPECTED_TIMES) or not np.isfinite(values).all():
            raise ValueError(f"Invalid occupancy {name} map")
        if (summary.get("map_hashes") or {}).get(name) != numeric_array_hash(values):
            raise ValueError(f"Occupancy numeric hash mismatch for {name}")
    times_s = np.asarray(arrays["times_s"], dtype=float)
    channels = [str(value) for value in np.asarray(arrays["channel_names"]).tolist()]
    if not np.array_equal(times_s, EXPECTED_TIME_VECTOR):
        raise ValueError("Occupancy time vector differs from the release grid")
    if len(channels) != EXPECTED_CHANNELS or len(set(channels)) != EXPECTED_CHANNELS:
        raise ValueError("Occupancy channel order is invalid")
    corrected_p = np.asarray(arrays["p_map"], dtype=float)
    mask = corrected_p <= 0.05
    if int(mask.sum()) != int(summary.get("nodes_p_map_at_0_05") or -1):
        raise ValueError("Occupancy corrected mask differs from summary")
    checkpoint, checkpoint_sha = _stable_load_npz(checkpoint_path)
    completed = int(np.asarray(checkpoint["completed_permutations"]).item())
    maxima = np.asarray(checkpoint["null_maxima"], dtype=float)
    if completed != 1_000 or not np.isfinite(maxima[:1_000]).all():
        raise ValueError("Occupancy checkpoint is not the exact completed release milestone")
    if np.isfinite(maxima[1_000:]).any():
        raise ValueError("Occupancy checkpoint contains computed values beyond 1,000")
    prefix_hash = numeric_array_hash(maxima[:1_000])
    if prefix_hash != (summary.get("map_hashes") or {}).get("null_maxima"):
        raise ValueError("Occupancy checkpoint prefix differs from summary")
    schedule = str(np.asarray(checkpoint["schedule_sha256"]).item())
    if schedule != str(summary.get("schedule_sha256")):
        raise ValueError("Occupancy checkpoint schedule differs from summary")
    sd, units = _scaling_from_manifest(manifest, tested_predictor="self_rate")
    return {
        "key": "partner_speech_occupancy",
        "analysis": "self_rate_partner_speech_occupancy",
        "run_identity": str(manifest.get("run_identity") or source.get("run_identity")),
        "manifest": manifest,
        "manifest_path": manifest_path,
        "maps_path": maps_path,
        "summary_path": summary_path,
        "checkpoint_path": checkpoint_path,
        "permutation_count": 1_000,
        "beta_v": np.asarray(arrays["beta_v"], dtype=float),
        "partial_t": np.asarray(arrays["partial_t"], dtype=float),
        "corrected_p": corrected_p,
        "significance_mask": mask,
        "times_s": times_s,
        "channel_names": channels,
        "tested_predictor": "self_rate",
        "predictor_sd": sd,
        "predictor_source_units": units,
        "minimum_corrected_p": float(corrected_p.min()),
        "significant_node_count": int(mask.sum()),
        "correction_family": "within-map two-sided TFCE",
        "validation": {
            "manifest_success_complete": True,
            "maps_sha256": maps_sha,
            "summary_sha256": summary_sha,
            "checkpoint_manifest_sha256": checkpoint_sha_manifest,
            "checkpoint_snapshot_sha256": checkpoint_sha,
            "checkpoint_prefix_sha256": prefix_hash,
            "schedule_sha256": schedule,
            "channel_order_sha256": channel_order_hash(channels),
            "time_vector_sha256": numeric_array_hash(times_s),
        },
    }


def _normalise_preprocessing(source: Mapping[str, Any], spec: Mapping[str, Any]) -> dict[str, Any]:
    item = load_and_validate_variant(
        source,
        expected_variant=str(spec["preprocessing_variant"]),
        significance_threshold=0.05,
    )
    item["key"] = str(spec["key"])
    return {
        **item,
        "tested_predictor": "self_rate",
        "predictor_sd": float(item["self_rate_sd"]),
        "predictor_source_units": "syllables_per_second",
        "correction_family": "within-map two-sided TFCE",
    }


def _normalise_followup(source: Mapping[str, Any], spec: Mapping[str, Any]) -> dict[str, Any]:
    item = load_and_validate_followup(source, panel_spec=spec, significance_threshold=0.05)
    predictor = str(spec["expected_predictor"])
    sd, units = _scaling_from_manifest(item["manifest"], tested_predictor=predictor)
    return {
        **item,
        "corrected_p": np.asarray(item["p_family"], dtype=float),
        "tested_predictor": predictor,
        "predictor_sd": sd,
        "predictor_source_units": units,
        "correction_family": str(spec["family_adjustment"]),
    }


def validate_release_sources(
    *,
    preprocessing_sources: Sequence[Mapping[str, Any]],
    followup_sources: Sequence[Mapping[str, Any]],
    occupancy_source: Mapping[str, Any],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    if len(preprocessing_sources) != 3 or len(followup_sources) != 3:
        raise ValueError("Release validation requires three preprocessing and three follow-up sources")
    prep = [
        _normalise_preprocessing(source, spec)
        for source, spec in zip(preprocessing_sources, VARIANTS, strict=True)
    ]
    followups = [
        _normalise_followup(source, spec)
        for source, spec in zip(followup_sources, FIGURE_3_PANELS, strict=True)
    ]
    occupancy = load_and_validate_occupancy(occupancy_source)
    primary = prep[0]
    panels = [prep[1], prep[2], *followups, occupancy]
    if int(primary["permutation_count"]) != 5_000:
        raise ValueError("Primary release source is not exactly 5,000 permutations")
    if any(int(item["permutation_count"]) != 1_000 for item in panels):
        raise ValueError("Every Figure 4/S2 release source must use exactly 1,000 permutations")
    reference_times = primary["times_s"]
    reference_channels = primary["channel_names"]
    for item in panels:
        if not np.array_equal(item["times_s"], reference_times):
            raise ValueError("Release source time axes differ")
        if item["channel_names"] != reference_channels:
            raise ValueError("Release source channel orders differ")
    for panel, title, item in zip("ABCDEF", FIGURE_4_TITLES, panels, strict=True):
        item["panel"] = panel
        item["title"] = title
    primary["panel"] = "A"
    primary["title"] = "Primary: no epoch correction"
    return primary, panels


def _render(
    variants: Sequence[Mapping[str, Any]],
    *,
    statistic_key: str,
    output_dir: Path,
    stem: str,
    axis_label: str,
    formats: Sequence[str],
    dpi: int,
    figsize: Sequence[float],
    grid: tuple[int, int],
    show_titles: bool,
    theme_config: Mapping[str, Any] | None,
) -> tuple[list[Path], dict[str, Any], np.ndarray, tuple[float, float], float]:
    output_dir.mkdir(parents=True, exist_ok=False)
    times = np.asarray(variants[0]["times_s"], dtype=float)
    selected = select_nearest_time_indices(times, (-0.900, -0.650, -0.422))
    values = [np.asarray(item[statistic_key], dtype=float) for item in variants]
    stack = np.stack(values)
    minimum, maximum = float(stack.min()), float(stack.max())
    padding = max(1e-12, 0.05 * (maximum - minimum))
    limits = (minimum - padding, maximum + padding)
    vlim = max(float(np.max(np.abs(value[:, selected]))) for value in values)
    plot_items = [
        {**dict(item), "coefficient_uv": value}
        for item, value in zip(variants, values, strict=True)
    ]
    theme = apply_theme(theme_config)
    paths, diagnostics = _plot_comparison(
        plot_items,
        selected_indices=selected,
        output_stem=output_dir / stem,
        formats=formats,
        dpi=dpi,
        montage="biosemi64",
        cmap="RdBu_r",
        y_limits=limits,
        vlim_uv=vlim,
        figsize=(float(figsize[0]), float(figsize[1])),
        thin_line_width=0.65,
        background_trace_alpha=0.25,
        significant_line_width=3.0,
        isolated_marker_size=4.0,
        topomap_marker_size=18.0,
        topomap_contours=3,
        connector_color="#B8BDC5",
        connector_line_width=1.6,
        connector_alpha=0.8,
        reference_color=get_theme_color("reference", theme),
        axis_label=axis_label,
        show_secondary_titles=False,
        topomap_marker_facecolor="#4B5563",
        topomap_marker_edgecolor="#FFF8E7",
        topomap_marker_edgewidth=1.5,
        show_topomap_time_guides=True,
        waveform_axis_fontsize_scale=1.4,
        panel_title_fontsize_scale=1.35,
        topomap_time_label_fontsize_scale=1.35,
        colorbar_fontsize_scale=1.35,
        colorbar_height_fraction=1.0 / 3.0,
        wrap_panel_titles=False,
        compact_title_to_topomap_spacing=False,
        require_full_waveform_y_range=True,
        panel_grid_shape=grid,
        show_panel_titles=show_titles,
        shared_x_axis_by_row=False,
        time_unit="ms",
        panel_grid_hspace_override=0.35 if show_titles and grid[0] > 1 else None,
    )
    for item, diag in zip(variants, diagnostics["panels"], strict=True):
        if diag["significant_overlay_node_count"] != int(item["significance_mask"].sum()):
            raise RuntimeError("Rendered highlighted samples differ from the saved mask")
        expected = [int(item["significance_mask"][:, index].sum()) for index in selected]
        if diag["topomap_marker_counts"] != expected:
            raise RuntimeError("Rendered topography markers differ from the saved mask")
        if not diag["coefficient_data_range_fully_visible"]:
            raise RuntimeError("Rendered data range is clipped")
    return paths, diagnostics, selected, limits, vlim


def _source_record(item: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "panel": item["panel"],
        "title": item["title"],
        "analysis": item.get("analysis") or item.get("key"),
        "run_identity": item["run_identity"],
        "manifest_path": str(item["manifest_path"]),
        "manifest_sha256": _sha256(Path(item["manifest_path"])),
        "maps_path": str(item["maps_path"]),
        "maps_sha256": _sha256(Path(item["maps_path"])),
        "summary_path": str(item["summary_path"]),
        "summary_sha256": _sha256(Path(item["summary_path"])),
        "checkpoint_path": str(item["checkpoint_path"]),
        "checkpoint_sha256": _sha256(Path(item["checkpoint_path"])),
        "permutation_count": int(item["permutation_count"]),
        "tested_predictor": item["tested_predictor"],
        "tested_predictor_sd": float(item["predictor_sd"]),
        "tested_predictor_source_units": item["predictor_source_units"],
        "coefficient_display_conversion": "beta_v * 1e6 / tested_predictor_sd",
        "minimum_corrected_p": float(item["minimum_corrected_p"]),
        "significant_channel_time_nodes": int(item["significant_node_count"]),
        "correction_family": item["correction_family"],
        "validation": item["validation"],
    }


def _write_bundle(
    *,
    output_dir: Path,
    stem: str,
    variants: Sequence[Mapping[str, Any]],
    statistic_key: str,
    paths: Sequence[Path],
    diagnostics: Mapping[str, Any],
    selected: np.ndarray,
    limits: tuple[float, float],
    vlim: float,
    caption: str,
    alt_text: str,
    repository_root: Path,
) -> dict[str, Any]:
    arrays_path = output_dir / f"{stem}_arrays.npz"
    np.savez_compressed(
        arrays_path,
        plotted_values=np.stack([item[statistic_key] for item in variants]),
        saved_beta_v=np.stack([item["beta_v"] for item in variants]),
        partial_t=np.stack([item["partial_t"] for item in variants]),
        corrected_p=np.stack([item["corrected_p"] for item in variants]),
        significance_mask=np.stack([item["significance_mask"] for item in variants]),
        times_s=variants[0]["times_s"],
        channel_names=np.asarray(variants[0]["channel_names"], dtype="U"),
        permutation_counts=np.asarray([item["permutation_count"] for item in variants]),
        tested_predictor_sds=np.asarray([item["predictor_sd"] for item in variants]),
        selected_topography_indices=selected,
        selected_topography_times_s=variants[0]["times_s"][selected],
    )
    values_path = output_dir / f"{stem}_values.csv"
    rows = []
    for item in variants:
        for channel_index, channel in enumerate(item["channel_names"]):
            for time_index, time_s in enumerate(item["times_s"]):
                rows.append(
                    {
                        "panel": item["panel"],
                        "analysis": item.get("analysis") or item.get("key"),
                        "channel": channel,
                        "time_s": float(time_s),
                        "plotted_value": float(item[statistic_key][channel_index, time_index]),
                        "corrected_p": float(item["corrected_p"][channel_index, time_index]),
                        "significant": bool(item["significance_mask"][channel_index, time_index]),
                    }
                )
    pd.DataFrame(rows).to_csv(values_path, index=False, lineterminator="\n", float_format="%.17g")
    caption_path = output_dir / f"{stem}_caption.txt"
    alt_path = output_dir / f"{stem}_alt_text.txt"
    caption_path.write_text(caption.rstrip() + "\n", encoding="utf-8")
    alt_path.write_text(alt_text.rstrip() + "\n", encoding="utf-8")
    metadata = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "release": "v1 candidate",
        "saved_results_only": True,
        "analysis_computation_performed": False,
        "statistic": statistic_key,
        "sources": [_source_record(item) for item in variants],
        "plot": {
            "complete_time_window_s": {"start": -2.0, "end_exclusive": 0.0},
            "selected_topography_indices": selected.tolist(),
            "selected_topography_times_s": variants[0]["times_s"][selected].tolist(),
            "waveform_limits": list(limits),
            "symmetric_topography_limits": [-vlim, vlim],
            "render_diagnostics": diagnostics,
        },
        "caption": caption,
        "alt_text": alt_text,
        "repository_git": _git_state(repository_root),
    }
    metadata_path = output_dir / f"{stem}_metadata.json"
    metadata_path.write_text(
        json.dumps(metadata, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    outputs = [*paths, arrays_path, values_path, caption_path, alt_path, metadata_path]
    return {
        "metadata_path": str(metadata_path),
        "outputs": [
            {"path": str(path), "sha256": _sha256(path), "size_bytes": path.stat().st_size}
            for path in outputs
        ],
        "sources": metadata["sources"],
    }


def build_release_v1_eeg_figures(
    *,
    primary: Mapping[str, Any],
    figure_4_panels: Sequence[Mapping[str, Any]],
    output_root: Path,
    repository_root: Path,
    formats: Sequence[str] = ("png", "pdf", "svg"),
    dpi: int = 200,
    theme_config: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Render Figure 4, S1, and S2 without fitting models or running permutations."""
    output_root = Path(output_root).resolve()
    output_root.mkdir(parents=True, exist_ok=False)

    fig4_paths, fig4_diag, fig4_sel, fig4_limits, fig4_vlim = _render(
        figure_4_panels,
        statistic_key="partial_t",
        output_dir=output_root / "figure_4",
        stem="figure_4_self_rate_robustness_partial_t",
        axis_label="Partial t",
        formats=formats,
        dpi=dpi,
        figsize=(24.0, 14.0),
        grid=(2, 3),
        show_titles=True,
        theme_config=theme_config,
    )
    fig4_caption = (
        "Figure 4. Robustness of pre-onset self-rate associations across preprocessing variants and model specifications. "
        "Signed partial-t maps show (A) early-baseline correction, (B) pre-onset detrending, (C) duration omitted, "
        "(D) within–between decomposition, (E) previous-speech controls, and (F) partner-speech-overlap adjustment. "
        "All panels use exactly 1,000 permutations. Highlighted samples and marked sensors survive the corresponding "
        "saved two-sided TFCE correction at p ≤ .05; panels D and E additionally use their saved two-test family correction. "
        "Differences between panels are descriptive, not formal cross-model tests."
    )
    fig4 = _write_bundle(
        output_dir=output_root / "figure_4", stem="figure_4_self_rate_robustness_partial_t",
        variants=figure_4_panels, statistic_key="partial_t", paths=fig4_paths,
        diagnostics=fig4_diag, selected=fig4_sel, limits=fig4_limits, vlim=fig4_vlim,
        caption=fig4_caption,
        alt_text="Six signed partial-t joint plots in a two-by-three grid, each based on exactly 1,000 permutations.",
        repository_root=repository_root,
    )

    primary_coefficient = np.asarray(primary["beta_v"], dtype=float) * 1e6 / float(primary["predictor_sd"])
    primary_item = {**dict(primary), "coefficient_uv_per_syllable_per_second": primary_coefficient}
    s1_paths, s1_diag, s1_sel, s1_limits, s1_vlim = _render(
        [primary_item],
        statistic_key="coefficient_uv_per_syllable_per_second",
        output_dir=output_root / "figure_s1",
        stem="figure_s1_primary_self_rate_coefficient",
        axis_label="Coefficient\n(µV per syllable/s)",
        formats=formats,
        dpi=dpi,
        figsize=(12.0, 7.5),
        grid=(1, 1),
        show_titles=False,
        theme_config=theme_config,
    )
    s1_caption = (
        "Figure S1. Pre-onset self-rate coefficient in the primary analysis, expressed as µV per 1 syllable/s increase "
        "in self-articulation rate. The conversion uses the saved self-rate SD (1.5327869098 syllables/s). "
        "Highlighted samples use the saved 5,000-permutation two-sided TFCE-corrected mask."
    )
    s1 = _write_bundle(
        output_dir=output_root / "figure_s1", stem="figure_s1_primary_self_rate_coefficient",
        variants=[primary_item], statistic_key="coefficient_uv_per_syllable_per_second", paths=s1_paths,
        diagnostics=s1_diag, selected=s1_sel, limits=s1_limits, vlim=s1_vlim,
        caption=s1_caption,
        alt_text="One coefficient joint plot for the 5,000-permutation primary self-rate analysis.",
        repository_root=repository_root,
    )

    coefficient_panels = [
        {
            **dict(item),
            "coefficient_uv_per_syllable_per_second": np.asarray(item["beta_v"], dtype=float)
            * 1e6
            / float(item["predictor_sd"]),
        }
        for item in figure_4_panels
    ]
    s2_paths, s2_diag, s2_sel, s2_limits, s2_vlim = _render(
        coefficient_panels,
        statistic_key="coefficient_uv_per_syllable_per_second",
        output_dir=output_root / "figure_s2",
        stem="figure_s2_self_rate_robustness_coefficients",
        axis_label="Coefficient\n(µV per syllable/s)",
        formats=formats,
        dpi=dpi,
        figsize=(24.0, 14.0),
        grid=(2, 3),
        show_titles=True,
        theme_config=theme_config,
    )
    s2_caption = (
        "Figure S2. Coefficient maps corresponding to Figure 4, expressed as µV per 1 syllable/s increase in the tested "
        "self-rate predictor. Each panel uses its own saved predictor SD: pooled self-rate for A–C and F, and the "
        "analysis-specific within-speaker self-rate SD for D and E. All panels use exactly 1,000 permutations and their "
        "own saved corrected masks; D and E include the saved two-test family correction."
    )
    s2 = _write_bundle(
        output_dir=output_root / "figure_s2", stem="figure_s2_self_rate_robustness_coefficients",
        variants=coefficient_panels, statistic_key="coefficient_uv_per_syllable_per_second", paths=s2_paths,
        diagnostics=s2_diag, selected=s2_sel, limits=s2_limits, vlim=s2_vlim,
        caption=s2_caption,
        alt_text="Six coefficient joint plots matching Figure 4; every panel uses exactly 1,000 permutations and its actual tested-predictor SD.",
        repository_root=repository_root,
    )

    manifest = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "release": "v1 candidate",
        "figures": {"figure_4": fig4, "figure_s1": s1, "figure_s2": s2},
        "validation": {
            "primary_permutations": 5_000,
            "figure_4_and_s2_permutations": [int(item["permutation_count"]) for item in figure_4_panels],
            "figure_4_and_s2_all_exactly_1000": True,
            "coefficient_units": "microvolts_per_1_syllable_per_second",
            "actual_tested_predictor_sd_used_per_panel": [float(item["predictor_sd"]) for item in figure_4_panels],
            "analysis_computation_performed": False,
        },
    }
    manifest_path = output_root / "release_v1_figure_manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    manifest["manifest_path"] = str(manifest_path)
    manifest["manifest_sha256"] = _sha256(manifest_path)
    return manifest
