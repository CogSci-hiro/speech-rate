"""Shared joint-plot helpers for topographic weight maps."""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any, Mapping, Sequence

import matplotlib
import numpy as np

matplotlib.use("Agg")

from matplotlib import pyplot as plt
from matplotlib.collections import Collection, LineCollection, PathCollection, QuadMesh
from matplotlib.contour import QuadContourSet
from matplotlib.patches import ConnectionPatch


def _infer_sfreq(times: np.ndarray) -> float:
    """Infer a sampling frequency from a 1D time vector."""
    if times.ndim != 1:
        raise ValueError("times must be a 1D array")
    if times.size < 2:
        return 1.0
    deltas = np.diff(times.astype(float))
    finite = deltas[np.isfinite(deltas)]
    if finite.size == 0:
        return 1.0
    delta = float(np.median(finite))
    if delta <= 0:
        return 1.0
    return 1.0 / delta


def sanitize_token(value: str) -> str:
    token = re.sub(r"[^a-zA-Z0-9_.-]+", "_", str(value).strip()).strip("._-")
    return token or "item"


def _extract_overlapping_channels(message: str) -> list[str]:
    lines = [line.strip() for line in str(message).splitlines() if line.strip()]
    if not lines:
        return []
    channel_line = lines[-1]
    return [name.strip() for name in channel_line.split(",") if name.strip()]


def _dash_pattern_has_no_positive_lengths(style: object) -> bool:
    """Return whether a Matplotlib linestyle payload resolves to an invalid dash list."""
    if isinstance(style, tuple) and len(style) == 2:
        _, dash_pattern = style
        if dash_pattern is None:
            return False
        try:
            dash_values = tuple(float(value) for value in dash_pattern)
        except TypeError:
            return False
        return bool(dash_values) and not any(value > 0.0 for value in dash_values)
    if isinstance(style, (list, tuple)):
        return any(_dash_pattern_has_no_positive_lengths(item) for item in style)
    return False


def _normalise_invalid_collection_linestyles(figure) -> None:
    """Coerce zero-length contour dash patterns to solid before vector export."""
    for axis in figure.axes:
        for collection in axis.collections:
            if not isinstance(collection, Collection):
                continue
            get_linestyle = getattr(collection, "get_linestyle", None)
            set_linestyle = getattr(collection, "set_linestyle", None)
            if get_linestyle is None or set_linestyle is None:
                continue
            try:
                linestyle = get_linestyle()
            except Exception:
                continue
            if _dash_pattern_has_no_positive_lengths(linestyle):
                set_linestyle("solid")


def _ensure_visible_topomap_contours(figure, *, line_width: float = 0.75) -> None:
    """Restore contour strokes when MNE creates them with zero-width lines."""
    for axis in figure.axes:
        for collection in axis.collections:
            if isinstance(collection, QuadContourSet):
                collection.set_linewidths(float(line_width))
                collection.set_linestyle("solid")
                collection.set_edgecolor("k")


def _style_butterfly_axis_lines(figure, *, n_times: int, line_width: float) -> None:
    """Only thicken the main time-series traces, not topomap outlines or mask joins."""
    for axis in figure.axes:
        if not axis.lines:
            continue
        if not any(len(np.asarray(line.get_xdata())) == int(n_times) for line in axis.lines):
            continue
        for line in axis.lines:
            line.set_linewidth(float(line_width))


def _remove_spatial_colors_inset_axis(figure, *, n_times: int) -> None:
    """Remove MNE's small sensor-color inset while preserving colored butterfly traces."""
    for axis in tuple(figure.axes):
        has_time_series = any(len(np.asarray(line.get_xdata())) == int(n_times) for line in axis.lines)
        if has_time_series:
            continue
        if axis.images:
            continue
        if any(isinstance(collection, (LineCollection, QuadMesh)) for collection in axis.collections):
            continue
        if any(isinstance(collection, PathCollection) for collection in axis.collections):
            figure.delaxes(axis)


def _pick_peak_indices(score: np.ndarray, *, n_peaks: int, min_separation: int) -> list[int]:
    ranking = np.argsort(np.asarray(score, dtype=float))[::-1]
    peaks: list[int] = []
    for index in ranking:
        if not np.isfinite(score[index]):
            continue
        if any(abs(int(index) - existing) < min_separation for existing in peaks):
            continue
        peaks.append(int(index))
        if len(peaks) >= n_peaks:
            break
    return sorted(peaks)


def _resolve_joint_times(
    beta_map: np.ndarray,
    time_array: np.ndarray,
    *,
    joint_times: str | Sequence[float],
    significance_mask: np.ndarray | None = None,
) -> np.ndarray:
    if isinstance(joint_times, str) and joint_times != "peaks":
        raise ValueError(f"Unsupported joint_times mode: {joint_times}")
    if not isinstance(joint_times, str):
        return np.asarray(joint_times, dtype=float)

    score = np.nanmax(np.abs(np.asarray(beta_map, dtype=float)), axis=0)
    if significance_mask is not None:
        significant_times = np.any(np.asarray(significance_mask, dtype=bool), axis=0)
        if np.any(significant_times):
            score = np.where(significant_times, score, -np.inf)
    min_separation = max(1, int(round(time_array.shape[0] / 10.0)))
    peak_indices = _pick_peak_indices(score, n_peaks=3, min_separation=min_separation)
    if not peak_indices:
        fallback = np.linspace(0, max(0, time_array.shape[0] - 1), num=min(3, time_array.shape[0]), dtype=int)
        peak_indices = sorted({int(index) for index in fallback.tolist()})
    return time_array[np.asarray(peak_indices, dtype=int)]


def _contiguous_true_spans(mask: np.ndarray, time_array: np.ndarray) -> list[tuple[float, float]]:
    boolean_mask = np.asarray(mask, dtype=bool)
    if boolean_mask.ndim != 1 or boolean_mask.shape[0] != time_array.shape[0]:
        raise ValueError("mask must be a 1D boolean array aligned to time_array")
    if not np.any(boolean_mask):
        return []

    if time_array.shape[0] > 1:
        finite_deltas = np.diff(np.asarray(time_array, dtype=float))
        finite_deltas = finite_deltas[np.isfinite(finite_deltas) & (finite_deltas > 0)]
        half_step = float(np.median(finite_deltas)) / 2.0 if finite_deltas.size else 0.0
    else:
        half_step = 0.0

    spans: list[tuple[float, float]] = []
    start_index: int | None = None
    for index, flag in enumerate(boolean_mask):
        if flag and start_index is None:
            start_index = index
        if not flag and start_index is not None:
            spans.append((float(time_array[start_index]) - half_step, float(time_array[index - 1]) + half_step))
            start_index = None
    if start_index is not None:
        spans.append((float(time_array[start_index]) - half_step, float(time_array[-1]) + half_step))
    return spans


def _isolated_true_indices(mask: np.ndarray) -> np.ndarray:
    """Return true samples that have no true neighbour on either side."""
    boolean_mask = np.asarray(mask, dtype=bool)
    if boolean_mask.ndim != 1:
        raise ValueError("mask must be a 1D boolean array")
    previous = np.r_[False, boolean_mask[:-1]]
    following = np.r_[boolean_mask[1:], False]
    return np.flatnonzero(boolean_mask & ~previous & ~following)


def _simplify_joint_connectors(
    figure,
    *,
    butterfly_axis,
    selected_times: np.ndarray,
    color: str,
    line_width: float,
    alpha: float,
) -> dict[str, int]:
    """Remove in-axis time lines while retaining MNE's external map links."""
    removed_vertical_lines = 0
    for line in tuple(butterfly_axis.lines):
        xdata = np.asarray(line.get_xdata(), dtype=float)
        ydata = np.asarray(line.get_ydata(), dtype=float)
        if xdata.size != 2 or ydata.size != 2:
            continue
        if not np.allclose(xdata, xdata[0], rtol=0.0, atol=1e-12):
            continue
        if not np.any(np.isclose(xdata[0], selected_times, rtol=0.0, atol=1e-12)):
            continue
        if not np.allclose(ydata, [0.0, 1.0], rtol=0.0, atol=1e-12):
            continue
        line.remove()
        removed_vertical_lines += 1

    external_connectors = [
        artist for artist in figure.artists if isinstance(artist, ConnectionPatch)
    ]
    for connector in external_connectors:
        connector.set_color(color)
        connector.set_linewidth(float(line_width))
        connector.set_alpha(float(alpha))
        connector.set_zorder(0)
        connector.set_clip_on(False)
    return {
        "removed_vertical_connector_count": removed_vertical_lines,
        "external_connector_count": len(external_connectors),
    }


def plot_tfce_coefficient_joint(
    coefficient_map_uv: np.ndarray,
    *,
    times: np.ndarray,
    channel_names: Sequence[str],
    significance_mask: np.ndarray,
    joint_times: Sequence[float],
    output_stem: Path,
    title: str = "Self-rate coefficients (64 channels)",
    formats: Sequence[str] = ("png", "pdf"),
    dpi: int = 300,
    montage: str = "biosemi64",
    cmap: str = "RdBu_r",
    vlim_uv: float | None = None,
    thin_line_width: float = 0.65,
    background_trace_alpha: float = 0.25,
    significant_line_width: float = 1.5,
    isolated_marker_size: float = 3.0,
    topomap_contours: int = 3,
    connector_color: str = "#B8BDC5",
    connector_line_width: float = 0.8,
    connector_alpha: float = 0.8,
    reference_color: str = "#6B7280",
    mask_params: Mapping[str, Any] | None = None,
) -> tuple[list[Path], dict[str, Any]]:
    """Render an MNE joint plot of coefficients with sample-specific TFCE emphasis.

    ``coefficient_map_uv`` is already in display units. It is converted back to
    volts only for the MNE container so MNE's EEG scaling reproduces the input
    values on the butterfly axis and topographies.
    """
    os.environ.setdefault("NUMBA_DISABLE_JIT", "1")
    os.environ.setdefault("MNE_DONTWRITE_HOME", "true")
    import mne

    coefficient_array = np.asarray(coefficient_map_uv, dtype=float)
    time_array = np.asarray(times, dtype=float)
    significance_array = np.asarray(significance_mask, dtype=bool)
    selected_times = np.asarray(joint_times, dtype=float)
    channel_list = [str(name) for name in channel_names]
    if coefficient_array.ndim != 2:
        raise ValueError("coefficient_map_uv must have shape (n_channels, n_times)")
    if coefficient_array.shape != significance_array.shape:
        raise ValueError("significance_mask must match coefficient_map_uv")
    if coefficient_array.shape != (len(channel_list), time_array.size):
        raise ValueError("coefficient map axes must match channel_names and times")
    if not np.isfinite(coefficient_array).all():
        raise ValueError("coefficient_map_uv contains non-finite values")
    if selected_times.ndim != 1 or selected_times.size == 0:
        raise ValueError("joint_times must be a non-empty one-dimensional sequence")
    if len(set(channel_list)) != len(channel_list):
        raise ValueError("channel_names must be unique")

    selected_indices = np.asarray(
        [int(np.argmin(np.abs(time_array - value))) for value in selected_times],
        dtype=int,
    )
    if not np.allclose(
        time_array[selected_indices], selected_times, rtol=0.0, atol=1e-12
    ):
        raise ValueError("joint_times must be exact samples in times")
    if vlim_uv is None:
        vlim_uv = float(np.max(np.abs(coefficient_array[:, selected_indices])))
    if not np.isfinite(vlim_uv) or float(vlim_uv) <= 0.0:
        raise ValueError("vlim_uv must be a finite positive value")
    if not 0.0 <= float(background_trace_alpha) <= 1.0:
        raise ValueError("background_trace_alpha must be between zero and one")
    if int(topomap_contours) < 0:
        raise ValueError("topomap_contours must be non-negative")

    info = mne.create_info(
        channel_list,
        sfreq=_infer_sfreq(time_array),
        ch_types=["eeg"] * len(channel_list),
    )
    info.set_montage(montage, on_missing="raise")
    positions = np.asarray([channel["loc"][:3] for channel in info["chs"]], dtype=float)
    if not np.isfinite(positions).all() or np.unique(positions, axis=0).shape[0] != len(
        channel_list
    ):
        raise ValueError(f"Montage {montage!r} does not provide unique finite positions")

    evoked = mne.EvokedArray(
        coefficient_array * 1e-6,
        info,
        tmin=float(time_array[0]),
        nave=1,
        comment="self-rate coefficient",
        verbose=False,
    )
    resolved_mask_params = {
        "marker": "o",
        "markerfacecolor": "none",
        "markeredgecolor": "#111827",
        "markeredgewidth": 1.0,
        "markersize": 6.0,
    }
    if mask_params:
        resolved_mask_params.update(dict(mask_params))
    topomap_args: dict[str, Any] = {
        "contours": int(topomap_contours),
        "cmap": cmap,
        "vlim": (-float(vlim_uv), float(vlim_uv)),
        "mask": significance_array,
        "mask_params": resolved_mask_params,
        "sensors": False,
    }
    with mne.utils.use_log_level("ERROR"):
        figure = evoked.plot_joint(
            times=selected_times,
            title=title,
            show=False,
            ts_args={"spatial_colors": True, "gfp": False},
            topomap_args=topomap_args,
        )

    butterfly_axes = [
        axis
        for axis in figure.axes
        if sum(
            len(np.asarray(line.get_xdata())) == time_array.size
            for line in axis.lines
        )
        == len(channel_list)
    ]
    if len(butterfly_axes) != 1:
        plt.close(figure)
        raise RuntimeError(
            f"Expected one MNE butterfly axis, found {len(butterfly_axes)}"
        )
    butterfly_axis = butterfly_axes[0]
    base_lines = [
        line
        for line in butterfly_axis.lines
        if len(np.asarray(line.get_xdata())) == time_array.size
    ]
    displayed = np.vstack([np.asarray(line.get_ydata(), dtype=float) for line in base_lines])
    maximum_scaling_error = float(np.max(np.abs(displayed - coefficient_array)))
    if not np.allclose(displayed, coefficient_array, rtol=1e-10, atol=1e-12):
        plt.close(figure)
        raise RuntimeError(
            "MNE display scaling changed the converted coefficients: "
            f"maximum absolute error={maximum_scaling_error:.3g} µV per syllable/s"
        )

    connector_diagnostics = _simplify_joint_connectors(
        figure,
        butterfly_axis=butterfly_axis,
        selected_times=selected_times,
        color=connector_color,
        line_width=connector_line_width,
        alpha=connector_alpha,
    )
    if connector_diagnostics != {
        "removed_vertical_connector_count": int(selected_times.size),
        "external_connector_count": int(selected_times.size),
    }:
        plt.close(figure)
        raise RuntimeError(
            "Unexpected MNE joint-plot connector structure: "
            f"{connector_diagnostics}"
        )

    isolated_count = 0
    overlay_points = 0
    for channel_index, base_line in enumerate(base_lines):
        base_line.set_linewidth(float(thin_line_width))
        base_line.set_alpha(float(background_trace_alpha))
        base_line.set_zorder(2)
        channel_mask = significance_array[channel_index]
        if not np.any(channel_mask):
            continue
        color = base_line.get_color()
        masked_values = np.ma.masked_where(
            ~channel_mask, coefficient_array[channel_index]
        )
        butterfly_axis.plot(
            time_array,
            masked_values,
            color=color,
            linewidth=float(significant_line_width),
            alpha=1.0,
            solid_capstyle="round",
            zorder=4,
        )
        overlay_points += int(channel_mask.sum())
        isolated_indices = _isolated_true_indices(channel_mask)
        isolated_count += int(isolated_indices.size)
        if isolated_indices.size:
            butterfly_axis.plot(
                time_array[isolated_indices],
                coefficient_array[channel_index, isolated_indices],
                linestyle="none",
                marker="o",
                markersize=float(isolated_marker_size),
                markeredgewidth=0.0,
                color=color,
                zorder=5,
            )

    butterfly_axis.axhline(
        0.0,
        color=reference_color,
        linewidth=0.9,
        alpha=0.85,
        zorder=1,
    )
    butterfly_axis.axvline(
        0.0,
        color=reference_color,
        linewidth=1.1,
        alpha=0.95,
        zorder=3,
    )
    butterfly_axis.set_xlim(float(time_array[0]), 0.0)
    butterfly_axis.set_xlabel("Time from self-speech onset (s)")
    butterfly_axis.set_ylabel("Coefficient (µV per syllable/s)")
    coefficient_data_range = [
        float(np.min(coefficient_array)),
        float(np.max(coefficient_array)),
    ]
    butterfly_y_limits = [float(value) for value in butterfly_axis.get_ylim()]
    if (
        butterfly_y_limits[0] > coefficient_data_range[0]
        or butterfly_y_limits[1] < coefficient_data_range[1]
    ):
        plt.close(figure)
        raise RuntimeError("Butterfly y-limits clip one or more coefficient traces")
    for text_artist in tuple(butterfly_axis.texts):
        if "N" in text_artist.get_text() and "ave" in text_artist.get_text():
            text_artist.remove()

    topomap_axes = [axis for axis in figure.axes if axis.images]
    if len(topomap_axes) != selected_times.size:
        plt.close(figure)
        raise RuntimeError(
            f"Expected {selected_times.size} topomap axes, found {len(topomap_axes)}"
        )
    marker_counts: list[int] = []
    for axis, selected_time, time_index in zip(
        topomap_axes, selected_times, selected_indices, strict=True
    ):
        axis.set_title(f"{selected_time:.3f} s")
        marker_lines = [line for line in axis.lines if line.get_marker() == "o"]
        observed_marker_count = int(
            sum(len(np.asarray(line.get_xdata())) for line in marker_lines)
        )
        expected_marker_count = int(significance_array[:, time_index].sum())
        if observed_marker_count != expected_marker_count:
            plt.close(figure)
            raise RuntimeError(
                "MNE topomap marker count differs from the selected-time significance "
                f"mask at {selected_time:.6f} s: observed={observed_marker_count}, "
                f"expected={expected_marker_count}"
            )
        marker_counts.append(observed_marker_count)

    contour_levels = []
    for axis in topomap_axes:
        contour_sets = [
            collection
            for collection in axis.collections
            if isinstance(collection, QuadContourSet)
        ]
        if len(contour_sets) != 1:
            plt.close(figure)
            raise RuntimeError(
                f"Expected one contour set per topomap, found {len(contour_sets)}"
            )
        contour_levels.append(
            [float(value) for value in np.asarray(contour_sets[0].levels)]
        )
    if any(levels != contour_levels[0] for levels in contour_levels[1:]):
        plt.close(figure)
        raise RuntimeError("Topographies do not share common contour levels")

    colorbar_axes = [
        axis
        for axis in figure.axes
        if any(isinstance(collection, QuadMesh) for collection in axis.collections)
    ]
    if len(colorbar_axes) != 1:
        plt.close(figure)
        raise RuntimeError(f"Expected one shared colorbar, found {len(colorbar_axes)}")
    colorbar_ticks = [-float(vlim_uv), 0.0, float(vlim_uv)]
    colorbar_axes[0].set_yticks(colorbar_ticks)
    colorbar_axes[0].set_yticklabels(
        [f"{colorbar_ticks[0]:.2f}", "0", f"{colorbar_ticks[2]:.2f}"]
    )
    colorbar_axes[0].set_ylabel("Coefficient\n(µV per syllable/s)")

    _ensure_visible_topomap_contours(figure)
    _remove_spatial_colors_inset_axis(figure, n_times=time_array.size)
    output_stem.parent.mkdir(parents=True, exist_ok=True)
    written_paths: list[Path] = []
    for fmt in formats:
        output_path = output_stem.with_suffix(f".{fmt}")
        if output_path.exists():
            plt.close(figure)
            raise FileExistsError(f"Refusing to overwrite figure output: {output_path}")
        _normalise_invalid_collection_linestyles(figure)
        figure.savefig(output_path, dpi=dpi, bbox_inches="tight")
        written_paths.append(output_path)
    plt.close(figure)

    diagnostics = {
        "mne_container_input_units": "volts",
        "mne_automatic_eeg_display_units": "microvolts",
        "maximum_display_scaling_error_uv_per_syllable_per_second": maximum_scaling_error,
        "base_trace_count": len(base_lines),
        "base_trace_samples_each": int(time_array.size),
        "background_trace_alpha": float(background_trace_alpha),
        "background_trace_line_width": float(thin_line_width),
        "coefficient_data_range_uv_per_syllable_per_second": coefficient_data_range,
        "butterfly_y_limits_uv_per_syllable_per_second": butterfly_y_limits,
        "coefficient_data_range_fully_visible": True,
        "significant_trace_alpha": 1.0,
        "significant_trace_line_width": float(significant_line_width),
        "highlight_to_background_width_ratio": float(
            significant_line_width / thin_line_width
        ),
        "significant_overlay_node_count": overlay_points,
        "isolated_significant_sample_markers": isolated_count,
        "topomap_marker_counts": marker_counts,
        "topomap_marker_style": {
            "marker": str(resolved_mask_params["marker"]),
            "markerfacecolor": str(resolved_mask_params["markerfacecolor"]),
            "markeredgecolor": str(resolved_mask_params["markeredgecolor"]),
            "markeredgewidth_requested": float(
                resolved_mask_params["markeredgewidth"]
            ),
            "markersize_requested": float(resolved_mask_params["markersize"]),
        },
        "topomap_contour_levels_uv_per_syllable_per_second": contour_levels[0],
        "topomap_count": len(topomap_axes),
        "shared_colorbar_count": len(colorbar_axes),
        "shared_colorbar_ticks_uv_per_syllable_per_second": colorbar_ticks,
        "connectors": {
            **connector_diagnostics,
            "color": connector_color,
            "line_width": float(connector_line_width),
            "alpha": float(connector_alpha),
            "zorder": 0,
            "target": "selected time at upper butterfly-axis boundary",
        },
    }
    return written_paths, diagnostics


def plot_joint_model_weights(
    beta_map: np.ndarray,
    *,
    times: np.ndarray,
    channel_names: Sequence[str],
    output_stem: Path,
    title: str | None = None,
    formats: Sequence[str] = ("png", "pdf"),
    dpi: int = 300,
    line_width: float = 2.5,
    joint_times: str | Sequence[float] = "peaks",
    significance_mask: np.ndarray | None = None,
) -> list[Path]:
    """Plot one weight map with an MNE joint plot."""
    os.environ.setdefault("NUMBA_DISABLE_JIT", "1")
    os.environ.setdefault("MNE_DONTWRITE_HOME", "true")
    import mne

    beta_array = np.asarray(beta_map, dtype=float)
    time_array = np.asarray(times, dtype=float)
    if beta_array.ndim != 2:
        raise ValueError("beta_map must have shape (n_channels, n_times)")
    if beta_array.shape[0] != len(channel_names):
        raise ValueError("beta_map channel dimension must match channel_names")
    if beta_array.shape[1] != time_array.shape[0]:
        raise ValueError("beta_map time dimension must match times")
    significance_array = None
    if significance_mask is not None:
        significance_array = np.asarray(significance_mask, dtype=bool)
        if significance_array.shape != beta_array.shape:
            raise ValueError("significance_mask must match beta_map shape")

    info = mne.create_info(list(channel_names), sfreq=_infer_sfreq(time_array), ch_types=["eeg"] * len(channel_names))
    try:
        info.set_montage("standard_1020", on_missing="ignore")
    except Exception:
        pass

    evoked = mne.EvokedArray(beta_array, info, tmin=float(time_array[0]), nave=1, comment=title or "beta")
    selected_joint_times = _resolve_joint_times(
        beta_array,
        time_array,
        joint_times=joint_times,
        significance_mask=significance_array,
    )
    topomap_args: dict[str, object] = {"contours": 6}
    if significance_array is not None:
        topomap_args["mask"] = significance_array
        topomap_args["mask_params"] = {
            "marker": "o",
            "markerfacecolor": "0.6",
            "markeredgecolor": "0.6",
            "markeredgewidth": 0.0,
            "markersize": 8.0,
        }
    try:
        figure = evoked.plot_joint(
            times=selected_joint_times,
            title=title,
            show=False,
            ts_args={"spatial_colors": True},
            topomap_args=topomap_args,
        )
    except ValueError as exc:
        if "overlapping positions" not in str(exc):
            raise
        overlapping_channels = _extract_overlapping_channels(str(exc))
        keep_channels = [name for name in evoked.ch_names if name not in overlapping_channels]
        if not keep_channels:
            raise
        keep_indices = [evoked.ch_names.index(name) for name in keep_channels]
        reduced_topomap_args = dict(topomap_args)
        if significance_array is not None:
            reduced_topomap_args["mask"] = significance_array[np.asarray(keep_indices, dtype=int)]
        figure = evoked.copy().pick(keep_channels).plot_joint(
            times=selected_joint_times,
            title=title,
            show=False,
            ts_args={"spatial_colors": True},
            topomap_args=reduced_topomap_args,
        )
    _ensure_visible_topomap_contours(figure)
    _remove_spatial_colors_inset_axis(figure, n_times=time_array.shape[0])
    _style_butterfly_axis_lines(figure, n_times=time_array.shape[0], line_width=line_width)
    if significance_array is not None and np.any(significance_array):
        significant_time_mask = np.any(significance_array, axis=0)
        line_axes = [axis for axis in figure.axes if axis.lines]
        if line_axes:
            main_axis = max(line_axes, key=lambda axis: len(axis.lines))
            for start_time, end_time in _contiguous_true_spans(significant_time_mask, time_array):
                main_axis.axvspan(start_time, end_time, color="0.85", alpha=0.7, zorder=0)

    output_stem.parent.mkdir(parents=True, exist_ok=True)
    written_paths: list[Path] = []
    for fmt in formats:
        output_path = output_stem.with_suffix(f".{fmt}")
        _normalise_invalid_collection_linestyles(figure)
        figure.savefig(output_path, dpi=dpi, bbox_inches="tight")
        written_paths.append(output_path)
    plt.close(figure)
    return written_paths
