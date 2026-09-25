from __future__ import annotations

import os
from pathlib import Path

import numpy as np

from rate.viz.figure_2_self_rate import (
    convert_beta_v_per_sd_to_uv_per_rate,
    select_nearest_time_indices,
)
from rate.viz.joint_weights import (
    _isolated_true_indices,
    plot_tfce_coefficient_joint,
)


def test_convert_beta_v_per_sd_to_uv_per_rate_uses_exact_fitted_sd() -> None:
    beta_v = np.asarray([[1.5327869097645777e-6, -3.0655738195291554e-6]])
    converted = convert_beta_v_per_sd_to_uv_per_rate(
        beta_v,
        self_rate_sd=1.5327869097645777,
    )
    np.testing.assert_allclose(converted, [[1.0, -2.0]], rtol=0.0, atol=1e-14)


def test_select_nearest_time_indices_returns_recorded_samples() -> None:
    times_s = -2.0 + np.arange(128, dtype=float) / 64.0
    indices = select_nearest_time_indices(times_s, [-0.900, -0.650, -0.422])
    assert indices.tolist() == [70, 86, 101]
    assert times_s[indices].tolist() == [-0.90625, -0.65625, -0.421875]


def test_isolated_true_indices_does_not_invent_temporal_extent() -> None:
    mask = np.asarray([False, True, False, True, True, False, True])
    assert _isolated_true_indices(mask).tolist() == [1, 6]


def test_tfce_joint_plot_verifies_scaling_segments_and_markers(tmp_path: Path) -> None:
    os.environ.setdefault("NUMBA_DISABLE_JIT", "1")
    os.environ.setdefault("MNE_DONTWRITE_HOME", "true")
    import mne

    channel_names = mne.channels.make_standard_montage("biosemi64").ch_names
    times_s = -0.25 + np.arange(16, dtype=float) / 64.0
    channel_scale = np.linspace(-0.2, 0.2, len(channel_names))[:, None]
    time_scale = np.linspace(-0.1, 0.1, times_s.size)[None, :]
    coefficients = channel_scale + time_scale
    significant = np.zeros_like(coefficients, dtype=bool)
    significant[0, 4] = True
    significant[1, 8:10] = True
    significant[2, 12] = True

    paths, diagnostics = plot_tfce_coefficient_joint(
        coefficients,
        times=times_s,
        channel_names=channel_names,
        significance_mask=significant,
        joint_times=times_s[[4, 8, 12]],
        output_stem=tmp_path / "joint",
        formats=("png",),
        dpi=36,
    )

    assert paths == [tmp_path / "joint.png"]
    assert paths[0].exists()
    assert diagnostics["base_trace_count"] == 64
    assert diagnostics["base_trace_samples_each"] == 16
    assert diagnostics["significant_overlay_node_count"] == 4
    assert diagnostics["isolated_significant_sample_markers"] == 2
    assert diagnostics["topomap_marker_counts"] == [1, 1, 1]
    assert diagnostics[
        "maximum_display_scaling_error_uv_per_syllable_per_second"
    ] < 1e-12
