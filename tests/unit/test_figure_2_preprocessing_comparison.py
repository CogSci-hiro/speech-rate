from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import numpy as np

from rate.viz.figure_2_preprocessing_comparison import (
    _plot_comparison,
    discover_latest_successful_variant_output,
)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_discovery_selects_latest_successful_reported_milestone(tmp_path: Path) -> None:
    run_dir = tmp_path / "run-id"
    outputs_dir = run_dir / "outputs"
    manifests_dir = run_dir / "manifests"
    outputs_dir.mkdir(parents=True)
    manifests_dir.mkdir()
    descriptors = []
    history = []
    for target in (500, 1000):
        summary_path = (
            outputs_dir / f"run-id__self_rate_gatekeeper_summary_{target}.json"
        )
        maps_path = outputs_dir / f"run-id__self_rate_sensor_time_maps_{target}.npz"
        summary_path.write_text(
            json.dumps({"permutations": {"count": target}}), encoding="utf-8"
        )
        np.savez_compressed(maps_path, value=np.asarray([target]))
        summary_descriptor = {
            "canonical_path": str(summary_path),
            "sha256": _sha256(summary_path),
        }
        descriptors.extend(
            [
                summary_descriptor,
                {"canonical_path": str(maps_path), "sha256": _sha256(maps_path)},
            ]
        )
        history.append(
            {
                "target_permutations": target,
                "status": "success",
                "summary": summary_descriptor,
            }
        )
    checkpoint_path = outputs_dir / "run-id__self_rate_permutation_checkpoint.npz"
    checkpoint_path.write_bytes(b"checkpoint")
    descriptors.append(
        {"canonical_path": str(checkpoint_path), "sha256": _sha256(checkpoint_path)}
    )
    manifest = {
        "run_identity": "run-id",
        "lifecycle": {
            "status": "interrupted",
            "complete": False,
            "completed_at_utc": "2026-09-25T00:00:00+00:00",
        },
        "scientific_design": {
            "preprocessing_variant": "sensitivity_preonset_detrend",
            "permutation_count": 1000,
        },
        "execution_control": {"fixed_final_target_permutations": 5000},
        "execution_target_history": history,
        "outputs": descriptors,
    }
    (manifests_dir / "extension.json").write_text(
        json.dumps(manifest), encoding="utf-8"
    )

    selected = discover_latest_successful_variant_output(
        run_dir, expected_variant="sensitivity_preonset_detrend"
    )

    assert selected["permutation_count"] == 1000
    assert selected["planned_permutation_count"] == 5000
    assert selected["preliminary"] is True
    assert selected["maps_path"].name.endswith("sensor_time_maps_1000.npz")

    exact = discover_latest_successful_variant_output(
        run_dir,
        expected_variant="sensitivity_preonset_detrend",
        target_permutations=1000,
    )
    assert exact["permutation_count"] == 1000

    with np.testing.assert_raises_regex(FileNotFoundError, "target 5000"):
        discover_latest_successful_variant_output(
            run_dir,
            expected_variant="sensitivity_preonset_detrend",
            target_permutations=5000,
        )


def test_comparison_renderer_uses_shared_scales_and_exact_masks(tmp_path: Path) -> None:
    os.environ.setdefault("NUMBA_DISABLE_JIT", "1")
    os.environ.setdefault("MNE_DONTWRITE_HOME", "true")
    import mne

    channel_names = mne.channels.make_standard_montage("biosemi64").ch_names
    times_s = -2.0 + np.arange(128, dtype=float) / 64.0
    channel_scale = np.linspace(-0.2, 0.2, 64)[:, None]
    time_scale = np.linspace(-0.1, 0.1, 128)[None, :]
    variants = []
    for index, (panel, title) in enumerate(
        (
            ("A", "Primary: no epoch correction"),
            ("B", "Early baseline: −2.0 to −1.5 s"),
            ("C", "Pre-onset linear detrending"),
        )
    ):
        coefficient = (index + 1) * (channel_scale + time_scale)
        mask = np.zeros_like(coefficient, dtype=bool)
        mask[index, 70] = True
        mask[index + 1, 86:88] = True
        mask[index + 2, 101] = True
        variants.append(
            {
                "panel": panel,
                "title": title,
                "coefficient_uv": coefficient,
                "significance_mask": mask,
                "times_s": times_s,
                "channel_names": channel_names,
                "permutation_count": 1000 if panel == "C" else 5000,
                "minimum_corrected_p": 0.01,
                "preliminary": panel == "C",
            }
        )

    paths, diagnostics = _plot_comparison(
        variants,
        selected_indices=np.asarray([70, 86, 101]),
        output_stem=tmp_path / "comparison",
        formats=("png",),
        dpi=36,
        montage="biosemi64",
        cmap="RdBu_r",
        y_limits=(-1.0, 1.0),
        vlim_uv=0.8,
        figsize=(12.0, 4.5),
        thin_line_width=0.65,
        background_trace_alpha=0.25,
        significant_line_width=1.5,
        isolated_marker_size=3.0,
        topomap_contours=3,
        connector_color="#B8BDC5",
        connector_line_width=0.8,
        connector_alpha=0.8,
        reference_color="#6B7280",
        axis_label="Partial t",
        show_secondary_titles=False,
        topomap_marker_facecolor="#E5E7EB",
        topomap_marker_edgecolor="#FFF8E7",
        topomap_marker_edgewidth=2.5,
        show_topomap_time_guides=True,
        waveform_axis_fontsize_scale=2.0,
        panel_title_fontsize_scale=1.92,
        topomap_time_label_fontsize_scale=2.0,
        colorbar_fontsize_scale=2.0,
        colorbar_height_fraction=1.0 / 3.0,
        wrap_panel_titles=False,
        compact_title_to_topomap_spacing=True,
    )

    assert paths == [tmp_path / "comparison.png"]
    assert paths[0].exists()
    assert diagnostics["channel_colours_identical_across_panels"] is True
    assert diagnostics["axis_label"] == "Partial t"
    assert diagnostics["common_waveform_y_limits_uv_per_syllable_per_second"] == [
        -1.0,
        1.0,
    ]
    assert diagnostics[
        "shared_symmetric_topography_vlim_uv_per_syllable_per_second"
    ] == [-0.8, 0.8]
    assert diagnostics["background_trace_alpha"] == 0.25
    assert diagnostics["secondary_panel_titles_visible"] is False
    assert diagnostics["waveform_axis_fontsize_scale"] == 2.0
    assert diagnostics["panel_title_fontsize_scale"] == 1.92
    assert diagnostics["panel_titles_wrapped"] is False
    assert diagnostics["compact_title_to_topomap_spacing"] is True
    assert diagnostics["topomap_time_label_fontsize_scale"] == 2.0
    assert diagnostics["colorbar_fontsize_scale"] == 2.0
    assert diagnostics["colorbar_height_fraction_of_plot"] == 1.0 / 3.0
    assert diagnostics["topomap_marker_style"]["markerfacecolor"] == "#E5E7EB"
    assert diagnostics["topomap_marker_style"]["markeredgecolor"] == "#FFF8E7"
    assert diagnostics["topomap_marker_style"]["markeredgewidth"] == 2.5
    assert diagnostics["topomap_time_guides"] == {
        "enabled": True,
        "color": "#B8BDC5",
        "line_width": 0.8,
        "alpha": 0.8,
        "zorder": 1,
        "behind_waveform_traces": True,
    }
    assert 2.0 <= diagnostics["highlight_to_background_width_ratio"] <= 2.5
    assert diagnostics["topomap_contour_levels_uv_per_syllable_per_second"] == [
        -0.8,
        0.0,
        0.8,
    ]
    for panel in diagnostics["panels"]:
        assert panel["base_trace_count"] == 64
        assert panel["base_trace_samples_each"] == 128
        assert panel["significant_overlay_node_count"] == 4
        assert panel["isolated_significant_sample_markers"] == 2
        assert panel["topomap_marker_counts"] == [1, 1, 1]
        assert panel["connector_count"] == 3
        assert panel["connector_zorder"] == 0
        assert panel["topomap_time_guide_count"] == 3
        assert panel["topomap_time_guides_match_connector_times"] is True
        assert panel["coefficient_data_range_fully_visible"] is True
        assert panel["maximum_display_scaling_error_uv_per_syllable_per_second"] < 1e-12
