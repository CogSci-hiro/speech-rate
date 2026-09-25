from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from matplotlib.colors import to_hex

from rate.revision.metadata import event_id_set_hash, ordered_id_hash
from rate.viz.behavioural import _build_dyad_palette
from rate.viz.behavioural_revision import (
    build_revised_behavioural_figure,
    validate_authoritative_behavioural_sample,
)


def _analysis_table() -> pd.DataFrame:
    row = np.arange(4_747)
    subject_number = row % 30
    return pd.DataFrame(
        {
            "event_id": [f"event-{value:05d}" for value in row],
            "subject_id": [f"sub-{value + 1:03d}" for value in subject_number],
            "dyad_id": [f"dyad-{(value // 2) + 1:03d}" for value in subject_number],
            "self_rate": 5.5 + np.sin(row / 40.0),
            "other_rate_within": np.linspace(-2.0, 3.0, len(row)),
            "lag2_available": row < 4_642,
        }
    )


def test_validate_authoritative_behavioural_sample_counts() -> None:
    counts = validate_authoritative_behavioural_sample(_analysis_table())
    assert counts == {
        "primary_rows": 4_747,
        "joint_lag2_rows": 4_642,
        "participants": 30,
        "dyads": 15,
        "unique_event_ids": 4_747,
    }


def test_validate_authoritative_behavioural_sample_rejects_row_loss() -> None:
    with pytest.raises(ValueError, match="sample mismatch"):
        validate_authoritative_behavioural_sample(_analysis_table().iloc[:-1].copy())


def test_build_revised_behavioural_figure_writes_sources_and_manifest(tmp_path: Path) -> None:
    analysis_path = tmp_path / "analysis.csv"
    _analysis_table().to_csv(analysis_path, index=False)
    legacy_path = tmp_path / "legacy_plot_data.csv"
    legacy = _analysis_table()[["subject_id", "dyad_id", "self_rate"]]
    legacy_extras = pd.DataFrame(
        {
            "subject_id": np.repeat(["sub-031", "sub-032", "sub-033", "sub-034"], 5),
            "dyad_id": np.repeat(["dyad-016", "dyad-016", "dyad-017", "dyad-017"], 5),
            "self_rate": np.linspace(4.0, 6.0, 20),
        }
    )
    pd.concat([legacy, legacy_extras], ignore_index=True).to_csv(legacy_path, index=False)

    x = np.linspace(-2.0, 3.0, 20)
    prediction_path = tmp_path / "figure_1_panel_c_population_prediction.csv"
    pd.DataFrame(
        {
            "other_rate_within": x,
            "predicted_self_rate": 5.6 + (0.04 * x),
            "confidence_lower": 5.3 + (0.04 * x),
            "confidence_upper": 5.9 + (0.04 * x),
        }
    ).to_csv(prediction_path, index=False)

    coefficient_path = tmp_path / "figure_1_panel_d_coefficients.csv"
    pd.DataFrame(
        {
            "row_label": [
                "Adjacent partner rate — primary model",
                "Adjacent partner rate — joint lag-2 model",
                "Lag-2 partner rate — joint lag-2 model",
            ],
            "sample_size": [4_747, 4_642, 4_642],
            "estimate": [0.04, 0.043, -0.01],
            "confidence_lower": [0.004, 0.008, -0.04],
            "confidence_upper": [0.076, 0.079, 0.02],
            "ci_method": ["profile_likelihood"] * 3,
        }
    ).to_csv(coefficient_path, index=False)

    model_metadata_path = tmp_path / "figure_1_saved_model_metadata.json"
    model_metadata_path.write_text(
        json.dumps(
            {
                "source_models": {"primary": "primary_full", "joint": "joint_full"},
                "primary_formula": "self_rate ~ other_rate_within + controls",
                "joint_formula": (
                    "self_rate ~ other_rate_within + other_rate_lag2_within + controls"
                ),
                "panel_c": {
                    "reference_values": {
                        "other_rate_between": 0.0,
                        "latency": 0.2,
                        "time_within_run": 0.5,
                        "run": 4.0,
                    },
                    "random_effects_included": False,
                },
                "panel_d": {
                    "confidence_interval_method": "profile_likelihood",
                    "lag2_interval_computed_for_figure": True,
                    "no_direct_adjacent_vs_lag2_test": True,
                },
            }
        ),
        encoding="utf-8",
    )

    model_objects_path = tmp_path / "models.rds"
    coefficients_path = tmp_path / "coefficients.csv"
    confidence_intervals_path = tmp_path / "confidence_intervals.csv"
    likelihood_ratio_tests_path = tmp_path / "lrt.csv"
    for path in (
        model_objects_path,
        coefficients_path,
        confidence_intervals_path,
        likelihood_ratio_tests_path,
    ):
        path.write_text("test source\n", encoding="utf-8")
    data = _analysis_table()
    primary_ids = data["event_id"].astype(str).tolist()
    joint_ids = data.loc[data["lag2_available"], "event_id"].astype(str).tolist()
    source_manifest_path = tmp_path / "source_manifest.json"
    source_manifest_path.write_text(
        json.dumps(
            {
                "run_identity": "test-behavioural-run",
                "lifecycle": {"status": "success", "complete": True},
                "selected_events": {
                    "primary": {
                        "rows": len(primary_ids),
                        "ordered_event_ids_sha256": ordered_id_hash(primary_ids),
                        "event_id_set_sha256": event_id_set_hash(primary_ids),
                    },
                    "joint_lag2_complete": {
                        "rows": len(joint_ids),
                        "ordered_event_ids_sha256": ordered_id_hash(joint_ids),
                        "event_id_set_sha256": event_id_set_hash(joint_ids),
                    },
                },
                "outputs": [
                    {
                        "canonical_path": str(path.resolve()),
                        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                    }
                    for path in (
                        analysis_path,
                        model_objects_path,
                        coefficients_path,
                        confidence_intervals_path,
                        likelihood_ratio_tests_path,
                    )
                ],
            }
        ),
        encoding="utf-8",
    )

    output_dir = tmp_path / "output"
    output_dir.mkdir()
    final_prediction_path = output_dir / prediction_path.name
    final_coefficient_path = output_dir / coefficient_path.name
    final_model_metadata_path = output_dir / model_metadata_path.name
    final_prediction_path.write_bytes(prediction_path.read_bytes())
    final_coefficient_path.write_bytes(coefficient_path.read_bytes())
    final_model_metadata_path.write_bytes(model_metadata_path.read_bytes())

    manifest = build_revised_behavioural_figure(
        analysis_table_path=analysis_path,
        prediction_source_path=final_prediction_path,
        coefficient_source_path=final_coefficient_path,
        model_metadata_path=final_model_metadata_path,
        source_manifest_path=source_manifest_path,
        model_objects_path=model_objects_path,
        coefficients_path=coefficients_path,
        confidence_intervals_path=confidence_intervals_path,
        likelihood_ratio_tests_path=likelihood_ratio_tests_path,
        legacy_plot_data_path=legacy_path,
        output_dir=output_dir,
        repository_root=Path.cwd(),
        figure_config={"font_scale": 0.5, "histogram_bins": 30, "random_seed": 42},
        formats=("png",),
        dpi=36,
    )

    assert manifest["status"] == "complete"
    assert (output_dir / "behavioural_figure_1_revised.png").exists()
    assert (output_dir / "figure_1_panel_a_event_rates.csv").exists()
    assert (output_dir / "figure_1_panel_b_participant_medians.csv").exists()
    assert (output_dir / "behavioural_figure_1_metadata.json").exists()
    assert Path(manifest["manifest_path"]).exists()
    metadata = json.loads(
        (output_dir / "behavioural_figure_1_metadata.json").read_text(encoding="utf-8")
    )
    style_identity = metadata["panel_b"]["legacy_style_identity"]
    assert style_identity["legacy_dyad_count"] == 17
    expected_palette = _build_dyad_palette(
        [f"dyad-{value:03d}" for value in range(1, 18)]
    )
    assert metadata["panel_b"]["dyad_colors"]["dyad-001"] == to_hex(
        expected_palette["dyad-001"]
    )
