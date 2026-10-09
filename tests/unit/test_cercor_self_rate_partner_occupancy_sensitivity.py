"""Focused tests for the post-review partner-occupancy sensitivity."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import sparse

from rate.cli.commands.cercor_run_self_rate_partner_occupancy_sensitivity import (
    _compare_primary,
    _finalize_maps,
)
from rate.revision.eeg_gatekeeper import SignedTfceMaps
from rate.revision.metadata import ordered_id_hash
from rate.revision.self_rate_partner_occupancy_sensitivity import (
    load_sensitivity_config,
    prepare_partner_occupancy_metadata,
)


def test_configuration_freezes_only_the_requested_model_change() -> None:
    spec = load_sensitivity_config()
    model = spec["model"]
    assert model["full_formula"] == (
        "EEG ~ self_rate + latency + duration_s + time_within_run + run + "
        "partner_speech_occupancy + (1 | subject_id)"
    )
    assert model["reduced_formula"] == (
        "EEG ~ latency + duration_s + time_within_run + run + "
        "partner_speech_occupancy + (1 | subject_id)"
    )
    assert model["tested_predictor"] == "self_rate"
    assert spec["inference"]["existing_two_test_production_family_membership"] is False
    assert spec["execution"]["initial_target"] == 500
    assert spec["execution"]["automatic_extension"] is False


def test_prepare_metadata_reuses_union_occupancy_and_preserves_primary_scaling(
    monkeypatch,
) -> None:
    rng = np.random.default_rng(7)
    occupancy = np.asarray([0.0, 0.1, 0.25, 0.4, 0.5, 0.6, 0.75, 0.9, 1.0, 0.2, 0.45, 0.8])
    canonical = pd.DataFrame(
        {
            "event_id": [f"e{index:02d}" for index in range(12)],
            "dyad_id": np.repeat(["d1", "d2", "d3"], 4),
            "partner_speech_occupancy_pre": occupancy,
            "partner_speech_duration_pre_s": 2.0 * occupancy,
            "partner_ipu_count_pre": [0, 1, 1, 2, 2, 2, 3, 3, 4, 1, 2, 3],
            "partner_speech_present_at_self_onset": [False, False, False, True, True, True, True, True, True, False, True, True],
        }
    )
    prepared = pd.DataFrame(
        {
            "event_id": canonical["event_id"],
            "subject_id": np.repeat(["s1", "s2", "s3"], 4),
            "run": np.tile([1.0, 2.0, 3.0, 4.0], 3),
            "self_ipu_onset": np.arange(12.0),
            "self_rate": rng.normal(size=12),
            "latency": rng.normal(size=12),
            "duration_s": rng.normal(size=12),
            "time_within_run": rng.normal(size=12),
        }
    )
    scaling = {
        "method": "pooled_z_score",
        "ddof": 0,
        "population_rows": 12,
        "variables": {
            name: {"mean": 0.0, "standard_deviation": 1.0}
            for name in ("self_rate", "latency", "duration_s", "time_within_run")
        },
        "run_standardized": False,
    }
    module = "rate.revision.self_rate_partner_occupancy_sensitivity"
    monkeypatch.setattr(f"{module}.EXPECTED_ROWS", 12)
    monkeypatch.setattr(f"{module}.EXPECTED_PARTICIPANTS", 3)
    monkeypatch.setattr(f"{module}.EXPECTED_DYADS", 3)
    monkeypatch.setattr(f"{module}.EXPECTED_ORDERED_IDS_SHA256", ordered_id_hash(canonical.event_id))
    monkeypatch.setattr(f"{module}.EXPECTED_CANONICAL_TABLE_SHA256", "fixture-canonical-hash")
    monkeypatch.setattr(f"{module}.canonical_table_hash", lambda _table: "fixture-canonical-hash")
    monkeypatch.setattr(
        f"{module}.prepare_self_rate_metadata",
        lambda *_args, **_kwargs: (prepared.copy(), scaling),
    )

    result, audit = prepare_partner_occupancy_metadata(canonical, config=object())

    assert np.isclose(result["partner_speech_occupancy"].mean(), 0.0)
    assert np.isclose(result["partner_speech_occupancy"].std(ddof=0), 1.0)
    assert audit["primary_scaling_unchanged"] is True
    assert audit["occupancy_provenance"]["all_partner_speech_not_selected_ipu_only"] is True
    assert audit["occupancy_distribution"]["zero_count"] == 1
    assert audit["occupancy_distribution"]["one_count"] == 1
    assert audit["design"]["full_rank"] == 7
    assert all(np.isfinite(list(audit["design"]["variance_inflation_factors"].values())))


def test_single_map_finalization_does_not_apply_production_family_correction() -> None:
    observed = SignedTfceMaps(
        positive=np.asarray([[3.0, 0.0]]),
        negative=np.zeros((1, 2)),
        signed_by_observed_t=np.asarray([[3.0, 0.0]]),
    )
    result = _finalize_maps(
        t_map=np.asarray([[2.0, 0.0]]),
        observed_tfce=observed,
        null_maxima=np.asarray([1.0, 2.0, 2.5, 2.8]),
        channels=("Cz",),
        times=np.asarray([-0.2, -0.1]),
        adjacency=sparse.csr_matrix(np.asarray([[0, 1], [1, 0]])),
    )
    assert result["p_map"][0, 0] == 0.2
    assert result["nodes"] == 0


def test_primary_comparison_reads_definitive_corrected_p_key(
    monkeypatch, tmp_path
) -> None:
    maps_path = tmp_path / "primary_maps.npz"
    summary_path = tmp_path / "primary_summary.json"
    primary_t = np.asarray([[2.0, -1.0], [0.5, 3.0]])
    primary_p = np.asarray([[0.01, 0.8], [0.2, 0.04]])
    np.savez(maps_path, partial_t=primary_t, corrected_p=primary_p)
    summary_path.write_text("{}", encoding="utf-8")
    monkeypatch.setattr(
        "rate.cli.commands.cercor_run_self_rate_partner_occupancy_sensitivity._primary_paths",
        lambda _base: (maps_path, summary_path),
    )

    result = _compare_primary(
        sensitivity_t=primary_t.copy(),
        sensitivity_p=primary_p.copy(),
        base=object(),
    )

    assert result["whole_map_partial_t_correlation"] == 1.0
    assert result["primary_significant_nodes"] == 2
    assert result["sensitivity_significant_nodes"] == 2
    assert result["corrected_mask_intersection_nodes"] == 2
