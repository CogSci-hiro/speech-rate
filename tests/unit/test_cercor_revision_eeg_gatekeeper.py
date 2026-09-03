"""Synthetic tests for the protected Step 7 self-rate EEG gatekeeper."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from scipy import sparse

from rate.revision import RevisionConfigError, load_cercor_revision_config
from rate.revision.eeg_gatekeeper import (
    build_biosemi64_adjacency,
    corrected_p_from_null_maxima,
    fit_full_model_maps,
    gate_outcome,
    run_resumable_null_batches,
    signed_two_sided_tfce,
    stationarity_diagnostics,
    summarize_significant_components,
    to_lmeeeg_formula,
)
from rate.revision.permutation import build_permutation_blocks, generate_permutation_schedule
from rate.revision.permutation import fit_reduced_model_state

FROZEN_CONFIG = Path("config/cercor_revision_2026.yaml")
FROZEN_CHANNELS = (
    "Fp1", "AF7", "AF3", "F1", "F3", "F5", "F7", "FT7", "FC5", "FC3", "FC1",
    "C1", "C3", "C5", "T7", "TP7", "CP5", "CP3", "CP1", "P1", "P3", "P5",
    "P7", "P9", "PO7", "PO3", "O1", "Iz", "Oz", "POz", "Pz", "CPz", "Fpz",
    "Fp2", "AF8", "AF4", "AFz", "Fz", "F2", "F4", "F6", "F8", "FT8", "FC6",
    "FC4", "FC2", "FCz", "Cz", "C2", "C4", "C6", "T8", "TP8", "CP6", "CP4",
    "CP2", "P2", "P4", "P6", "P8", "P10", "PO8", "PO4", "O2",
)


def _metadata():
    import pandas as pd

    return pd.DataFrame(
        {
            "event_id": [f"e{index}" for index in range(8)],
            "subject_id": ["s1"] * 4 + ["s2"] * 4,
            "run": [1] * 4 + [1] * 4,
            "self_ipu_onset": [0.0, 1.0, 2.0, 3.0] * 2,
        }
    )


def test_biosemi64_mapping_and_channel_major_flattening() -> None:
    config = load_cercor_revision_config(FROZEN_CONFIG)
    bundle = build_biosemi64_adjacency(FROZEN_CHANNELS, n_times=128, config=config)

    assert bundle.audit["sensor_matrix_sha256"] == (
        "c34d58a54a55adf389124cda599272c7af51d9a9e40b8434799b3444ec3e7da0"
    )
    assert bundle.audit["sensor_undirected_edge_count"] == 211
    assert bundle.audit["combined_undirected_edge_count"] == 35136
    assert bundle.audit["first_last_time_connected"] is False
    assert bundle.combined[0, 1] == 1
    assert bundle.combined[0, 127] == 0
    sensor_neighbor = int(np.flatnonzero(bundle.sensor.toarray()[0])[0])
    assert bundle.combined[0, sensor_neighbor * 128] == 1
    assert bundle.combined[0, sensor_neighbor * 128 + 1] == 0


def test_biosemi64_mismatch_fails_without_fallback() -> None:
    config = load_cercor_revision_config(FROZEN_CONFIG)
    changed = list(FROZEN_CHANNELS)
    changed[-1] = "not-a-biosemi-channel"
    with pytest.raises(RevisionConfigError, match="channel-set mismatch"):
        build_biosemi64_adjacency(changed, n_times=128, config=config)


def test_formula_adapter_changes_only_symbolic_response() -> None:
    formula = "EEG ~ self_rate + latency + (1 | subject_id)"
    assert to_lmeeeg_formula(formula) == "y ~ self_rate + latency + (1 | subject_id)"
    with pytest.raises(RevisionConfigError, match="symbolic outcome"):
        to_lmeeeg_formula("voltage ~ self_rate + (1 | subject_id)")


def test_exact_step7_formulas_run_through_installed_lmeeeg() -> None:
    import pandas as pd

    rng = np.random.default_rng(2026090361)
    rows = []
    for subject_index in range(8):
        for run in range(2):
            for trial in range(5):
                rows.append(
                    {
                        "subject_id": f"s{subject_index}",
                        "run": float(run),
                        "self_rate": float(rng.normal()),
                        "latency": float(rng.normal()),
                        "duration_s": float(rng.normal()),
                        "time_within_run": float(trial),
                    }
                )
    metadata = pd.DataFrame(rows)
    subject_effect = metadata["subject_id"].map(
        {f"s{index}": float(rng.normal()) for index in range(8)}
    ).to_numpy()
    response_vector = (
        1.5 * metadata["self_rate"].to_numpy()
        + 0.4 * metadata["latency"].to_numpy()
        + subject_effect
        + rng.normal(scale=0.5, size=len(metadata))
    )
    response = np.stack([response_vector, response_vector + rng.normal(size=len(metadata))], axis=1)[:, None, :]
    full_formula = to_lmeeeg_formula(
        "EEG ~ self_rate + latency + duration_s + time_within_run + run + (1 | subject_id)"
    )
    reduced_formula = to_lmeeeg_formula(
        "EEG ~ latency + duration_s + time_within_run + run + (1 | subject_id)"
    )

    reduced = fit_reduced_model_state(
        response, metadata, reduced_formula=reduced_formula, group_column="subject_id"
    )
    full = fit_full_model_maps(
        response, metadata, formula=full_formula, effect="self_rate"
    )

    assert reduced.residuals.shape == response.shape
    assert full.t.shape == (1, 2)
    assert np.isfinite(full.beta).all()
    assert np.isfinite(full.standard_error).all()


def test_signed_tfce_uses_both_tails_and_plus_one_p_values() -> None:
    adjacency = sparse.diags(
        [np.ones(5), np.ones(5)], [-1, 1], shape=(6, 6), format="csr"
    )
    statistic = np.asarray([[0.0, 1.2, 1.1], [-1.4, -1.3, 0.0]])
    parameters = {"start": 0.0, "step": 0.2, "h_power": 2.0, "e_power": 0.5}
    transformed = signed_two_sided_tfce(
        statistic, adjacency=adjacency, parameters=parameters
    )
    assert transformed.positive[0, 1] > 0
    assert transformed.negative[1, 0] > 0
    assert transformed.signed_by_observed_t[0, 1] > 0
    assert transformed.signed_by_observed_t[1, 0] < 0
    corrected = corrected_p_from_null_maxima(
        transformed, np.asarray([0.0, 0.5, 100.0])
    )
    expected = (1 + np.sum(
        np.asarray([0.0, 0.5, 100.0])[:, None, None]
        >= np.maximum(transformed.positive, transformed.negative)[None],
        axis=0,
    )) / 4
    np.testing.assert_array_equal(corrected, expected)


def test_components_never_merge_opposite_signs() -> None:
    adjacency = sparse.diags(
        [np.ones(3), np.ones(3)], [-1, 1], shape=(4, 4), format="csr"
    )
    t_map = np.asarray([[2.0, 1.0], [-1.0, -2.0]])
    components = summarize_significant_components(
        t_map=t_map,
        tfce_map=t_map * 3,
        corrected_p=np.full((2, 2), 0.01),
        adjacency=adjacency,
        channel_names=("A", "B"),
        times_s=np.asarray([-0.2, -0.1]),
        alpha=0.05,
    )
    assert [component["direction"] for component in components] == ["positive", "negative"]
    assert [component["node_count"] for component in components] == [2, 2]


def test_stationarity_thresholds_are_warning_only() -> None:
    metadata = _metadata()
    blocks = build_permutation_blocks(metadata).blocks
    residuals = np.zeros((8, 1, 2), dtype=float)
    residuals[:4, 0, 0] = [0.0, 1.0, 2.0, 3.0]
    residuals[4:, 0, 0] = [0.0, 1.0, 2.0, 3.0]
    residuals[:, 0, 1] = [0.0, 0.0, 0.0, 10.0] * 2
    result = stationarity_diagnostics(
        residuals,
        blocks=blocks,
        thresholds={
            "absolute_end_to_end_linear_drift_residual_sd": 1.0,
            "absolute_half_mean_difference_residual_sd": 1.0,
            "half_variance_ratio_either_direction": 4.0,
            "wrap_jump_over_median_ordinary_adjacent_absolute_jump": 5.0,
            "absolute_lag1_autocorrelation_report_only": 0.8,
        },
        severe_fraction=0.10,
    )
    assert result["diagnostic_only"] is True
    assert result["severe_warning"] is True
    with pytest.raises(RevisionConfigError, match="finite"):
        stationarity_diagnostics(
            residuals * np.nan,
            blocks=blocks,
            thresholds={
                "absolute_end_to_end_linear_drift_residual_sd": 1.0,
                "absolute_half_mean_difference_residual_sd": 1.0,
                "half_variance_ratio_either_direction": 4.0,
                "wrap_jump_over_median_ordinary_adjacent_absolute_jump": 5.0,
                "absolute_lag1_autocorrelation_report_only": 0.8,
            },
            severe_fraction=0.10,
        )


def test_atomic_checkpoint_resumes_without_repeating_completed_rows(tmp_path: Path) -> None:
    metadata = _metadata()
    schedule = generate_permutation_schedule(
        build_permutation_blocks(metadata), n_permutations=3, seed=2026090321
    )
    checkpoint = tmp_path / "checkpoint.npz"
    calls: list[tuple[int, ...]] = []

    def statistic(row_map: np.ndarray) -> np.ndarray:
        calls.append(tuple(row_map))
        return np.asarray([[float(np.sum((np.arange(len(row_map)) + 1) * row_map))]])

    def transform(values: np.ndarray):
        scalar = abs(float(values.item()))
        from rate.revision.eeg_gatekeeper import SignedTfceMaps

        return SignedTfceMaps(
            positive=np.asarray([[scalar]]),
            negative=np.asarray([[scalar / 2]]),
            signed_by_observed_t=np.asarray([[scalar]]),
        )

    first = run_resumable_null_batches(
        schedule=schedule,
        statistic_for_row_map=statistic,
        tfce_for_statistic=transform,
        checkpoint_path=checkpoint,
        batch_size=1,
        resume=False,
    )
    assert len(calls) == 3
    calls.clear()
    resumed = run_resumable_null_batches(
        schedule=schedule,
        statistic_for_row_map=statistic,
        tfce_for_statistic=transform,
        checkpoint_path=checkpoint,
        batch_size=2,
        resume=True,
    )
    assert calls == []
    np.testing.assert_array_equal(first, resumed)


@pytest.mark.parametrize(
    ("minimum_p", "expected"),
    [(0.05, "provisional_pass"), (0.051, "inconclusive_boundary_zone"), (0.10, "inconclusive_boundary_zone"), (0.11, "provisional_failure")],
)
def test_gate_boundaries(minimum_p: float, expected: str) -> None:
    assert gate_outcome(minimum_p) == expected
