"""Synthetic tests for the protected Step 7 self-rate EEG gatekeeper."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import sparse
from statsmodels.regression.mixed_linear_model import MixedLM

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
from rate.revision.epochs import numeric_array_hash
from rate.revision.metadata import ordered_id_hash
from rate.revision.mixed_model import feature_diagnostics_records
from rate.revision.permutation import (
    _fit_lmeeeg_response,
    build_permutation_blocks,
    fit_reduced_model_state,
    generate_permutation_schedule,
)

FROZEN_CONFIG = Path("config/cercor_revision_2026.yaml")
FROZEN_CHANNELS = (
    "Fp1",
    "AF7",
    "AF3",
    "F1",
    "F3",
    "F5",
    "F7",
    "FT7",
    "FC5",
    "FC3",
    "FC1",
    "C1",
    "C3",
    "C5",
    "T7",
    "TP7",
    "CP5",
    "CP3",
    "CP1",
    "P1",
    "P3",
    "P5",
    "P7",
    "P9",
    "PO7",
    "PO3",
    "O1",
    "Iz",
    "Oz",
    "POz",
    "Pz",
    "CPz",
    "Fpz",
    "Fp2",
    "AF8",
    "AF4",
    "AFz",
    "Fz",
    "F2",
    "F4",
    "F6",
    "F8",
    "FT8",
    "FC6",
    "FC4",
    "FC2",
    "FCz",
    "Cz",
    "C2",
    "C4",
    "C6",
    "T8",
    "TP8",
    "CP6",
    "CP4",
    "CP2",
    "P2",
    "P4",
    "P6",
    "P8",
    "P10",
    "PO8",
    "PO4",
    "O2",
)


def _metadata():
    return pd.DataFrame(
        {
            "event_id": [f"e{index}" for index in range(8)],
            "subject_id": ["s1"] * 4 + ["s2"] * 4,
            "run": [1] * 4 + [1] * 4,
            "self_ipu_onset": [0.0, 1.0, 2.0, 3.0] * 2,
        }
    )


def _model_inputs(n_times: int = 2):
    rng = np.random.default_rng(2026090361)
    rows = []
    for subject_index in range(8):
        for run in range(2):
            for trial in range(5):
                rows.append(
                    {
                        "event_id": f"s{subject_index}-r{run}-t{trial}",
                        "subject_id": f"s{subject_index}",
                        "run": float(run),
                        "self_rate": float(rng.normal()),
                        "latency": float(rng.normal()),
                        "duration_s": float(rng.normal()),
                        "time_within_run": float(trial),
                    }
                )
    metadata = pd.DataFrame(rows)
    subject_effect = (
        metadata["subject_id"]
        .map({f"s{index}": float(rng.normal()) for index in range(8)})
        .to_numpy()
    )
    response_vector = (
        1.5 * metadata["self_rate"].to_numpy()
        + 0.4 * metadata["latency"].to_numpy()
        + subject_effect
        + rng.normal(scale=0.5, size=len(metadata))
    )
    response = np.stack(
        [
            response_vector + rng.normal(scale=0.2, size=len(metadata))
            for _ in range(n_times)
        ],
        axis=1,
    )[:, None, :]
    full_formula = to_lmeeeg_formula(
        "EEG ~ self_rate + latency + duration_s + time_within_run + run + (1 | subject_id)"
    )
    reduced_formula = to_lmeeeg_formula(
        "EEG ~ latency + duration_s + time_within_run + run + (1 | subject_id)"
    )
    return metadata, response, full_formula, reduced_formula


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
    metadata, response, full_formula, reduced_formula = _model_inputs()
    numerical = load_cercor_revision_config(FROZEN_CONFIG).revision["eeg_models"][
        "self_rate_primary"
    ]["numerical_fitting"]

    reduced = fit_reduced_model_state(
        response,
        metadata,
        reduced_formula=reduced_formula,
        group_column="subject_id",
        numerical_fitting=numerical,
    )
    full = fit_full_model_maps(
        response,
        metadata,
        formula=full_formula,
        effect="self_rate",
        numerical_fitting=numerical,
    )

    assert reduced.residuals.shape == response.shape
    assert full.t.shape == (1, 2)
    assert np.isfinite(full.beta).all()
    assert np.isfinite(full.standard_error).all()
    assert reduced.diagnostics["selected_optimizer_counts"] == {"lbfgs": 2}
    assert full.diagnostics["selected_optimizer_counts"] == {"lbfgs": 2}


def test_production_adapter_scaling_laws_and_volt_outputs() -> None:
    metadata, response, full_formula, reduced_formula = _model_inputs()
    numerical = load_cercor_revision_config(FROZEN_CONFIG).revision["eeg_models"][
        "self_rate_primary"
    ]["numerical_fitting"]
    original_response = response.copy()
    original_event_hash = ordered_id_hash(metadata["event_id"].tolist())
    original_response_hash = numeric_array_hash(response)

    unscaled = _fit_lmeeeg_response(
        response,
        metadata,
        formula=reduced_formula,
        group_column="subject_id",
        store_fitted_random_effects=True,
        store_marginal_eeg=True,
    )
    scaled = _fit_lmeeeg_response(
        response,
        metadata,
        formula=reduced_formula,
        group_column="subject_id",
        store_fitted_random_effects=True,
        store_marginal_eeg=True,
        numerical_fitting=numerical,
    )
    scale = 1e6
    for name in unscaled.design_spec.fixed_column_names:
        np.testing.assert_allclose(
            scaled.fixed_effects_maps[name],
            unscaled.fixed_effects_maps[name] * scale,
            rtol=2e-5,
            atol=1e-7,
        )
        np.testing.assert_allclose(
            scaled.ols_betas[name],
            unscaled.ols_betas[name] * scale,
            rtol=2e-5,
            atol=1e-7,
        )
        np.testing.assert_allclose(
            scaled.ols_t_values[name],
            unscaled.ols_t_values[name],
            rtol=2e-5,
            atol=1e-7,
        )
    design = np.asarray(unscaled.design_spec.fixed_design_matrix, dtype=float)
    unscaled_fixed = np.einsum(
        "np,pct->nct",
        design,
        np.stack(
            [
                unscaled.fixed_effects_maps[name]
                for name in unscaled.design_spec.fixed_column_names
            ]
        ),
    )
    scaled_fixed = np.einsum(
        "np,pct->nct",
        design,
        np.stack(
            [
                scaled.fixed_effects_maps[name]
                for name in scaled.design_spec.fixed_column_names
            ]
        ),
    )
    unscaled_fitted = unscaled_fixed + unscaled.fitted_random_effects
    scaled_fitted = scaled_fixed + scaled.fitted_random_effects
    np.testing.assert_allclose(
        scaled_fitted, unscaled_fitted * scale, rtol=2e-5, atol=1e-7
    )
    np.testing.assert_allclose(
        response * scale - scaled_fitted,
        (response - unscaled_fitted) * scale,
        rtol=2e-5,
        atol=1e-7,
    )
    np.testing.assert_allclose(
        scaled.fitted_random_effects,
        unscaled.fitted_random_effects * scale,
        rtol=2e-5,
        atol=1e-7,
    )
    np.testing.assert_allclose(
        scaled.marginal_eeg,
        unscaled.marginal_eeg * scale,
        rtol=2e-5,
        atol=1e-7,
    )
    np.testing.assert_allclose(
        scaled.random_effect_variance_map,
        unscaled.random_effect_variance_map * scale**2,
        rtol=5e-5,
    )
    np.testing.assert_allclose(
        scaled.residual_variance_map,
        unscaled.residual_variance_map * scale**2,
        rtol=5e-5,
    )
    effect_index = list(unscaled.design_spec.fixed_column_names).index("latency")
    variance_multiplier = float(
        np.linalg.inv(design.T @ design)[effect_index, effect_index]
    )
    unscaled_se = np.sqrt(unscaled.ols_residual_variance * variance_multiplier)
    scaled_se = np.sqrt(scaled.ols_residual_variance * variance_multiplier)
    np.testing.assert_allclose(scaled_se, unscaled_se * scale, rtol=2e-5)
    unscaled_icc = unscaled.random_effect_variance_map / (
        unscaled.random_effect_variance_map + unscaled.residual_variance_map
    )
    scaled_icc = scaled.random_effect_variance_map / (
        scaled.random_effect_variance_map + scaled.residual_variance_map
    )
    np.testing.assert_allclose(scaled_icc, unscaled_icc, rtol=5e-5)
    assert {
        "optimizer_attempts",
        "selected_optimizer",
        "random_intercept_variance_microvolts_squared",
        "residual_variance_microvolts_squared",
        "scale_invariant_icc",
        "covariance_singular",
        "hessian_finite",
        "hessian_positive_definite",
    }.issubset(scaled.feature_diagnostics.columns)
    assert set(scaled.feature_diagnostics["raw_boundary_warning_label"]) == {
        "unit_dependent_absolute_covariance_threshold"
    }

    reduced_unscaled = fit_reduced_model_state(
        response, metadata, reduced_formula=reduced_formula
    )
    reduced_scaled = fit_reduced_model_state(
        response,
        metadata,
        reduced_formula=reduced_formula,
        numerical_fitting=numerical,
    )
    full_unscaled = fit_full_model_maps(
        response, metadata, formula=full_formula, effect="self_rate"
    )
    full_scaled = fit_full_model_maps(
        response,
        metadata,
        formula=full_formula,
        effect="self_rate",
        numerical_fitting=numerical,
    )
    np.testing.assert_allclose(
        reduced_scaled.fitted_values, reduced_unscaled.fitted_values, rtol=2e-5
    )
    np.testing.assert_allclose(
        reduced_scaled.residuals, reduced_unscaled.residuals, rtol=2e-5
    )
    np.testing.assert_allclose(full_scaled.beta, full_unscaled.beta, rtol=2e-5)
    np.testing.assert_allclose(
        full_scaled.standard_error, full_unscaled.standard_error, rtol=2e-5
    )
    np.testing.assert_allclose(full_scaled.t, full_unscaled.t, rtol=2e-5)

    adjacency = sparse.csr_array([[0, 1], [1, 0]])
    parameters = {"start": 0.0, "step": 0.2, "h_power": 2.0, "e_power": 0.5}
    tfce_unscaled = signed_two_sided_tfce(
        full_unscaled.t, adjacency=adjacency, parameters=parameters
    )
    tfce_scaled = signed_two_sided_tfce(
        full_scaled.t, adjacency=adjacency, parameters=parameters
    )
    np.testing.assert_allclose(
        tfce_scaled.signed_by_observed_t,
        tfce_unscaled.signed_by_observed_t,
        rtol=2e-5,
    )
    null = np.asarray([0.0, 1.0, 2.0])
    np.testing.assert_array_equal(
        corrected_p_from_null_maxima(tfce_scaled, null),
        corrected_p_from_null_maxima(tfce_unscaled, null),
    )
    np.testing.assert_array_equal(response, original_response)
    assert numeric_array_hash(response) == original_response_hash
    assert ordered_id_hash(metadata["event_id"].tolist()) == original_event_hash
    schedule_metadata = _metadata()
    schedule_before = generate_permutation_schedule(
        build_permutation_blocks(schedule_metadata), n_permutations=3, seed=2026090321
    )
    schedule_after = generate_permutation_schedule(
        build_permutation_blocks(schedule_metadata), n_permutations=3, seed=2026090321
    )
    np.testing.assert_array_equal(schedule_after.row_maps, schedule_before.row_maps)
    assert schedule_after.schedule_sha256 == schedule_before.schedule_sha256


def _optimizer_calls_with_forced_failures(monkeypatch, failed: set[str]):
    original_fit = MixedLM.fit
    calls: list[str] = []

    def controlled_fit(self, *args, method=None, **kwargs):
        result = original_fit(self, *args, method=method, **kwargs)
        calls.append(str(method))
        if method in failed:
            result._results.converged = False
        return result

    monkeypatch.setattr(MixedLM, "fit", controlled_fit)
    return calls


@pytest.mark.parametrize(
    ("failed", "expected_calls", "selected"),
    [
        (set(), ["lbfgs"], "lbfgs"),
        ({"lbfgs"}, ["lbfgs", "bfgs"], "bfgs"),
        ({"lbfgs", "bfgs"}, ["lbfgs", "bfgs", "cg"], "cg"),
    ],
)
def test_production_adapter_optimizer_sequence(
    monkeypatch, failed: set[str], expected_calls: list[str], selected: str
) -> None:
    metadata, response, full_formula, _ = _model_inputs(n_times=1)
    numerical = load_cercor_revision_config(FROZEN_CONFIG).revision["eeg_models"][
        "self_rate_primary"
    ]["numerical_fitting"]
    calls = _optimizer_calls_with_forced_failures(monkeypatch, failed)

    fitted = fit_full_model_maps(
        response,
        metadata,
        formula=full_formula,
        effect="self_rate",
        numerical_fitting=numerical,
    )

    assert calls == expected_calls
    assert fitted.feature_diagnostics.iloc[0]["selected_optimizer"] == selected
    attempts = fitted.feature_diagnostics.iloc[0]["optimizer_attempts"]
    assert [attempt["optimizer"] for attempt in attempts] == expected_calls
    assert [attempt["warm_started_from_previous"] for attempt in attempts] == [
        False,
        *([True] * (len(attempts) - 1)),
    ]


def test_production_adapter_all_optimizer_failure_is_fail_closed(monkeypatch) -> None:
    metadata, response, full_formula, _ = _model_inputs(n_times=1)
    numerical = load_cercor_revision_config(FROZEN_CONFIG).revision["eeg_models"][
        "self_rate_primary"
    ]["numerical_fitting"]
    calls = _optimizer_calls_with_forced_failures(monkeypatch, {"lbfgs", "bfgs", "cg"})

    with pytest.raises(RevisionConfigError, match="failed to converge"):
        fit_full_model_maps(
            response,
            metadata,
            formula=full_formula,
            effect="self_rate",
            numerical_fitting=numerical,
        )
    assert calls == ["lbfgs", "bfgs", "cg"]


def test_optimizer_choice_is_independent_of_focal_effect() -> None:
    metadata, response, full_formula, _ = _model_inputs(n_times=1)
    numerical = load_cercor_revision_config(FROZEN_CONFIG).revision["eeg_models"][
        "self_rate_primary"
    ]["numerical_fitting"]

    self_rate = fit_full_model_maps(
        response,
        metadata,
        formula=full_formula,
        effect="self_rate",
        numerical_fitting=numerical,
    )
    latency = fit_full_model_maps(
        response,
        metadata,
        formula=full_formula,
        effect="latency",
        numerical_fitting=numerical,
    )

    assert self_rate.feature_diagnostics.iloc[0]["selected_optimizer"] == (
        latency.feature_diagnostics.iloc[0]["selected_optimizer"]
    )
    assert self_rate.feature_diagnostics.iloc[0]["optimizer_attempts"] == (
        latency.feature_diagnostics.iloc[0]["optimizer_attempts"]
    )
    serialized = feature_diagnostics_records(self_rate.feature_diagnostics)
    assert (
        json.loads(json.dumps(serialized))[0]["optimizer_attempts"][0]["optimizer"]
        == "lbfgs"
    )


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
    corrected = corrected_p_from_null_maxima(transformed, np.asarray([0.0, 0.5, 100.0]))
    expected = (
        1
        + np.sum(
            np.asarray([0.0, 0.5, 100.0])[:, None, None]
            >= np.maximum(transformed.positive, transformed.negative)[None],
            axis=0,
        )
    ) / 4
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
    assert [component["direction"] for component in components] == [
        "positive",
        "negative",
    ]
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


def test_atomic_checkpoint_resumes_without_repeating_completed_rows(
    tmp_path: Path,
) -> None:
    metadata = _metadata()
    schedule = generate_permutation_schedule(
        build_permutation_blocks(metadata), n_permutations=3, seed=2026090321
    )
    checkpoint = tmp_path / "checkpoint.npz"
    calls: list[tuple[int, ...]] = []
    completed_batches: list[int] = []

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
        before_checkpoint=completed_batches.append,
    )
    assert len(calls) == 3
    assert completed_batches == [1, 2, 3]
    calls.clear()
    completed_batches.clear()
    resumed = run_resumable_null_batches(
        schedule=schedule,
        statistic_for_row_map=statistic,
        tfce_for_statistic=transform,
        checkpoint_path=checkpoint,
        batch_size=2,
        resume=True,
        before_checkpoint=completed_batches.append,
    )
    assert calls == []
    assert completed_batches == []
    np.testing.assert_array_equal(first, resumed)


def test_extendable_checkpoint_matches_uninterrupted_prefix_run(tmp_path: Path) -> None:
    schedule = generate_permutation_schedule(
        build_permutation_blocks(_metadata()), n_permutations=6, seed=2026090321
    )

    def statistic(row_map: np.ndarray) -> np.ndarray:
        return np.asarray([[float(np.dot(np.arange(len(row_map)) + 1, row_map))]])

    def transform(values: np.ndarray):
        scalar = abs(float(values.item()))
        from rate.revision.eeg_gatekeeper import SignedTfceMaps

        return SignedTfceMaps(
            positive=np.asarray([[scalar]]),
            negative=np.asarray([[scalar / 2]]),
            signed_by_observed_t=np.asarray([[scalar]]),
        )

    metadata = {"variant": "sensitivity_early_baseline", "model": "frozen"}
    uninterrupted = run_resumable_null_batches(
        schedule=schedule,
        statistic_for_row_map=statistic,
        tfce_for_statistic=transform,
        checkpoint_path=tmp_path / "uninterrupted.npz",
        batch_size=2,
        resume=False,
        target_permutations=6,
        checkpoint_metadata=metadata,
    )
    first = run_resumable_null_batches(
        schedule=schedule,
        statistic_for_row_map=statistic,
        tfce_for_statistic=transform,
        checkpoint_path=tmp_path / "extended.npz",
        batch_size=2,
        resume=False,
        target_permutations=3,
        checkpoint_metadata=metadata,
    )
    extended = run_resumable_null_batches(
        schedule=schedule,
        statistic_for_row_map=statistic,
        tfce_for_statistic=transform,
        checkpoint_path=tmp_path / "extended.npz",
        batch_size=2,
        resume=True,
        target_permutations=6,
        checkpoint_metadata=metadata,
    )

    np.testing.assert_array_equal(first, uninterrupted[:3])
    np.testing.assert_array_equal(extended, uninterrupted)
    with np.load(tmp_path / "extended.npz", allow_pickle=False) as checkpoint:
        assert int(checkpoint["completed_permutations"].item()) == 6
        assert checkpoint["null_maxima"].shape == (6,)


def test_completed_checkpoint_can_report_an_authorized_prefix(tmp_path: Path) -> None:
    schedule = generate_permutation_schedule(
        build_permutation_blocks(_metadata()), n_permutations=6, seed=2026090321
    )

    def statistic(row_map: np.ndarray) -> np.ndarray:
        return np.asarray([[float(np.dot(np.arange(len(row_map)) + 1, row_map))]])

    def transform(values: np.ndarray):
        from rate.revision.eeg_gatekeeper import SignedTfceMaps

        scalar = abs(float(values.item()))
        return SignedTfceMaps(
            positive=np.asarray([[scalar]]),
            negative=np.asarray([[scalar / 2]]),
            signed_by_observed_t=np.asarray([[scalar]]),
        )

    checkpoint = tmp_path / "completed-prefix.npz"
    complete = run_resumable_null_batches(
        schedule=schedule,
        statistic_for_row_map=statistic,
        tfce_for_statistic=transform,
        checkpoint_path=checkpoint,
        batch_size=2,
        resume=False,
        target_permutations=6,
        checkpoint_metadata={"variant": "sensitivity_preonset_detrend"},
    )
    prefix = run_resumable_null_batches(
        schedule=schedule,
        statistic_for_row_map=statistic,
        tfce_for_statistic=transform,
        checkpoint_path=checkpoint,
        batch_size=2,
        resume=True,
        target_permutations=4,
        checkpoint_metadata={"variant": "sensitivity_preonset_detrend"},
        allow_completed_prefix_report=True,
    )

    np.testing.assert_array_equal(prefix, complete[:4])
    with np.load(checkpoint, allow_pickle=False) as stored:
        assert int(stored["completed_permutations"].item()) == 6
        np.testing.assert_array_equal(stored["null_maxima"], complete)


def test_extendable_checkpoint_rejects_cross_variant_resume(tmp_path: Path) -> None:
    schedule = generate_permutation_schedule(
        build_permutation_blocks(_metadata()), n_permutations=3, seed=2026090321
    )

    def transform(values: np.ndarray):
        from rate.revision.eeg_gatekeeper import SignedTfceMaps

        return SignedTfceMaps(values, values, values)

    run_resumable_null_batches(
        schedule=schedule,
        statistic_for_row_map=lambda _: np.asarray([[1.0]]),
        tfce_for_statistic=transform,
        checkpoint_path=tmp_path / "variant.npz",
        batch_size=1,
        resume=False,
        target_permutations=1,
        checkpoint_metadata={"variant": "sensitivity_early_baseline"},
    )
    with pytest.raises(RevisionConfigError, match="identity changed"):
        run_resumable_null_batches(
            schedule=schedule,
            statistic_for_row_map=lambda _: np.asarray([[1.0]]),
            tfce_for_statistic=transform,
            checkpoint_path=tmp_path / "variant.npz",
            batch_size=1,
            resume=True,
            target_permutations=2,
            checkpoint_metadata={"variant": "sensitivity_preonset_detrend"},
        )


def test_500_permutation_plus_one_denominator() -> None:
    from rate.revision.eeg_gatekeeper import SignedTfceMaps

    observed = SignedTfceMaps(
        positive=np.asarray([[2.0]]),
        negative=np.asarray([[0.0]]),
        signed_by_observed_t=np.asarray([[2.0]]),
    )
    corrected = corrected_p_from_null_maxima(observed, np.ones(500))
    assert corrected.item() == pytest.approx(1 / 501)


def test_failed_parallel_batch_preserves_previous_checkpoint(tmp_path: Path) -> None:
    metadata = _metadata()
    schedule = generate_permutation_schedule(
        build_permutation_blocks(metadata), n_permutations=3, seed=2026090321
    )
    checkpoint = tmp_path / "checkpoint.npz"
    maxima = np.asarray([12.0, np.nan, np.nan])
    np.savez_compressed(
        checkpoint,
        schedule_sha256=np.asarray(schedule.schedule_sha256),
        completed_permutations=np.asarray(1, dtype=np.int64),
        null_maxima=maxima,
    )
    preserved = checkpoint.read_bytes()

    def failed_batch(_: int, __: np.ndarray) -> np.ndarray:
        raise RuntimeError("synthetic worker failure")

    with pytest.raises(RuntimeError, match="synthetic worker failure"):
        run_resumable_null_batches(
            schedule=schedule,
            statistic_for_row_map=lambda _: np.asarray([[0.0]]),
            tfce_for_statistic=lambda _: None,
            checkpoint_path=checkpoint,
            batch_size=2,
            resume=True,
            batch_evaluator=failed_batch,
        )

    assert checkpoint.read_bytes() == preserved


@pytest.mark.parametrize(
    ("minimum_p", "expected"),
    [
        (0.05, "provisional_pass"),
        (0.051, "inconclusive_boundary_zone"),
        (0.10, "inconclusive_boundary_zone"),
        (0.11, "provisional_failure"),
    ],
)
def test_gate_boundaries(minimum_p: float, expected: str) -> None:
    assert gate_outcome(minimum_p) == expected
