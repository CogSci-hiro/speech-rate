"""Synthetic tests for the constrained Cerebral Cortex permutation backend."""

from __future__ import annotations

import json
from argparse import Namespace
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from rate.cli.commands import cercor_validate_permutations
from rate.revision import RevisionConfigError
from rate.revision.permutation import (
    PermutationSchedule,
    _circular_autocorrelation,
    apply_row_map,
    build_permutation_blocks,
    corrected_statistic_map,
    generate_permutation_schedule,
    load_schedule_bundle,
    monte_carlo_corrected_p_values,
    reconstruct_permuted_response,
    run_synthetic_backend_validation,
    save_schedule_bundle,
)


def _metadata(block_sizes: tuple[int, ...] = (3, 4, 1)) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for block_index, size in enumerate(block_sizes):
        for event_index in range(size):
            rows.append(
                {
                    "event_id": f"b{block_index}-e{event_index}",
                    "subject_id": f"s{block_index // 2}",
                    "run": block_index,
                    "self_ipu_onset": float(event_index),
                    "predictor": float(event_index * 10),
                }
            )
    return pd.DataFrame(rows)


def test_index_invariance_seed_and_within_block_restriction() -> None:
    metadata = _metadata()
    blocks = build_permutation_blocks(metadata)
    first = generate_permutation_schedule(blocks, n_permutations=5, seed=101)
    repeated = generate_permutation_schedule(blocks, n_permutations=5, seed=101)
    different = generate_permutation_schedule(blocks, n_permutations=5, seed=102)

    np.testing.assert_array_equal(first.row_maps, repeated.row_maps)
    np.testing.assert_array_equal(first.offsets, repeated.offsets)
    assert first.schedule_sha256 == repeated.schedule_sha256
    assert first.schedule_sha256 != different.schedule_sha256
    identity = np.arange(len(metadata))
    for row_map in first.row_maps:
        np.testing.assert_array_equal(np.sort(row_map), identity)
        assert not np.array_equal(row_map, identity)
        for block in blocks.blocks:
            assert set(row_map[block.chronological_indices]) == set(
                block.chronological_indices
            )
            assert len(row_map[block.chronological_indices]) == block.size
    singleton = blocks.singleton_blocks[0].chronological_indices.item()
    assert np.all(first.row_maps[:, singleton] == singleton)


def test_complete_direct_product_is_enumerated_except_identity() -> None:
    metadata = _metadata((2, 3))
    blocks = build_permutation_blocks(metadata)
    schedule = generate_permutation_schedule(blocks, n_permutations=5, seed=22)
    actual = {tuple(int(value) for value in row) for row in schedule.offsets}
    exhaustive = set(product(range(2), range(3))) - {(0, 0)}

    assert actual == exhaustive
    assert any(0 in offsets for offsets in actual)
    assert (0, 0) not in actual
    assert len({tuple(row) for row in schedule.row_maps.tolist()}) == 5
    assert schedule.identity_redraws == 2
    assert schedule.duplicate_redraws == 3
    with pytest.raises(RevisionConfigError, match="only 5"):
        generate_permutation_schedule(blocks, n_permutations=6, seed=22)


def test_exhaustive_direct_product_p_value_matches_reference() -> None:
    metadata = _metadata((2, 3))
    blocks = build_permutation_blocks(metadata)
    schedule = generate_permutation_schedule(blocks, n_permutations=5, seed=23)
    response = np.array([0.0, 2.0, -1.0, 1.0, 4.0])
    predictor = np.array([-1.0, 1.0, -1.0, 0.0, 1.0])

    observed = np.array([[float(response @ predictor)]])
    generated_maps = np.asarray(
        [[[float(response[row_map] @ predictor)]] for row_map in schedule.row_maps]
    )
    corrected, _ = monte_carlo_corrected_p_values(observed, generated_maps, tail=0)

    exhaustive_statistics: list[float] = []
    identity = np.arange(len(metadata))
    for offsets in set(product(range(2), range(3))) - {(0, 0)}:
        row_map = identity.copy()
        for block, offset in zip(blocks.blocks, offsets, strict=True):
            rows = block.chronological_indices
            row_map[rows] = np.roll(rows, offset)
        exhaustive_statistics.append(float(response[row_map] @ predictor))
    reference_p = (
        1 + np.sum(np.abs(exhaustive_statistics) >= abs(observed.item()))
    ) / 6

    assert corrected.item() == reference_p


def test_schedule_is_independent_of_predictor_and_response_values() -> None:
    metadata = _metadata()
    first = generate_permutation_schedule(
        build_permutation_blocks(metadata), n_permutations=4, seed=33
    )
    changed = metadata.copy()
    changed["predictor"] = np.arange(len(changed)) ** 3
    changed["unrelated_response"] = -999.0
    second = generate_permutation_schedule(
        build_permutation_blocks(changed), n_permutations=4, seed=33
    )

    np.testing.assert_array_equal(first.row_maps, second.row_maps)
    assert first.schedule_sha256 == second.schedule_sha256


def test_temporal_sequence_and_circular_autocorrelation_are_preserved() -> None:
    metadata = _metadata((5, 4))
    blocks = build_permutation_blocks(metadata)
    schedule = generate_permutation_schedule(blocks, n_permutations=3, seed=44)
    residual = np.arange(len(metadata), dtype=float) ** 2

    for permutation_index, row_map in enumerate(schedule.row_maps):
        shifted = residual[row_map]
        for block in blocks.blocks:
            rows = block.chronological_indices
            expected = np.roll(
                residual[rows],
                int(schedule.offsets[permutation_index, block.block_index]),
            )
            np.testing.assert_array_equal(shifted[rows], expected)
            np.testing.assert_allclose(
                _circular_autocorrelation(shifted[rows]),
                _circular_autocorrelation(residual[rows]),
            )


def test_one_row_map_is_shared_across_all_channel_time_features() -> None:
    metadata = _metadata((4, 3))
    schedule = generate_permutation_schedule(
        build_permutation_blocks(metadata), n_permutations=2, seed=55
    )
    sentinel = np.broadcast_to(
        np.arange(len(metadata))[:, None, None], (len(metadata), 3, 4)
    ).copy()

    actual = apply_row_map(sentinel, schedule.row_maps[0])

    np.testing.assert_array_equal(
        actual,
        np.broadcast_to(schedule.row_maps[0][:, None, None], actual.shape),
    )


def test_freedman_lane_reconstruction_and_nuisance_preservation() -> None:
    metadata = _metadata((4, 4))
    schedule = generate_permutation_schedule(
        build_permutation_blocks(metadata), n_permutations=2, seed=66
    )
    fitted = np.arange(len(metadata), dtype=float)[:, None, None] * 10.0
    residual = np.arange(len(metadata), dtype=float)[:, None, None] - 3.0

    np.testing.assert_array_equal(fitted + residual, fitted + residual)
    actual = reconstruct_permuted_response(fitted, residual, schedule.row_maps[0])
    manual = fitted + residual[schedule.row_maps[0]]

    np.testing.assert_array_equal(actual, manual)
    np.testing.assert_array_equal(actual - residual[schedule.row_maps[0]], fitted)


def test_maxstat_tail_and_plus_one_p_values_match_explicit_reference() -> None:
    observed = np.array([[2.0, -4.0], [1.0, 0.5]])
    permutations = np.array(
        [
            [[1.0, -2.0], [0.0, 0.0]],
            [[3.0, -1.0], [1.5, 0.0]],
            [[0.5, -5.0], [2.0, 0.0]],
        ]
    )

    corrected, null_max = monte_carlo_corrected_p_values(observed, permutations, tail=0)
    reference_max = np.array([2.0, 3.0, 5.0])
    reference = np.empty_like(observed)
    for index in np.ndindex(observed.shape):
        reference[index] = (1 + np.sum(reference_max >= abs(observed[index]))) / 4

    np.testing.assert_array_equal(null_max, reference_max)
    np.testing.assert_array_equal(corrected, reference)


def test_tfce_transform_and_maximum_p_values_match_explicit_reference() -> None:
    observed_raw = np.array([[0.4, 1.1, -0.7], [0.2, 0.8, -1.2]])
    null_raw = np.stack([observed_raw * 0.5, -observed_raw * 0.75])
    threshold = {"start": 0.0, "step": 0.2, "h_power": 2.0, "e_power": 0.5}
    observed_tfce = corrected_statistic_map(
        observed_raw, correction="tfce", tail=0, threshold=threshold
    )
    null_tfce = np.stack(
        [
            corrected_statistic_map(
                values, correction="tfce", tail=0, threshold=threshold
            )
            for values in null_raw
        ]
    )
    corrected, null_max = monte_carlo_corrected_p_values(
        observed_tfce, null_tfce, tail=0
    )
    explicit_max = np.max(np.abs(null_tfce), axis=(1, 2))
    explicit_p = (
        1
        + np.sum(
            explicit_max[:, None, None] >= np.abs(observed_tfce)[None, :, :],
            axis=0,
        )
    ) / 3

    np.testing.assert_array_equal(null_max, explicit_max)
    np.testing.assert_array_equal(corrected, explicit_p)


def test_tfce_refuses_silent_parameter_defaults() -> None:
    with pytest.raises(RevisionConfigError, match="supplied explicitly"):
        corrected_statistic_map(
            np.asarray([[1.0]]), correction="tfce", tail=1, threshold=None
        )


def test_schedule_serialization_roundtrip_and_hashes(tmp_path: Path) -> None:
    metadata = _metadata()
    schedule = generate_permutation_schedule(
        build_permutation_blocks(metadata), n_permutations=4, seed=77
    )
    schedule_path = tmp_path / "schedule.npz"
    metadata_path = tmp_path / "schedule.json"

    payload = save_schedule_bundle(
        schedule, schedule_path=schedule_path, metadata_path=metadata_path
    )
    reloaded = load_schedule_bundle(
        schedule_path=schedule_path,
        metadata_path=metadata_path,
        metadata=metadata,
    )

    assert payload["seed"] == 77
    assert payload["schedule_sha256"] == schedule.schedule_sha256
    assert payload["block_identity_sha256"] == schedule.blocks.block_identity_sha256
    np.testing.assert_array_equal(reloaded.row_maps, schedule.row_maps)
    np.testing.assert_array_equal(reloaded.offsets, schedule.offsets)
    assert reloaded.schedule_sha256 == schedule.schedule_sha256
    with pytest.raises(RevisionConfigError, match="overwrite"):
        save_schedule_bundle(
            schedule, schedule_path=schedule_path, metadata_path=metadata_path
        )


def test_corrupted_or_duplicate_schedule_fails_closed() -> None:
    metadata = _metadata()
    original = generate_permutation_schedule(
        build_permutation_blocks(metadata), n_permutations=3, seed=88
    )
    duplicated_rows = original.row_maps.copy()
    duplicated_rows[1] = duplicated_rows[0]
    corrupted = PermutationSchedule(
        blocks=original.blocks,
        seed=original.seed,
        effective_seed=original.effective_seed,
        row_maps=duplicated_rows,
        offsets=original.offsets,
        identity_redraws=original.identity_redraws,
        duplicate_redraws=original.duplicate_redraws,
        schedule_sha256=original.schedule_sha256,
    )

    from rate.revision.permutation import validate_permutation_schedule

    with pytest.raises(RevisionConfigError, match="duplicates"):
        validate_permutation_schedule(corrupted)


@pytest.mark.parametrize("failure", ["reorder", "missing", "duplicate", "block", "na"])
def test_row_identity_failures_are_explicit(failure: str) -> None:
    metadata = _metadata()
    expected = metadata["event_id"].astype(str).tolist()
    changed = metadata.copy()
    if failure == "reorder":
        changed = changed.iloc[::-1].reset_index(drop=True)
    elif failure == "missing":
        changed = changed.iloc[:-1].copy()
    elif failure == "duplicate":
        changed.loc[1, "event_id"] = changed.loc[0, "event_id"]
    elif failure == "block":
        changed.loc[0, "run"] = 999
    else:
        changed.loc[0, "self_ipu_onset"] = np.nan

    if failure == "block":
        schedule = generate_permutation_schedule(
            build_permutation_blocks(metadata), n_permutations=2, seed=90
        )
        from rate.revision.permutation import validate_permutation_schedule

        with pytest.raises(RevisionConfigError, match="block or row identity"):
            validate_permutation_schedule(schedule, metadata=changed)
    else:
        with pytest.raises(RevisionConfigError, match="missing|duplicated|differ"):
            build_permutation_blocks(changed, expected_event_ids=expected)


def test_actual_production_mixed_model_path_null_positive_and_nuisance() -> None:
    summary, schedule = run_synthetic_backend_validation(
        n_permutations=3, seed=2026090311
    )

    assert summary["status"] == "ok"
    assert summary["scope"] == "synthetic_backend_validation_only"
    assert summary["study_eeg_loaded"] is False
    assert summary["study_predictors_loaded"] is False
    assert summary["simulation"]["null_target_coefficient"] == 0.0
    assert summary["simulation"]["residual_process"] == "within-block AR(1)"
    assert summary["freedman_lane"]["mixed_model_fit_count"] == 5
    assert summary["freedman_lane"]["nuisance_preservation_error"] < 1e-12
    assert summary["temporal_and_mapping"]["shared_channel_time_mapping_error"] == 0
    assert summary["statistics"]["positive_feature_exceeds_every_null_maximum"]
    assert 0 < summary["statistics"]["null_feature_corrected_p"] <= 1
    assert schedule.n_permutations == 3


def _temporary_config(tmp_path: Path) -> Path:
    source = Path("config/cercor_revision_2026.yaml")
    payload = yaml.safe_load(source.read_text(encoding="utf-8"))
    payload["cercor_revision_2026"]["paths"]["revised_output_root"] = str(
        tmp_path / "cercor_revision_2026"
    )
    destination = tmp_path / "config.yaml"
    destination.write_text(yaml.safe_dump(payload, sort_keys=True), encoding="utf-8")
    return destination


def test_protected_cli_dry_run_and_nondevelopment_refusal(
    tmp_path: Path, monkeypatch
) -> None:
    config = _temporary_config(tmp_path)
    printed: list[str] = []
    monkeypatch.setattr("builtins.print", lambda value: printed.append(str(value)))
    development = Namespace(config=str(config), level="development", dry_run=True)
    assert cercor_validate_permutations.run(development) == 0
    display = json.loads(printed.pop())
    assert display["backend_assertions"]["synthetic_only"] is True
    assert display["backend_assertions"]["development_permutations"] == 25

    forbidden = Namespace(config=str(config), level="intermediate", dry_run=True)
    assert cercor_validate_permutations.run(forbidden) == 1
