"""Focused prospective tests for the exploratory crossed-alignment extension."""

from __future__ import annotations

import json
from argparse import Namespace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from rate.cli.commands import cercor_prepare_crossed_eeg as prepare_cli
from rate.cli.commands import cercor_run_crossed_eeg as run_cli
from rate.revision.config import RevisionConfigError, load_cercor_revision_config
from rate.revision.crossed_alignment import (
    CROSSED_CONFIG_SHA256,
    EXPECTED_ORDERED_IDS_SHA256,
    EXPECTED_ROWS,
    _source_inventory_table,
    add_alignment_occupancies,
    bonferroni_four,
    build_extension_cohort,
    default_input_paths,
    interval_union_occupancy,
    load_crossed_config,
    prepare_model_metadata,
)
from rate.revision.eeg_gatekeeper import SignedTfceMaps, build_biosemi64_adjacency, run_resumable_null_batches
from rate.revision.epochs import load_and_validate_canonical_metadata
from rate.revision.metadata import load_shifted_annotation_intervals, ordered_id_hash
from rate.revision.paths import RevisionOutputGuard, UnsafeRevisionPathError
from rate.revision.permutation import build_permutation_blocks, generate_permutation_schedule


@pytest.fixture(scope="module")
def prepared_metadata():
    paths = default_input_paths("config/cercor_revision_2026.yaml")
    canonical = load_and_validate_canonical_metadata(paths.canonical)
    inventory = _source_inventory_table(paths.source_inventory)
    cohort, mapping, audit = build_extension_cohort(canonical, inventory)
    annotations = load_shifted_annotation_intervals(pd.read_csv(paths.events))
    onset = add_alignment_occupancies(cohort, annotations, alignment="self_onset")
    offset = add_alignment_occupancies(cohort, annotations, alignment="partner_offset")
    onset_model, offset_model, design = prepare_model_metadata(onset, offset)
    return cohort, mapping, audit, onset_model, offset_model, design


def test_crossed_configuration_is_exactly_frozen() -> None:
    spec = load_crossed_config()
    assert CROSSED_CONFIG_SHA256 == "f842e229cc26100328be716dcd32c16eb24fcc30d96845f05d520ecdb0a16b47"
    assert spec["cohort"]["filter"] == "latency_s > 0"
    assert spec["permutation"]["seed"] == 2026091601
    assert spec["permutation"]["capacity"] == 5000
    assert spec["permutation"]["initial_target"] == 500
    assert spec["permutation"]["automatic_escalation"] is False
    assert spec["models"]["full_formula"] == (
        "EEG ~ self_rate + partner_rate + self_duration_s + partner_duration_s + "
        "latency + time_within_run + run + self_speech_occupancy + (1 | subject_id)"
    )
    assert spec["models"]["reduced_formulas"] == {
        "self_rate": (
            "EEG ~ partner_rate + self_duration_s + partner_duration_s + latency + "
            "time_within_run + run + self_speech_occupancy + (1 | subject_id)"
        ),
        "partner_rate": (
            "EEG ~ self_rate + self_duration_s + partner_duration_s + latency + "
            "time_within_run + run + self_speech_occupancy + (1 | subject_id)"
        ),
    }


def test_positive_latency_selection_then_deterministic_deduplication(prepared_metadata) -> None:
    cohort, mapping, audit, *_ = prepared_metadata
    assert audit["positive_latency_rows_before_deduplication"] == 3675
    assert audit["positive_latency_duplicate_anchor_groups"] == 15
    assert audit["positive_latency_duplicate_affected_rows"] == 30
    assert len(cohort) == EXPECTED_ROWS
    assert ordered_id_hash(cohort["event_id"].astype(str)) == EXPECTED_ORDERED_IDS_SHA256
    assert mapping["exclusion_reason"].value_counts().to_dict() == {
        "retained": 3660,
        "nonpositive_latency": 1072,
        "duplicate_partner_anchor": 15,
    }
    assert (cohort["latency_s"] > 0.0).all()
    assert not cohort.duplicated(
        ["self_participant_id", "source_recording", "selected_other_ipu_id"]
    ).any()


def test_interval_union_occupancy_merges_overlap_and_respects_half_open_boundaries() -> None:
    intervals = np.asarray([[-1.5, -0.5], [-1.0, -0.25], [0.0, 0.5]])
    assert interval_union_occupancy(intervals, start=-1.0, end=0.0) == pytest.approx(0.75)
    assert interval_union_occupancy(np.asarray([[0.0, 1.0]]), start=-1.0, end=0.0) == 0.0
    assert interval_union_occupancy(np.asarray([[-2.0, -1.0]]), start=-1.0, end=0.0) == 0.0


def test_cross_alignment_rows_scaling_and_exact_full_reduced_designs(prepared_metadata) -> None:
    cohort, _, audit, onset, offset, design = prepared_metadata
    assert onset["event_id"].tolist() == offset["event_id"].tolist() == cohort["event_id"].tolist()
    assert audit["chronology"]["changed_blocks_between_anchors"] == 0
    shared = [
        "self_rate",
        "partner_rate",
        "self_duration_s",
        "partner_duration_s",
        "latency",
        "time_within_run",
    ]
    np.testing.assert_array_equal(onset[shared].to_numpy(), offset[shared].to_numpy())
    for column in shared:
        assert onset[column].mean() == pytest.approx(0.0, abs=1e-12)
        assert onset[column].std(ddof=0) == pytest.approx(1.0)
    for alignment in ("self_onset", "partner_offset"):
        audit_design = design["designs"][alignment]
        assert audit_design["full_rank"] == len(audit_design["full_columns"])
        assert audit_design["reduced_designs"]["self_rate"]["removed_only"] == "self_rate"
        assert audit_design["reduced_designs"]["partner_rate"]["removed_only"] == "partner_rate"
        assert audit_design["reduced_designs"]["self_rate"]["rank"] == 8
        assert audit_design["reduced_designs"]["partner_rate"]["rank"] == 8
    assert int(offset["no_annotated_self_speech"].sum()) == 2554


def test_conditional_coefficient_recovery_with_correlated_rates() -> None:
    rng = np.random.default_rng(2026091601)
    self_rate = rng.normal(size=600)
    partner_rate = 0.65 * self_rate + rng.normal(scale=0.6, size=600)
    nuisance = rng.normal(size=(600, 6))
    design = np.column_stack([np.ones(600), self_rate, partner_rate, nuisance])
    truth = np.asarray([0.3, 1.75, -0.9, 0.2, -0.1, 0.05, 0.15, -0.2, 0.1])
    response = design @ truth
    estimate = np.linalg.lstsq(design, response, rcond=None)[0]
    np.testing.assert_allclose(estimate, truth, atol=1e-10)


def test_four_test_bonferroni_is_mapwise_and_clipped() -> None:
    values = np.asarray([[0.001, 0.02, 0.30]])
    np.testing.assert_allclose(bonferroni_four(values), [[0.004, 0.08, 1.0]])
    with pytest.raises(RevisionConfigError, match="outside"):
        bonferroni_four(np.asarray([-0.1]))


def test_alignment_specific_adjacency_dimensions() -> None:
    paths = default_input_paths("config/cercor_revision_2026.yaml")
    validation = json.loads(paths.epoch_validation.read_text())
    channels = validation["channels"]["ordered_names"]
    base = load_cercor_revision_config("config/cercor_revision_2026.yaml")
    onset = build_biosemi64_adjacency(channels, n_times=128, config=base)
    offset = build_biosemi64_adjacency(channels, n_times=64, config=base)
    assert onset.combined.shape == (8192, 8192)
    assert offset.combined.shape == (4096, 4096)
    assert onset.audit["sensor_matrix_sha256"] == offset.audit["sensor_matrix_sha256"]
    assert onset.audit["combined_sparse_sha256"] != offset.audit["combined_sparse_sha256"]


def test_crossed_runner_translates_frozen_tfce_names_and_executes_backend() -> None:
    base = load_cercor_revision_config("config/cercor_revision_2026.yaml")
    assert run_cli._tfce_parameters(base) == {
        "start": 0.0,
        "step": 0.2,
        "h_power": 2.0,
        "e_power": 0.5,
    }
    adjacency = sparse.diags(
        [np.ones(5), np.ones(5)], [-1, 1], shape=(6, 6), format="csr"
    )
    statistic = np.asarray([[0.0, 1.2, 1.1], [-1.4, -1.3, 0.0]])
    transformed = run_cli._configured_tfce(
        statistic, adjacency=adjacency, base_config=base
    )
    assert transformed.positive[0, 1] > 0
    assert transformed.negative[1, 0] > 0
    assert transformed.signed_by_observed_t[0, 1] > 0
    assert transformed.signed_by_observed_t[1, 0] < 0


def test_checkpoint_prefix_stability_and_cross_test_rejection(tmp_path: Path) -> None:
    metadata = pd.DataFrame(
        {
            "event_id": [f"e{x}" for x in range(8)],
            "subject_id": ["s1"] * 4 + ["s2"] * 4,
            "run": [1] * 8,
            "self_ipu_onset": np.arange(8, dtype=float),
        }
    )
    blocks = build_permutation_blocks(metadata)
    schedule = generate_permutation_schedule(blocks, n_permutations=4, seed=2026091601)
    checkpoint = tmp_path / "checkpoint.npz"

    def statistic(row_map):
        return np.asarray([[float(row_map[0] + 1)]])

    def transform(values):
        return SignedTfceMaps(positive=values, negative=np.zeros_like(values), signed_by_observed_t=values)

    first = run_resumable_null_batches(
        schedule=schedule,
        statistic_for_row_map=statistic,
        tfce_for_statistic=transform,
        checkpoint_path=checkpoint,
        batch_size=1,
        resume=False,
        target_permutations=2,
        checkpoint_metadata={"alignment": "self_onset", "effect": "self_rate"},
    )
    extended = run_resumable_null_batches(
        schedule=schedule,
        statistic_for_row_map=statistic,
        tfce_for_statistic=transform,
        checkpoint_path=checkpoint,
        batch_size=1,
        resume=True,
        target_permutations=4,
        checkpoint_metadata={"alignment": "self_onset", "effect": "self_rate"},
    )
    np.testing.assert_array_equal(first, extended[:2])
    with pytest.raises(RevisionConfigError, match="identity changed"):
        run_resumable_null_batches(
            schedule=schedule,
            statistic_for_row_map=statistic,
            tfce_for_statistic=transform,
            checkpoint_path=checkpoint,
            batch_size=1,
            resume=True,
            target_permutations=4,
            checkpoint_metadata={"alignment": "partner_offset", "effect": "self_rate"},
        )


def test_protected_output_routing_refuses_overwrite(tmp_path: Path) -> None:
    root = tmp_path / "cercor_revision_2026"
    guard = RevisionOutputGuard(root=root)
    path = guard.resolve_run_output(
        run_identity="crossed-test",
        level=__import__("rate.revision.identity", fromlist=["RunLevel"]).RunLevel.DEVELOPMENT,
        logical_name="specific.json",
    )
    path.parent.mkdir(parents=True)
    path.write_text("{}")
    with pytest.raises(UnsafeRevisionPathError, match="overwrite"):
        guard.resolve_run_output(
            run_identity="crossed-test",
            level=__import__("rate.revision.identity", fromlist=["RunLevel"]).RunLevel.DEVELOPMENT,
            logical_name="specific.json",
        )


def test_prepare_dry_run_does_not_access_eeg(monkeypatch) -> None:
    monkeypatch.setattr(
        prepare_cli,
        "prepare_crossed_artifacts",
        lambda **_: pytest.fail("dry run accessed preparation or EEG"),
    )
    args = Namespace(
        config="config/cercor_crossed_alignment_2026.yaml",
        base_config="config/cercor_revision_2026.yaml",
        dry_run=True,
        extract_partner_offset=True,
    )
    assert prepare_cli.run(args) == 0
