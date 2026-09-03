"""Synthetic tests for result-free Cerebral Cortex canonical metadata."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from rate.revision import RevisionConfig, RevisionConfigError
from rate.revision.metadata import (
    CANONICAL_COLUMNS,
    add_sequence_lag2,
    build_canonical_metadata,
    canonical_table_hash,
    event_id_set_hash,
    merge_intervals,
    occupancy_for_onset,
    ordered_id_hash,
    validate_canonical_metadata,
    write_canonical_outputs,
)


def _config_for_two_rows() -> RevisionConfig:
    from rate.revision import load_cercor_revision_config

    frozen = load_cercor_revision_config("config/cercor_revision_2026.yaml")
    data = copy.deepcopy(frozen.snapshot())
    population = data["cercor_revision_2026"]["population"]
    population["common_case"].update(observations=2, participants=1, dyads=1)
    population["latency_subsets"]["positive"]["observations"] = 1
    population["latency_subsets"]["negative"]["observations"] = 1
    population["latency_subsets"]["zero"]["observations"] = 0
    return RevisionConfig(
        source_path=frozen.source_path,
        data=data,
        config_hash=frozen.config_hash,
        structure_hash=frozen.structure_hash,
    )


def _event(
    event_id: str,
    speaker: str,
    listener: str,
    onset: float,
    offset: float,
    *,
    latency: float = np.nan,
    other_rate: float = np.nan,
    other_syllables: float = np.nan,
    other_duration: float = np.nan,
) -> dict:
    syllables = 4.0 if speaker == "p1" else 3.0
    duration = offset - onset
    return {
        "event_id": event_id,
        "subject_id": speaker,
        "speaker": speaker,
        "listener": listener,
        "dyad_id": "dyad-01",
        "task": "task-a",
        "run": 1,
        "t_onset": onset,
        "t_offset": offset,
        "latency": latency,
        "time_within_run": onset / 10.0,
        "duration_s": duration,
        "syllables": syllables,
        "self_rate": syllables / duration,
        "other_rate": other_rate,
        "other_n_syllables": other_syllables,
        "other_ipu_duration": other_duration,
        "annotations_path": "/synthetic/annotations.csv",
    }


def _synthetic_inputs() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    events = pd.DataFrame(
        [
            _event("partner-a", "p2", "p1", 0.0, 0.5),
            _event("partner-b", "p2", "p1", 1.0, 1.5),
            _event(
                "self-1",
                "p1",
                "p2",
                1.6,
                2.1,
                latency=0.1,
                other_rate=6.0,
                other_syllables=3.0,
                other_duration=0.5,
            ),
            _event(
                "self-2",
                "p1",
                "p2",
                2.4,
                2.9,
                latency=-0.1,
                other_rate=6.0,
                other_syllables=3.0,
                other_duration=0.5,
            ),
            _event("partner-c", "p2", "p1", 2.0, 2.5),
        ]
    )
    selection = pd.DataFrame({"event_id": ["self-1", "self-2"]})
    annotations = pd.DataFrame(
        {
            "source_annotation_id": ["a", "b", "c"],
            "dyad_id": ["dyad-01"] * 3,
            "subject_id": ["p2"] * 3,
            "task": ["task-a"] * 3,
            "run": [1] * 3,
            "t_onset": [0.0, 1.0, 2.0],
            "t_offset": [0.5, 1.5, 2.5],
            "duration_s": [0.5] * 3,
            "syllables": [3.0] * 3,
        }
    )
    return events, selection, annotations


def _result():
    events, selection, annotations = _synthetic_inputs()
    return build_canonical_metadata(
        events, selection, annotations, _config_for_two_rows()
    )


def test_builder_is_deterministic_and_hashes_order_and_set_separately() -> None:
    first = _result()
    second = _result()

    pd.testing.assert_frame_equal(first.table, second.table)
    assert tuple(first.table.columns) == CANONICAL_COLUMNS
    assert canonical_table_hash(first.table) == canonical_table_hash(second.table)
    assert ordered_id_hash(["a", "b"]) != ordered_id_hash(["b", "a"])
    assert event_id_set_hash(["a", "b"]) == event_id_set_hash(["b", "a"])


def test_frozen_configuration_contains_every_required_count() -> None:
    from rate.revision import load_cercor_revision_config

    population = load_cercor_revision_config(
        "config/cercor_revision_2026.yaml"
    ).revision["population"]
    assert population["common_case"] == {
        "observations": 4747,
        "participants": 30,
        "dyads": 15,
        "row_key": "event_id",
        "order_key": ["subject_id", "run", "self_ipu_onset", "event_id"],
        "require_identical_rows_for_comparative_models": True,
        "require_identical_rows_across_permutations": True,
    }
    assert {
        key: value["observations"]
        for key, value in population["latency_subsets"].items()
    } == {"positive": 3675, "negative": 1070, "zero": 2}


def test_within_between_decomposition_centres_and_reconstructs() -> None:
    table = _result().table

    assert (
        table.groupby("self_participant_id")["other_rate_within"].mean().abs().max()
        < 1e-12
    )
    assert (
        table["other_rate_within"]
        + table["other_rate_between"]
        + table["grand_mean_other_rate"]
    ).equals(table["other_rate"])
    assert (
        table.groupby("self_participant_id")["other_rate_between"].nunique().eq(1).all()
    )


def test_sequence_lag_uses_predecessor_and_reports_definition_change() -> None:
    result = _result()

    assert result.table["lag2_other_event_id"].tolist() == ["partner-a", "partner-b"]
    assert result.table["lag2_available"].all()
    assert result.validation_summary["lag2"]["overall"]["definitions_different"] == 1
    assert result.validation_summary["lag2"]["overall"]["timing_violations"] == 0


def test_sequence_lag_stops_at_boundary_and_rejects_noncompleted_candidate() -> None:
    table = pd.DataFrame(
        {
            "event_id": ["self-a", "self-b"],
            "dyad_id": ["d", "d"],
            "task": ["t", "t"],
            "run": [1, 2],
            "partner_participant_id": ["p", "p"],
            "selected_other_ipu_id": ["p-first", "p-later"],
            "self_onset_s": [1.0, 2.0],
            "latency_class": ["positive_latency", "negative_latency"],
        }
    )
    eligible = pd.DataFrame(
        {
            "event_id": ["other-run", "p-first", "p-before", "p-later"],
            "dyad_id": ["d", "d", "d", "d"],
            "task": ["t", "t", "t", "t"],
            "run": [0, 1, 2, 2],
            "speaker": ["p", "p", "p", "p"],
            "t_onset": [0.0, 0.5, 1.8, 1.9],
            "t_offset": [0.4, 0.9, 2.1, 2.2],
            "self_rate": [5.0] * 4,
            "duration_s": [0.4, 0.4, 0.3, 0.3],
            "syllables": [3.0] * 4,
        }
    )

    enriched, audit = add_sequence_lag2(table, eligible)

    assert not enriched.loc[0, "lag2_available"]
    assert pd.isna(enriched.loc[0, "lag2_other_event_id"])
    assert not enriched.loc[0, "lag2_timing_violation"]
    assert not enriched.loc[1, "lag2_available"]
    assert enriched.loc[1, "lag2_timing_violation"]
    assert audit["overall"]["timing_violations"] == 1


@pytest.mark.parametrize(
    ("intervals", "duration", "count", "present"),
    [
        ([], 0.0, 0, False),
        ([(8.0, 10.0)], 2.0, 1, False),
        ([(7.0, 8.5)], 0.5, 1, False),
        ([(8.0, 8.5), (9.0, 9.5)], 1.0, 2, False),
        ([(8.0, 9.0), (9.0, 10.0)], 2.0, 2, False),
        ([(8.0, 9.5), (9.0, 10.0)], 2.0, 2, False),
        ([(9.5, 10.5)], 0.5, 1, True),
    ],
)
def test_occupancy_union_clipping_and_boundaries(
    intervals, duration: float, count: int, present: bool
) -> None:
    actual = occupancy_for_onset(10.0, intervals)

    assert actual["partner_speech_duration_pre_s"] == pytest.approx(duration)
    assert actual["partner_speech_occupancy_pre"] == pytest.approx(duration / 2.0)
    assert actual["partner_ipu_count_pre"] == count
    assert actual["partner_speech_present_at_self_onset"] is present


def test_touching_intervals_are_merged() -> None:
    assert merge_intervals([(0.0, 1.0), (1.0, 2.0)]) == [(0.0, 2.0)]


def test_same_context_and_exact_rate_reconstruction_fail_closed() -> None:
    events, selection, annotations = _synthetic_inputs()
    events.loc[events["event_id"] == "partner-b", "task"] = "wrong-task"
    with pytest.raises(RevisionConfigError, match="partner reconstruction"):
        build_canonical_metadata(events, selection, annotations, _config_for_two_rows())

    result = _result()
    invalid = result.table.copy()
    invalid.loc[0, "self_rate"] += 0.01
    with pytest.raises(RevisionConfigError, match="Self rate"):
        validate_canonical_metadata(
            invalid,
            submitted_event_ids=["self-1", "self-2"],
            config=_config_for_two_rows(),
            lag2_audit=result.validation_summary["lag2"],
        )


def test_ambiguous_duration_and_forbidden_outcome_columns_fail_closed() -> None:
    result = _result()
    invalid = result.table.copy()
    invalid["duration_s"] = invalid["self_duration_s"]
    invalid["eeg_amplitude"] = 0.0

    with pytest.raises(
        RevisionConfigError, match="Ambiguous duration_s alias|Forbidden EEG"
    ):
        validate_canonical_metadata(
            invalid,
            submitted_event_ids=["self-1", "self-2"],
            config=_config_for_two_rows(),
            lag2_audit=result.validation_summary["lag2"],
        )


def test_output_writer_refuses_overwrite_and_leaves_complete_bundle(
    tmp_path: Path,
) -> None:
    result = _result()
    names = (
        "canonical_metadata.parquet",
        "canonical_metadata.csv",
        "validation_summary.json",
        "trial_counts.csv",
        "data_dictionary.json",
    )
    output_paths = {name: tmp_path / name for name in names}

    write_canonical_outputs(result, output_paths)

    assert all(path.is_file() for path in output_paths.values())
    summary = json.loads(output_paths["validation_summary.json"].read_text())
    assert summary["status"] == "ok"
    with pytest.raises(RevisionConfigError, match="overwrite"):
        write_canonical_outputs(result, output_paths)
