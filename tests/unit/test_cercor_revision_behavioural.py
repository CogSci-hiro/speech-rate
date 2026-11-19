"""Synthetic tests for the protected Step 6 behavioural gatekeeper."""

from __future__ import annotations

import copy
import json
import os
import subprocess
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import rate.revision.behavioural as behavioural
from rate.revision import RevisionConfigError, load_cercor_revision_config
from rate.revision.config import configuration_hash
from rate.revision.metadata import event_id_set_hash, ordered_id_hash

CONFIG = Path("config/cercor_revision_2026.yaml")
R_SCRIPT = Path("workflow/scripts/cercor_behavioural_gatekeeper.R")


def _canonical_fixture() -> pd.DataFrame:
    event_ids = [f"event-{index}" for index in range(6)]
    return pd.DataFrame(
        {
            "event_id": event_ids,
            "self_participant_id": ["s1"] * 3 + ["s2"] * 3,
            "dyad_id": ["d1"] * 6,
            "self_rate": [4.0, 5.0, 6.0, 4.5, 5.5, 6.5],
            "other_rate": [3.0, 4.0, 5.0, 3.5, 4.5, 5.5],
            "other_rate_within": [-1.0, 0.0, 1.0, -1.0, 0.0, 1.0],
            "other_rate_between": [-0.25] * 3 + [0.25] * 3,
            "latency_s": [0.2, 0.1, -0.1, 0.3, 0.2, -0.2],
            "time_within_run": [0.0, 0.5, 1.0, 0.0, 0.5, 1.0],
            "run_progression_numeric": [1, 1, 1, 1, 1, 1],
            "self_duration_s": [0.5, 0.6, 0.7, 0.5, 0.6, 0.7],
            "lag2_other_rate": [2.0, 4.0, np.nan, 3.0, 5.0, np.nan],
            "lag2_available": [True, True, False, True, True, False],
            "lag2_timing_violation": [False] * 6,
            "lag2_offset_to_self_onset_s": [1.0, 0.8, np.nan, 0.9, 0.7, np.nan],
        }
    )


def _patch_fixture_identity(monkeypatch: pytest.MonkeyPatch, table: pd.DataFrame) -> None:
    ids = table["event_id"].tolist()
    monkeypatch.setattr(behavioural, "EXPECTED_PRIMARY_ROWS", 6)
    monkeypatch.setattr(behavioural, "EXPECTED_LAG2_ROWS", 4)
    monkeypatch.setattr(behavioural, "EXPECTED_PARTICIPANTS", 2)
    monkeypatch.setattr(behavioural, "EXPECTED_DYADS", 1)
    monkeypatch.setattr(
        behavioural, "EXPECTED_ORDERED_EVENT_IDS_SHA256", ordered_id_hash(ids)
    )
    monkeypatch.setattr(
        behavioural, "EXPECTED_EVENT_ID_SET_SHA256", event_id_set_hash(ids)
    )
    monkeypatch.setattr(
        behavioural,
        "canonical_table_hash",
        lambda value: behavioural.EXPECTED_CANONICAL_TABLE_SHA256,
    )


def test_preparation_derives_lag2_centering_and_row_identities(monkeypatch) -> None:
    table = _canonical_fixture()
    _patch_fixture_identity(monkeypatch, table)
    config = load_cercor_revision_config(CONFIG)

    result = behavioural.prepare_behavioural_data(table, config)

    assert result.row_identities["primary"]["rows"] == 6
    assert result.row_identities["joint_lag2_complete"]["rows"] == 4
    assert result.row_identities["excluded_from_joint"]["rows"] == 2
    available = result.table["lag2_available"]
    means = result.table.loc[available].groupby("subject_id")[
        "other_rate_lag2_within"
    ].mean()
    np.testing.assert_allclose(means.to_numpy(), 0.0, atol=1e-12)
    assert result.table["self_rate_z"].std(ddof=0) == pytest.approx(1.0)


def test_preparation_fails_closed_on_lag2_timing_violation(monkeypatch) -> None:
    table = _canonical_fixture()
    table.loc[0, "lag2_timing_violation"] = True
    _patch_fixture_identity(monkeypatch, table)
    config = load_cercor_revision_config(CONFIG)

    with pytest.raises(RevisionConfigError, match="timing violation"):
        behavioural.prepare_behavioural_data(table, config)


def test_compatibility_proof_hashes_metadata_semantics(monkeypatch) -> None:
    config = load_cercor_revision_config(CONFIG)
    snapshot = config.snapshot()
    producer_hash = configuration_hash(snapshot)
    monkeypatch.setattr(behavioural, "EXPECTED_PRODUCER_CONFIG_SHA256", producer_hash)
    manifest = {
        "configuration": {"sha256": producer_hash, "snapshot": snapshot},
        "selected_events": {
            "ordered_event_ids_sha256": behavioural.EXPECTED_ORDERED_EVENT_IDS_SHA256,
            "total_trials": behavioural.EXPECTED_PRIMARY_ROWS,
        },
    }

    proof = behavioural.build_compatibility_proof(manifest, config)

    assert proof["compatible"] is True
    assert proof["metadata_semantics"]["producer_sha256"] == proof[
        "metadata_semantics"
    ]["consumer_sha256"]
    assert proof["pre_existing_behavioural_analysis_semantics"]["identical"] is True
    assert proof["all_configuration_changes_allowed"] is True

    changed = copy.deepcopy(manifest)
    changed["configuration"]["snapshot"]["cercor_revision_2026"]["events"][
        "minimum_syllables"
    ] = 4
    changed_hash = configuration_hash(changed["configuration"]["snapshot"])
    changed["configuration"]["sha256"] = changed_hash
    monkeypatch.setattr(behavioural, "EXPECTED_PRODUCER_CONFIG_SHA256", changed_hash)
    with pytest.raises(RevisionConfigError, match="semantics changed"):
        behavioural.build_compatibility_proof(changed, config)


def test_compatibility_proof_allows_only_declared_output_relocation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    output_root = tmp_path / "output" / "cercor_revision_2026"
    monkeypatch.setenv("RATE_REPRO_OUTPUT_ROOT", str(output_root))
    monkeypatch.setenv("RATE_REPRO_PROTECTED_ROOTS", str(tmp_path / "protected"))
    monkeypatch.setenv("RATE_REPRO_REPOSITORY_ROOT", str(Path.cwd().resolve()))
    monkeypatch.setenv("RATE_REPRO_EXECUTION", "1")
    config = load_cercor_revision_config(CONFIG)
    snapshot = config.snapshot()
    producer_hash = configuration_hash(snapshot)
    manifest = {
        "configuration": {"sha256": producer_hash, "snapshot": snapshot},
        "git": {"dirty": False},
        "selected_events": {
            "ordered_event_ids_sha256": behavioural.EXPECTED_ORDERED_EVENT_IDS_SHA256,
            "total_trials": behavioural.EXPECTED_PRIMARY_ROWS,
        },
    }

    proof = behavioural.build_compatibility_proof(manifest, config)

    assert proof["compatible"] is True
    assert proof["all_configuration_changes"] == ["paths.revised_output_root"]

    invalid = copy.deepcopy(config.operational_overrides)
    invalid["effective_value"] = str(tmp_path / "different")
    invalid_config = replace(config, operational_overrides=invalid)
    with pytest.raises(RevisionConfigError, match="not the declared"):
        behavioural.build_compatibility_proof(manifest, invalid_config)


def test_r_backend_parses_and_freezes_sequential_controls() -> None:
    parsed = subprocess.run(
        ["Rscript", "-e", f"parse(file={str(R_SCRIPT)!r})"],
        check=False,
        capture_output=True,
        text=True,
    )
    assert parsed.returncode == 0, parsed.stderr
    source = R_SCRIPT.read_text(encoding="utf-8")
    assert 'optimizer = "bobyqa"' in source
    assert "maxfun = 200000L" in source
    assert 'optimizer = "nloptwrap"' in source
    assert "maxeval = 200000L" in source
    assert "isSingular(model, tol = 1e-4)" in source
    assert "mclapply" not in source
    assert "makeCluster" not in source


@pytest.mark.skipif(
    os.environ.get("RATE_RUN_R_INTEGRATION") != "1",
    reason="opt-in sequential R mixed-model integration test",
)
def test_r_backend_end_to_end_on_synthetic_data(tmp_path, monkeypatch) -> None:
    rng = np.random.default_rng(20260903)
    participants = np.repeat([f"s{i:02d}" for i in range(20)], 30)
    subject_index = np.repeat(np.arange(20), 30)
    dyads = np.array([f"d{i // 2:02d}" for i in subject_index])
    n = len(participants)
    within = rng.normal(size=n)
    within -= pd.Series(within).groupby(participants).transform("mean").to_numpy()
    between_subject = rng.normal(scale=0.7, size=20)
    between = between_subject[subject_index]
    latency = rng.normal(scale=0.4, size=n)
    time_within_run = rng.uniform(size=n)
    run = rng.integers(1, 5, size=n)
    duration = rng.uniform(0.35, 1.5, size=n)
    subject_intercepts = rng.normal(scale=0.6, size=20)
    subject_slopes = rng.normal(loc=0.25, scale=0.12, size=20)
    dyad_intercepts = rng.normal(scale=0.45, size=10)
    lag2_within = 0.35 * within + rng.normal(scale=0.9, size=n)
    lag2_within -= (
        pd.Series(lag2_within).groupby(participants).transform("mean").to_numpy()
    )
    lag2_between_subject = rng.normal(scale=0.6, size=20)
    lag2_between = lag2_between_subject[subject_index]
    self_rate = (
        5.0
        + subject_intercepts[subject_index]
        + dyad_intercepts[subject_index // 2]
        + subject_slopes[subject_index] * within
        + 0.15 * between
        + 0.08 * lag2_within
        - 0.1 * latency
        + 0.05 * time_within_run
        + 0.03 * run
        + rng.normal(scale=0.65, size=n)
    )
    lag2_available = np.ones(n, dtype=bool)
    lag2_available[np.arange(0, n, 30)] = False
    frame = pd.DataFrame(
        {
            "event_id": [f"synthetic-{i:04d}" for i in range(n)],
            "subject_id": participants,
            "dyad_id": dyads,
            "self_rate": self_rate,
            "other_rate_within": within,
            "other_rate_between": between,
            "latency": latency,
            "time_within_run": time_within_run,
            "run": run,
            "duration_s": duration,
            "lag2_available": lag2_available,
            "other_rate_lag2_within": np.where(
                lag2_available, lag2_within, np.nan
            ),
            "other_rate_lag2_between": np.where(
                lag2_available, lag2_between, np.nan
            ),
            "self_rate_z": (self_rate - self_rate.mean()) / self_rate.std(ddof=0),
            "other_rate_within_z": within / within.std(ddof=0),
        }
    )
    input_path = tmp_path / "synthetic.csv"
    frame.to_csv(input_path, index=False, na_rep="<NA>")
    output_names = [
        "models.rds",
        "coefficients.csv",
        "lrt.csv",
        "r2.csv",
        "ci.csv",
        "diagnostics.json",
        "residuals.csv",
        "influence.csv",
        "decision.json",
        "session.txt",
    ]
    output_paths = [tmp_path / name for name in output_names]
    monkeypatch.setenv("RATE_CERCOR_BEHAVIOURAL_SYNTHETIC_TEST", "1")

    behavioural.run_r_backend(R_SCRIPT, [input_path, *output_paths])

    assert all(path.is_file() and path.stat().st_size > 0 for path in output_paths)
    lrt = pd.read_csv(tmp_path / "lrt.csv")
    assert set(lrt["model"]) == {
        "primary_adjacent_rate",
        "joint_lag2_specificity",
    }
    assert (lrt["df"] == 1).all()
    decision = json.loads((tmp_path / "decision.json").read_text())
    assert decision["standalone_adjacent_or_lag2_models_fitted"] is False
