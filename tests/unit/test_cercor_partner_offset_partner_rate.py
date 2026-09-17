"""Focused qualification tests for the fifth exploratory EEG extension."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from rate.cli.commands import cercor_run_partner_offset_partner_rate_eeg as runner
from rate.revision.config import RevisionConfigError
from rate.revision.crossed_alignment import load_prepared_manifest, preparation_outputs, preparation_root
from rate.revision.eeg_gatekeeper import SignedTfceMaps, run_resumable_null_batches
from rate.revision.permutation import build_permutation_blocks, generate_permutation_schedule


def test_configuration_freezes_exact_single_rate_model() -> None:
    spec = runner.load_extension_config()
    assert runner.CONFIG_SHA256 == "fa4df0b65050d1ddb76da037f889c9958949a9d755ae4b0c03729e6426994d0a"
    assert spec["model"]["full_formula"] == "EEG ~ partner_rate + latency + partner_duration_s + time_within_run + run + (1 | subject_id)"
    assert spec["model"]["reduced_formula"] == "EEG ~ latency + partner_duration_s + time_within_run + run + (1 | subject_id)"
    assert spec["model"]["scaling"]["standardized"] == ["partner_rate", "latency", "partner_duration_s", "time_within_run"]
    assert spec["inference"]["tfce"] == {"start": 0.0, "step": 0.2, "h_power": 2.0, "e_power": 0.5}


def test_prepared_routing_scaling_and_rank() -> None:
    prep = preparation_outputs(preparation_root())
    raw = pd.read_parquet(prep["model_metadata_partner_offset.parquet"])
    table, audit = runner.prepare_model_metadata(raw, load_prepared_manifest("config/cercor_revision_2026.yaml"))
    assert len(table) == 3660 and table["subject_id"].nunique() == 30
    assert audit["recording_blocks"] == 238
    assert audit["full_rank"] == 6 and audit["reduced_rank"] == 5
    assert audit["removed_only"] == "partner_rate"
    validation = json.loads(prep["partner_offset_extraction_validation.json"].read_text())
    assert validation["reloaded_ordered_data_sha256"] == runner.EXPECTED_RESPONSE_SHA256


def test_real_tfce_interface_uses_backend_names() -> None:
    spec = runner.load_extension_config()
    adjacency = sparse.diags([np.ones(5), np.ones(5)], [-1, 1], shape=(6, 6), format="csr")
    transformed = runner._configured_tfce(np.asarray([[0.0, 1.2, 1.1], [-1.4, -1.3, 0.0]]), adjacency=adjacency, spec=spec)
    assert transformed.positive[0, 1] > 0 and transformed.negative[1, 0] > 0


def test_family5_and_finalization_empty_and_nonempty_masks() -> None:
    adjacency = sparse.eye(2, format="csr")
    channels, times = ["A"], np.asarray([-1.0, -0.5])
    t = np.asarray([[2.0, -3.0]])
    tfce = SignedTfceMaps(positive=np.asarray([[2.0, 0.0]]), negative=np.asarray([[0.0, 3.0]]), signed_by_observed_t=np.asarray([[2.0, -3.0]]))
    empty = runner.finalize_maps(t_map=t, observed_tfce=tfce, null_maxima=np.ones(19) * 10.0, channels=channels, times=times, adjacency=adjacency)
    assert empty["nodes_p_map"] == empty["nodes_p_family5"] == 0
    nonempty = runner.finalize_maps(t_map=t, observed_tfce=tfce, null_maxima=np.zeros(500), channels=channels, times=times, adjacency=adjacency)
    assert nonempty["nodes_p_map"] == nonempty["nodes_p_family5"] == 2
    assert len(nonempty["components_p_map"]) == len(nonempty["components_p_family5"]) == 2
    np.testing.assert_allclose(nonempty["p_family5"], 5.0 * nonempty["p_map"])


def test_checkpoint_prefix_and_other_identity_rejection(tmp_path: Path) -> None:
    metadata = pd.DataFrame({"event_id": [f"e{x}" for x in range(8)], "subject_id": ["s1"] * 4 + ["s2"] * 4, "run": [1] * 8, "self_ipu_onset": np.arange(8, dtype=float)})
    schedule = generate_permutation_schedule(build_permutation_blocks(metadata), n_permutations=4, seed=2026091601)
    checkpoint = tmp_path / "checkpoint.npz"
    def statistic(row_map): return np.asarray([[float(row_map[0] + 1)]])
    def transform(values): return SignedTfceMaps(values, np.zeros_like(values), values)
    first = run_resumable_null_batches(schedule=schedule, statistic_for_row_map=statistic, tfce_for_statistic=transform, checkpoint_path=checkpoint, batch_size=1, resume=False, target_permutations=2, checkpoint_metadata={"analysis_name": "fifth"})
    extended = run_resumable_null_batches(schedule=schedule, statistic_for_row_map=statistic, tfce_for_statistic=transform, checkpoint_path=checkpoint, batch_size=1, resume=True, target_permutations=4, checkpoint_metadata={"analysis_name": "fifth"})
    np.testing.assert_array_equal(first, extended[:2])
    with pytest.raises(RevisionConfigError, match="identity changed"):
        run_resumable_null_batches(schedule=schedule, statistic_for_row_map=statistic, tfce_for_statistic=transform, checkpoint_path=checkpoint, batch_size=1, resume=True, target_permutations=4, checkpoint_metadata={"analysis_name": "crossed_joint"})
