"""Focused execution-interface tests for self-rate production follow-ups."""

from __future__ import annotations

import json

import numpy as np
from scipy import sparse

from rate.cli.commands.cercor_run_self_rate_production_followup import (
    _configured_tfce,
    _run_paths,
    _write_completed_manifest,
    bonferroni_two,
    finalize_maps,
)
from rate.revision.config import load_cercor_revision_config
from rate.revision.eeg_gatekeeper import SignedTfceMaps
from rate.revision.self_rate_production_followups import load_followup_config


def test_bonferroni_two_is_elementwise_and_capped() -> None:
    result = bonferroni_two(np.asarray([[0.01, 0.30, 0.80]]))
    assert np.array_equal(result, np.asarray([[0.02, 0.60, 1.0]]))


def test_real_tfce_interface_accepts_frozen_keywords() -> None:
    spec = load_followup_config()
    statistic = np.asarray([[0.0, 2.0, 2.5], [-1.0, -2.0, 0.0]])
    adjacency = sparse.csr_matrix(
        np.asarray(
            [
                [0, 1, 0, 1, 0, 0],
                [1, 0, 1, 0, 1, 0],
                [0, 1, 0, 0, 0, 1],
                [1, 0, 0, 0, 1, 0],
                [0, 1, 0, 1, 0, 1],
                [0, 0, 1, 0, 1, 0],
            ],
            dtype=int,
        )
    )
    transformed = _configured_tfce(statistic, adjacency=adjacency, spec=spec)
    assert transformed.positive.shape == statistic.shape
    assert transformed.negative.shape == statistic.shape
    assert np.isfinite(transformed.signed_by_observed_t).all()


def test_finalize_empty_family_mask_is_valid() -> None:
    observed = SignedTfceMaps(
        positive=np.asarray([[1.0, 0.0]]),
        negative=np.zeros((1, 2)),
        signed_by_observed_t=np.asarray([[1.0, 0.0]]),
    )
    result = finalize_maps(
        analysis="within_between",
        t_map=np.asarray([[1.0, 0.0]]),
        observed_tfce=observed,
        null_maxima=np.asarray([2.0, 3.0, 4.0]),
        channels=("Cz",),
        times=np.asarray([-0.2, -0.1]),
        adjacency=sparse.csr_matrix(np.asarray([[0, 1], [1, 0]])),
    )
    assert result["nodes_p_family"] == 0
    assert result["components_p_family"] == []


def test_completed_manifest_atomic_write_supports_long_destination_name(tmp_path) -> None:
    # The real prospective run's final filename fits NAME_MAX, while appending the
    # old ".complete-<pid>" suffix did not. The shared atomic writer hashes the
    # temporary sibling name so publication remains atomic and portable.
    manifest_path = tmp_path / ("m" * 230 + ".json")
    manifest_path.write_text('{"lifecycle": {"complete": false}}\n')

    payload = {"lifecycle": {"complete": True, "status": "success"}}
    _write_completed_manifest(manifest_path, payload)

    assert json.loads(manifest_path.read_text()) == payload
    assert list(tmp_path.iterdir()) == [manifest_path]


def test_extension_paths_preserve_500_outputs_and_use_short_manifest_name() -> None:
    base = load_cercor_revision_config("config/cercor_revision_2026.yaml")
    identity, outputs, parent_manifest = _run_paths(
        base, "prospective_specificity", "a" * 64, 4657, target=1000
    )

    assert outputs["summary.json"].name == f"{identity}__summary_1000.json"
    assert outputs["sensor_time_maps.npz"].name == (
        f"{identity}__sensor_time_maps_1000.npz"
    )
    assert parent_manifest.name == f"{identity}__run_provenance_manifest.json"
    assert outputs["manifest"].name.startswith("permutation-extension-5000__")
    assert len(outputs["manifest"].name) < 80
