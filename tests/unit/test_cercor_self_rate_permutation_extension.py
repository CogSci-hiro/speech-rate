"""Focused tests for the execution-only 5,000-permutation extension."""

from __future__ import annotations

import hashlib
import json
import os

import numpy as np

from rate.revision.provenance import sha256_file
from rate.revision.self_rate_permutation_extension import (
    EXTENSION_CONFIG_SHA256,
    load_extension_config,
    numeric_prefix_sha256,
    qualify_parent_checkpoint,
    snapshot_historical_run,
)


def test_extension_configuration_is_frozen() -> None:
    extension = load_extension_config()
    assert EXTENSION_CONFIG_SHA256 == (
        "bd9da23eec99351294793fc479dcb879874834038d127a2f03f189a6bec5ae17"
    )
    assert extension["status"]["fixed_final_target"] == 5000
    assert extension["status"]["milestone_targets"] == [500, 1000, 5000]
    assert extension["status"]["significance_based_stopping_prohibited"] is True


def test_parent_qualification_preserves_exact_500_prefix(tmp_path) -> None:
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps({"lifecycle": {"status": "success", "complete": True}})
    )
    maxima = np.full(5000, np.nan)
    maxima[:500] = np.arange(500, dtype=float)
    checkpoint = tmp_path / "checkpoint.npz"
    np.savez_compressed(
        checkpoint,
        schedule_sha256=np.asarray("schedule"),
        completed_permutations=np.asarray(500),
        null_maxima=maxima,
    )
    extension = {
        "analyses": {
            "test": {
                "parent_manifest_sha256": sha256_file(manifest),
                "parent_checkpoint_sha256": sha256_file(checkpoint),
                "schedule_sha256": "schedule",
                "prefix_500_null_maxima_sha256": numeric_prefix_sha256(maxima, 500),
            }
        }
    }

    qualified = qualify_parent_checkpoint(
        analysis="test",
        extension=extension,
        parent_manifest=manifest,
        checkpoint=checkpoint,
    )

    assert qualified["completed_permutations"] == 500
    assert qualified["prefix_500_null_maxima_sha256"] == numeric_prefix_sha256(
        maxima, 500
    )


def test_historical_snapshot_survives_atomic_source_replacement(tmp_path) -> None:
    run_root = tmp_path / "run"
    outputs = run_root / "outputs"
    manifests = run_root / "manifests"
    outputs.mkdir(parents=True)
    manifests.mkdir()
    result = outputs / "checkpoint.npz"
    result.write_bytes(b"500-prefix")
    parent_manifest = manifests / "manifest.json"
    parent_manifest.write_text('{"lifecycle": {"status": "success"}}\n')

    inventory = snapshot_historical_run(
        run_root=run_root,
        analysis="test",
        parent_manifest=parent_manifest,
    )
    snapshot = run_root / "historical_targets" / "500" / "outputs" / result.name
    original_hash = hashlib.sha256(b"500-prefix").hexdigest()
    assert sha256_file(snapshot) == original_hash
    assert inventory["source_manifest_sha256"] == sha256_file(parent_manifest)

    replacement = outputs / ".replacement"
    replacement.write_bytes(b"extended-prefix")
    os.replace(replacement, result)

    assert sha256_file(snapshot) == original_hash
    assert snapshot_historical_run(
        run_root=run_root,
        analysis="test",
        parent_manifest=parent_manifest,
    )["files"] == inventory["files"]
