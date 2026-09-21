"""Execution-only qualification for the authorized self-rate permutation extension."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from rate.config import load_yaml_config
from rate.revision.config import RevisionConfigError, configuration_hash
from rate.revision.paths import atomic_write_bytes
from rate.revision.provenance import sha256_file, utc_now

EXTENSION_CONFIG_PATH = Path("config/cercor_self_rate_5000_extension_2026.yaml")
EXTENSION_CONFIG_SHA256 = (
    "bd9da23eec99351294793fc479dcb879874834038d127a2f03f189a6bec5ae17"
)
MILESTONE_TARGETS = (500, 1000, 5000)


def load_extension_config(
    path: Path | str = EXTENSION_CONFIG_PATH,
) -> Mapping[str, Any]:
    payload = load_yaml_config(Path(path).resolve())
    if set(payload) != {"cercor_self_rate_5000_extension_2026"}:
        raise RevisionConfigError("Self-rate extension configuration root changed.")
    actual = configuration_hash(payload)
    if actual != EXTENSION_CONFIG_SHA256:
        raise RevisionConfigError(
            f"Self-rate extension configuration hash changed: {actual}."
        )
    return payload["cercor_self_rate_5000_extension_2026"]


def numeric_prefix_sha256(values: np.ndarray, count: int) -> str:
    prefix = np.ascontiguousarray(np.asarray(values, dtype=float)[: int(count)])
    return hashlib.sha256(prefix.view(np.uint8)).hexdigest()


def extension_manifest_path(parent_manifest: Path) -> Path:
    identity = hashlib.sha256(parent_manifest.name.encode("utf-8")).hexdigest()[:16]
    return parent_manifest.parent / f"permutation-extension-5000__{identity}.json"


def qualify_parent_checkpoint(
    *,
    analysis: str,
    extension: Mapping[str, Any],
    parent_manifest: Path,
    checkpoint: Path,
) -> Mapping[str, Any]:
    try:
        frozen = extension["analyses"][analysis]
    except KeyError as exc:
        raise RevisionConfigError(
            f"Analysis is absent from the authorized extension: {analysis}."
        ) from exc
    manifest = json.loads(parent_manifest.read_text(encoding="utf-8"))
    lifecycle = manifest.get("lifecycle", {})
    if lifecycle.get("status") != "success" or not lifecycle.get("complete"):
        raise RevisionConfigError("The historical 500 manifest is not successful.")
    manifest_hash = sha256_file(parent_manifest)
    if manifest_hash != frozen["parent_manifest_sha256"]:
        raise RevisionConfigError("The historical 500 manifest identity changed.")
    with np.load(checkpoint, allow_pickle=False) as stored:
        completed = int(stored["completed_permutations"].item())
        schedule_hash = str(stored["schedule_sha256"].item())
        maxima = np.asarray(stored["null_maxima"], dtype=float)
    if completed < 500 or completed > 5000 or completed % 5:
        raise RevisionConfigError("Extension checkpoint completion is invalid.")
    if maxima.shape != (5000,):
        raise RevisionConfigError("Extension checkpoint does not have 5,000 slots.")
    if not np.isfinite(maxima[:completed]).all() or np.isfinite(maxima[completed:]).any():
        raise RevisionConfigError("Extension checkpoint completion mask is invalid.")
    if schedule_hash != frozen["schedule_sha256"]:
        raise RevisionConfigError("Extension master schedule identity changed.")
    prefix_hash = numeric_prefix_sha256(maxima, 500)
    if prefix_hash != frozen["prefix_500_null_maxima_sha256"]:
        raise RevisionConfigError("The completed 500-record prefix changed.")
    if completed == 500 and sha256_file(checkpoint) != frozen["parent_checkpoint_sha256"]:
        raise RevisionConfigError("The historical 500 checkpoint identity changed.")
    return {
        "status": "qualified",
        "analysis": analysis,
        "completed_permutations": completed,
        "schedule_sha256": schedule_hash,
        "prefix_500_null_maxima_sha256": prefix_hash,
        "parent_manifest": str(parent_manifest),
        "parent_manifest_sha256": manifest_hash,
        "parent_checkpoint": str(checkpoint),
        "historical_500_checkpoint_sha256": frozen["parent_checkpoint_sha256"],
        "extension_configuration_sha256": EXTENSION_CONFIG_SHA256,
    }


def snapshot_historical_run(
    *, run_root: Path, analysis: str, parent_manifest: Path
) -> Mapping[str, Any]:
    """Hard-link the complete pre-extension run into an immutable 500 snapshot."""
    snapshot_root = run_root / "historical_targets" / "500"
    inventory_path = snapshot_root / "snapshot_inventory.json"
    if inventory_path.is_file():
        inventory = json.loads(inventory_path.read_text(encoding="utf-8"))
        for item in inventory.get("files", []):
            copied = snapshot_root / item["relative_path"]
            if not copied.is_file() or sha256_file(copied) != item["sha256"]:
                raise RevisionConfigError("Historical 500 snapshot changed.")
        return inventory
    if snapshot_root.exists():
        raise RevisionConfigError("Historical 500 snapshot is incomplete.")
    staging = snapshot_root.parent / f".500-building-{os.getpid()}"
    if staging.exists():
        raise RevisionConfigError("Historical snapshot staging path already exists.")
    source_files = sorted(
        path
        for directory in (run_root / "outputs", run_root / "manifests")
        for path in directory.rglob("*")
        if path.is_file()
    )
    if parent_manifest not in source_files:
        raise RevisionConfigError("Historical manifest is outside the snapshotted run.")
    records: list[dict[str, Any]] = []
    staging.mkdir(parents=True)
    for source in source_files:
        relative = source.relative_to(run_root)
        destination = staging / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        os.link(source, destination)
        records.append(
            {
                "relative_path": str(relative),
                "sha256": sha256_file(source),
                "size_bytes": source.stat().st_size,
            }
        )
    inventory = {
        "schema_version": "self-rate-historical-target-snapshot-1.0.0",
        "analysis": analysis,
        "target_permutations": 500,
        "created_at_utc": utc_now(),
        "source_run_root": str(run_root),
        "source_manifest": str(parent_manifest),
        "source_manifest_sha256": sha256_file(parent_manifest),
        "storage": "hard_links_preserving_pre_extension_inodes",
        "files": records,
    }
    atomic_write_bytes(
        staging / "snapshot_inventory.json",
        (json.dumps(inventory, indent=2, sort_keys=True) + "\n").encode("utf-8"),
    )
    os.replace(staging, snapshot_root)
    return inventory
