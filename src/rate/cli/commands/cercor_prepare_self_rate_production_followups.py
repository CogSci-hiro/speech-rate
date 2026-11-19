"""Prepare result-independent metadata for self-rate production follow-ups."""

from __future__ import annotations

import json
import os
from argparse import ArgumentParser, Namespace
from pathlib import Path
from typing import Any, Mapping

import pandas as pd

from rate.revision.crossed_alignment import _source_inventory_table, default_input_paths
from rate.revision.epochs import load_and_validate_canonical_metadata
from rate.revision.metadata import load_shifted_annotation_intervals
from rate.revision.provenance import capture_git_state, execution_branch_allowed, sha256_file, utc_now
from rate.revision.self_rate_production_followups import CONFIG_PATH, CONFIG_SHA256, load_followup_config, preparation_outputs, preparation_root, prepare_prospective_specificity, prepare_within_between
from rate.util import write_parquet_dataframe

REQUIRES_CONFIG = False


def add_subparser(subparsers) -> ArgumentParser:
    parser = subparsers.add_parser("cercor-prepare-self-rate-production-followups", help="Prepare protected self-rate follow-up metadata.")
    parser.add_argument("--config", default=str(CONFIG_PATH))
    parser.add_argument("--base-config", default="config/cercor_revision_2026.yaml")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--execute", action="store_true")
    return parser


def register_subparser(subparsers) -> ArgumentParser:
    return add_subparser(subparsers)


def _atomic_parquet(path: Path, table: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True); temporary = path.with_name(f".{path.name}.building-{os.getpid()}")
    if path.exists() or temporary.exists(): raise RuntimeError(f"Refusing to overwrite {path}")
    try:
        write_parquet_dataframe(table, temporary); os.link(temporary, path)
    finally: temporary.unlink(missing_ok=True)


def _atomic_json(path: Path, value: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True); temporary = path.with_name(f".{path.name}.building-{os.getpid()}")
    if path.exists() or temporary.exists(): raise RuntimeError(f"Refusing to overwrite {path}")
    try:
        temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n"); os.link(temporary, path)
    finally: temporary.unlink(missing_ok=True)


def run(args: Namespace, config=None) -> int:
    del config
    spec = load_followup_config(args.config); paths = default_input_paths(args.base_config); root = preparation_root(args.base_config); outputs = preparation_outputs(root)
    plan = {"status": "ready", "configuration_sha256": CONFIG_SHA256, "protected_root": str(root), "outputs": {k:str(v) for k,v in outputs.items()}, "metadata_only": True, "eeg_access": False}
    if args.dry_run or not args.execute: print(json.dumps(plan,indent=2,sort_keys=True)); return 0
    git = capture_git_state(Path.cwd())
    if git.dirty or not execution_branch_allowed(git): raise RuntimeError("Preparation requires a clean authorized execution branch.")
    if any(path.exists() for path in outputs.values()): raise RuntimeError("Refusing to overwrite existing follow-up preparation.")
    canonical = load_and_validate_canonical_metadata(paths.canonical); annotations = load_shifted_annotation_intervals(pd.read_csv(paths.events)); inventory = _source_inventory_table(paths.source_inventory)
    within, within_audit = prepare_within_between(canonical); prospective, selection, prospective_audit = prepare_prospective_specificity(canonical, annotations, inventory)
    audit = {"within_between": within_audit, "prospective_specificity": prospective_audit}
    _atomic_parquet(outputs["within_between_metadata.parquet"], within); _atomic_parquet(outputs["prospective_metadata.parquet"], prospective); _atomic_parquet(outputs["previous_self_selection.parquet"], selection); _atomic_json(outputs["metadata_audit.json"], audit)
    manifest = {**plan, "status": "success", "lifecycle": {"complete": True, "completed_at_utc": utc_now()}, "git": git.as_dict(), "resolved_specification": spec, "inputs": [{"path":str(p),"sha256":sha256_file(p)} for p in (paths.canonical,paths.events,paths.source_inventory)], "outputs": [{"path":str(p),"sha256":sha256_file(p),"size_bytes":p.stat().st_size} for k,p in outputs.items() if k != "manifest"], "audit": audit}
    _atomic_json(outputs["manifest"], manifest); print(json.dumps(manifest,indent=2,sort_keys=True)); return 0
