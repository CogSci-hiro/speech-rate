"""Stable internal API for protected Cerebral Cortex revision runs."""

from rate.revision.config import (
    DEFAULT_REVISION_CONFIG_PATH,
    REVISION_ID,
    RevisionConfig,
    RevisionConfigError,
    configuration_hash,
    load_cercor_revision_config,
)
from rate.revision.identity import RevisionRunSpec, RunLevel, build_run_identity
from rate.revision.metadata import (
    CANONICAL_COLUMNS,
    CanonicalMetadataResult,
    build_canonical_metadata,
    canonical_table_hash,
    event_id_set_hash,
    ordered_id_hash,
)
from rate.revision.paths import RevisionOutputGuard, UnsafeRevisionPathError
from rate.revision.planning import RevisionRunPlan, plan_revision_run
from rate.revision.provenance import (
    GitState,
    InputIdentity,
    RevisionManifestSession,
    ScientificRunMetadata,
    base_manifest_payload,
    capture_git_state,
    identify_input,
    validate_manifest_payload,
)

__all__ = [
    "DEFAULT_REVISION_CONFIG_PATH",
    "CANONICAL_COLUMNS",
    "CanonicalMetadataResult",
    "REVISION_ID",
    "RevisionConfig",
    "RevisionConfigError",
    "RevisionOutputGuard",
    "RevisionManifestSession",
    "RevisionRunPlan",
    "RevisionRunSpec",
    "RunLevel",
    "ScientificRunMetadata",
    "UnsafeRevisionPathError",
    "GitState",
    "InputIdentity",
    "base_manifest_payload",
    "build_canonical_metadata",
    "build_run_identity",
    "canonical_table_hash",
    "capture_git_state",
    "configuration_hash",
    "event_id_set_hash",
    "identify_input",
    "load_cercor_revision_config",
    "ordered_id_hash",
    "plan_revision_run",
    "validate_manifest_payload",
]
