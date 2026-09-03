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
    "build_run_identity",
    "capture_git_state",
    "configuration_hash",
    "identify_input",
    "load_cercor_revision_config",
    "plan_revision_run",
    "validate_manifest_payload",
]
