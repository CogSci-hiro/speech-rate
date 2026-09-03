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
from rate.revision.epochs import (
    EpochTimeGeometry,
    SourceInventory,
    apply_epoch_variant,
    build_time_geometry,
    extract_epoch_variant,
)
from rate.revision.metadata import (
    CANONICAL_COLUMNS,
    CanonicalMetadataResult,
    build_canonical_metadata,
    canonical_table_hash,
    event_id_set_hash,
    ordered_id_hash,
)
from rate.revision.permutation import (
    ConstrainedPermutationResult,
    PermutationBlocks,
    PermutationSchedule,
    apply_row_map,
    build_permutation_blocks,
    generate_permutation_schedule,
    monte_carlo_corrected_p_values,
    reconstruct_permuted_response,
    run_constrained_lmeeeg_permutation,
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
    "ConstrainedPermutationResult",
    "EpochTimeGeometry",
    "REVISION_ID",
    "RevisionConfig",
    "RevisionConfigError",
    "RevisionOutputGuard",
    "RevisionManifestSession",
    "RevisionRunPlan",
    "RevisionRunSpec",
    "RunLevel",
    "ScientificRunMetadata",
    "SourceInventory",
    "UnsafeRevisionPathError",
    "GitState",
    "InputIdentity",
    "PermutationBlocks",
    "PermutationSchedule",
    "base_manifest_payload",
    "apply_epoch_variant",
    "apply_row_map",
    "build_canonical_metadata",
    "build_run_identity",
    "build_time_geometry",
    "build_permutation_blocks",
    "canonical_table_hash",
    "capture_git_state",
    "configuration_hash",
    "event_id_set_hash",
    "extract_epoch_variant",
    "generate_permutation_schedule",
    "identify_input",
    "load_cercor_revision_config",
    "monte_carlo_corrected_p_values",
    "ordered_id_hash",
    "plan_revision_run",
    "reconstruct_permuted_response",
    "run_constrained_lmeeeg_permutation",
    "validate_manifest_payload",
]
