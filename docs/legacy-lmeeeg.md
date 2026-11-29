# Current and historical lmeEEG paths

This repository intentionally retains two generations of EEG-analysis code.
They serve different purposes and should not be treated as interchangeable.

## Accepted-v1 route

The supported current entry point is the root `Snakefile`, which includes
`workflow/rules/reproduce_v1.smk`. Current EEG fitting and permutation logic
live under `src/rate/revision/`. That implementation calls the externally
installed `lmeeeg` fitting API through controlled revision wrappers and adds the
accepted-v1 event selection, design validation, constrained permutation
schedules, correction families, checkpointing, provenance, and result checks.

The presence of `reproduce_v1.smk` below `workflow/` does not make it legacy.
Follow the root `Snakefile`, not the historical workflow entry point, for the
accepted analysis.

## Historical route retained for v0

The following paths preserve the pre-review implementation and workflow:

- `workflow/Snakefile`;
- `workflow/rules/lmeeeg.smk` and the historical workflow scripts it calls;
- `src/rate/lmeeeg/`; and
- `legacy/phase/`.

They support inspection and recovery of the pre-review nested EEG,
topographic-similarity, variance-partitioning, and related analyses. They are
not evidence for the accepted-v1 conclusions and are not invoked by the root
v1 workflow.

Retention does not imply that every historical path has been independently
validated in the current environment, nor that the code is obsolete for all
historical purposes. Its role is provenance and recoverability. Do not rewrite
historical outputs, substitute them for current recomputation, or infer that a
historical result belongs in the accepted paper merely because it remains in
Git.

## Practical guidance

For accepted-v1 reproduction:

1. use the root `Snakefile` and the locked environment;
2. configure only the declared external input and new output roots;
3. follow `docs/reproducibility.md` and its predeclared comparison gates; and
4. treat `release/v1/evidence_index.json` as the indexed saved baseline, not as
   proof that a new run passed.

For pre-review recovery, begin with the candidate v0 history and the
preservation records in the [refactor and recovery report](production/REFACTOR_REPORT.md).
Keep the resulting provenance and outputs separate from accepted-v1 evidence.

Related documentation:

- [Reproducibility protocol](reproducibility.md)
- [Result reproduction matrix](result_reproduction_matrix.csv)
- [Accepted-asset mapping](accepted_asset_mapping.md)
- [Production and recovery records](production/README.md)
