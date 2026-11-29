# Release permutation decision — 2026-10-12

For the v1 release candidate, the primary self-rate EEG analysis uses its saved
5,000-permutation result. The partner-rate analysis and every retained self-rate
sensitivity or exploratory permutation analysis use saved 1,000-permutation
results. Leave-one-dyad-out refits remain descriptive and do not acquire a
permutation count.

This record supersedes `config/cercor_self_rate_5000_extension_2026.yaml` only
for selecting evidence and figures for the v1 release. It does not erase or
reinterpret that earlier plan, its manifests, its checkpoints, or any saved
results. The release decision is recorded because it was explicitly authorized
for release preparation; no result-dependent rationale is inferred.

The correction families are unchanged. Early baseline, detrending, duration
omission, and partner-speech occupancy are corrected within their respective
sensor–time maps. The within–between and previous-speech tests retain the saved
additional two-test correction. Figure differences remain descriptive and are
not formal comparisons among models or preprocessing choices.
