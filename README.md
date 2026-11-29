# Pre-speech EEG covaries with upcoming speech rate during conversation

This repository accompanies the accepted manuscript by Hiroyoshi Yamasaki,
Philippe Blache, and Daniele Schön. It tests whether neural activity before a
speaker begins an utterance covaries with the rate of that upcoming speech in
natural conversation.

Conversational partners can align their speaking rates, but behavioural
coupling alone cannot show whether an upcoming production rate is reflected in
neural activity before articulation. The study therefore combines turn-level
behavioural models with pre-speech EEG analyses of self and partner rate.

The preserved evidence supports a positive frontocentral association between
pre-onset EEG and upcoming **self** speech rate, approximately 1.05–0.30 s
before speech onset. No corrected association was found for upcoming partner
speech rate. These are observational sensor-space results: they do not
establish causality, identify a neural source, or resolve the mechanism linking
conversation to speech production.

> **Reproduction status.** The numerical values and figures below come from
> indexed, previously completed release evidence. Full recomputation and its
> predeclared comparisons have not been verified.

## Reproduce the analysis

From the repository root, [set up the locked Python and R
environments](environment/README.md), then run:

```bash
python -m rate.reproducibility configure --snapshot-root /path/to/verified-snapshot
snakemake --cores 5 --dry-run reproduce
snakemake --cores 5 reproduce
```

The setup command needs only the archive path for the standard layout. It
writes `config/reproducibility.local.yaml` without touching the archive.
Use `--run-root /path/to/new-run` to put the run on another disk. Keep the
existing config when resuming. Run the full workflow from a clean
reproduction checkout, and see the [reproduction guide](docs/reproducibility.md)
for storage requirements, custom layouts, and validation.

## Paper overview

| Item | Accepted v1 analysis |
| --- | --- |
| Sample | 4,747 speech events, 30 participants, 15 dyads |
| Setting | DUET dual-EEG dataset; face-to-face French Diapix conversations in which dyads identified differences between related images |
| EEG | 64 Hz; inference restricted to `-2 <= t < 0 s` |
| Primary model | `EEG ~ self_rate + latency + duration_s + time_within_run + run + (1 | subject_id)` |
| Primary inference | 5,000 constrained residual circular-shift permutations; joint two-sided TFCE correction within the sensor-time map |
| Partner-rate inference | 1,000 permutations using the corresponding corrected sensor-time procedure |
| Retained checks | Early baseline, pre-onset detrending, duration omission, within/between decomposition, previous-self-speech controls, partner-speech occupancy, overlap adjustment, and descriptive leave-one-dyad-out refits |

The saved release evidence records:

- a primary self-rate minimum corrected `p = .0116`, 286 significant
  sensor-time nodes, and a positive frontocentral component spanning
  approximately -1.047 to -0.297 s;
- no corrected partner-rate association (minimum corrected `p = .7343`); and
- descriptive leave-one-dyad-out refits, with no inferential test attached.

## Key figures

### Behavioural rate coupling

![Behavioural speech-rate distributions, participant estimates, adjacent-turn association, and model coefficients](docs/assets/readme/behavioural-rate-coupling.png)

Saved-result rendering of the behavioural figure candidate. The exact accepted
export is not present in the preservation snapshot, so this is deliberately
labelled a candidate rather than the final journal asset.

### Primary self-rate EEG association

![Primary self-rate sensor-time coefficient map with frontocentral component](docs/assets/readme/primary-self-rate-eeg.png)

Saved-result rendering of the preserved definitive primary result.

### Retained robustness analyses

![Six retained self-rate robustness analyses rendered with a common plotter](docs/assets/readme/self-rate-robustness.png)

Saved-result rendering of the retained 1,000-permutation robustness analyses.
Figure identities, source hashes, and accepted-asset limitations are documented
in [docs/accepted_asset_mapping.md](docs/accepted_asset_mapping.md).

## Reproduction boundary

The accepted v1 workflow begins with preserved analysis-ready derivatives:

- the submitted event table and frozen 4,747-event common-case selection;
- manually curated inter-pausal-unit annotations;
- preprocessed continuous EEG after manual ICA classification; and
- raw BIDS and ICA roots used for custody and identity checks.

It does **not** recreate the speech annotations or manual ICA decisions. The
supported claim is therefore analysis-ready derivatives to paper results, not
raw data to paper. Controlled inputs are external to Git. The exact boundary,
validation gates, and expected comparisons are in
[docs/reproducibility.md](docs/reproducibility.md) and
[docs/result_reproduction_matrix.csv](docs/result_reproduction_matrix.csv).

## Workflow

The root [Snakefile](Snakefile) is the supported v1 entry point. In conceptual
order it:

1. verifies the locked Python and R environments and protected input roots;
2. prepares canonical metadata and the frozen epoch index;
3. runs the behavioural models;
4. computes primary self-rate inference (1,000-permutation intermediate gate,
   then the definitive 5,000-permutation target);
5. computes partner-rate and retained sensitivity analyses at 1,000
   permutations;
6. runs descriptive leave-one-dyad-out refits; and
7. validates and renders the supported figures.

The supported saved-result figure-only route, which does not fit models or run
permutations, is:

```bash
snakemake --cores 1 figures_from_saved_results
```

## Repository map

| Path | Role |
| --- | --- |
| `Snakefile` | Supported accepted-v1 workflow entry point |
| `workflow/rules/reproduce_v1.smk` | Current v1 orchestration and validation gates |
| `src/rate/revision/` | Current behavioural, EEG, permutation, diagnostic, and rendering implementation |
| `config/` | Versioned schemas, frozen analysis configuration, and local-path template |
| `environment/` | Locked Python/R inventories and environment verifiers |
| `release/v1/` | Saved baseline evidence index and release metadata |
| `docs/` | Reproduction protocol, result matrix, asset mapping, and scientific decisions |
| `docs/production/` | Historical production and recovery records, separate from setup |
| `workflow/Snakefile`, `workflow/rules/lmeeeg.smk`, `src/rate/lmeeeg/`, `legacy/phase/` | Historical pre-review workflow and local lmeEEG implementation retained for v0 provenance |

## Current and historical lmeEEG code

The accepted-v1 route does not execute the historical local
`src/rate/lmeeeg/` implementation or the old `workflow/Snakefile`. Current EEG
fitting uses the externally installed `lmeeeg` package through the controlled
wrappers in `src/rate/revision/`. Historical code remains in Git so that the
pre-review analyses—including nested EEG, topographic similarity, and variance
partitioning—remain inspectable and recoverable; those analyses are not current
v1 evidence.

The boundary is important because `workflow/rules/reproduce_v1.smk` is current
despite living under `workflow/`. See
[docs/legacy-lmeeeg.md](docs/legacy-lmeeeg.md) before using or interpreting any
historical entry point.

## Data, environment, and reproducibility

- The manuscript names planned OpenNeuro accession `ds007764`; this checkout
  does not independently establish that the accession is publicly available.
- Controlled analysis-ready derivatives, annotations, raw-BIDS custody roots,
  ICA roots, and saved results are deliberately not stored in Git.
- The validated execution target is macOS arm64 with Python 3.14.0 and R 4.5.3.
  Exact inventories and verification scripts are in `environment/`.
- Atomic checkpoints and validated manifests support safe resumption. The
  workflow never treats historical fit or permutation outputs as newly
  recomputed results.
- Saved-result figure rendering verifies declared source identities before
  rendering, but it is not a substitute for a full recomputation.

## Versions and recovery

- Pre-review v0 candidate: `58558beb1197e339391b06a0eb7a1217f57d7c76`.
- Reviewed numerical-evidence base: `0af0fbbee7ea64fd78bd7abb549feca5a7c7ede0`.
- No v0 or v1 release tag is created by the documentation work in this branch.

Restore instructions, Git bundles, data checksums, and dirty-state evidence are
described in the [refactor and recovery report](docs/production/REFACTOR_REPORT.md).
The candidate boundaries remain subject to the release-readiness evidence
recorded there; a commit hash alone does not establish the historical manuscript
snapshot.

## Citation, authors, and contact

Until a final bibliographic record and DOI are recorded in this repository,
cite the accepted manuscript as:

> Yamasaki, H., Blache, P., & Schön, D. *Pre-speech EEG covaries with upcoming
> speech rate during conversation*. Accepted manuscript, *Cerebral Cortex*.

Authors: Hiroyoshi Yamasaki, Philippe Blache, and Daniele Schön. Correspondence:
[Daniele Schön](mailto:daniele.schon@univ-amu.fr).

No software license file is currently present. Reuse rights should therefore
not be inferred from public repository access; the repository owner should add
an explicit license before a public release.

## Further documentation

- [Reproducibility protocol](docs/reproducibility.md)
- [Production and recovery records](docs/production/README.md)
- [Result reproduction matrix](docs/result_reproduction_matrix.csv)
- [Accepted-asset mapping](docs/accepted_asset_mapping.md)
- [README figure provenance](docs/assets/readme/README.md)
- [Legacy lmeEEG boundary](docs/legacy-lmeeeg.md)
