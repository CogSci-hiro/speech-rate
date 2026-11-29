# Full accepted-v1 reproduction report

Status: **IN PROGRESS — final comparisons pending**

The definitive rerun is active. This documentation update did not inspect,
interact with, or infer progress from that run. This report will be completed
from workflow-produced evidence after the run exits. Until every required row
passes, it must not be read as a claim of full reproduction.

## Execution identity

- Repository: `/Users/hiro/.codex/worktrees/speech-rate-reproducibility-v1/speech-rate`
- Branch: `codex/reproducibility-refactor-v1`
- Scientific implementation commit before this report: `538a26c8c55224a6388eaee495d6ac970d5b7ceb`
- The exact clean checkout commit used at launch is recorded in the external
  `execution_manifest.json` and will be copied here after completion.
- Preserved baseline: `/Volumes/workdata/archive/speech-rate-preservation-20261118`
- Run root: `/Volumes/workdata/reproductions/speech-rate-v1-20261119`
- Work root: `/Volumes/workdata/reproductions/speech-rate-v1-20261119/work`
- Output root: `/Volumes/workdata/reproductions/speech-rate-v1-20261119/output`
- Launch command: `/private/tmp/speech-rate-repro-env-test/bin/snakemake --cores 5 reproduce`

No push, tag, merge, release, or publication is authorized by this run.

## Starting-input boundary

The claim boundary is preserved analysis-ready derivatives to supported paper
results. It begins with the historical event table, submitted common-case
selection, curated IPU annotations, and preprocessed continuous EEG after
manual ICA classification. Raw BIDS and ICA roots are custody/identity inputs;
manual annotations and ICA decisions are not regenerated. This is not a
raw-to-paper claim.

The prepared input manifest records 12,201 source events, 4,747 selected
events, 30 participants, 15 dyads, 252 annotation files, and 252 qualified
continuous recordings. The ordered selected-event SHA-256 is
`7b9693f70d9461cc5ab129e5a929835a2e4e3571abdd7b2e68ae6d64829fbdd6`.
The manifest SHA-256 is
`82268cfbf62454bd306df2c88df04f639930ece20efab21bce25686c6f631842`.

## Environments and storage

- Python: 3.14.0, exact package lock, import pinned to this checkout.
- R: 4.5.3 with every non-recommended locked package built from exact CRAN
  source into `environment/R-library-v2`.
- R source URLs and SHA-256 values are recorded in
  `environment/r_environment_manifest.json` (SHA-256
  `c9be66559f60e997e9fab2f162d4b08f6fcfeadf44703014e2ebef259ff78465`).
- Environment preflight state SHA-256:
  `2405f9e737f1b8add2e2962b381bc2d9b570707b34a900f0deddf462d518e7b5`.
  It records the corrected Python 3.14.0 assertion and the final lock hashes.
- Filesystem: exFAT external volume. Same-directory `os.replace` completed and
  was recorded before launch. Available capacity was 3.1 TiB, versus a 50 GiB
  launch threshold. Historical generated results occupy about 3.7 GiB and
  historical consumed preprocessed inputs about 38 GiB; no input copy is made.
- Five permutation workers, batch size five, and one thread for OpenMP,
  OpenBLAS, MKL, vecLib, NumExpr, and BLIS are fixed.

Targets are exactly 5,000 primary self-rate permutations, 1,000 partner-rate
permutations, 1,000 for each retained secondary permutation analysis, and 15
descriptive leave-one-dyad-out refits with no significance tests.

## Comparison criteria fixed before execution

These criteria were declared before inspecting any recomputed scientific
result:

1. Event membership/order, participant/dyad counts, epoch order, channel/time
   axes, formulas, design-column names/order, exclusions, seeds, schedules,
   permutation totals, correction-family labels, tested predictors, scaling
   constants, and significant masks must match exactly.
2. Checkpoint null distributions and corrected p-value arrays must match
   exactly. They are deterministic and discrete under the frozen schedules.
3. EEG coefficient, partial-t, TFCE, and observed-model arrays are first tested
   byte-for-byte and element-for-element. If bytes differ only because of
   container metadata, array equality is decisive. A non-exact floating array
   is reported with maximum absolute and relative differences; it passes only
   if `abs(new-reference) <= 1e-12 + 1e-10 * abs(reference)` at every finite
   element and all masks/conclusions remain exact. This tolerance reflects
   last-bit floating-point variation only and was fixed before results.
4. Behavioural coefficients, standard errors, intervals, likelihoods, and test
   statistics are tested exactly first. Because source-built R numerical
   libraries may differ at the last bits, numeric fields may pass at
   `abs(new-reference) <= 1e-10 + 1e-8 * abs(reference)`. Event counts, terms,
   model formulas, convergence/singularity decisions, and scientific decisions
   remain exact requirements.
5. JSON key ordering, timestamps, absolute relocated paths, Git/runtime
   provenance, archive compression metadata, and serialized object bytes are
   not scientific equality criteria. Every difference is still inventoried.
6. Figure source arrays, panel values, units, masks, and labels must meet the
   criteria above. Raster/PDF/SVG bytes may differ because of metadata or
   renderer serialization; figures require a manual visual inspection.
7. Any failure outside these predeclared bounds is material. Dependent
   expensive work is paused at the earliest observed divergence; methods,
   seeds, reference values, and tolerances are not changed to force a pass.

## Protected baseline fingerprints before execution

- `CHECKSUMS.sha256`: `413640f1a9e68facf47c3351a278849505a5978b30d9390567514aeaed5d033f`
- `SNAPSHOT_MANIFEST.tsv`: `1c421179d2e037ce9bd338168f7d84d31b5b6d4f25b6a61cd048b524c5a34b83`
- Raw-BIDS manifest: `ef8c9a12e9b8f8c9924753e637ffe642463c80e6613595c8f59ca904ab641b26`
- ICA manifest: `fe8f3c1861413990ed2fb36e7452485dcab7a347135857eea146f9ea1b0bf587`
- Annotation manifest: `8420044226632a003c6724bdfc3282113ca6bb647ca736bca5b55469b62e478c`
- Results manifest: `c73c876859cc743e33b74824d002d6f79e4f133f04f54f86328a7cebe07584ac`
- Evidence index: `a952d26f69cd9eb3f33c9ae018470b0e8d6a7d0ed489de80ffd9dfc1e463391c`

The same manifest identities will be checked after execution. Final protected
verification will use the preservation checksum manifests rather than infer
immutability merely from separate output paths.

## Runtime and interruptions

In progress. No progress percentage or ETA is asserted here because this
documentation-only update did not inspect the active process, logs,
checkpoints, or outputs. The final report will record launch/completion times,
process identifiers, restarts, checkpoint recovery, measured disk growth, and
available resource metrics from workflow-produced evidence.

## Result comparisons

Pending. Every supported row in `docs/result_reproduction_matrix.csv` must be
reported with baseline identity, recomputed identity, maximum differences,
pass/fail status, and conclusion status. Accepted manuscript and exact final
figure-export mapping remain unavailable and cannot be silently upgraded from
candidate status.

## Final decision

Pending. Full reproduction may be claimed only if the workflow completes and
all required comparisons pass from the derivative starting boundary above.
