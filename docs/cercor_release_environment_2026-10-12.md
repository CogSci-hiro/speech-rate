# Release environment record — 2026-10-12

## Historical scientific results

The protected EEG manifests record Python 3.14.0 with `lmeeeg` 0.4.0, MNE
1.11.0, NumPy 2.4.3, pandas 3.0.1, SciPy 1.17.1, and statsmodels 0.14.6. These
versions describe the saved scientific results; they are not reconstructed from
current dependency ranges.

The protected behavioural session record reports R 4.5.3 on
`aarch64-apple-darwin25.3.0`, with OpenBLAS 0.3.31 and these attached packages:
`jsonlite` 2.0.0, `performance` 0.16.0, `lmerTest` 3.2-1, `lme4` 2.0-1, and
`Matrix` 1.7-4. The full session record remains beside the behavioural result.

## Local release validation

The isolated release worktree was validated with Python 3.14.0 and:

- rate 0.1.0
- lmeeeg 0.4.0
- MNE 1.11.0
- NumPy 2.4.3
- pandas 3.0.1
- SciPy 1.17.1
- statsmodels 0.14.6
- Matplotlib 3.10.8
- PyArrow 23.0.1
- scikit-learn 1.8.0
- PyYAML 6.0.3
- pytest 9.0.2

Imports were pinned with `PYTHONPATH` to the isolated release worktree because a
shared editable installation otherwise resolved to the dirty main checkout.
Figure rendering used one thread for OpenMP, OpenBLAS, MKL, Accelerate/vecLib,
NumExpr, and BLIS. No dependency was installed or upgraded during release
preparation.
