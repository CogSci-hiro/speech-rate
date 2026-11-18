# Reproduction environments

The accepted-v1 workflow was validated on macOS arm64 with Python 3.14.2 and
R 4.5.3. `requirements-reproducibility.lock.txt` is the exact Python package
inventory used for the bounded validation. Create a clean environment with:

```bash
python3.14 -m venv .venv-reproduce
.venv-reproduce/bin/pip install -r environment/requirements-reproducibility.lock.txt
.venv-reproduce/bin/pip install --no-deps -e .
PYTHONPATH=src .venv-reproduce/bin/python environment/verify_environment.py
```

`r-packages-reproducibility.lock.tsv` records the exact R package closure used
by the behavioural gatekeeper. The versions are historically evidenced and
were re-checked in the local R 4.5.3 installation. They are not a claim that a
particular CRAN snapshot will retain source tarballs forever. Install these
versions in an isolated R library, then run:

```bash
R_LIBS_USER=/absolute/path/to/isolated-R-library \
R_LIBS_SITE=/absolute/path/to/isolated-R-library \
  Rscript environment/verify_r_environment.R
```

The verifier rejects non-recommended packages that resolve outside the supplied
isolated library. The Python lock was installation-tested in an isolated
virtual environment. The R inventory was version/import-tested against the
existing local R 4.5.3 installation, without changing it; the stricter
isolated-origin verification will pass only after the exact closure is rebuilt
in a new library. Portability to Linux and Intel macOS remains unverified.
