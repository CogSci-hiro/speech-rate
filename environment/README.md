# Reproduction environments

The accepted-v1 workflow was validated on macOS arm64 with Python 3.14.0 and
R 4.5.3. `requirements-reproducibility.lock.txt` is the exact Python package
inventory used for the bounded validation. Create a clean environment with:

```bash
python3.14 -m venv .venv
source .venv/bin/activate
python -m pip install -r environment/requirements-reproducibility.lock.txt
python -m pip install --no-deps -e .
PYTHONPATH=src python environment/verify_environment.py
```

`r-packages-reproducibility.lock.tsv` records the exact R package closure used
by the behavioural gatekeeper. The versions are historically evidenced and
were re-checked in the local R 4.5.3 installation. Build them from exact CRAN
source versions into a new empty library and source cache. These locations
match the default used by the reproduction setup command:

```bash
speech_rate_r_env="$HOME/.local/share/speech-rate/environment/R-4.5.3"
mkdir -p "$speech_rate_r_env/library" "$speech_rate_r_env/source-cache"
Rscript environment/install_r_environment.R \
  "$speech_rate_r_env/library" "$speech_rate_r_env/source-cache"
```

The installer selects CRAN Archive when the current repository has advanced,
checks each source and installed version, records every source URL and SHA-256
in `r_environment_manifest.json`, and invokes the strict verifier. The source
cache and manifest should be retained with the run. An existing non-empty
library is rejected to prevent mixed environments. To recheck it independently:

```bash
R_LIBS_USER="$speech_rate_r_env/library" \
R_LIBS_SITE="$speech_rate_r_env/library" \
  Rscript environment/verify_r_environment.R
```

The verifier rejects non-recommended packages that resolve outside the supplied
isolated library. The Python lock was installation-tested in an isolated
virtual environment. The R inventory was version/import-tested against the
existing local R 4.5.3 installation, without changing it; the stricter
isolated-origin verification will pass only after the exact closure is rebuilt
in a new library. Portability to Linux and Intel macOS remains unverified.
