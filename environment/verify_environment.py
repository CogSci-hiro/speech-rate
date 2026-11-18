from __future__ import annotations

import importlib.metadata
import platform
from pathlib import Path

import rate


EXPECTED = {
    "lmeeeg": "0.4.0",
    "mne": "1.11.0",
    "numpy": "2.4.3",
    "pandas": "3.0.1",
    "pyarrow": "23.0.1",
    "pytest": "9.0.2",
    "snakemake": "9.17.2",
    "statsmodels": "0.14.6",
}

EXPECTED_PYTHON = "3.14.0"
if platform.python_version() != EXPECTED_PYTHON:
    raise SystemExit(
        f"Python: expected {EXPECTED_PYTHON}, observed {platform.python_version()}"
    )

for package, expected in EXPECTED.items():
    observed = importlib.metadata.version(package)
    if observed != expected:
        raise SystemExit(f"{package}: expected {expected}, observed {observed}")

repository = Path(__file__).resolve().parents[1]
origin = Path(rate.__file__).resolve()
if not origin.is_relative_to(repository):
    raise SystemExit(f"rate import resolves outside this checkout: {origin}")
print(f"Python environment verified; rate import: {origin}")
