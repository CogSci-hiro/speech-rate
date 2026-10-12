"""Compatibility wrapper for the validated v1 release-figure command.

The earlier one-off renderer selected a 5,000-permutation early-baseline map,
500-permutation production checks, and one pooled self-rate SD for every panel.
Those choices are not valid for the v1 release.  This wrapper now delegates to
the exact-milestone, panel-specific release command.
"""

from __future__ import annotations

import sys

from rate.cli.main import main


if __name__ == "__main__":
    raise SystemExit(main(["cercor-figure-release-v1", *sys.argv[1:]]))
