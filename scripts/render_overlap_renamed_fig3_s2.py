"""Compatibility wrapper for the validated v1 release-figure command.

The historical script relabelled already-rendered arrays and could preserve
obsolete permutation counts.  The release command instead loads and validates
the exact saved 1,000-permutation sources before applying overlap terminology.
"""

from __future__ import annotations

import sys

from rate.cli.main import main


if __name__ == "__main__":
    raise SystemExit(main(["cercor-figure-release-v1", *sys.argv[1:]]))
