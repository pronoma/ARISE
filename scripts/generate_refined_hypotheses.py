"""Explicit entry point for the critical refined-hypothesis JSON generation stage."""

from __future__ import annotations

import sys

from arise_wce.cli import main


if __name__ == "__main__":
    main(["generate", *sys.argv[1:]])
