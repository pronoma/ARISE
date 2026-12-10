from __future__ import annotations

import sys

from arise_wce.cli import main


if __name__ == "__main__":
    main(["ablate", *sys.argv[1:]])
