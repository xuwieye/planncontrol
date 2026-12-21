#!/usr/bin/env python3
"""Executable wrapper for :mod:`workflow_pipeline`.

The wrapper adds ``d405_handeye`` to ``sys.path`` so it works from any current
directory on Orin or in the development checkout.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "d405_handeye"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from workflow_pipeline import main  # noqa: E402


if __name__ == "__main__":
    raise SystemExit(main())
