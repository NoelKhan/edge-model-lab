"""Where edge-model-lab keeps its data (git-ignored)."""

from __future__ import annotations

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def data_dir() -> Path:
    """Root for leaderboard, caches and reports. Override with EML_DATA_DIR."""
    p = Path(os.environ.get("EML_DATA_DIR") or PROJECT_ROOT / ".data")
    p.mkdir(parents=True, exist_ok=True)
    return p
