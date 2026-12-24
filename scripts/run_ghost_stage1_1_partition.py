"""ARANYA Mission 12 — Stage 1.1 Runner (CAL/BLIND Partition Manifest).

Reads ONLY header + `site_id` (index 0) from `reference_occupancy.csv`.

Usage:
    python scripts/run_ghost_stage1_1_partition.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from src.ghost.partition import build_site_partition_manifest  # noqa: E402

RAW_DIR = REPO / "data" / "ghost" / "raw"
OUT_DIR = REPO / "outputs" / "ghost"


def main() -> None:
    res = build_site_partition_manifest(RAW_DIR, OUT_DIR)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
