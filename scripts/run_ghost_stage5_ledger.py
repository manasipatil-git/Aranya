"""ARANYA Mission 12 — Stage 5 Runner (Ghost Ledger & Uncertainty Engine).

Usage:
    python scripts/run_ghost_stage5_ledger.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from src.ghost.ghost_ledger import run_stage5_ghost_ledger  # noqa: E402


def main() -> None:
    res = run_stage5_ghost_ledger(REPO / "outputs" / "ghost", REPO / "data" / "ghost" / "raw")
    print(f"Stage 5 complete: CAL={res['cal_rows']}, BLIND={res['blind_rows']}")
    print(f"  thresholds: {json.dumps(res['thresholds'])}")


if __name__ == "__main__":
    main()
