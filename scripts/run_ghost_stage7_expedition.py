"""ARANYA Mission 12 — Stage 7 Runner (Ghost Expedition Planner).

Usage:
    python scripts/run_ghost_stage7_expedition.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from src.ghost.ghost_expedition import run_stage7_expedition_planner  # noqa: E402


def main() -> None:
    res = run_stage7_expedition_planner(REPO / "outputs" / "ghost", REPO / "data" / "ghost" / "raw")
    print(f"Stage 7 complete: {json.dumps(res)}")


if __name__ == "__main__":
    main()