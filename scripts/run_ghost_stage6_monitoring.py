"""ARANYA Mission 12 — Stage 6 Runner (Monitoring Replay & Sensor Shadow Index).

Usage:
    python scripts/run_ghost_stage6_monitoring.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from src.ghost.monitoring_replay import run_stage6_monitoring_and_ssi  # noqa: E402


def main() -> None:
    res = run_stage6_monitoring_and_ssi(REPO / "outputs" / "ghost", REPO / "data" / "ghost" / "raw")
    print(f"Stage 6 complete: {json.dumps(res)}")


if __name__ == "__main__":
    main()
