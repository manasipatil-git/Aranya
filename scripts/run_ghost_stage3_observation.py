"""ARANYA Mission 12 — Stage 3 Runner (Ghost Observation Engine).

Usage:
    python scripts/run_ghost_stage3_observation.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from src.ghost.observation_model import run_stage3_observation_engine  # noqa: E402


def main() -> None:
    res = run_stage3_observation_engine(REPO / "outputs" / "ghost", REPO / "data" / "ghost" / "raw")
    print(f"Stage 3 complete: n_obs={res['n_obs_total']} (present={res['n_present']}, absent={res['n_absent']})")
    print(f"  Model A best: {res['model_a_best']['spec']} C={res['model_a_best']['C']} brier={res['model_a_best']['brier']} ll={res['model_a_best']['log_loss']} auc={res['model_a_best']['roc_auc']}")
    print(f"  Model B best: {res['model_b_best']['spec']} C={res['model_b_best']['C']} brier={res['model_b_best']['brier']} ll={res['model_b_best']['log_loss']} auc={res['model_b_best']['roc_auc']}")
    print(f"  Integrity #8 diff={res['check8']['difference']}, plot_saved={res['plot_saved']}")


if __name__ == "__main__":
    main()
