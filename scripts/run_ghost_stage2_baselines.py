"""ARANYA Mission 12 — Stage 2 Runner (Detection Baselines & 5-Fold CV).

Usage:
    python scripts/run_ghost_stage2_baselines.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from src.ghost.baselines import run_stage2_baselines  # noqa: E402


def main() -> None:
    res = run_stage2_baselines(REPO / "outputs" / "ghost", REPO / "data" / "ghost" / "raw")
    print(f"Stage 2 complete: n_cal_sites={res['n_cal_sites']}, n_eval_cells={res['n_eval_cells']}, zero_valid={res['n_zero_valid_cells']}")
    for r in res["summary_rows"]:
        print(
            f"  {r['method']:34s} brier={r['brier_score']:.4f} prec={r['precision']:.3f} "
            f"rec={r['recall']:.3f} fpr={r['false_positive_rate']:.3f} bias={r['calibration_bias']:+.4f} "
            f"trend_mae={r['trend_w3_w0_mae']:.4f}"
        )


if __name__ == "__main__":
    main()
