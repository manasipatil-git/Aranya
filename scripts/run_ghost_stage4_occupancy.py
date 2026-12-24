"""ARANYA Mission 12 — Stage 4 Runner (Dynamic Occupancy & Ghost Intelligence Engine).

Usage:
    python scripts/run_ghost_stage4_occupancy.py
"""

from __future__ import annotations

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from src.ghost.dynamic_occupancy import run_stage4_dynamic_occupancy  # noqa: E402


def main() -> None:
    res = run_stage4_dynamic_occupancy(REPO / "outputs" / "ghost", REPO / "data" / "ghost" / "raw")
    b = res["best_row"]
    print(f"Stage 4 complete: best_spec={res['best_spec']}, CAL={res['cal_rows']}, BLIND={res['blind_rows']}")
    print(f"  Brier={b['brier_score']:.4f} ([{b['brier_ci95_low']:.4f}, {b['brier_ci95_high']:.4f}]) LL={b['log_loss']:.4f} AUC={b['roc_auc']:.4f} Prec={b['precision']:.3f} Rec={b['recall']:.3f} FPR={b['false_positive_rate']:.3f} Bias={b['calibration_bias']:+.4f} TrendMAE={b['trend_w3_w0_mae']:.4f}")
    print("  SOUTH CAL_OOF:")
    for r in res["cal_south"]:
        print(f"    {r['wave']}: true={r['true_occupancy_rate']:.3f} dynamic={r['dynamic_fp_p_present']:.3f} any={r['any_report_baseline']:.3f} no_fp={r['simple_occ_no_fp_baseline']:.3f}")


if __name__ == "__main__":
    main()
