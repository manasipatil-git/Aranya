"""ARANYA Mission 12 — Stage 1 Runner (Data Forensic Audit & Cleaning).

Usage:
    python scripts/run_ghost_stage1.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from src.ghost import run_stage1_audit_and_clean  # noqa: E402

RAW_DIR = REPO / "data" / "ghost" / "raw"
OUT_DIR = REPO / "outputs" / "ghost"


def main() -> None:
    if not RAW_DIR.is_dir():
        print(f"STOP: Raw Ghost Population data missing at {RAW_DIR}", file=sys.stderr)
        sys.exit(1)
    recon = run_stage1_audit_and_clean(RAW_DIR, OUT_DIR)
    print(f"Mission 12 Stage 1 complete. Outputs written to {OUT_DIR}")
    print(json.dumps(recon["actual_cleaned_counts"], indent=2))
    print(f"all_targets_match={recon['all_targets_match']}, audit_rows={recon['cleaning_audit_row_count']}")


if __name__ == "__main__":
    main()
