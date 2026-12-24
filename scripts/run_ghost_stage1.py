"""ARANYA Mission 12 — Stage 1 Runner (Data Forensic Audit & Cleaning).

Usage:
    python scripts/run_ghost_stage1.py
    python scripts/run_ghost_stage1.py --input-dir path/to/raw --output-dir path/to/out
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from src.ghost import run_stage1_audit_and_clean  # noqa: E402

DEFAULT_RAW_DIR = REPO / "data" / "ghost" / "raw"
DEFAULT_OUT_DIR = REPO / "outputs" / "ghost"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=DEFAULT_RAW_DIR, help="Directory with raw Mission 12 CSVs")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUT_DIR, help="Directory for cleaned Stage 1 outputs")
    args = parser.parse_args()

    if not args.input_dir.is_dir():
        print(f"STOP: Raw Ghost Population data missing at {args.input_dir}", file=sys.stderr)
        sys.exit(1)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    recon = run_stage1_audit_and_clean(args.input_dir, args.output_dir)
    print(f"Mission 12 Stage 1 complete. Outputs written to {args.output_dir}")
    print(json.dumps(recon["actual_cleaned_counts"], indent=2))
    print(f"all_targets_match={recon['all_targets_match']}, audit_rows={recon['cleaning_audit_row_count']}")


if __name__ == "__main__":
    main()
