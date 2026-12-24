"""ARANYA Mission 12 — Offline Ghost Population Dashboard Entrypoint.

Launch offline (no internet or API keys required):
    streamlit run scripts/run_ghost_dashboard.py --browser.gatherUsageStats false

Validate data loading without starting a web server:
    python scripts/run_ghost_dashboard.py --check
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from src.ghost.ghost_dashboard import GHOST_OUT, load_ghost_platform_data, render_ghost_dashboard  # noqa: E402


def _is_streamlit_run() -> bool:
    try:
        from streamlit.runtime.scriptrunner import get_script_run_ctx

        return get_script_run_ctx() is not None
    except Exception:
        return False


if __name__ == "__main__" and "--check" in sys.argv:
    d = load_ghost_platform_data(GHOST_OUT)
    summary = {
        "offline_load_ok": True,
        "sites": int(d["manifest"]["site_id"].nunique()),
        "cal_sites": int((d["manifest"]["partition"] == "CAL").sum()),
        "blind_sites": int((d["manifest"]["partition"] == "BLIND").sum()),
        "ledger_records": len(d["ledger_cal"]) + len(d["ledger_blind"]),
        "ssi_records": len(d["ssi_cal"]) + len(d["ssi_blind"]),
        "blind_plan_sites": int((d["exp_plan"]["partition"] == "BLIND").sum()),
        "blind_plan_cost": float(d["exp_plan"][d["exp_plan"]["partition"] == "BLIND"]["audit_cost"].sum()),
        "occupied_col_present": any("occupied" in df.columns for df in d.values()),
    }
    print(json.dumps(summary))
elif _is_streamlit_run():
    render_ghost_dashboard(GHOST_OUT)
else:
    render_ghost_dashboard(GHOST_OUT)
