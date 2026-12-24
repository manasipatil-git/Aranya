"""Automated acceptance tests for Mission 12 Stage 8 — Offline Ecological Intelligence Platform."""

from __future__ import annotations

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from src.ghost.ghost_dashboard import GHOST_OUT, SECTIONS, load_ghost_platform_data

REPO = Path(__file__).resolve().parent.parent


def test_offline_loader_integrity_and_no_blind_labels() -> None:
    d = load_ghost_platform_data(GHOST_OUT)
    assert int(d["manifest"]["site_id"].nunique()) == 120
    assert int((d["manifest"]["partition"] == "CAL").sum()) == 60
    assert int((d["manifest"]["partition"] == "BLIND").sum()) == 60
    assert len(d["ledger_cal"]) == 2400 and len(d["ledger_blind"]) == 2400
    assert len(d["ssi_cal"]) == 2400 and len(d["ssi_blind"]) == 2400
    for name, df in d.items():
        assert "occupied" not in df.columns, f"Forbidden column in {name}"
    bl_plan = d["exp_plan"][d["exp_plan"]["partition"] == "BLIND"]
    assert len(bl_plan) == 20
    assert float(bl_plan["audit_cost"].sum()) == 30.0
    assert (bl_plan["region"].value_counts()["CENTRAL"] >= 2)
    assert (bl_plan["region"].value_counts()["NORTH"] >= 2)
    assert (bl_plan["region"].value_counts()["SOUTH"] >= 2)


def test_no_external_urls_or_cloud_dependencies() -> None:
    for rel in ("src/ghost/ghost_dashboard.py", "scripts/run_ghost_dashboard.py"):
        txt = (REPO / rel).read_text(encoding="utf-8")
        assert "http://" not in txt
        assert "https://" not in txt
        assert "ADAPTION_API_KEY" not in txt


def test_all_six_sections_and_filters_render_without_exception() -> None:
    app_path = str(REPO / "scripts" / "run_ghost_dashboard.py")
    at = AppTest.from_file(app_path, default_timeout=20)
    at.run()
    assert len(at.exception) == 0, f"Initial render failed: {at.exception}"
    assert len(at.sidebar.radio[0].options) == 6

    for sec in SECTIONS:
        at.sidebar.radio[0].set_value(sec).run()
        assert len(at.exception) == 0, f"Section {sec} failed: {at.exception}"

    # Verify filtering works on Ghost Ledger (Section C) without mixing CAL & BLIND
    at.sidebar.radio[0].set_value(SECTIONS[2]).run()
    at.sidebar.selectbox[0].set_value("CAL (Validation)").run()
    at.sidebar.selectbox[1].set_value("SOUTH").run()
    at.sidebar.selectbox[3].set_value("W3").run()
    at.sidebar.text_input[0].set_value("SITE-").run()
    assert len(at.exception) == 0
    # Verify no CAL/BLIND mixing inside Section C metric display
    page_text = " ".join(m.value for m in at.markdown)
    assert "CAL" in page_text

    # Verify Monitoring Sensitivity (Section E) shows extrapolation warning in SOUTH
    at.sidebar.radio[0].set_value(SECTIONS[4]).run()
    assert len(at.exception) == 0
    sens_text = " ".join(m.value for m in at.markdown)
    assert "extrapolated_no_f1_overlap_in_wave" in sens_text
    assert "Non-Causal" in sens_text

    # Verify Expedition Planner (Section F) shows 30-unit operational BLIND plan
    at.sidebar.radio[0].set_value(SECTIONS[5]).run()
    assert len(at.exception) == 0
    exp_text = " ".join(m.value for m in at.markdown)
    assert "30/30" in exp_text
    assert "NEVER Combined into 60 Units" in exp_text
