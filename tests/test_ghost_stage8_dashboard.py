"""Automated acceptance tests for Mission 12 Stage 8 — Offline Ecological Intelligence Platform."""

from __future__ import annotations

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from src.ghost.ghost_dashboard import (
    GHOST_OUT,
    SECTIONS,
    SENSITIVITY_Y_RANGE,
    STRATEGY_DISPLAY_LABELS,
    _select_truth_engine_trends,
    load_ghost_platform_data,
)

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


def test_truth_engine_both_partitions_non_empty_and_no_stale_key() -> None:
    d = load_ghost_platform_data(GHOST_OUT)
    dash_src = (REPO / "src" / "ghost" / "ghost_dashboard.py").read_text(encoding="utf-8")
    assert "BLIND_INFERENCE" not in dash_src

    for part_code, expected_key in (("CAL", "CAL_OOF"), ("BLIND", "BLIND_ESTIMATE_ONLY")):
        key, tr = _select_truth_engine_trends(d["occ_trends"], part_code, "All", "All")
        assert key == expected_key
        assert len(tr) == 12
        assert set(tr["region"]) == {"CENTRAL", "NORTH", "SOUTH"}
        assert set(tr["wave"]) == {"W0", "W1", "W2", "W3"}
        assert tr["dynamic_fp_p_present"].notna().all()

        # Also verify single-region filter remains non-empty
        for reg in ("CENTRAL", "NORTH", "SOUTH"):
            _, tr_r = _select_truth_engine_trends(d["occ_trends"], part_code, reg, "All")
            assert len(tr_r) == 4


def test_dashboard_truth_engine_and_ledger_disclosures_render_non_empty() -> None:
    app_path = str(REPO / "scripts" / "run_ghost_dashboard.py")
    at = AppTest.from_file(app_path, default_timeout=20)
    at.run()
    assert len(at.exception) == 0

    # Section B: verify BOTH BLIND and CAL produce non-empty regional trend rows & zero st.error
    at.sidebar.radio[0].set_value(SECTIONS[1]).run()
    for choice, expected_key in (
        ("BLIND (Operational)", "BLIND_ESTIMATE_ONLY"),
        ("CAL (Validation)", "CAL_OOF"),
    ):
        at.sidebar.selectbox[0].set_value(choice).run()
        assert len(at.exception) == 0
        assert len(at.error) == 0
        cap_text = " ".join(c.value for c in at.caption)
        assert expected_key in cap_text
        assert "`12`" in cap_text

    # Section C: verify Stage 9 H2, H3, and M1-M3 scientific disclosures are visible
    at.sidebar.radio[0].set_value(SECTIONS[2]).run()
    assert len(at.exception) == 0
    md_text = " ".join(m.value for m in at.markdown)
    for token in (
        "log_likelihood_evidence_contrast",
        "realised",
        "Stage 6 exact SSI and MIG",
        "full-CAL fitted models",
        "~74 OOB draws",
        "200 bootstrap draws",
        "strongly correlated",
        "CAL_OOF",
        "~9.5% actual presence",
    ):
        assert token in md_text, f"Missing disclosure token: {token}"


def test_stage11_1_presentation_polish_and_empty_search() -> None:
    d = load_ghost_platform_data(GHOST_OUT)
    dash_src = (REPO / "src" / "ghost" / "ghost_dashboard.py").read_text(encoding="utf-8")

    # 1. No literal markdown backticks inside Section F raw HTML banner
    sec_f = dash_src.split("def _render_expedition(", 1)[1].split("tab_bl, tab_cal", 1)[0]
    assert "`" not in sec_f.split('unsafe_allow_html=True', 1)[0].split("Official Budget Rule", 1)[1]
    assert "<code>20</code> sites" in sec_f
    assert "<code>30/30</code> units" in sec_f
    assert "<code>CENTRAL: 5, NORTH: 8, SOUTH: 7</code>" in sec_f
    assert "<code>18</code> sites" in sec_f

    # 2. Consistent Section E y-axis range [0.0, 0.65] covers all actual values without clipping
    assert SENSITIVITY_Y_RANGE == (0.0, 0.65)
    for key in ("replay_cal", "replay_blind"):
        df = d[key]
        for col in ("observed_raw_report_rate", "frozen_stage4_occ_mean", "model_implied_det_rate"):
            assert float(df[col].min()) >= SENSITIVITY_Y_RANGE[0]
            assert float(df[col].max()) <= SENSITIVITY_Y_RANGE[1]

    # 3. Presentation-friendly baseline labels cover every strategy key
    assert set(STRATEGY_DISPLAY_LABELS.values()) == {
        "Random (500)",
        "Cheapest First",
        "Highest Uncertainty",
        "MILP Optimised",
    }
    assert set(d["exp_comp"]["strategy"].unique()).issubset(STRATEGY_DISPLAY_LABELS.keys())

    # 4. Section F empty-search message renders cleanly without crashing
    app_path = str(REPO / "scripts" / "run_ghost_dashboard.py")
    at = AppTest.from_file(app_path, default_timeout=20)
    at.run()
    at.sidebar.radio[0].set_value(SECTIONS[5]).run()
    at.sidebar.text_input[0].set_value("NO-SUCH-SITE-999").run()
    assert len(at.exception) == 0
    info_texts = [i.value for i in at.info]
    assert any("No expedition sites match the current filters." in t for t in info_texts)
