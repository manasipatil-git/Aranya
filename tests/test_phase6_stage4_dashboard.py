"""Automated tests for ARANYA Phase 6 Stage 4 — Dashboard Evidence Integration."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import pandas as pd
from streamlit.testing.v1 import AppTest

from src.dashboard.phase6_view import LEGACY_WARNING_TEXT, load_phase6_data

REPO = Path(__file__).resolve().parent.parent
APP_PATH = str(REPO / "src" / "dashboard" / "app.py")


def test_loader_reads_stage2_stage3_and_matches_source_counts() -> None:
    p6 = load_phase6_data(REPO)
    assert p6["available"] is True
    assert p6["synthetic_excluded"] == 0

    v_src = pd.read_csv(REPO / "outputs/v3/p6/stage2/verdicts.csv")
    c_src = pd.read_csv(REPO / "outputs/v3/p6/stage2/changes.csv")
    q_src = pd.read_csv(REPO / "outputs/v3/p6/stage2/candidate_queue.csv")
    l_src = json.loads((REPO / "outputs/v3/p6/stage3/linkage_summary.json").read_text(encoding="utf-8"))

    assert len(p6["verdicts_df"]) == len(v_src) == 596
    assert len(p6["changes_df"]) == len(c_src) == 216
    assert len(p6["queue_df"]) == len(q_src) == 596
    assert p6["linkage_summary"]["real_cross_modal_links_created"] == l_src["real_cross_modal_links_created"] == 0

    # Zero candidates when none qualify
    assert int((p6["verdicts_df"]["final_verdict"] == "candidate_biological_pattern").sum()) == 0
    # Missing image quality stays explicitly not_available
    im_obs = p6["verdicts_df"][(p6["verdicts_df"]["modality"] == "image") & (p6["verdicts_df"]["entity_type"] == "observation")]
    assert int((im_obs["quality_status"] == "not_available").sum()) == 475
    assert (im_obs[im_obs["quality_status"] == "not_available"]["quality_tier"] == "not_available").all()
    # Synthetic records excluded from real counts
    assert (p6["verdicts_df"]["is_synthetic"] == False).all()  # noqa: E712


def test_loader_handles_missing_files_without_fabricating_data() -> None:
    with tempfile.TemporaryDirectory() as td:
        res = load_phase6_data(Path(td))
        assert res["available"] is False
        assert len(res["missing_files"]) == 6
        assert "verdicts_df" not in res


def test_refresh_button_cannot_overwrite_protected_outputs() -> None:
    src = (REPO / "src/dashboard/app.py").read_text(encoding="utf-8")
    # Confirm destructive pipeline call is absent from runtime body
    assert "run_falsification_pipeline(PROJECT_ROOT, FALS_DIR)" not in src
    assert "Reload Cached Outputs (Read-Only)" in src


def test_dashboard_renders_phase6_primary_and_separates_legacy() -> None:
    at = AppTest.from_file(APP_PATH, default_timeout=30)
    at.run()
    assert len(at.exception) == 0
    assert len(at.error) == 0

    # Primary tab + legacy disclaimer both present
    all_md = "\n".join(str(x.value) for x in at.markdown)
    all_info = "\n".join(str(x.value) for x in at.info)
    all_warn = "\n".join(str(x.value) for x in at.warning)
    assert "10. Phase 6 — Unified Evidence View (Primary)" in all_md
    assert LEGACY_WARNING_TEXT in all_warn
    assert "0 qualifying `candidate_biological_pattern` verdicts" in all_info
    assert "US California/Southwest fauna" in all_warn
    assert "not_available" in all_warn
    assert "475 / 480" in all_warn
    assert "Real cross-modal links created: **`0`**" in all_md
