"""Offline unit & integration tests for Mission 12 Stage 1 (src/ghost/)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.ghost.audit_and_clean import (
    _parse_event_count,
    _parse_model_score,
    _parse_reported_detection,
)

REPO = Path(__file__).resolve().parent.parent
OUT_DIR = REPO / "outputs" / "ghost"


def test_score_parsing_percent_and_invalid_error_codes() -> None:
    v, fmt, st = _parse_model_score("54.60%")
    assert v == pytest.approx(0.546) and fmt == "percent_converted" and st == "valid"

    v_neg, _, st_neg = _parse_model_score("-0.12")
    assert v_neg is None and st_neg == "invalid_error_code_neg_0.12"

    v_hi, _, st_hi = _parse_model_score("1.14")
    assert v_hi is None and st_hi == "invalid_error_code_1.14"

    v_miss, _, st_miss = _parse_model_score("NULL")
    assert v_miss is None and st_miss == "missing"

    assert _parse_reported_detection("true") == (1, "valid_boolean_converted")
    assert _parse_reported_detection("false") == (0, "valid_boolean_converted")
    assert _parse_event_count("-1") == (None, "invalid_negative_sentinel")


def test_stage1_outputs_reconciliation_and_safeguards() -> None:
    if not (OUT_DIR / "record_reconciliation_report.json").is_file():
        pytest.skip("Run scripts/run_ghost_stage1.py first.")

    recon = json.loads((OUT_DIR / "record_reconciliation_report.json").read_text(encoding="utf-8"))
    assert recon["all_targets_match"] is True
    assert recon["cal_blind_labels_accessed"] is False
    assert recon["orphaned_detector_survey_ids"] == 0
    assert recon["conflicting_duplicates_after_std"] == {"surveys": 0, "detector_outputs": 0, "habitat_by_wave": 0}

    inv = pd.read_csv(OUT_DIR / "data_inventory.csv")
    ref_row = inv[inv["filename"] == "reference_occupancy.csv"].iloc[0]
    assert ref_row["inspection_status"] == "quarantined_stage1_not_opened"
    assert ref_row["raw_row_count"] == "NOT_OPENED_STAGE1"

    sv = pd.read_csv(OUT_DIR / "cleaned_surveys.csv")
    assert len(sv) == 5760
    # Missing effort NEVER coerced to zero!
    miss_eff = sv[sv["effort_status"] == "missing_effort_unknown"]
    assert len(miss_eff) == 57
    assert miss_eff["active_minutes_clean"].isna().all()
    # Zero-effort surveys explicitly marked unusable
    zero_eff = sv[sv["effort_status"] == "zero_effort_no_information"]
    assert len(zero_eff) == 443
    assert (~zero_eff["has_usable_effort"]).all()
    # Negative effort flagged & cleaned to NaN
    neg_eff = sv[sv["effort_status"] == "invalid_negative_effort"]
    assert len(neg_eff) == 19
    assert neg_eff["active_minutes_clean"].isna().all()

    dt = pd.read_csv(OUT_DIR / "cleaned_detector_outputs.csv", low_memory=False)
    assert len(dt) == 57600
    assert (dt["is_synthetic_detector_output"] == True).all()  # noqa: E712
    assert (dt["event_count_is_abundance"] == False).all()  # noqa: E712
    # Invalid error codes NEVER become valid detections!
    bad_scores = dt[dt["score_status"].isin(["invalid_error_code_neg_0.12", "invalid_error_code_1.14"])]
    assert len(bad_scores) > 0
    assert bad_scores["model_score_clean"].isna().all()
    assert bad_scores["reported_detection_clean"].isna().all()
    assert (~bad_scores["valid_for_detection"]).all()
    # Zero-effort detector rows NEVER become valid detections or absence!
    z_det = dt[dt["effort_status"] == "zero_effort_no_information"]
    assert z_det["reported_detection_clean"].isna().all()
    assert (~z_det["valid_for_detection"]).all()
    # All converted clean scores in [0, 1]
    valid_s = dt["model_score_clean"].dropna()
    assert (valid_s >= 0.0).all() and (valid_s <= 1.0).all()
    assert np.isfinite(valid_s).all()

    hb = pd.read_csv(OUT_DIR / "cleaned_habitat_by_wave.csv")
    assert len(hb) == 480
    audit = pd.read_csv(OUT_DIR / "cleaning_audit.csv")
    assert len(audit) > 1000
