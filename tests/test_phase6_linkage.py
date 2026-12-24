"""Automated tests for ARANYA Phase 6 Stage 3 — Evidence Linkage Safeguards."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from src.integration_v3.linkage import (
    ALLOWED_RELATIONSHIPS,
    assert_no_synthetic_links,
    evaluate_observation_pair,
)

REPO = Path(__file__).resolve().parent.parent
FIXTURE_PATH = REPO / "tests" / "fixtures" / "p6_synthetic_linked.json"
S3_DIR = REPO / "outputs" / "v3" / "p6" / "stage3"


def test_synthetic_fixtures_all_marked_and_pass_rules() -> None:
    fx = json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))
    assert fx["is_synthetic"] is True
    win = float(fx["window_seconds"])

    for case in fx["cases"]:
        assert case["is_synthetic"] is True
        assert case["obs_a"]["is_synthetic"] is True
        assert case["obs_b"]["is_synthetic"] is True

        # Must be REFUSED without explicit test-mode flag!
        with pytest.raises(ValueError, match="Synthetic observation forbidden"):
            evaluate_observation_pair(case["obs_a"], case["obs_b"], window_seconds=win)

        # Must pass deterministically WITH explicit test-mode flag
        res1 = evaluate_observation_pair(
            case["obs_a"], case["obs_b"], window_seconds=win, allow_synthetic_test_mode=True
        )
        res2 = evaluate_observation_pair(
            case["obs_a"], case["obs_b"], window_seconds=win, allow_synthetic_test_mode=True
        )
        assert res1 == res2
        assert res1["relationship"] in ALLOWED_RELATIONSHIPS
        assert res1["relationship"] == case["expected_relationship"], f"Failed case {case['case_name']}"
        assert res1["is_synthetic"] is True

        # Synthetic linkage record MUST be blocked from entering any real ledger
        with pytest.raises(ValueError, match="Synthetic linkage record forbidden"):
            assert_no_synthetic_links([res1])


def test_independent_datasets_never_become_linked() -> None:
    au = {
        "observation_id": "AUD:birdclef2024:ashpri1:XC1",
        "modality": "audio",
        "source_dataset": "birdclef-2024",
        "station_id": "",
        "timestamp": "",
        "is_synthetic": False,
    }
    im = {
        "observation_id": "IMG:cct20:abc",
        "modality": "image",
        "source_dataset": "cct20",
        "station_id": "cct20_loc_42",
        "timestamp": "2014-08-01T14:06:30Z",
        "is_synthetic": False,
    }
    res = evaluate_observation_pair(au, im)
    assert res["relationship"] == "independent"
    assert res["is_cross_modal_link"] is False
    assert res["is_synthetic"] is False


def test_saved_stage3_real_outputs_zero_cross_modal_links() -> None:
    if not (S3_DIR / "linkage_summary.json").is_file():
        pytest.skip("Run scripts/run_phase6_linkage.py first.")

    summary = json.loads((S3_DIR / "linkage_summary.json").read_text(encoding="utf-8"))
    assert summary["allowed_relationships"] == list(ALLOWED_RELATIONSHIPS)
    assert summary["real_cross_modal_links_created"] == 0
    assert summary["synthetic_records_included"] == 0
    assert summary["shared_verified_stations"] == []
    assert summary["verdicts_promoted"] is False

    rels = pd.read_csv(S3_DIR / "linkage_relationships.csv")
    assert (rels["is_synthetic"] == False).all()  # noqa: E712
    assert (rels["is_cross_modal_link"] == False).all()  # noqa: E712
    assert (rels["relationship"] == "independent").all()

    # Confirm all 7 Phase 4 gates in Stage 2 records.json remain untouched
    s2 = json.loads((REPO / "outputs/v3/p6/stage2/records.json").read_text(encoding="utf-8"))
    clusters = [r for r in s2["records"] if r["entity_type"] == "cluster"]
    assert all(len(c["gates"]) == 7 for c in clusters)
