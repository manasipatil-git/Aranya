"""Tests for ARANYA Phase 6 Stage 1 — Unified Evidence Integration & Conservative Downgrade Policy."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from src.falsification_engine.models import (
    ALLOWED_VERDICTS,
    VERDICT_AMBIGUOUS,
    VERDICT_KNOWN_SPECIES,
    VERDICT_NOISE_OR_ARTEFACT,
)
from src.integration_v3 import (
    DOWNGRADE_REASON_IMAGE_UNCONFIRMED,
    integrate_audio_row,
    integrate_cluster_record,
    integrate_image_row,
)

REPO = Path(__file__).resolve().parent.parent
S1_DIR = REPO / "outputs" / "v3" / "p6" / "stage1"


def test_image_matched_known_bank_downgraded_with_possible_match() -> None:
    row = integrate_image_row(
        observation_id="IMG:cct20:test1",
        original_verdict=VERDICT_KNOWN_SPECIES,
        bank_status="matched_known_bank",
        top1_predicted="opossum",
        score_name="nn_sim",
        score_value=0.95,
        threshold_used=0.921625,
        technical_status="ok",
        quality_info=None,
    )
    assert row["integrated_verdict"] == VERDICT_AMBIGUOUS
    assert row["was_downgraded"] is True
    assert DOWNGRADE_REASON_IMAGE_UNCONFIRMED in row["downgrade_reason"]
    assert row["possible_match"] == "opossum"
    assert row["match_confirmation_status"] == "possible_match_unconfirmed"
    # Missing quality MUST remain not_available, NEVER clean!
    assert row["quality_status"] == "not_available"
    assert row["quality_tier"] == "not_available"


def test_audio_known_species_not_downgraded_by_image_rule() -> None:
    row = integrate_audio_row(
        observation_id="AUD:birdclef2024:ashpri1:XC1",
        original_verdict=VERDICT_KNOWN_SPECIES,
        bank_status="matched_known_bank",
        top1_predicted="ashpri1",
        score_name="proto_margin",
        score_value=0.06,
        threshold_used=0.036451,
        technical_status="ok",
        quality_info={"quality_tier": "clean", "technical_status": "ok", "quality_flags": ""},
    )
    assert row["integrated_verdict"] == VERDICT_KNOWN_SPECIES
    assert row["was_downgraded"] is False
    assert DOWNGRADE_REASON_IMAGE_UNCONFIRMED not in row["downgrade_reason"]


def test_missing_quality_never_defaults_to_clean() -> None:
    au = integrate_audio_row(
        observation_id="AUD:test:missingq",
        original_verdict=VERDICT_AMBIGUOUS,
        bank_status="unknown_to_bank",
        top1_predicted="ashpri1",
        score_name="proto_margin",
        score_value=0.01,
        threshold_used=0.036451,
        technical_status="ok",
        quality_info=None,
    )
    assert au["quality_status"] == "not_available"
    assert au["quality_tier"] == "not_available"
    assert au["integrated_verdict"] == VERDICT_AMBIGUOUS


def test_integration_never_promotes_or_accepts_synthetic() -> None:
    # Cannot promote ambiguous -> known_species
    with pytest.raises(ValueError, match="Synthetic observation forbidden"):
        integrate_image_row(
            observation_id="IMG:syn:1",
            original_verdict=VERDICT_AMBIGUOUS,
            bank_status="unknown_to_bank",
            top1_predicted="bobcat",
            score_name="nn_sim",
            score_value=0.80,
            threshold_used=0.921625,
            technical_status="ok",
            is_synthetic=True,
        )

    # Confirm image cluster downgrade preserves all 7 gates verbatim
    fake_cluster = {
        "cluster_id": 2,
        "modality": "image",
        "record_kind": "discovered_cluster",
        "primary_verdict": VERDICT_KNOWN_SPECIES,
        "cluster_size": 5,
        "observation_ids": ["IMG:1", "IMG:2"],
        "gates": {f"g{i}": False for i in range(7)},
        "failed_gates": ["g0"],
    }
    ic = integrate_cluster_record(fake_cluster, member_possible_matches={"IMG:1": "deer", "IMG:2": "deer"})
    assert ic["original_p4_verdict"] == VERDICT_KNOWN_SPECIES
    assert ic["integrated_verdict"] == VERDICT_AMBIGUOUS
    assert ic["downgrade_reason"] == DOWNGRADE_REASON_IMAGE_UNCONFIRMED
    assert len(ic["gates"]) == 7
    assert ic["possible_match_summary"][0]["label"] == "deer"
    assert ic["possible_match_summary"][0]["status"] == "possible_match_unconfirmed"


def test_saved_stage1_outputs_integrity() -> None:
    if not (S1_DIR / "stage1_summary.json").is_file():
        pytest.skip("Run scripts/run_phase6_stage1.py first.")

    summary = json.loads((S1_DIR / "stage1_summary.json").read_text(encoding="utf-8"))
    assert summary["allowed_verdicts"] == list(ALLOWED_VERDICTS)
    assert summary["cross_modal_links_created"] == 0
    assert summary["dataset_labels_used_for_verdicts"] is False
    assert summary["thresholds_modified"] is False
    assert summary["clusters"]["all_seven_gates_preserved"] is True

    au = pd.read_csv(S1_DIR / "integrated_audio_observations.csv")
    im = pd.read_csv(S1_DIR / "integrated_image_observations.csv")
    audit = pd.read_csv(S1_DIR / "downgrade_audit_trail.csv")

    assert len(au) == 100
    assert len(im) == 480
    assert (im["integrated_verdict"] != VERDICT_KNOWN_SPECIES).all()
    assert (im["link_status"] == "unlinked_independent_dataset").all()
    assert (au["link_status"] == "unlinked_independent_dataset").all()
    assert (au["integrated_verdict"] == VERDICT_KNOWN_SPECIES).sum() == 38
    assert (au["integrated_verdict"] == VERDICT_NOISE_OR_ARTEFACT).sum() == 2
    assert (im[im["quality_status"] == "not_available"]["quality_tier"] == "not_available").all()
    assert len(audit) == int(au["was_downgraded"].sum()) + int(im["was_downgraded"].sum()) + summary["clusters"]["image_downgraded_count"]
