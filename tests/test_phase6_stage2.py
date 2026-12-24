"""Automated tests for ARANYA Phase 6 Stage 2 — Ordered Checks, Final Verdicts & Queue."""

from __future__ import annotations

import hashlib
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
from src.integration_v3.checks import CHECK_ORDER, check_geographic_plausibility, run_six_checks
from src.integration_v3.integrate import _apply_verdict_caps, integrate_stage2
from src.integration_v3.queue import build_investigation_queue

REPO = Path(__file__).resolve().parent.parent
S2_DIR = REPO / "outputs" / "v3" / "p6" / "stage2"


def test_six_checks_order_and_synthetic_or_untraceable_refused() -> None:
    with pytest.raises(ValueError, match="Synthetic observation refused"):
        run_six_checks(
            entity_id="AUD:syn:1",
            entity_type="observation",
            modality="audio",
            source_dataset="synthetic",
            source_ref="tmp.wav",
            is_synthetic=True,
            quality_status="available",
            quality_tier="clean",
            quality_technical_status="ok",
            technical_status="ok",
            bank_status="matched_known_bank",
            original_verdict=VERDICT_KNOWN_SPECIES,
            possible_match="ashpri1",
            fauna_region="Western Ghats, India",
            latitude=12.0,
            longitude=76.0,
            link_status="unlinked_independent_dataset",
        )
    with pytest.raises(ValueError, match="Untraceable observation refused"):
        run_six_checks(
            entity_id="BADID:1",
            entity_type="observation",
            modality="audio",
            source_dataset="",
            source_ref="",
            is_synthetic=False,
            quality_status="not_available",
            quality_tier="not_available",
            quality_technical_status="not_available",
            technical_status="ok",
            bank_status="unknown_to_bank",
            original_verdict=VERDICT_AMBIGUOUS,
            possible_match="",
            fauna_region="Western Ghats, India",
            latitude=None,
            longitude=None,
            link_status="unlinked_independent_dataset",
        )


def test_geographic_contradiction_triggers_review_flag_only() -> None:
    c = check_geographic_plausibility(
        modality="audio",
        fauna_region="Western Ghats, India",
        latitude=45.0,  # Outside WG box
        longitude=-120.0,
    )
    assert c["review_flag"] is True
    assert c["recommended_verdict_cap"] is None  # NEVER auto-changes verdict!

    final_v, reasons = _apply_verdict_caps("AUD:test:geo", VERDICT_KNOWN_SPECIES, [c])
    assert final_v == VERDICT_KNOWN_SPECIES
    assert reasons == []


def test_corrupt_noise_and_image_downgrade_and_audio_preserved() -> None:
    # Corrupt audio -> noise_or_artefact
    checks_corrupt = run_six_checks(
        entity_id="AUD:test:corrupt",
        entity_type="observation",
        modality="audio",
        source_dataset="birdclef-2024",
        source_ref="a.ogg",
        is_synthetic=False,
        quality_status="available",
        quality_tier="unusable",
        quality_technical_status="corrupt_signal",
        technical_status="ok",
        bank_status="unknown_to_bank",
        original_verdict=VERDICT_AMBIGUOUS,
        possible_match="",
        fauna_region="Western Ghats, India",
        latitude=12.0,
        longitude=76.0,
        link_status="unlinked_independent_dataset",
    )
    assert tuple(c["check_name"] for c in checks_corrupt) == CHECK_ORDER
    vf, rf = _apply_verdict_caps("AUD:test:corrupt", VERDICT_AMBIGUOUS, checks_corrupt)
    assert vf == VERDICT_NOISE_OR_ARTEFACT
    assert "audio_corrupt_signal_flat_or_empty" in rf

    # Image matched_known_bank -> ambiguous (reference_match_unconfirmed)
    checks_img = run_six_checks(
        entity_id="IMG:cct20:x",
        entity_type="observation",
        modality="image",
        source_dataset="cct20",
        source_ref="x.jpg",
        is_synthetic=False,
        quality_status="not_available",
        quality_tier="not_available",
        quality_technical_status="not_available",
        technical_status="ok",
        bank_status="matched_known_bank",
        original_verdict=VERDICT_KNOWN_SPECIES,
        possible_match="opossum",
        fauna_region="US_California_Southwest_CameraTraps (NOT Western Ghats)",
        latitude=None,
        longitude=None,
        link_status="unlinked_independent_dataset",
    )
    vi, ri = _apply_verdict_caps("IMG:cct20:x", VERDICT_KNOWN_SPECIES, checks_img)
    assert vi == VERDICT_AMBIGUOUS
    assert "reference_match_unconfirmed" in ri
    assert checks_img[1]["status"] == "not_available"


def test_saved_stage2_outputs_deterministic_and_safeguards() -> None:
    if not (S2_DIR / "records.json").is_file():
        pytest.skip("Run scripts/run_phase6_integration.py first.")

    payload = json.loads((S2_DIR / "records.json").read_text(encoding="utf-8"))
    assert payload["check_order"] == list(CHECK_ORDER)
    assert payload["allowed_verdicts"] == list(ALLOWED_VERDICTS)
    assert payload["dataset_labels_used_in_decision_logic"] is False
    assert payload["thresholds_modified"] is False
    assert payload["cross_modal_links_created"] == 0
    assert payload["synthetic_records_included"] == 0
    assert payload["total_records"] == 596

    # Determinism check: recomputing in memory matches saved records exactly!
    recomp = integrate_stage2(REPO)
    assert recomp["records"] == payload["records"]
    assert recomp["input_hashes"] == json.loads((S2_DIR / "input_hashes.json").read_text(encoding="utf-8"))

    # Verify queue determinism
    q_saved = pd.read_csv(S2_DIR / "candidate_queue.csv")
    q_recomp = pd.DataFrame(build_investigation_queue(recomp["records"]))
    assert list(q_saved["entity_id"]) == list(q_recomp["entity_id"])

    # Verify verdict invariants & no timestamps in report.md
    v_df = pd.read_csv(S2_DIR / "verdicts.csv")
    c_df = pd.read_csv(S2_DIR / "changes.csv")
    assert len(v_df) == 596
    assert len(c_df) == int(v_df["verdict_changed"].sum())
    assert (v_df["is_synthetic"] == False).all()  # noqa: E712
    assert (v_df["link_status"] == "unlinked_independent_dataset").all()
    assert (v_df[v_df["modality"] == "image"]["final_verdict"] != VERDICT_KNOWN_SPECIES).all()
    assert (v_df[(v_df["modality"] == "audio") & (v_df["entity_type"] == "observation")]["final_verdict"] == VERDICT_KNOWN_SPECIES).sum() == 38
    assert (v_df[v_df["quality_status"] == "not_available"]["quality_tier"] == "not_available").all()
    assert "generated_at_utc" not in (S2_DIR / "report.md").read_text(encoding="utf-8").lower()

    # Check Stage 2 SHA-256 input hashes match live disk
    for rel, exp_h in recomp["input_hashes"].items():
        act_h = hashlib.sha256((REPO / rel).read_bytes()).hexdigest()
        assert act_h == exp_h, f"Input hash mismatch for {rel}"
