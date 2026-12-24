"""Phase 6 Stage 5 — Comprehensive Scientific Integrity, Determinism & 7-Gate Tests."""

from __future__ import annotations

import json
import shutil
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.discovery_v3.cluster_falsification import ClusterObservation, evaluate_one_cluster
from src.falsification_engine.models import VERDICT_AMBIGUOUS, VERDICT_CANDIDATE_PATTERN, VERDICT_KNOWN_SPECIES
from src.integration_v3.checks import check_geographic_plausibility, check_quality
from src.integration_v3.integrate import INPUT_RELATIVE_PATHS, _apply_verdict_caps, integrate_stage2

REPO = Path(__file__).resolve().parent.parent
FA_DIR = REPO / "outputs" / "v3" / "p6" / "final_audit"


def _base_candidate_members() -> list[ClusterObservation]:
    """Controlled fixture passing all 7 gates (unit test ONLY, never in real ledger)."""
    return [
        ClusterObservation(
            observation_id=f"AUD:fix:{i}",
            modality="audio",
            source_id=f"rec_{i}|loc_{i}",
            event_id=f"evt_{i}",
            bank_status="unknown_to_bank",
            technical_status="ok",
            is_usable_biological=True,
            is_artefact_or_non_bio=False,
            capture_hour=6 + i * 4,
            quality_caution=False,
            validation_issues=(),
            is_synthetic=False,
        )
        for i in range(4)
    ]


_STABLE = {
    "persistence_jaccard_mean": 0.92,
    "membership_consistency_mean": 0.95,
    "n_resamples_evaluated": 25,
    "is_stable": True,
}


def test_label_scrambling_and_deletion_invariance() -> None:
    """Category A: Scrambling/removing all dataset species labels leaves decisions unchanged."""
    label_cols = {
        "primary_label",
        "scientific_name",
        "common_name",
        "dataset_species_label",
        "eval_only_true_label",
        "eval_only_is_held_out",
        "true_class",
    }
    base = integrate_stage2(REPO)["records"]
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        for rel in INPUT_RELATIVE_PATHS:
            src = REPO / rel
            dst = tmp / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            if rel.endswith(".csv"):
                df = pd.read_csv(src)
                for col in list(df.columns):
                    if col in label_cols:
                        df[col] = "DELETED_OR_RANDOM"
                df.to_csv(dst, index=False)
            else:
                shutil.copy2(src, dst)
        alt = integrate_stage2(tmp)["records"]

    assert len(base) == len(alt) == 596
    for b, a in zip(base, alt):
        assert b["final_verdict"] == a["final_verdict"]
        assert b["original_verdict"] == a["original_verdict"]
        assert b["change_reasons"] == a["change_reasons"]
        assert b["review_flags"] == a["review_flags"]
        assert b["possible_match"] == a["possible_match"]


def test_missing_evidence_never_becomes_positive_or_clean() -> None:
    """Category B: Missing quality / coordinates remain not_available, never passed/clean."""
    q = check_quality(quality_status="not_available", quality_tier="not_available", quality_technical_status="not_available")
    assert q["status"] == "not_available"
    assert q["recommended_verdict_cap"] is None
    g = check_geographic_plausibility(modality="audio", fauna_region="Western Ghats, India", latitude=None, longitude=None)
    assert g["status"] == "not_available"


def test_cannot_promote_existing_verdict() -> None:
    """Category C: Even a passed check cannot promote ambiguous -> known_species."""
    fake_cap = [{"check_name": "x", "flag": "bad", "recommended_verdict_cap": VERDICT_KNOWN_SPECIES}]
    final_v, _ = _apply_verdict_caps("IMG:test:1", VERDICT_AMBIGUOUS, fake_cap)
    assert final_v == VERDICT_AMBIGUOUS


def test_all_seven_candidate_promotion_gates_independently() -> None:
    """Category F: Baseline passes all 7 gates; breaking ANY single gate blocks promotion."""
    ok = evaluate_one_cluster(7, _base_candidate_members(), _STABLE)
    assert ok.primary_verdict == VERDICT_CANDIDATE_PATTERN
    assert all(ok.gates.values())

    # 1. Fail usable_biological_signal
    m1 = _base_candidate_members()
    m1 = [ClusterObservation(**{**m.__dict__, "is_usable_biological": False}) for m in m1]
    r1 = evaluate_one_cluster(7, m1, _STABLE)
    assert r1.primary_verdict != VERDICT_CANDIDATE_PATTERN and "usable_biological_signal" in r1.failed_gates

    # 2. Fail bank_rejected
    m2 = [ClusterObservation(**{**m.__dict__, "bank_status": "matched_known_bank"}) for m in _base_candidate_members()]
    r2 = evaluate_one_cluster(7, m2, _STABLE)
    assert r2.primary_verdict != VERDICT_CANDIDATE_PATTERN and "bank_rejected" in r2.failed_gates

    # 3. Fail no_artefact_explanation
    m3 = [ClusterObservation(**{**m.__dict__, "is_artefact_or_non_bio": True}) for m in _base_candidate_members()]
    r3 = evaluate_one_cluster(7, m3, _STABLE)
    assert r3.primary_verdict != VERDICT_CANDIDATE_PATTERN and "no_artefact_explanation" in r3.failed_gates

    # 4. Fail min_independent_sources (all from 1 source)
    m4 = [ClusterObservation(**{**m.__dict__, "source_id": "single_src"}) for m in _base_candidate_members()]
    r4 = evaluate_one_cluster(7, m4, _STABLE)
    assert r4.primary_verdict != VERDICT_CANDIDATE_PATTERN and "min_independent_sources" in r4.failed_gates

    # 5. Fail stable_cluster
    r5 = evaluate_one_cluster(7, _base_candidate_members(), {**_STABLE, "is_stable": False})
    assert r5.primary_verdict != VERDICT_CANDIDATE_PATTERN and "stable_cluster" in r5.failed_gates

    # 6. Fail sufficient_evidence (size < 3)
    r6 = evaluate_one_cluster(7, _base_candidate_members()[:2], _STABLE)
    assert r6.primary_verdict != VERDICT_CANDIDATE_PATTERN and "sufficient_evidence" in r6.failed_gates

    # 7. Fail no_unresolved_contradiction
    m7 = _base_candidate_members()
    m7[0] = ClusterObservation(**{**m7[0].__dict__, "validation_issues": ("contradiction",)})
    r7 = evaluate_one_cluster(7, m7, _STABLE)
    assert r7.primary_verdict != VERDICT_CANDIDATE_PATTERN and "no_unresolved_contradiction" in r7.failed_gates

    # HDBSCAN outlier (-1) NEVER becomes candidate even if all member traits pass!
    r_out = evaluate_one_cluster(-1, _base_candidate_members(), _STABLE)
    assert r_out.primary_verdict != VERDICT_CANDIDATE_PATTERN


def test_saved_stage5_final_audit_outputs_and_provenance() -> None:
    """Categories G & H: Determinism, traceability, provenance, and zero fabricated claims."""
    if not (FA_DIR / "final_audit_summary.json").is_file():
        pytest.skip("Run scripts/run_phase6_final_audit.py first.")

    summary = json.loads((FA_DIR / "final_audit_summary.json").read_text(encoding="utf-8"))
    det = json.loads((FA_DIR / "determinism_report.json").read_text(encoding="utf-8"))
    sci = json.loads((FA_DIR / "scientific_integrity_report.json").read_text(encoding="utf-8"))
    trace = pd.read_csv(FA_DIR / "end_to_end_traceability.csv")

    assert summary["overall_passed"] is True
    assert det["passed"] is True
    assert sci["label_independence"]["passed"] is True
    assert sci["provenance_audit"]["passed"] is True
    assert sci["synthetic_records_in_stage2"] == 0
    assert sci["cross_modal_links_in_stage3"] == 0
    assert sci["qualifying_candidates"] == 0
    assert sci["new_species_discovery_claimed"] is False
    assert sci["multimodal_corroboration_claimed"] is False
    assert sci["provenance_audit"]["audio_is_perch"] is False
    assert sci["provenance_audit"]["audio_embedding_dim"] == 1024
    assert sci["provenance_audit"]["image_embedding_dim"] == 768
    assert sci["provenance_audit"]["image_model_revision"] == "2957b322090f9cb17ae72c71981c7218a28d81e0"
    assert len(trace) == 9
    assert (trace["dashboard_verdict_matches_stage2"] == True).all()  # noqa: E712
