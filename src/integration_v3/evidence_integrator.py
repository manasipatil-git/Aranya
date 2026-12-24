"""ARANYA Phase 6 Stage 1 — Unified Evidence Integration & Conservative Downgrade Engine.

Design invariants (strictly enforced):
1. Original Phase 3 verdicts, Phase 4 cluster reports, and Phase 5/5.1 quality outputs
   are READ-ONLY and never modified.
2. Image-specific downgrade: EVERY image `matched_known_bank` observation (and every
   `known_species` image cluster display) is downgraded to
   `ambiguous_insufficient_evidence` with reason `reference_match_unconfirmed`.
   The matched class name is exposed separately ONLY as `possible_match`,
   never as a confirmed identification.
3. Audio verdicts are NOT affected by the image-specific `reference_match_unconfirmed` rule.
4. All 7 Phase 4 candidate-promotion gates remain unchanged verbatim.
5. Dataset labels are NEVER passed to or inspected by integration verdict functions.
6. No threshold tuning is performed (frozen Phase 2/3 thresholds preserved verbatim).
7. All 4 canonical verdict categories remain valid.
8. Every downgrade emits an explicit audit-trail record (`original_verdict`,
   `integrated_verdict`, `downgrade_reason`, `explanation`).
9. Missing quality metadata remains `"not_available"`, NEVER `"clean"` or `"good"`.
10. Integration can NEVER promote an existing verdict (e.g., ambiguous -> known_species
    or ambiguous -> candidate_biological_pattern is forbidden and raises ValueError).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.falsification_engine.models import (
    ALLOWED_VERDICTS,
    VERDICT_AMBIGUOUS,
    VERDICT_CANDIDATE_PATTERN,
    VERDICT_KNOWN_SPECIES,
    VERDICT_NOISE_OR_ARTEFACT,
)

DOWNGRADE_REASON_IMAGE_UNCONFIRMED = "reference_match_unconfirmed"
DOWNGRADE_REASON_NO_DETECTION = "no_animal_detection"
DOWNGRADE_REASON_AUDIO_CORRUPT = "audio_corrupt_signal_flat_or_empty"
DOWNGRADE_REASON_AUDIO_CLIPPED = "audio_confirmed_clipping_artefact"
DOWNGRADE_REASON_AUDIO_POOR_SNR = "audio_low_signal_quality"
DOWNGRADE_REASON_IMAGE_LOW_QUALITY = "image_low_quality_or_obstructed"

# Partial conservativeness order: higher rank = more conservative / weaker claim.
# Integration may only move rank UP or stay equal (NEVER promote toward known/candidate!).
_VERDICT_CONSERVATIVE_RANK: dict[str, int] = {
    VERDICT_CANDIDATE_PATTERN: 0,
    VERDICT_KNOWN_SPECIES: 1,
    VERDICT_AMBIGUOUS: 2,
    VERDICT_NOISE_OR_ARTEFACT: 3,
}


def _assert_no_promotion(obs_id: str, original_verdict: str, integrated_verdict: str) -> None:
    if original_verdict not in ALLOWED_VERDICTS:
        raise ValueError(f"Invalid original verdict '{original_verdict}' for {obs_id}")
    if integrated_verdict not in ALLOWED_VERDICTS:
        raise ValueError(f"Invalid integrated verdict '{integrated_verdict}' for {obs_id}")
    if _VERDICT_CONSERVATIVE_RANK[integrated_verdict] < _VERDICT_CONSERVATIVE_RANK[original_verdict]:
        raise ValueError(
            f"Forbidden verdict promotion for {obs_id}: {original_verdict} -> {integrated_verdict}"
        )


def _quality_fields(q_info: dict[str, Any] | None) -> dict[str, Any]:
    if not q_info:
        return {
            "quality_status": "not_available",
            "quality_tier": "not_available",
            "quality_technical_status": "not_available",
            "quality_flags": "",
        }
    return {
        "quality_status": "available",
        "quality_tier": str(q_info.get("quality_tier") or "not_available"),
        "quality_technical_status": str(q_info.get("technical_status") or "not_available"),
        "quality_flags": str(q_info.get("quality_flags") or ""),
    }


def integrate_audio_row(
    *,
    observation_id: str,
    original_verdict: str,
    bank_status: str,
    top1_predicted: str,
    score_name: str,
    score_value: float,
    threshold_used: float,
    technical_status: str,
    quality_info: dict[str, Any] | None = None,
    cluster_id: int | None = None,
    is_synthetic: bool = False,
) -> dict[str, Any]:
    """Integrate a single REAL audio observation (ZERO dataset labels accepted!).

    Does NOT apply the image-specific `reference_match_unconfirmed` downgrade.
    Missing quality stays `not_available` (never `clean`).
    """
    if is_synthetic:
        raise ValueError(f"Synthetic observation forbidden in real ledger: {observation_id}")

    qf = _quality_fields(quality_info)
    integrated = original_verdict
    reasons: list[str] = []
    q_tech = qf["quality_technical_status"]
    q_tier = qf["quality_tier"]

    if q_tech == "corrupt_signal":
        integrated = VERDICT_NOISE_OR_ARTEFACT
        reasons.append(DOWNGRADE_REASON_AUDIO_CORRUPT)
    elif q_tech == "confirmed_artefact":
        integrated = VERDICT_NOISE_OR_ARTEFACT
        reasons.append(DOWNGRADE_REASON_AUDIO_CLIPPED)
    elif q_tier in {"poor", "unusable"} and integrated == VERDICT_KNOWN_SPECIES:
        integrated = VERDICT_AMBIGUOUS
        reasons.append(DOWNGRADE_REASON_AUDIO_POOR_SNR)

    _assert_no_promotion(observation_id, original_verdict, integrated)
    downgraded = integrated != original_verdict
    possible_match = str(top1_predicted) if bank_status == "matched_known_bank" else ""

    return {
        "observation_id": observation_id,
        "modality": "audio",
        "original_verdict": original_verdict,
        "integrated_verdict": integrated,
        "was_downgraded": downgraded,
        "downgrade_reason": ";".join(reasons),
        "possible_match": possible_match,
        "match_confirmation_status": "reference_bank_match_audio" if bank_status == "matched_known_bank" else "unmatched",
        "bank_status": bank_status,
        "technical_status": technical_status,
        "score_name": score_name,
        "score_value": score_value,
        "threshold_used": threshold_used,
        "cluster_id": cluster_id,
        "link_status": "unlinked_independent_dataset",
        "is_synthetic": False,
        **qf,
    }


def integrate_image_row(
    *,
    observation_id: str,
    original_verdict: str,
    bank_status: str,
    top1_predicted: str,
    score_name: str,
    score_value: float | None,
    threshold_used: float,
    technical_status: str,
    quality_info: dict[str, Any] | None = None,
    cluster_id: int | None = None,
    is_synthetic: bool = False,
) -> dict[str, Any]:
    """Integrate a single REAL image observation (ZERO dataset labels accepted!).

    Approved conservative rule:
      EVERY image `matched_known_bank` result is downgraded to
      `ambiguous_insufficient_evidence` with reason `reference_match_unconfirmed`.
      `top1_predicted` is stored separately as `possible_match` (never confirmed).
    """
    if is_synthetic:
        raise ValueError(f"Synthetic observation forbidden in real ledger: {observation_id}")

    qf = _quality_fields(quality_info)
    integrated = original_verdict
    reasons: list[str] = []

    if technical_status == "no_animal_detection":
        integrated = VERDICT_AMBIGUOUS
        if integrated != original_verdict or not reasons:
            reasons.append(DOWNGRADE_REASON_NO_DETECTION)
    elif bank_status == "matched_known_bank" or original_verdict == VERDICT_KNOWN_SPECIES:
        integrated = VERDICT_AMBIGUOUS
        reasons.append(DOWNGRADE_REASON_IMAGE_UNCONFIRMED)

    # Also record low-quality / obstructed flag without overwriting reference_match_unconfirmed
    if qf["quality_tier"] in {"poor", "unusable"} or qf["quality_technical_status"] in {
        "low_quality_image",
        "obstructed_animal",
    }:
        if integrated == VERDICT_KNOWN_SPECIES:
            integrated = VERDICT_AMBIGUOUS
        reasons.append(DOWNGRADE_REASON_IMAGE_LOW_QUALITY)

    _assert_no_promotion(observation_id, original_verdict, integrated)
    downgraded = integrated != original_verdict
    possible_match = str(top1_predicted) if (bank_status == "matched_known_bank" and top1_predicted) else ""

    return {
        "observation_id": observation_id,
        "modality": "image",
        "original_verdict": original_verdict,
        "integrated_verdict": integrated,
        "was_downgraded": downgraded,
        "downgrade_reason": ";".join(reasons),
        "possible_match": possible_match,
        "match_confirmation_status": "possible_match_unconfirmed" if possible_match else ("detector_miss" if technical_status == "no_animal_detection" else "unmatched"),
        "bank_status": bank_status,
        "technical_status": technical_status,
        "score_name": score_name,
        "score_value": score_value,
        "threshold_used": threshold_used,
        "cluster_id": cluster_id,
        "link_status": "unlinked_independent_dataset",
        "fauna_region": "US_California_Southwest_CameraTraps (NOT Western Ghats)",
        "is_synthetic": False,
        **qf,
    }


def integrate_cluster_record(
    cluster: dict[str, Any],
    *,
    member_possible_matches: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Apply conservative policy to cluster displays while preserving all 7 gates unchanged."""
    modality = str(cluster["modality"])
    orig_verdict = str(cluster["primary_verdict"])
    cid = int(cluster["cluster_id"])
    obs_id = f"CLUSTER:{modality}:{cid}"

    integrated = orig_verdict
    downgrade_reason = ""
    if modality == "image" and orig_verdict == VERDICT_KNOWN_SPECIES:
        integrated = VERDICT_AMBIGUOUS
        downgrade_reason = DOWNGRADE_REASON_IMAGE_UNCONFIRMED

    _assert_no_promotion(obs_id, orig_verdict, integrated)

    # Summarize member possible matches separately (never as confirmed species!)
    possible_summary: dict[str, int] = {}
    if member_possible_matches:
        for oid in cluster.get("observation_ids", []):
            pm = member_possible_matches.get(str(oid), "")
            if pm:
                possible_summary[pm] = possible_summary.get(pm, 0) + 1
    top_possible = sorted(possible_summary.items(), key=lambda kv: (-kv[1], kv[0]))

    # Deep-copy 7 Phase 4 gates untouched
    gates = dict(cluster.get("gates", {}))
    assert len(gates) == 7, f"Expected all 7 candidate-promotion gates unchanged on {obs_id}, got {len(gates)}"

    return {
        "cluster_key": obs_id,
        "cluster_id": cid,
        "modality": modality,
        "record_kind": str(cluster.get("record_kind", "")),
        "cluster_size": int(cluster.get("cluster_size", len(cluster.get("observation_ids", [])))),
        "original_p4_verdict": orig_verdict,
        "integrated_verdict": integrated,
        "was_downgraded": integrated != orig_verdict,
        "downgrade_reason": downgrade_reason,
        "possible_match_summary": [{"label": k, "count": v, "status": "possible_match_unconfirmed"} for k, v in top_possible],
        "gates": gates,
        "failed_gates": list(cluster.get("failed_gates", [])),
        "artefact_flags": list(cluster.get("artefact_flags", [])),
        "stability_metrics": dict(cluster.get("stability_metrics", {})),
        "n_independent_sources": int(cluster.get("n_independent_sources", 0)),
        "time_of_day_check": dict(cluster.get("time_of_day_check", {})),
        "remaining_uncertainties": list(cluster.get("remaining_uncertainties", [])),
        "link_status": "unlinked_independent_dataset",
        "observation_ids": list(cluster.get("observation_ids", [])),
    }


def integrate_all_evidence(repo_root: Path) -> dict[str, Any]:
    """Read-only integration across Phase 3, Phase 4, Phase 5, and Phase 5.1 artifacts."""
    au_p3 = pd.read_csv(repo_root / "outputs/v2/open_set/audio_open_set_verdicts.csv")
    im_p3 = pd.read_csv(repo_root / "outputs/v2/open_set/image_open_set_verdicts.csv")
    im_man = pd.read_csv(repo_root / "data/v2/image_manifest.csv")
    im_emb = np.load(repo_root / "outputs/v2/banks/image_embeddings_v2.npz", allow_pickle=False)
    calib = json.loads((repo_root / "outputs/v2/open_set/calibration_thresholds.json").read_text(encoding="utf-8"))
    p4 = json.loads((repo_root / "outputs/v3/p4/cluster_falsification_report.json").read_text(encoding="utf-8"))
    ac_df = pd.read_csv(repo_root / "outputs/v3/p4/audio_discovery_clusters.csv")
    ic_df = pd.read_csv(repo_root / "outputs/v3/p4/image_discovery_clusters.csv")
    aq_df = pd.read_csv(repo_root / "outputs/v3/p5_1/audio_quality_v5_1.csv")
    iq_df = pd.read_csv(repo_root / "outputs/v3/p5/image_quality_v3.csv")

    # Build lookup maps (never reading eval_only_* labels!)
    aq_map = {
        str(r["observation_id"]): {
            "quality_tier": r["new_quality_tier"],
            "technical_status": r["new_technical_status"],
            "quality_flags": r["quality_flags"],
        }
        for r in aq_df.to_dict(orient="records")
    }
    iq_animals = iq_df[iq_df["asset_type"] == "animal_crop"]
    iq_map = {
        str(r["observation_id"]): {
            "quality_tier": r["quality_tier"],
            "technical_status": r["technical_status"],
            "quality_flags": r["quality_flags"],
        }
        for r in iq_animals.to_dict(orient="records")
    }
    # Also support IMG: parent ID lookup if quality was recorded on raw frame
    iq_raw = iq_df[iq_df["asset_type"] == "raw_frame"]
    for r in iq_raw.to_dict(orient="records"):
        oid = str(r["observation_id"])
        if oid not in iq_map:
            iq_map[oid] = {
                "quality_tier": r["quality_tier"],
                "technical_status": r["technical_status"],
                "quality_flags": r["quality_flags"],
            }

    ac_map = {str(r["observation_id"]): int(r["cluster_id"]) for r in ac_df.to_dict(orient="records")}
    ic_map = {str(r["observation_id"]): int(r["cluster_id"]) for r in ic_df.to_dict(orient="records")}

    # 1. Audio rows (100 eval observations)
    audio_rows = [
        integrate_audio_row(
            observation_id=str(r["observation_id"]),
            original_verdict=str(r["primary_verdict"]),
            bank_status=str(r["bank_status"]),
            top1_predicted=str(r["top1_predicted"]),
            score_name=str(r["score_name"]),
            score_value=float(r["score_value"]),
            threshold_used=float(r["threshold_used"]),
            technical_status=str(r["technical_status"]),
            quality_info=aq_map.get(str(r["observation_id"])),
            cluster_id=ac_map.get(str(r["observation_id"])),
            is_synthetic=False,
        )
        for r in au_p3.to_dict(orient="records")
    ]

    # 2. Image rows (394 detected eval rows + 86 manifest detector misses = 480 total)
    image_rows: list[dict[str, Any]] = []
    img_possible_map: dict[str, str] = {}
    seen_img_ids: set[str] = set()
    for r in im_p3.to_dict(orient="records"):
        oid = str(r["observation_id"])
        seen_img_ids.add(oid)
        row = integrate_image_row(
            observation_id=oid,
            original_verdict=str(r["primary_verdict"]),
            bank_status=str(r["bank_status"]),
            top1_predicted=str(r["top1_predicted"]),
            score_name=str(r["score_name"]),
            score_value=float(r["score_value"]),
            threshold_used=float(r["threshold_used"]),
            technical_status=str(r["technical_status"]),
            quality_info=iq_map.get(oid),
            cluster_id=ic_map.get(oid),
            is_synthetic=False,
        )
        image_rows.append(row)
        if row["possible_match"]:
            img_possible_map[oid] = row["possible_match"]

    # Add the 86 detector-miss rows from image_manifest.csv + image_embeddings_v2.npz
    emb_status_map = {str(o): str(s) for o, s in zip(im_emb["observation_ids"], im_emb["status"])}
    im_eval_man = im_man[im_man["split"].isin(["test", "held_out_test"])]
    p3_img_thr = float(calib["image"]["selected_threshold"])
    p3_img_score = str(calib["image"]["selected_score_name"])
    for r in im_eval_man.to_dict(orient="records"):
        oid = str(r["observation_id"])
        if oid in seen_img_ids:
            continue
        det_st = emb_status_map.get(oid, "no_animal_detection")
        image_rows.append(
            integrate_image_row(
                observation_id=oid,
                original_verdict=VERDICT_AMBIGUOUS,
                bank_status="detector_no_detection",
                top1_predicted="",
                score_name=p3_img_score,
                score_value=None,
                threshold_used=p3_img_thr,
                technical_status=det_st,
                quality_info=None,  # Missing quality MUST remain not_available!
                cluster_id=None,
                is_synthetic=False,
            )
        )

    # 3. Clusters (3 audio + 13 image)
    au_clusters = [integrate_cluster_record(c) for c in p4["audio_clusters"]]
    im_clusters = [
        integrate_cluster_record(c, member_possible_matches=img_possible_map)
        for c in p4["image_clusters"]
    ]

    # 4. Complete downgrade audit trail
    audit_rows: list[dict[str, Any]] = []
    for row in audio_rows + image_rows:
        if row["was_downgraded"]:
            audit_rows.append(
                {
                    "entity_type": "observation",
                    "entity_id": row["observation_id"],
                    "modality": row["modality"],
                    "original_verdict": row["original_verdict"],
                    "integrated_verdict": row["integrated_verdict"],
                    "downgrade_reason": row["downgrade_reason"],
                    "possible_match": row["possible_match"],
                    "quality_status": row["quality_status"],
                    "quality_tier": row["quality_tier"],
                }
            )
    for c in au_clusters + im_clusters:
        if c["was_downgraded"]:
            audit_rows.append(
                {
                    "entity_type": "cluster",
                    "entity_id": c["cluster_key"],
                    "modality": c["modality"],
                    "original_verdict": c["original_p4_verdict"],
                    "integrated_verdict": c["integrated_verdict"],
                    "downgrade_reason": c["downgrade_reason"],
                    "possible_match": ";".join(
                        f"{x['label']}({x['count']})" for x in c["possible_match_summary"][:3]
                    ),
                    "quality_status": "not_available",
                    "quality_tier": "not_available",
                }
            )

    return {
        "audio_observations": audio_rows,
        "image_observations": image_rows,
        "audio_clusters": au_clusters,
        "image_clusters": im_clusters,
        "downgrade_audit_trail": audit_rows,
    }
