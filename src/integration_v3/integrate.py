"""ARANYA Phase 6 Stage 2 — Deterministic Evidence Integrator.

Runs the 6 ordered falsification checks across all real observations and clusters,
enforces strict no-promotion and no-synthetic safeguards, preserves all 7 Phase 4
candidate-promotion gates verbatim, never uses dataset species labels in decision
logic, and emits reproducible, timestamp-free output structures plus exact input
file SHA-256 checksums.
"""

from __future__ import annotations

import hashlib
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
from .checks import run_six_checks

# Higher rank = more conservative / weaker biological claim. Never move DOWN!
_VERDICT_CONSERVATIVE_RANK: dict[str, int] = {
    VERDICT_CANDIDATE_PATTERN: 0,
    VERDICT_KNOWN_SPECIES: 1,
    VERDICT_AMBIGUOUS: 2,
    VERDICT_NOISE_OR_ARTEFACT: 3,
}

INPUT_RELATIVE_PATHS: tuple[str, ...] = (
    "data/v2/audio_manifest.csv",
    "data/v2/image_manifest.csv",
    "outputs/v2/banks/image_embeddings_v2.npz",
    "outputs/v2/open_set/audio_open_set_verdicts.csv",
    "outputs/v2/open_set/calibration_thresholds.json",
    "outputs/v2/open_set/image_open_set_verdicts.csv",
    "outputs/v3/p4/audio_discovery_clusters.csv",
    "outputs/v3/p4/cluster_falsification_report.json",
    "outputs/v3/p4/image_discovery_clusters.csv",
    "outputs/v3/p5/image_quality_v3.csv",
    "outputs/v3/p5_1/audio_quality_v5_1.csv",
)


def compute_input_hashes(repo_root: Path) -> dict[str, str]:
    """Compute sorted SHA-256 checksums for every read input artifact."""
    hashes: dict[str, str] = {}
    for rel in sorted(INPUT_RELATIVE_PATHS):
        p = repo_root / rel
        h = hashlib.sha256()
        with p.open("rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        hashes[rel] = h.hexdigest()
    return hashes


def _apply_verdict_caps(entity_id: str, original_verdict: str, checks: list[dict[str, Any]]) -> tuple[str, list[str]]:
    """Apply conservative verdict caps from ordered checks without ever promoting."""
    if original_verdict not in ALLOWED_VERDICTS:
        raise ValueError(f"Invalid original verdict '{original_verdict}' for {entity_id}")
    final = original_verdict
    final_rank = _VERDICT_CONSERVATIVE_RANK[final]
    reasons: list[str] = []

    for c in checks:
        cap = c.get("recommended_verdict_cap")
        if cap is None:
            continue
        if cap not in ALLOWED_VERDICTS:
            raise ValueError(f"Invalid verdict cap '{cap}' on {entity_id}")
        cap_rank = _VERDICT_CONSERVATIVE_RANK[cap]
        if cap_rank > final_rank:
            final = cap
            final_rank = cap_rank
            reasons.append(str(c["flag"]))
        elif cap_rank == final_rank and c["flag"] in {"reference_match_unconfirmed", "no_animal_detection"}:
            if c["flag"] not in reasons:
                reasons.append(str(c["flag"]))

    # Final hard invariant: NEVER promote!
    if _VERDICT_CONSERVATIVE_RANK[final] < _VERDICT_CONSERVATIVE_RANK[original_verdict]:
        raise ValueError(f"Forbidden verdict promotion for {entity_id}: {original_verdict} -> {final}")
    return final, reasons


def _opt_float(val: Any) -> float | None:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return None
    try:
        return round(float(val), 6)
    except (TypeError, ValueError):
        return None


def integrate_stage2(repo_root: Path) -> dict[str, Any]:
    """Build deterministic Stage 2 records, verdicts, changes, and input hashes."""
    input_hashes = compute_input_hashes(repo_root)

    am_df = pd.read_csv(repo_root / "data/v2/audio_manifest.csv")
    im_man = pd.read_csv(repo_root / "data/v2/image_manifest.csv")
    im_emb = np.load(repo_root / "outputs/v2/banks/image_embeddings_v2.npz", allow_pickle=False)
    au_p3 = pd.read_csv(repo_root / "outputs/v2/open_set/audio_open_set_verdicts.csv")
    im_p3 = pd.read_csv(repo_root / "outputs/v2/open_set/image_open_set_verdicts.csv")
    calib = json.loads((repo_root / "outputs/v2/open_set/calibration_thresholds.json").read_text(encoding="utf-8"))
    p4 = json.loads((repo_root / "outputs/v3/p4/cluster_falsification_report.json").read_text(encoding="utf-8"))
    ac_df = pd.read_csv(repo_root / "outputs/v3/p4/audio_discovery_clusters.csv")
    ic_df = pd.read_csv(repo_root / "outputs/v3/p4/image_discovery_clusters.csv")
    aq_df = pd.read_csv(repo_root / "outputs/v3/p5_1/audio_quality_v5_1.csv")
    iq_df = pd.read_csv(repo_root / "outputs/v3/p5/image_quality_v3.csv")

    # Metadata lookup maps (ZERO species labels read or stored!)
    audio_geo = {
        str(r["observation_id"]): (
            _opt_float(r.get("latitude")),
            _opt_float(r.get("longitude")),
            str(r.get("filename", "")),
            bool(r.get("is_synthetic", False)),
        )
        for r in am_df.to_dict(orient="records")
    }
    image_geo = {
        str(r["observation_id"]): (
            _opt_float(r.get("latitude")),
            _opt_float(r.get("longitude")),
            str(r.get("image_filename", "")),
            str(r.get("fauna_region", "US_California_Southwest_CameraTraps (NOT Western Ghats)")),
            bool(r.get("is_synthetic", False)),
        )
        for r in im_man.to_dict(orient="records")
    }
    aq_map = {
        str(r["observation_id"]): (
            "available",
            str(r["new_quality_tier"]),
            str(r["new_technical_status"]),
            str(r["quality_flags"]) if pd.notna(r["quality_flags"]) else "",
        )
        for r in aq_df.to_dict(orient="records")
    }
    iq_map: dict[str, tuple[str, str, str, str]] = {}
    for _, grp_filter in (("animal_crop", True), ("raw_frame", False)):
        sub = iq_df[iq_df["asset_type"] == ("animal_crop" if grp_filter else "raw_frame")]
        for r in sub.to_dict(orient="records"):
            oid = str(r["observation_id"])
            if oid not in iq_map:
                iq_map[oid] = (
                    "available",
                    str(r["quality_tier"]),
                    str(r["technical_status"]),
                    str(r["quality_flags"]) if pd.notna(r["quality_flags"]) else "",
                )

    ac_map = {str(r["observation_id"]): int(r["cluster_id"]) for r in ac_df.to_dict(orient="records")}
    ic_map = {str(r["observation_id"]): int(r["cluster_id"]) for r in ic_df.to_dict(orient="records")}

    records: list[dict[str, Any]] = []
    img_possible_map: dict[str, str] = {}

    # 1. Audio observations (100)
    for r in sorted(au_p3.to_dict(orient="records"), key=lambda x: str(x["observation_id"])):
        oid = str(r["observation_id"])
        lat, lon, fname, is_syn = audio_geo[oid]
        q_status, q_tier, q_tech, q_flags = aq_map.get(oid, ("not_available", "not_available", "not_available", ""))
        orig_v = str(r["primary_verdict"])
        b_stat = str(r["bank_status"])
        possible = str(r["top1_predicted"]) if b_stat == "matched_known_bank" else ""
        checks = run_six_checks(
            entity_id=oid,
            entity_type="observation",
            modality="audio",
            source_dataset="birdclef-2024",
            source_ref=fname or oid,
            is_synthetic=is_syn,
            quality_status=q_status,
            quality_tier=q_tier,
            quality_technical_status=q_tech,
            technical_status=str(r["technical_status"]),
            bank_status=b_stat,
            original_verdict=orig_v,
            possible_match=possible,
            fauna_region="Western Ghats, India",
            latitude=lat,
            longitude=lon,
            link_status="unlinked_independent_dataset",
        )
        final_v, reasons = _apply_verdict_caps(oid, orig_v, checks)
        review_flags = [c["flag"] for c in checks if c["review_flag"]]
        records.append(
            {
                "entity_id": oid,
                "entity_type": "observation",
                "modality": "audio",
                "original_verdict": orig_v,
                "final_verdict": final_v,
                "verdict_changed": final_v != orig_v,
                "change_reasons": reasons,
                "review_flags": review_flags,
                "possible_match": possible,
                "match_confirmation_status": "reference_bank_match_audio" if possible else "unmatched",
                "bank_status": b_stat,
                "technical_status": str(r["technical_status"]),
                "score_name": str(r["score_name"]),
                "score_value": _opt_float(r["score_value"]),
                "threshold_used": _opt_float(r["threshold_used"]),
                "quality_status": q_status,
                "quality_tier": q_tier,
                "quality_technical_status": q_tech,
                "quality_flags": q_flags,
                "cluster_id": ac_map.get(oid),
                "fauna_region": "Western Ghats, India",
                "link_status": "unlinked_independent_dataset",
                "is_synthetic": False,
                "checks": checks,
            }
        )

    # 2. Image observations (394 detected + 86 manifest detector misses = 480)
    seen_img: set[str] = set()
    for r in sorted(im_p3.to_dict(orient="records"), key=lambda x: str(x["observation_id"])):
        oid = str(r["observation_id"])
        seen_img.add(oid)
        lat, lon, fname, region, is_syn = image_geo[oid]
        q_status, q_tier, q_tech, q_flags = iq_map.get(oid, ("not_available", "not_available", "not_available", ""))
        orig_v = str(r["primary_verdict"])
        b_stat = str(r["bank_status"])
        possible = str(r["top1_predicted"]) if b_stat == "matched_known_bank" else ""
        checks = run_six_checks(
            entity_id=oid,
            entity_type="observation",
            modality="image",
            source_dataset="cct20",
            source_ref=fname or oid,
            is_synthetic=is_syn,
            quality_status=q_status,
            quality_tier=q_tier,
            quality_technical_status=q_tech,
            technical_status=str(r["technical_status"]),
            bank_status=b_stat,
            original_verdict=orig_v,
            possible_match=possible,
            fauna_region=region,
            latitude=lat,
            longitude=lon,
            link_status="unlinked_independent_dataset",
        )
        final_v, reasons = _apply_verdict_caps(oid, orig_v, checks)
        review_flags = [c["flag"] for c in checks if c["review_flag"]]
        if possible:
            img_possible_map[oid] = possible
        records.append(
            {
                "entity_id": oid,
                "entity_type": "observation",
                "modality": "image",
                "original_verdict": orig_v,
                "final_verdict": final_v,
                "verdict_changed": final_v != orig_v,
                "change_reasons": reasons,
                "review_flags": review_flags,
                "possible_match": possible,
                "match_confirmation_status": "possible_match_unconfirmed" if possible else "unmatched",
                "bank_status": b_stat,
                "technical_status": str(r["technical_status"]),
                "score_name": str(r["score_name"]),
                "score_value": _opt_float(r["score_value"]),
                "threshold_used": _opt_float(r["threshold_used"]),
                "quality_status": q_status,
                "quality_tier": q_tier,
                "quality_technical_status": q_tech,
                "quality_flags": q_flags,
                "cluster_id": ic_map.get(oid),
                "fauna_region": region,
                "link_status": "unlinked_independent_dataset",
                "is_synthetic": False,
                "checks": checks,
            }
        )

    # Append 86 detector-miss manifest observations
    emb_status_map = {str(o): str(s) for o, s in zip(im_emb["observation_ids"], im_emb["status"])}
    im_eval_man = im_man[im_man["split"].isin(["test", "held_out_test"])]
    p3_img_thr = float(calib["image"]["selected_threshold"])
    p3_img_score = str(calib["image"]["selected_score_name"])
    for r in sorted(im_eval_man.to_dict(orient="records"), key=lambda x: str(x["observation_id"])):
        oid = str(r["observation_id"])
        if oid in seen_img:
            continue
        lat, lon, fname, region, is_syn = image_geo[oid]
        det_st = emb_status_map.get(oid, "no_animal_detection")
        checks = run_six_checks(
            entity_id=oid,
            entity_type="observation",
            modality="image",
            source_dataset="cct20",
            source_ref=fname or oid,
            is_synthetic=is_syn,
            quality_status="not_available",
            quality_tier="not_available",
            quality_technical_status="not_available",
            technical_status=det_st,
            bank_status="detector_no_detection",
            original_verdict=VERDICT_AMBIGUOUS,
            possible_match="",
            fauna_region=region,
            latitude=lat,
            longitude=lon,
            link_status="unlinked_independent_dataset",
        )
        final_v, reasons = _apply_verdict_caps(oid, VERDICT_AMBIGUOUS, checks)
        review_flags = [c["flag"] for c in checks if c["review_flag"]]
        records.append(
            {
                "entity_id": oid,
                "entity_type": "observation",
                "modality": "image",
                "original_verdict": VERDICT_AMBIGUOUS,
                "final_verdict": final_v,
                "verdict_changed": final_v != VERDICT_AMBIGUOUS,
                "change_reasons": reasons,
                "review_flags": review_flags,
                "possible_match": "",
                "match_confirmation_status": "detector_miss",
                "bank_status": "detector_no_detection",
                "technical_status": det_st,
                "score_name": p3_img_score,
                "score_value": None,
                "threshold_used": _opt_float(p3_img_thr),
                "quality_status": "not_available",
                "quality_tier": "not_available",
                "quality_technical_status": "not_available",
                "quality_flags": "",
                "cluster_id": None,
                "fauna_region": region,
                "link_status": "unlinked_independent_dataset",
                "is_synthetic": False,
                "checks": checks,
            }
        )

    # 3. Clusters (3 audio + 13 image; all 7 Phase 4 candidate-promotion gates preserved verbatim)
    for modality, cluster_list, src_ds, region in (
        ("audio", p4["audio_clusters"], "birdclef-2024", "Western Ghats, India"),
        ("image", p4["image_clusters"], "cct20", "US_California_Southwest_CameraTraps (NOT Western Ghats)"),
    ):
        for c in sorted(cluster_list, key=lambda x: int(x["cluster_id"])):
            cid = int(c["cluster_id"])
            ekey = f"CLUSTER:{modality}:{cid}"
            orig_v = str(c["primary_verdict"])
            gates = dict(c["gates"])
            assert len(gates) == 7, f"Expected 7 Phase 4 gates on {ekey}, got {len(gates)}"
            b_stat = "matched_known_bank" if (orig_v == VERDICT_KNOWN_SPECIES) else "unknown_to_bank"

            # Possible matches summary (separate, unconfirmed!)
            pm_counts: dict[str, int] = {}
            if modality == "image":
                for mem_id in c.get("observation_ids", []):
                    pm = img_possible_map.get(str(mem_id), "")
                    if pm:
                        pm_counts[pm] = pm_counts.get(pm, 0) + 1
            top_pm = ";".join(f"{k}({v})" for k, v in sorted(pm_counts.items(), key=lambda kv: (-kv[1], kv[0]))[:3])

            checks = run_six_checks(
                entity_id=ekey,
                entity_type="cluster",
                modality=modality,
                source_dataset=src_ds,
                source_ref=f"outputs/v3/p4/cluster_falsification_report.json#{ekey}",
                is_synthetic=False,
                quality_status="not_available",
                quality_tier="not_available",
                quality_technical_status="not_available",
                technical_status="cluster_level_record",
                bank_status=b_stat,
                original_verdict=orig_v,
                possible_match=top_pm,
                fauna_region=region,
                latitude=None,
                longitude=None,
                link_status="unlinked_independent_dataset",
            )
            final_v, reasons = _apply_verdict_caps(ekey, orig_v, checks)
            review_flags = [ck["flag"] for ck in checks if ck["review_flag"]]
            records.append(
                {
                    "entity_id": ekey,
                    "entity_type": "cluster",
                    "modality": modality,
                    "original_verdict": orig_v,
                    "final_verdict": final_v,
                    "verdict_changed": final_v != orig_v,
                    "change_reasons": reasons,
                    "review_flags": review_flags,
                    "possible_match": top_pm,
                    "match_confirmation_status": "possible_match_unconfirmed" if (modality == "image" and top_pm) else "cluster_unconfirmed",
                    "bank_status": b_stat,
                    "technical_status": "cluster_level_record",
                    "score_name": "cluster_unknown_to_bank_fraction",
                    "score_value": _opt_float(c.get("unknown_to_bank_fraction")),
                    "threshold_used": None,
                    "quality_status": "not_available",
                    "quality_tier": "not_available",
                    "quality_technical_status": "not_available",
                    "quality_flags": "",
                    "cluster_id": cid,
                    "cluster_size": int(c.get("cluster_size", 0)),
                    "n_independent_sources": int(c.get("n_independent_sources", 0)),
                    "gates": gates,
                    "failed_gates": sorted(str(g) for g in c.get("failed_gates", [])),
                    "artefact_flags": sorted(str(f) for f in c.get("artefact_flags", [])),
                    "fauna_region": region,
                    "link_status": "unlinked_independent_dataset",
                    "is_synthetic": False,
                    "checks": checks,
                }
            )

    # Strict deterministic sort across all records
    records.sort(key=lambda r: (r["modality"], r["entity_type"], r["entity_id"]))
    return {"records": records, "input_hashes": input_hashes}
