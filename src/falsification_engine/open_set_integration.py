"""Non-destructive Phase 3.1 integration scoring existing 48 baseline observations against v2 banks.

Strict guarantees:
- NEVER modifies outputs/audio/, outputs/images/, outputs/falsification/, or data/.
- Verifies exact model names, revisions, and embedding dimensions before scoring.
- Applies strict LEAVE-SELF-OUT exclusion so NO reference observation can match itself
  (excludes matching audio observation_id AND matching image parent IMG: observation_id).
- Dataset labels are NEVER passed to scoring or verdict generation; they appear ONLY in
  `eval_only_dataset_label` for human audit.
- Detector misses (`no_detection`) carry `technical_status='detector_no_detection'` and
  return `ambiguous_insufficient_evidence` (NEVER `noise_or_artefact`).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .open_set_v2 import (
    LabelFreeObservationInput,
    ReferenceBankModel,
    generate_label_free_verdict,
    score_single_leave_self_out,
)

EXPECTED_AUDIO_DIM = 1024
EXPECTED_IMAGE_DIM = 768
EXPECTED_BIOCLIP_MODEL = "imageomics/bioclip-2"
EXPECTED_BIOCLIP_REV = "2957b322090f9cb17ae72c71981c7218a28d81e0"


def run_baseline_48_open_set_integration(
    project_root: Path | str = ".",
    output_dir: Path | str | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Score the existing 48 baseline observations label-free against v2 reference banks."""
    root = Path(project_root)
    out = Path(output_dir) if output_dir else root / "outputs/v2/open_set"
    out.mkdir(parents=True, exist_ok=True)

    # Load frozen Phase 3 calibration thresholds (never tuned on test or baseline 48!)
    cal_path = root / "outputs/v2/open_set/calibration_thresholds.json"
    cal = json.loads(cal_path.read_text(encoding="utf-8"))
    aud_score_name = str(cal["audio"]["selected_score_name"])
    aud_thr = float(cal["audio"]["selected_threshold"])
    img_score_name = str(cal["image"]["selected_score_name"])
    img_thr = float(cal["image"]["selected_threshold"])

    # Load v2 reference banks (allow_pickle=False)
    aud_bank = ReferenceBankModel.from_npz(root / "outputs/v2/banks/audio_species_bank.npz", modality="audio")
    img_bank = ReferenceBankModel.from_npz(root / "outputs/v2/banks/image_species_bank.npz", modality="image")

    # Verify model compatibility strictly
    aud_emb = np.load(root / "outputs/audio/birdnet_embeddings.npy")
    aud_idx = pd.read_csv(root / "outputs/audio/audio_embedding_index.csv").sort_values("embedding_row").reset_index(drop=True)
    aud_qual = pd.read_csv(root / "outputs/audio/audio_quality_report.csv").set_index("filename")
    if aud_emb.ndim != 2 or aud_emb.shape[1] != EXPECTED_AUDIO_DIM or aud_bank.prototypes.shape[1] != EXPECTED_AUDIO_DIM:
        raise ValueError(f"Audio embedding dim mismatch: query={aud_emb.shape}, bank={aud_bank.prototypes.shape}")
    if bool(aud_idx["is_perch"].any()) or aud_bank.is_perch is not False:
        raise ValueError("Audio is_perch mismatch — expected BirdNET v2.4 (is_perch=False).")

    img_emb = np.load(root / "outputs/images/bioclip_embeddings.npy")
    img_idx = pd.read_csv(root / "outputs/images/image_embedding_index.csv").sort_values("embedding_row").reset_index(drop=True)
    img_det = pd.read_csv(root / "outputs/images/megadetector_detections.csv")
    if img_emb.ndim != 2 or img_emb.shape[1] != EXPECTED_IMAGE_DIM or img_bank.prototypes.shape[1] != EXPECTED_IMAGE_DIM:
        raise ValueError(f"Image embedding dim mismatch: query={img_emb.shape}, bank={img_bank.prototypes.shape}")
    if img_bank.model_name != EXPECTED_BIOCLIP_MODEL or img_bank.model_revision != EXPECTED_BIOCLIP_REV:
        raise ValueError(f"Image bank model/revision mismatch: {img_bank.model_name}@{img_bank.model_revision}")
    if not (img_idx["model_name"] == EXPECTED_BIOCLIP_MODEL).all():
        raise ValueError("Person 3 image_embedding_index.csv model_name mismatch.")
    if not img_idx["model_version"].str.contains(EXPECTED_BIOCLIP_REV, regex=False).all():
        raise ValueError("Person 3 image_embedding_index.csv missing pinned BioCLIP 2 revision SHA.")

    rows: list[dict[str, Any]] = []
    aud_self_excluded_obs = 0
    aud_self_excluded_rows = 0
    img_self_excluded_obs = 0
    img_self_excluded_rows = 0

    # --- 20 Person 1 Audio Observations (label-free!) ---
    for r in aud_idx.itertuples():
        fn = str(r.filename)
        stem = Path(fn).stem
        obs_id = f"AUD:birdclef2024:{r.primary_label}:{stem}"
        qrow = aud_qual.loc[fn] if fn in aud_qual.index else None
        usable = bool(qrow["technically_usable"]) if qrow is not None and pd.notna(qrow["technically_usable"]) else True
        q_flags = str(qrow["quality_flags"]) if qrow is not None and pd.notna(qrow["quality_flags"]) else "ok"
        is_clipped = bool(qrow["is_clipped"]) if qrow is not None and pd.notna(qrow["is_clipped"]) else False
        is_silent = bool(qrow["is_mostly_silent"]) if qrow is not None and pd.notna(qrow["is_mostly_silent"]) else False

        if not usable:
            tech_st = "corrupt_signal"
            is_non_bio = True
            non_bio_reason = f"Audio unusable ({q_flags})."
            scored = None
            n_excl = 0
        elif is_clipped or is_silent:
            tech_st = "confirmed_artefact"
            is_non_bio = True
            non_bio_reason = f"Major audio artefact (clipped={is_clipped}, mostly_silent={is_silent})."
            scored = None
            n_excl = 0
        else:
            tech_st = "ok"
            is_non_bio = False
            non_bio_reason = None
            q_vec = aud_emb[int(r.embedding_row)]
            scored, n_excl = score_single_leave_self_out(q_vec, aud_bank, {obs_id})
            if n_excl > 0:
                aud_self_excluded_obs += 1
                aud_self_excluded_rows += n_excl

        obs = LabelFreeObservationInput(
            observation_id=obs_id,
            modality="audio",
            signal_usable=usable and not is_non_bio,
            technical_status=tech_st,
            is_non_biological_trigger=is_non_bio,
            non_bio_reason=non_bio_reason,
            has_embedding=scored is not None,
            independent_repeat_count=1,
            cluster_stable=None,
        )
        v = generate_label_free_verdict(obs, scored, aud_score_name, aud_thr)
        rows.append({
            "observation_id": v.observation_id,
            "modality": v.modality,
            "source_filename": fn,
            "technical_status": v.technical_status,
            "primary_verdict": v.primary_verdict,
            "bank_status": v.bank_status,
            "top1_predicted": v.top1_predicted,
            "score_name": v.score_name,
            "score_value": v.score_value,
            "threshold_used": v.threshold_used,
            "top1_proto_sim": v.top1_proto_sim,
            "proto_margin": v.proto_margin,
            "nn_sim": v.nn_sim,
            "self_match_rows_excluded": n_excl,
            "explanation": v.explanation,
            "eval_only_dataset_label": str(r.primary_label),
        })

    # --- 28 Person 2/3 Image Observations (label-free!) ---
    crop_to_row = {str(r.crop_filename): int(r.embedding_row) for r in img_idx.itertuples()}
    for r in img_det.to_dict(orient="records"):
        obs_id = str(r["observation_id"])
        parent_id = str(r["parent_image_observation_id"])
        cat = str(r["detection_category"]) if pd.notna(r["detection_category"]) else ""
        proc = str(r["processing_status"]) if pd.notna(r["processing_status"]) else ""
        crop_fn = str(r["crop_filename"]) if pd.notna(r["crop_filename"]) else ""
        ds_lbl = str(r["dataset_species_label"]) if pd.notna(r["dataset_species_label"]) else ""

        scored = None
        n_excl = 0
        if proc == "error":
            tech_st = "corrupt_signal"
            sig_ok = False
            is_non_bio = True
            reason = f"Image processing error: {r.get('error')}"
        elif cat in {"person", "vehicle"}:
            tech_st = "confirmed_non_wildlife_trigger"
            sig_ok = False
            is_non_bio = True
            reason = f"MegaDetector detected non-wildlife category '{cat}'."
        elif proc == "no_detection" or cat == "empty":
            tech_st = "detector_no_detection"
            sig_ok = False
            is_non_bio = False
            reason = "MegaDetector produced no detection above conf=0.20 (possible miss/occlusion/night-IR)."
        elif cat == "animal" and crop_fn in crop_to_row:
            tech_st = "ok"
            sig_ok = True
            is_non_bio = False
            reason = None
            q_vec = img_emb[crop_to_row[crop_fn]]
            # Exclude parent IMG: observation_id from v2 image bank so crop never matches its own frame!
            scored, n_excl = score_single_leave_self_out(q_vec, img_bank, {obs_id, parent_id})
            if n_excl > 0:
                img_self_excluded_obs += 1
                img_self_excluded_rows += n_excl
        else:
            tech_st = "missing_embedding"
            sig_ok = True
            is_non_bio = False
            reason = "Animal detection missing BioCLIP 2 embedding."

        obs = LabelFreeObservationInput(
            observation_id=obs_id,
            modality="image",
            signal_usable=sig_ok,
            technical_status=tech_st,
            is_non_biological_trigger=is_non_bio,
            non_bio_reason=reason,
            has_embedding=scored is not None,
            independent_repeat_count=1,
            cluster_stable=None,
        )
        v = generate_label_free_verdict(obs, scored, img_score_name, img_thr)
        rows.append({
            "observation_id": v.observation_id,
            "modality": v.modality,
            "source_filename": crop_fn or str(r["image_filename"]),
            "technical_status": v.technical_status,
            "primary_verdict": v.primary_verdict,
            "bank_status": v.bank_status,
            "top1_predicted": v.top1_predicted,
            "score_name": v.score_name,
            "score_value": v.score_value,
            "threshold_used": v.threshold_used,
            "top1_proto_sim": v.top1_proto_sim,
            "proto_margin": v.proto_margin,
            "nn_sim": v.nn_sim,
            "self_match_rows_excluded": n_excl,
            "explanation": v.explanation,
            "eval_only_dataset_label": ds_lbl,
        })

    out_df = pd.DataFrame(rows)
    out_csv = out / "baseline_48_open_set_verdicts.csv"
    out_df.to_csv(out_csv, index=False)

    status = {
        "total_observations_scored": int(len(out_df)),
        "audio_observations": int((out_df["modality"] == "audio").sum()),
        "image_observations": int((out_df["modality"] == "image").sum()),
        "cross_modal_links": 0,
        "dataset_labels_used_in_verdicts": False,
        "audio_bank": {
            "path": "outputs/v2/banks/audio_species_bank.npz",
            "model_name": aud_bank.model_name,
            "is_perch": aud_bank.is_perch,
            "embedding_dim": int(aud_bank.prototypes.shape[1]),
            "n_classes": len(aud_bank.class_names),
            "n_bank_rows": len(aud_bank.bank_labels),
            "selected_score": aud_score_name,
            "threshold": aud_thr,
            "self_match_observations_excluded": aud_self_excluded_obs,
            "self_match_bank_rows_excluded": aud_self_excluded_rows,
        },
        "image_bank": {
            "path": "outputs/v2/banks/image_species_bank.npz",
            "model_name": img_bank.model_name,
            "model_revision": img_bank.model_revision,
            "embedding_dim": int(img_bank.prototypes.shape[1]),
            "n_classes": len(img_bank.class_names),
            "n_bank_rows": len(img_bank.bank_labels),
            "fauna_region": img_bank.fauna_region,
            "selected_score": img_score_name,
            "threshold": img_thr,
            "self_match_observations_excluded": img_self_excluded_obs,
            "self_match_bank_rows_excluded": img_self_excluded_rows,
        },
        "verdict_counts": out_df["primary_verdict"].value_counts().to_dict(),
        "technical_status_counts": out_df["technical_status"].value_counts().to_dict(),
        "output_csv": "outputs/v2/open_set/baseline_48_open_set_verdicts.csv",
    }
    (out / "integration_status.json").write_text(json.dumps(status, indent=2), encoding="utf-8")
    return out_df, status


if __name__ == "__main__":
    df, st = run_baseline_48_open_set_integration()
    print(json.dumps(st, indent=2))
