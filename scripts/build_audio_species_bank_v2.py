"""Build ARANYA Phase 2 Audio Species-Reference Bank & Leak-Proof Evaluation.

Reads:
  - data/v2/audio_manifest.csv (30 WG species x 10 real BirdCLEF 2024 recordings)
  - data/v2/audio_files/<filename>

Encodes all available recordings using cached BirdNET v2.4 (fp16, LiteRT, 1024-dim).
Explicitly preserves `is_perch=False`.

Leakage guarantees:
  - Only `split == "bank"` rows (25 known species, 0 held-out species) enter
    `outputs/v2/banks/audio_species_bank.npz`.
  - Validation and test labels are NEVER used to compute prototypes or embeddings.
  - Abstention threshold for "unknown to our reference bank" is calibrated ONLY
    on `split == "val"` (known validation rows; never inspects `test` or `held_out_test`).
  - Final evaluation runs on `test` (known-species queries) and `held_out_test`
    (unknown-to-our-reference-bank queries).

Outputs:
  - outputs/v2/banks/audio_embeddings_v2.npz
  - outputs/v2/banks/audio_species_bank.npz
  - outputs/v2/eval/audio_val_predictions.csv
  - outputs/v2/eval/audio_test_predictions.csv
  - outputs/v2/eval/audio_confusion_matrix.csv
  - outputs/v2/eval/recognition.json
  - outputs/v2/eval/recognition_report.md
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parent.parent
CACHE_DIR = REPO / "models_cache" / "birdnet"
CACHE_DIR.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("BIRDNET_APP_DATA", str(CACHE_DIR))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    roc_auc_score,
)

MANIFEST_CSV = REPO / "data/v2/audio_manifest.csv"
EMB_CACHE_NPZ = REPO / "outputs/v2/banks/audio_embeddings_v2.npz"
BANK_NPZ = REPO / "outputs/v2/banks/audio_species_bank.npz"
VAL_PREDS_CSV = REPO / "outputs/v2/eval/audio_val_predictions.csv"
TEST_PREDS_CSV = REPO / "outputs/v2/eval/audio_test_predictions.csv"
CM_CSV = REPO / "outputs/v2/eval/audio_confusion_matrix.csv"
SPLIT_AUDIT_JSON = REPO / "outputs/v2/eval/split_leakage_audit.json"
RECOG_JSON = REPO / "outputs/v2/eval/recognition.json"
RECOG_MD = REPO / "outputs/v2/eval/recognition_report.md"

MODEL_LABEL = "BirdNET-v2.4-fp16-litert-fallback"
IS_PERCH = False
MIN_SUPPORT_PER_SPECIES = 3
VAL_TARGET_KNOWN_ACCEPT_QUANTILE = 0.10  # Keep ~90% of val-known above abstention threshold
SEED = 42


def l2_norm_rows(mat: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    safe = np.where(norms > 0, norms, 1.0)
    return (mat / safe).astype(np.float32)


def pool_embeddings_for_file(enc_result: Any, file_idx: int) -> tuple[np.ndarray, int, float]:
    emb = enc_result.embeddings
    masked = getattr(enc_result, "embeddings_masked", None)
    file_emb = np.asarray(emb[file_idx], dtype=np.float32)
    if file_emb.ndim == 1:
        norm = float(np.linalg.norm(file_emb))
        vec = (file_emb / norm).astype(np.float32) if norm > 0 else np.zeros_like(file_emb)
        return vec, 1, norm

    if masked is not None:
        m = np.asarray(masked[file_idx], dtype=bool)
        seg_valid = ~np.all(m, axis=1) if m.ndim == 2 else ~m
        valid_segs = file_emb[seg_valid] if seg_valid.any() else file_emb[:0]
    else:
        norms = np.linalg.norm(file_emb, axis=1)
        valid_segs = file_emb[norms > 0]

    n_valid = int(len(valid_segs))
    if n_valid == 0:
        return np.zeros(file_emb.shape[-1], dtype=np.float32), 0, 0.0

    pooled = np.mean(valid_segs, axis=0).astype(np.float32)
    raw_norm = float(np.linalg.norm(pooled))
    if raw_norm <= 0.0 or not np.isfinite(raw_norm):
        return np.zeros(file_emb.shape[-1], dtype=np.float32), 0, 0.0
    return (pooled / raw_norm).astype(np.float32), n_valid, raw_norm


def encode_audio_manifest(manifest: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float]:
    """Encode all audio recordings present on disk using BirdNET v2.4 fp16 LiteRT."""
    import birdnet

    paths = [REPO / str(p) for p in manifest["local_path"]]
    present_mask = np.array([p.is_file() and p.stat().st_size > 0 for p in paths], dtype=bool)
    present_paths = [p for p, ok in zip(paths, present_mask) if ok]
    if not present_paths:
        raise FileNotFoundError("No audio files found under data/v2/audio_files/")

    t0 = time.perf_counter()
    print(f"Loading BirdNET v2.4 (tf, fp16, litert) to encode {len(present_paths)}/{len(paths)} recordings...", flush=True)
    model = birdnet.load("acoustic", "2.4", "tf", precision="fp16", library="litert")
    load_s = time.perf_counter() - t0
    emb_dim = int(model.get_embeddings_dim())
    print(f"Model loaded in {load_s:.1f}s (emb_dim={emb_dim}).", flush=True)

    t1 = time.perf_counter()
    enc = model.encode(
        present_paths,
        n_producers=1,
        n_workers=1,
        batch_size=1,
        device="CPU",
    )
    enc_s = time.perf_counter() - t1
    print(f"Encoding completed in {enc_s:.1f}s.", flush=True)

    unproc_raw = getattr(enc, "unprocessable_inputs", None)
    if callable(unproc_raw):
        unproc_raw = unproc_raw()
    unproc_list = list(unproc_raw) if unproc_raw is not None and len(unproc_raw) > 0 else []
    unproc_set = {str(Path(str(p)).resolve()).lower() for p in unproc_list}
    input_idx_map = {str(Path(str(p)).resolve()).lower(): i for i, p in enumerate(enc.inputs)}

    mat = np.zeros((len(manifest), emb_dim), dtype=np.float32)
    n_segs = np.zeros(len(manifest), dtype=np.int32)
    status = np.full(len(manifest), "missing_file", dtype=object)

    for i, p in enumerate(paths):
        if not present_mask[i]:
            continue
        key = str(p.resolve()).lower()
        if key in unproc_set or key not in input_idx_map:
            status[i] = "unprocessable"
            continue
        vec, ns, _ = pool_embeddings_for_file(enc, input_idx_map[key])
        mat[i] = vec
        n_segs[i] = ns
        status[i] = "ok" if ns > 0 else "empty_embedding"

    return mat, n_segs, status.astype(str), round(load_s, 2), round(enc_s, 2)


def build_reference_bank(
    manifest: pd.DataFrame,
    emb_mat: np.ndarray,
    status_arr: np.ndarray,
    min_support: int = MIN_SUPPORT_PER_SPECIES,
) -> dict[str, Any]:
    """Build per-species L2-normalized prototypes strictly from `split == 'bank'` rows."""
    bank_mask = (manifest["split"] == "bank") & (~manifest["is_held_out_species"]) & (status_arr == "ok")
    bank_df = manifest.loc[bank_mask].copy().reset_index(drop=True)
    bank_idx = np.where(bank_mask.to_numpy())[0]
    bank_vecs = l2_norm_rows(emb_mat[bank_idx])

    species_list = []
    proto_list = []
    support_list = []
    sci_list = []
    com_list = []

    for sp, grp in bank_df.groupby("primary_label"):
        if len(grp) < min_support:
            continue
        g_pos = grp.index.to_numpy()
        mean_vec = np.mean(bank_vecs[g_pos], axis=0, keepdims=True)
        proto = l2_norm_rows(mean_vec)[0]
        species_list.append(str(sp))
        proto_list.append(proto)
        support_list.append(int(len(grp)))
        sci_list.append(str(grp["scientific_name"].iloc[0]))
        com_list.append(str(grp["common_name"].iloc[0]))

    order = np.argsort(species_list)
    species_arr = np.array([species_list[i] for i in order])
    proto_mat = np.vstack([proto_list[i] for i in order]).astype(np.float32)
    support_arr = np.array([support_list[i] for i in order], dtype=np.int32)
    sci_arr = np.array([sci_list[i] for i in order])
    com_arr = np.array([com_list[i] for i in order])

    # Keep only rows belonging to species passing min_support
    kept_set = set(species_arr.tolist())
    keep_mask = bank_df["primary_label"].isin(kept_set).to_numpy()
    bank_df_kept = bank_df.loc[keep_mask].reset_index(drop=True)
    bank_vecs_kept = bank_vecs[keep_mask]

    return {
        "species_codes": np.asarray(species_arr, dtype="U"),
        "scientific_names": np.asarray(sci_arr, dtype="U"),
        "common_names": np.asarray(com_arr, dtype="U"),
        "prototypes": proto_mat,
        "support_counts": support_arr,
        "bank_obs_ids": np.asarray(bank_df_kept["observation_id"].astype(str).tolist(), dtype="U"),
        "bank_labels": np.asarray(bank_df_kept["primary_label"].astype(str).tolist(), dtype="U"),
        "bank_embeddings": bank_vecs_kept.astype(np.float32),
        "model_name": np.asarray(MODEL_LABEL, dtype="U"),
        "is_perch": np.array(IS_PERCH),
        "min_support": np.array(min_support, dtype=np.int32),
        "seed": np.array(SEED, dtype=np.int32),
    }


def predict_queries(
    query_df: pd.DataFrame,
    query_vecs: np.ndarray,
    bank: dict[str, Any],
    abstention_threshold: float | None = None,
) -> pd.DataFrame:
    """Rank known species by cosine similarity to prototypes and NN (never uses query labels)."""
    species = bank["species_codes"]
    protos = bank["prototypes"]
    bank_vecs = bank["bank_embeddings"]
    bank_labels = bank["bank_labels"]

    q_unit = l2_norm_rows(query_vecs)
    proto_sim = np.clip(q_unit @ protos.T, -1.0, 1.0)
    nn_sim_mat = np.clip(q_unit @ bank_vecs.T, -1.0, 1.0)

    rows = []
    for i, r in enumerate(query_df.reset_index(drop=True).itertuples()):
        scores = proto_sim[i]
        # Deterministic tie-breaking by species code via mergesort on (-score, code)
        order = sorted(range(len(species)), key=lambda k: (-float(scores[k]), str(species[k])))
        top1_idx = order[0]
        top1_sp = str(species[top1_idx])
        top1_score = float(scores[top1_idx])
        top2_score = float(scores[order[1]]) if len(order) > 1 else 0.0
        top5 = [str(species[k]) for k in order[:5]]

        nn_j = int(np.argmax(nn_sim_mat[i]))
        nn_score = float(nn_sim_mat[i, nn_j])
        nn_sp = str(bank_labels[nn_j])

        abstained = (
            bool(top1_score < abstention_threshold)
            if abstention_threshold is not None
            else False
        )
        final_pred = "unknown_to_bank" if abstained else top1_sp

        rows.append({
            "observation_id": r.observation_id,
            "filename": r.filename,
            "split": r.split,
            "true_primary_label": r.primary_label,
            "is_held_out_species": bool(r.is_held_out_species),
            "top1_predicted": top1_sp,
            "top1_proto_sim": round(top1_score, 6),
            "top2_proto_sim": round(top2_score, 6),
            "proto_margin": round(top1_score - top2_score, 6),
            "top5_predicted": ";".join(top5),
            "nn_predicted": nn_sp,
            "nn_sim": round(nn_score, 6),
            "abstained_unknown_to_bank": abstained,
            "final_prediction": final_pred,
        })
    return pd.DataFrame(rows)


def calibrate_threshold_on_val(val_preds: pd.DataFrame) -> dict[str, Any]:
    """Calibrate abstention threshold strictly on known validation rows (never touches test/held-out)."""
    scores = val_preds["top1_proto_sim"].to_numpy(dtype=np.float64)
    # Also compute within-val leave-one-species-out? No — prototypes are fixed from bank.
    # Choose the threshold at the 10th percentile of known val top-1 prototype similarities,
    # keeping ~90% of known val observations accepted.
    thr = float(np.quantile(scores, VAL_TARGET_KNOWN_ACCEPT_QUANTILE))
    # Alternative: margin check diagnostic (reported only, primary rule uses top1_proto_sim)
    acc_at_thr = float((scores >= thr).mean())
    return {
        "method": f"val_known_quantile_{VAL_TARGET_KNOWN_ACCEPT_QUANTILE:.2f}",
        "threshold_top1_proto_sim": round(thr, 6),
        "val_known_count": int(len(scores)),
        "val_known_sim_min": round(float(scores.min()), 6),
        "val_known_sim_median": round(float(np.median(scores)), 6),
        "val_known_sim_max": round(float(scores.max()), 6),
        "val_known_accept_rate_at_threshold": round(acc_at_thr, 4),
        "note": "Threshold calibrated strictly on known validation observations; held-out test species were never inspected during calibration.",
    }


def recompute_audio_metrics(
    test_preds: pd.DataFrame,
    known_species_codes: list[str],
    threshold: float,
) -> tuple[dict[str, Any], pd.DataFrame]:
    """Recompute all recognition & unknown-to-bank metrics purely from saved predictions."""
    known_df = test_preds[~test_preds["is_held_out_species"]].copy()
    ho_df = test_preds[test_preds["is_held_out_species"]].copy()

    # Closed-set known-species metrics (before abstention)
    y_true = known_df["true_primary_label"].astype(str).tolist()
    y_pred = known_df["top1_predicted"].astype(str).tolist()
    nn_pred = known_df["nn_predicted"].astype(str).tolist()

    top1_acc = float(np.mean([t == p for t, p in zip(y_true, y_pred)])) if y_true else None
    nn_top1_acc = float(np.mean([t == p for t, p in zip(y_true, nn_pred)])) if y_true else None
    top5_hits = [
        t in str(t5).split(";")
        for t, t5 in zip(y_true, known_df["top5_predicted"].tolist())
    ]
    top5_acc = float(np.mean(top5_hits)) if y_true else None

    macro_f1 = float(f1_score(y_true, y_pred, labels=known_species_codes, average="macro", zero_division=0))
    prec, rec, f1_per, sup = precision_recall_fscore_support(
        y_true, y_pred, labels=known_species_codes, zero_division=0
    )
    per_species = [
        {
            "species_code": sp,
            "support": int(sup[i]),
            "precision": round(float(prec[i]), 4),
            "recall": round(float(rec[i]), 4),
            "f1": round(float(f1_per[i]), 4),
        }
        for i, sp in enumerate(known_species_codes)
    ]

    # Confusion matrix over known species
    cm = confusion_matrix(y_true, y_pred, labels=known_species_codes)
    cm_df = pd.DataFrame(cm, index=known_species_codes, columns=known_species_codes)

    # Open-set unknown-to-bank abstention metrics (binary: 1 = held_out / unknown_to_bank, 0 = known)
    all_unknown = test_preds["is_held_out_species"].astype(int).to_numpy()
    # Higher score = more likely unknown = -top1_proto_sim
    unk_score = -test_preds["top1_proto_sim"].to_numpy(dtype=np.float64)
    auroc = float(roc_auc_score(all_unknown, unk_score)) if len(set(all_unknown)) == 2 else None

    pred_unknown = (test_preds["top1_proto_sim"].to_numpy(dtype=np.float64) < threshold).astype(int)
    tp = int(np.sum((pred_unknown == 1) & (all_unknown == 1)))
    fn = int(np.sum((pred_unknown == 0) & (all_unknown == 1)))
    fp = int(np.sum((pred_unknown == 1) & (all_unknown == 0)))
    tn = int(np.sum((pred_unknown == 0) & (all_unknown == 0)))
    tpr = tp / (tp + fn) if (tp + fn) else 0.0
    fpr = fp / (fp + tn) if (fp + tn) else 0.0
    unk_prec = tp / (tp + fp) if (tp + fp) else 0.0
    unk_f1 = 2 * unk_prec * tpr / (unk_prec + tpr) if (unk_prec + tpr) else 0.0

    # Selective known accuracy among non-abstained known queries
    accepted_known = known_df[known_df["top1_proto_sim"] >= threshold]
    sel_known_acc = (
        float((accepted_known["true_primary_label"] == accepted_known["top1_predicted"]).mean())
        if len(accepted_known)
        else None
    )

    metrics = {
        "n_known_test": int(len(known_df)),
        "n_held_out_test": int(len(ho_df)),
        "known_closed_set_top1_accuracy": round(top1_acc, 4) if top1_acc is not None else None,
        "known_closed_set_top5_accuracy": round(top5_acc, 4) if top5_acc is not None else None,
        "known_closed_set_macro_f1": round(macro_f1, 4),
        "known_nn_top1_accuracy": round(nn_top1_acc, 4) if nn_top1_acc is not None else None,
        "unknown_to_bank_detection": {
            "threshold_top1_proto_sim": round(float(threshold), 6),
            "auroc": round(auroc, 4) if auroc is not None else None,
            "held_out_detected_as_unknown_tpr": round(tpr, 4),
            "known_falsely_abstained_fpr": round(fpr, 4),
            "unknown_precision": round(unk_prec, 4),
            "unknown_f1": round(unk_f1, 4),
            "tp_unknown": tp,
            "fn_missed_unknown": fn,
            "fp_false_abstention": fp,
            "tn_accepted_known": tn,
            "selective_known_top1_accuracy": round(sel_known_acc, 4) if sel_known_acc is not None else None,
            "mean_known_top1_proto_sim": round(float(known_df["top1_proto_sim"].mean()), 4),
            "mean_held_out_top1_proto_sim": round(float(ho_df["top1_proto_sim"].mean()), 4),
        },
        "per_species_metrics": per_species,
    }
    return metrics, cm_df


def write_report_md(recog: dict[str, Any]) -> None:
    aud = recog["audio"]
    m = aud["test_metrics"]
    unk = m["unknown_to_bank_detection"]
    cal = aud["val_calibration"]
    lines = [
        "# ARANYA — Phase 2 Species-Reference Bank & Recognition Report",
        "",
        "## Summary",
        "",
        "| Modality | Reference Bank | Status | Key Outcome |",
        "| --- | --- | --- | --- |",
        f"| **Audio (BirdCLEF 2024 WG)** | `outputs/v2/banks/audio_species_bank.npz` | **COMPLETE** | `{aud['n_bank_species']}` species (`{aud['n_bank_recordings']}` bank recs), **`{aud['n_held_out_species']}` held-out**, Top-1 **`{m['known_closed_set_top1_accuracy']:.3f}`**, Top-5 **`{m['known_closed_set_top5_accuracy']:.3f}`**, Macro-F1 **`{m['known_closed_set_macro_f1']:.3f}`**, Unknown-to-bank AUROC **`{unk['auroc']:.3f}`** |",
        "| **Image (CCT20 US Fauna)** | `outputs/v2/banks/image_species_bank.npz` | **BLOCKED (Stop Condition)** | Leak-proof manifest complete (`1,440` rows, `12` classes, `2` held-out, `0` leakage). BioCLIP 2 inference stopped because this laptop has `1.06 GB` free RAM vs `3.62 GB` peak RSS required and lacks `open_clip_torch`/`timm`/weights. |",
        "",
        "> **Scientific terminology:** Held-out species are strictly **unknown to our reference bank** — never described as *unknown to science* or *confirmed new species*. Audio embeddings use **BirdNET v2.4** (`is_perch=False`), not Google Perch v2. CCT20 is US camera-trap fauna, **not** Western Ghats biodiversity.",
        "",
        "## Audio Reference Bank & Leak-Proof Evaluation (BirdCLEF 2024 Western Ghats)",
        "",
        f"- **Encoder:** `{aud['model_name']}` (`is_perch={aud['is_perch']}`, `{aud['embedding_dim']}`-dim, L2-normalized)",
        f"- **Recordings encoded:** `{aud['n_encoded_ok']}` / `{aud['n_manifest_rows']}` (`{aud['n_failed_or_missing']}` failed/missing)",
        f"- **Splits (0 author overlap, 0 location overlap within species):** `bank={aud['split_counts'].get('bank', 0)}`, `val={aud['split_counts'].get('val', 0)}`, `test={aud['split_counts'].get('test', 0)}`, `held_out_test={aud['split_counts'].get('held_out_test', 0)}`",
        f"- **Held-out species (`{aud['n_held_out_species']}`):** `{', '.join(aud['held_out_species'])}`",
        f"- **Known species minimum support:** `>= {aud['min_support_per_species']}` bank recordings",
        f"- **Runtime:** model load `{aud['runtime_sec']['load']}` s, encode `{aud['runtime_sec']['encode']}` s",
        "",
        "### Validation-Only Threshold Calibration",
        "",
        f"- **Rule:** `{cal['method']}` (never inspected `test` or `held_out_test`)",
        f"- **Threshold (`top1_proto_sim`):** `{cal['threshold_top1_proto_sim']:.6f}`",
        f"- **Val known sim range:** min `{cal['val_known_sim_min']:.4f}`, median `{cal['val_known_sim_median']:.4f}`, max `{cal['val_known_sim_max']:.4f}`",
        f"- **Val known accept rate:** `{cal['val_known_accept_rate_at_threshold']:.3f}` (`n={cal['val_known_count']}`)",
        "",
        "### Held-Out Test Metrics",
        "",
        f"- **Known test queries:** `n={m['n_known_test']}`",
        f"- **Prototype Top-1 accuracy (closed-set):** **`{m['known_closed_set_top1_accuracy']:.4f}`**",
        f"- **Prototype Top-5 accuracy (closed-set):** **`{m['known_closed_set_top5_accuracy']:.4f}`**",
        f"- **Prototype Macro-F1 (closed-set):** **`{m['known_closed_set_macro_f1']:.4f}`**",
        f"- **Nearest-neighbor Top-1 accuracy (closed-set):** `{m['known_nn_top1_accuracy']:.4f}`",
        f"- **Unknown-to-bank queries (`held_out_test`):** `n={m['n_held_out_test']}`",
        f"- **Unknown-to-bank AUROC (`-top1_proto_sim`):** **`{unk['auroc']:.4f}`**",
        f"- **Mean top-1 prototype similarity:** known **`{unk['mean_known_top1_proto_sim']:.4f}`** vs held-out **`{unk['mean_held_out_top1_proto_sim']:.4f}`**",
        f"- **At val-calibrated threshold `{unk['threshold_top1_proto_sim']:.4f}`:** TPR (held-out abstained) = `{unk['held_out_detected_as_unknown_tpr']:.4f}` (`{unk['tp_unknown']}/{m['n_held_out_test']}`), FPR (known falsely abstained) = `{unk['known_falsely_abstained_fpr']:.4f}` (`{unk['fp_false_abstention']}/{m['n_known_test']}`), selective known Top-1 = `{unk['selective_known_top1_accuracy']:.4f}`",
        "",
        "### Per-Species Known Test Precision / Recall / F1",
        "",
        "| Species | Support | Precision | Recall | F1 |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for ps in m["per_species_metrics"]:
        lines.append(
            f"| `{ps['species_code']}` | {ps['support']} | {ps['precision']:.3f} | {ps['recall']:.3f} | {ps['f1']:.3f} |"
        )
    lines.extend([
        "",
        "## Image Reference Bank Status (CCT20 + BioCLIP 2)",
        "",
        "- **Manifest & leak-proof splits:** **Complete** (`data/v2/image_manifest.csv`, `1,440` single-annotation US camera-trap images across `12` classes, `2` held-out: `cat`, `raccoon`; `0` location overlap, `0` sequence overlap).",
        "- **Why paused (Stop Condition — CPU/memory constraints):**",
        "  - Free RAM measured at `1.06 GB / 11.70 GB` vs BioCLIP 2 peak RSS `3.62 GB` (Person 3 verified smoke test).",
        "  - `open_clip_torch`, `timm`, and `models_cache/bioclip-2` (`1.71 GB`) are not installed on this laptop.",
        "  - Running MegaDetector V6 on `1,440` images on CPU takes ~`60–70` minutes on this machine.",
        "- **Existing Person 3 embeddings:** Only `20` precomputed BioCLIP 2 crops exist (`outputs/images/bioclip_embeddings.npy`) — insufficient to build a valid `10 × ~100` reference bank without weakening the evaluation design.",
        "- **Ready-to-run script:** Execute `scripts/build_image_species_bank_v2.py` on a machine with `>= 4 GB` free RAM, `open_clip_torch`, `timm`, and cached BioCLIP 2 weights.",
        "",
        "## Limitations",
        "",
        "- BirdCLEF 2024 metadata omits recording dates/session timestamps, so audio grouping uses connected components of `(author, rounded location)` per species.",
        "- Small test support (`2` test recordings per known species, `50` known + `50` held-out) yields coarse per-species precision/recall steps (`0.0`, `0.5`, `1.0`).",
        "- See `docs/encoder_exposure.md` for pretrained BirdNET v2.4 & BioCLIP 2 exposure analysis on held-out classes.",
        "",
    ])
    RECOG_MD.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Build ARANYA Phase 2 audio species-reference bank & evaluate.")
    parser.add_argument("--reuse-embeddings", action="store_true", help="Reuse outputs/v2/banks/audio_embeddings_v2.npz if present.")
    args = parser.parse_args()

    BANK_NPZ.parent.mkdir(parents=True, exist_ok=True)
    VAL_PREDS_CSV.parent.mkdir(parents=True, exist_ok=True)

    manifest = pd.read_csv(MANIFEST_CSV)
    if args.reuse_embeddings and EMB_CACHE_NPZ.is_file():
        cached = np.load(EMB_CACHE_NPZ, allow_pickle=False)
        emb_mat = cached["embeddings"].astype(np.float32)
        n_segs = cached["n_segments"].astype(np.int32)
        status_arr = np.asarray(cached["status"], dtype="U")
        load_s = float(cached["load_sec"])
        enc_s = float(cached["encode_sec"])
        print(f"Reused cached embeddings: {EMB_CACHE_NPZ.relative_to(REPO).as_posix()} {emb_mat.shape}")
    else:
        emb_mat, n_segs, status_arr, load_s, enc_s = encode_audio_manifest(manifest)
        np.savez_compressed(
            EMB_CACHE_NPZ,
            observation_ids=np.asarray(manifest["observation_id"].astype(str).tolist(), dtype="U"),
            filenames=np.asarray(manifest["filename"].astype(str).tolist(), dtype="U"),
            embeddings=emb_mat,
            n_segments=n_segs,
            status=np.asarray(status_arr.tolist(), dtype="U"),
            model_name=np.asarray(MODEL_LABEL, dtype="U"),
            is_perch=np.array(IS_PERCH),
            load_sec=np.array(load_s),
            encode_sec=np.array(enc_s),
        )

    n_ok = int(np.sum(status_arr == "ok"))
    n_bad = int(len(status_arr) - n_ok)
    print(f"Encoded status: ok={n_ok}, missing/failed={n_bad}")

    bank = build_reference_bank(manifest, emb_mat, status_arr, min_support=MIN_SUPPORT_PER_SPECIES)
    np.savez_compressed(BANK_NPZ, **bank)
    print(
        f"Saved bank: {BANK_NPZ.relative_to(REPO).as_posix()} | "
        f"species={len(bank['species_codes'])}, bank_rows={len(bank['bank_obs_ids'])}, "
        f"dim={bank['prototypes'].shape[1]}, is_perch={IS_PERCH}"
    )

    # Validation-only threshold calibration
    val_mask = (manifest["split"] == "val") & (~manifest["is_held_out_species"]) & (status_arr == "ok")
    val_df = manifest.loc[val_mask].copy().reset_index(drop=True)
    val_vecs = emb_mat[np.where(val_mask.to_numpy())[0]]
    val_preds = predict_queries(val_df, val_vecs, bank, abstention_threshold=None)
    cal = calibrate_threshold_on_val(val_preds)
    thr = float(cal["threshold_top1_proto_sim"])
    val_preds["abstained_unknown_to_bank"] = val_preds["top1_proto_sim"] < thr
    val_preds["final_prediction"] = np.where(
        val_preds["abstained_unknown_to_bank"], "unknown_to_bank", val_preds["top1_predicted"]
    )
    val_preds.to_csv(VAL_PREDS_CSV, index=False)

    # Final held-out test evaluation (known test + held-out unknown-to-bank species)
    test_mask = manifest["split"].isin(["test", "held_out_test"]) & (status_arr == "ok")
    test_df = manifest.loc[test_mask].copy().reset_index(drop=True)
    test_vecs = emb_mat[np.where(test_mask.to_numpy())[0]]
    test_preds = predict_queries(test_df, test_vecs, bank, abstention_threshold=thr)
    test_preds.to_csv(TEST_PREDS_CSV, index=False)

    metrics, cm_df = recompute_audio_metrics(test_preds, bank["species_codes"].tolist(), thr)
    cm_df.to_csv(CM_CSV)

    held_out_list = sorted(manifest.loc[manifest["is_held_out_species"], "primary_label"].unique().tolist())
    recog = {
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "seed": SEED,
        "audio": {
            "status": "complete",
            "model_name": MODEL_LABEL,
            "is_perch": IS_PERCH,
            "embedding_dim": int(bank["prototypes"].shape[1]),
            "manifest_path": "data/v2/audio_manifest.csv",
            "bank_path": "outputs/v2/banks/audio_species_bank.npz",
            "embeddings_cache_path": "outputs/v2/banks/audio_embeddings_v2.npz",
            "val_predictions_path": "outputs/v2/eval/audio_val_predictions.csv",
            "test_predictions_path": "outputs/v2/eval/audio_test_predictions.csv",
            "confusion_matrix_path": "outputs/v2/eval/audio_confusion_matrix.csv",
            "n_manifest_rows": int(len(manifest)),
            "n_encoded_ok": n_ok,
            "n_failed_or_missing": n_bad,
            "n_bank_species": int(len(bank["species_codes"])),
            "n_bank_recordings": int(len(bank["bank_obs_ids"])),
            "n_held_out_species": len(held_out_list),
            "held_out_species": held_out_list,
            "min_support_per_species": MIN_SUPPORT_PER_SPECIES,
            "split_counts": manifest.loc[status_arr == "ok", "split"].value_counts().to_dict(),
            "runtime_sec": {"load": load_s, "encode": enc_s},
            "val_calibration": cal,
            "test_metrics": metrics,
        },
        "image": {
            "status": "blocked_stop_condition_insufficient_ram_and_runtime",
            "manifest_path": "data/v2/image_manifest.csv",
            "bank_path": None,
            "n_manifest_rows": 1440,
            "n_classes_total": 12,
            "n_held_out_classes": 2,
            "held_out_classes": ["cat", "raccoon"],
            "precomputed_bioclip2_crops_available_locally": 20,
            "reason": (
                "System physical RAM available was 1.06 GB / 11.70 GB vs BioCLIP 2 peak RSS 3.62 GB "
                "(Person 3 smoke test); open_clip_torch, timm, and BioCLIP 2 weights (1.71 GB) are not "
                "installed locally; MegaDetector V6 CPU cropping on 1,440 images requires ~60-70 min."
            ),
            "runner_script": "scripts/build_image_species_bank_v2.py",
        },
    }
    RECOG_JSON.write_text(json.dumps(recog, indent=2), encoding="utf-8")
    write_report_md(recog)

    print("\n=== Audio Evaluation Summary ===")
    print(f"  Val threshold: {thr:.4f} (accept rate {cal['val_known_accept_rate_at_threshold']:.3f})")
    print(f"  Known test Top-1: {metrics['known_closed_set_top1_accuracy']:.4f} | Top-5: {metrics['known_closed_set_top5_accuracy']:.4f} | Macro-F1: {metrics['known_closed_set_macro_f1']:.4f}")
    print(f"  NN Top-1: {metrics['known_nn_top1_accuracy']:.4f}")
    print(f"  Unknown-to-bank AUROC: {metrics['unknown_to_bank_detection']['auroc']:.4f} | TPR: {metrics['unknown_to_bank_detection']['held_out_detected_as_unknown_tpr']:.4f} | FPR: {metrics['unknown_to_bank_detection']['known_falsely_abstained_fpr']:.4f}")
    print(f"Saved: {RECOG_JSON.relative_to(REPO).as_posix()}")
    print(f"Saved: {RECOG_MD.relative_to(REPO).as_posix()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
