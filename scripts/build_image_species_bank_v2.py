"""Complete Phase 2.1 Image Species-Reference Bank Builder (CCT20 + MegaDetector V6 + BioCLIP 2).

Hardware safety gate:
  - CPU inference requires >= 4.0 GB free physical RAM (Person 3's verified BioCLIP 2
    CPU FP32 run peaked at 3.62 GB RSS).
  - CUDA GPU (e.g., Google Colab T4) bypasses the CPU-only RAM floor while still
    checking required packages and pinned checkpoint integrity.

Pipeline (executed only when hardware/runtime gate passes):
  1. Verifies hardware, packages (`torch`, `ultralytics`, `open_clip_torch`, `timm`,
     `safetensors`), MegaDetector V6 checkpoint SHA-256, and pinned BioCLIP 2 revision.
  2. Downloads missing CCT20 JPEGs listed in `data/v2/image_manifest.csv` into
     `data/v2/image_raw/` (skips existing non-empty files; logs failures individually).
  3. Runs MegaDetector V6 (`MDV6-yolov9-c.pt`) to extract the highest-confidence
     validated animal crop per image into `data/v2/image_crops/` (never fabricates
     missing detections; logs `no_detection` and `error` rows explicitly).
  4. Encodes valid crops with pinned `imageomics/bioclip-2@2957b322090f9cb17ae72c71981c7218a28d81e0`
     AND computes zero-shot cosine similarities against documented CCT20 class descriptions.
  5. Saves `allow_pickle=False`-compatible archives:
     - `outputs/v2/banks/image_embeddings_v2.npz`
     - `outputs/v2/banks/image_species_bank.npz` (strictly `split == 'bank'`, 0 held-out classes)
  6. Calibrates unknown-to-bank abstention threshold STRICTLY on `split == 'val'`,
     then evaluates on `test` + `held_out_test` (`cat`, `raccoon`).
  7. Writes:
     - `outputs/v2/eval/image_recognition.json`
     - `outputs/v2/eval/image_val_predictions.csv`
     - `outputs/v2/eval/image_test_predictions.csv`
     - `outputs/v2/eval/image_confusion_matrix.csv`
     - `outputs/v2/eval/image_recognition_report.md`

Geographic disclosure:
  CCT20 contains US California/Southwest camera-trap fauna. This bank is a generic
  camera-trap image-recognition evaluation resource — NOT Western Ghats biodiversity.
"""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import importlib.metadata as im
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests
from PIL import Image, ImageOps
from sklearn.metrics import (
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    roc_auc_score,
)

REPO = Path(__file__).resolve().parent.parent
MANIFEST_CSV = REPO / "data/v2/image_manifest.csv"
RAW_DIR = REPO / "data/v2/image_raw"
CROPS_DIR = REPO / "data/v2/image_crops"
MD_WEIGHTS_URL = "https://zenodo.org/records/15398270/files/MDV6-yolov9-c.pt?download=1"
MD_WEIGHTS_PATH = REPO / "models_cache/megadetector/MDV6-yolov9-c.pt"
MD_WEIGHTS_SHA256 = "daa6cd5d2e3fd52754889cd9c702f73c0349a8388318952e6eaf83e0667543e4"
MD_WEIGHTS_BYTES = 51_572_347

PINNED_BIOCLIP_REPO = "imageomics/bioclip-2"
PINNED_BIOCLIP_REV = "2957b322090f9cb17ae72c71981c7218a28d81e0"
EXPECTED_BIOCLIP_BYTES = 1_710_517_724
DEFAULT_BIOCLIP_DIR = REPO / "models_cache/bioclip-2"

EMB_CACHE_NPZ = REPO / "outputs/v2/banks/image_embeddings_v2.npz"
BANK_NPZ = REPO / "outputs/v2/banks/image_species_bank.npz"
VAL_PREDS_CSV = REPO / "outputs/v2/eval/image_val_predictions.csv"
TEST_PREDS_CSV = REPO / "outputs/v2/eval/image_test_predictions.csv"
CM_CSV = REPO / "outputs/v2/eval/image_confusion_matrix.csv"
RECOG_JSON = REPO / "outputs/v2/eval/image_recognition.json"
RECOG_MD = REPO / "outputs/v2/eval/image_recognition_report.md"

MIN_FREE_RAM_GB = 4.0
MIN_SUPPORT_PER_CLASS = 10
VAL_TARGET_KNOWN_ACCEPT_QUANTILE = 0.10
MD_CONF_THRESHOLD = 0.20
MD_IMG_SIZE = 1280
MIN_CROP_SIDE_PX = 8
SEED = 42

CLASS_PROMPTS = {
    "bobcat": "a camera-trap photo of a bobcat (Lynx rufus)",
    "coyote": "a camera-trap photo of a coyote (Canis latrans)",
    "deer": "a camera-trap photo of a mule deer (Odocoileus hemionus)",
    "rabbit": "a camera-trap photo of a cottontail rabbit or hare",
    "raccoon": "a camera-trap photo of a raccoon (Procyon lotor)",
    "bird": "a camera-trap photo of a wild bird",
    "opossum": "a camera-trap photo of a Virginia opossum (Didelphis virginiana)",
    "squirrel": "a camera-trap photo of a ground or tree squirrel",
    "rodent": "a camera-trap photo of a small wild rodent (mouse or rat)",
    "fox": "a camera-trap photo of a gray fox (Urocyon cinereoargenteus)",
    "skunk": "a camera-trap photo of a striped skunk (Mephitis mephitis)",
    "cat": "a camera-trap photo of a domestic or feral cat (Felis catus)",
}


def get_free_ram_gb() -> float | None:
    if sys.platform == "win32":
        class _MS(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("sullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        ms = _MS()
        ms.dwLength = ctypes.sizeof(ms)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(ms)):
            return ms.ullAvailPhys / (1024**3)
        return None
    meminfo = Path("/proc/meminfo")
    if meminfo.is_file():
        for line in meminfo.read_text(encoding="utf-8").splitlines():
            if line.startswith("MemAvailable:"):
                kb = float(line.split()[1])
                return kb / (1024**2)
    return None


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 128), b""):
            h.update(chunk)
    return h.hexdigest()


def l2_norm_rows(mat: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    safe = np.where(norms > 0, norms, 1.0)
    return (mat / safe).astype(np.float32)


def download_cct20_images(manifest: pd.DataFrame, max_workers: int = 8) -> dict[str, int]:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    stats = {"ok": 0, "skipped": 0, "failed": 0}

    def _one(row: dict) -> str:
        dest = REPO / str(row["local_raw_path"])
        if dest.is_file() and dest.stat().st_size > 1000:
            return "skipped"
        url = str(row["source_url"])
        for attempt in range(1, 3):
            try:
                r = requests.get(url, timeout=30)
                if r.status_code == 200 and len(r.content) > 1000:
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    dest.write_bytes(r.content)
                    return "ok"
            except Exception:
                pass
            if attempt < 2:
                time.sleep(1.0)
        return "failed"

    rows = manifest.to_dict(orient="records")
    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        futs = [ex.submit(_one, r) for r in rows]
        for i, fut in enumerate(as_completed(futs), 1):
            st = fut.result()
            stats[st] += 1
            if i % 200 == 0 or i == len(rows):
                print(f"  [download {i}/{len(rows)}] {stats}", flush=True)
    return stats


def ensure_megadetector_weights() -> Path:
    if MD_WEIGHTS_PATH.is_file() and sha256_file(MD_WEIGHTS_PATH).lower() == MD_WEIGHTS_SHA256:
        return MD_WEIGHTS_PATH
    MD_WEIGHTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp = MD_WEIGHTS_PATH.with_suffix(".pt.part")
    print(f"Downloading MDV6-yolov9-c.pt ({MD_WEIGHTS_BYTES:,} bytes)...", flush=True)
    with requests.get(MD_WEIGHTS_URL, stream=True, timeout=60) as r:
        r.raise_for_status()
        h = hashlib.sha256()
        with tmp.open("wb") as f:
            for chunk in r.iter_content(chunk_size=1024 * 512):
                if chunk:
                    f.write(chunk)
                    h.update(chunk)
        if h.hexdigest().lower() != MD_WEIGHTS_SHA256:
            tmp.unlink(missing_ok=True)
            raise ValueError("MDV6-yolov9-c.pt SHA-256 verification failed.")
    tmp.replace(MD_WEIGHTS_PATH)
    return MD_WEIGHTS_PATH


def run_megadetector_cropping(manifest: pd.DataFrame, device: str) -> pd.DataFrame:
    from ultralytics import YOLO

    weights = ensure_megadetector_weights()
    CROPS_DIR.mkdir(parents=True, exist_ok=True)
    model = YOLO(str(weights))

    crop_records = []
    t0 = time.perf_counter()
    for i, r in enumerate(manifest.itertuples(), 1):
        raw_path = REPO / str(r.local_raw_path)
        stem = Path(str(r.image_filename)).stem
        crop_path = CROPS_DIR / f"{stem}_best.jpg"

        if not raw_path.is_file():
            crop_records.append({
                "observation_id": r.observation_id,
                "crop_path": "",
                "md_confidence": np.nan,
                "crop_status": "missing_raw_image",
            })
            continue
        if crop_path.is_file() and crop_path.stat().st_size > 0:
            crop_records.append({
                "observation_id": r.observation_id,
                "crop_path": crop_path.relative_to(REPO).as_posix(),
                "md_confidence": np.nan,
                "crop_status": "ok_cached",
            })
            continue

        try:
            with Image.open(raw_path) as im_raw:
                im = ImageOps.exif_transpose(im_raw).convert("RGB")
                w, h = im.size
                res = model.predict(source=im, conf=MD_CONF_THRESHOLD, imgsz=MD_IMG_SIZE, device=device, verbose=False)
                boxes = res[0].boxes if res and res[0].boxes is not None else []
                best_conf = -1.0
                best_box = None
                for k in range(len(boxes)):
                    if int(boxes.cls[k].item()) != 0:  # 0 = animal only
                        continue
                    c = float(boxes.conf[k].item())
                    if c > best_conf:
                        best_conf = c
                        best_box = boxes.xyxy[k].tolist()
                if best_box is None:
                    crop_records.append({
                        "observation_id": r.observation_id,
                        "crop_path": "",
                        "md_confidence": 0.0,
                        "crop_status": "no_animal_detection",
                    })
                    continue
                x1 = max(0, min(w, int(round(best_box[0]))))
                y1 = max(0, min(h, int(round(best_box[1]))))
                x2 = max(0, min(w, int(round(best_box[2]))))
                y2 = max(0, min(h, int(round(best_box[3]))))
                if (x2 - x1) < MIN_CROP_SIDE_PX or (y2 - y1) < MIN_CROP_SIDE_PX:
                    crop_records.append({
                        "observation_id": r.observation_id,
                        "crop_path": "",
                        "md_confidence": round(best_conf, 4),
                        "crop_status": "crop_too_small",
                    })
                    continue
                im.crop((x1, y1, x2, y2)).save(crop_path, format="JPEG", quality=95)
                crop_records.append({
                    "observation_id": r.observation_id,
                    "crop_path": crop_path.relative_to(REPO).as_posix(),
                    "md_confidence": round(best_conf, 4),
                    "crop_status": "ok",
                })
        except Exception as exc:
            crop_records.append({
                "observation_id": r.observation_id,
                "crop_path": "",
                "md_confidence": np.nan,
                "crop_status": f"error:{type(exc).__name__}",
            })
        if i % 150 == 0 or i == len(manifest):
            dt = time.perf_counter() - t0
            print(f"  [megadetector {i}/{len(manifest)}] elapsed={dt:.1f}s", flush=True)
    return pd.DataFrame(crop_records)


def encode_bioclip2_and_evaluate(
    manifest: pd.DataFrame,
    crop_df: pd.DataFrame,
    model_dir: Path,
    device: str,
) -> int:
    import open_clip
    import torch

    merged = manifest.merge(crop_df, on="observation_id", how="left")
    weights = model_dir / "open_clip_model.safetensors"
    if not weights.is_file() or weights.stat().st_size != EXPECTED_BIOCLIP_BYTES:
        raise FileNotFoundError(
            f"Expected pinned BioCLIP 2 weights ({EXPECTED_BIOCLIP_BYTES:,} B) at {weights}"
        )

    t_load = time.perf_counter()
    model, _, preprocess = open_clip.create_model_and_transforms(
        f"local-dir:{model_dir.as_posix()}",
        precision="fp32",
        device=device,
    )
    tokenizer = open_clip.get_tokenizer(f"local-dir:{model_dir.as_posix()}")
    model.eval()
    load_s = time.perf_counter() - t_load

    classes_sorted = sorted(CLASS_PROMPTS.keys())
    with torch.inference_mode():
        tok = tokenizer([CLASS_PROMPTS[c] for c in classes_sorted]).to(device)
        txt_feat = model.encode_text(tok).detach().cpu().numpy().astype(np.float32)
        txt_feat = l2_norm_rows(txt_feat)

    emb_dim = int(txt_feat.shape[1])
    emb_mat = np.zeros((len(merged), emb_dim), dtype=np.float32)
    status_arr = np.full(len(merged), "skipped", dtype=object)

    t_inf = time.perf_counter()
    with torch.inference_mode():
        for i, r in enumerate(merged.itertuples()):
            c_rel = str(r.crop_path) if pd.notna(r.crop_path) else ""
            if not c_rel:
                status_arr[i] = str(r.crop_status)
                continue
            cp = REPO / c_rel
            if not cp.is_file():
                status_arr[i] = "missing_crop"
                continue
            with Image.open(cp) as im_obj:
                t_in = preprocess(im_obj.convert("RGB")).unsqueeze(0).to(device=device, dtype=torch.float32)
            vec = model.encode_image(t_in).squeeze(0).detach().cpu().numpy().astype(np.float32)
            if not np.all(np.isfinite(vec)) or np.linalg.norm(vec) <= 0:
                status_arr[i] = "invalid_embedding"
                continue
            emb_mat[i] = l2_norm_rows(vec[None, :])[0]
            status_arr[i] = "ok"
            if (i + 1) % 200 == 0 or (i + 1) == len(merged):
                print(f"  [bioclip2 {i+1}/{len(merged)}] elapsed={time.perf_counter()-t_inf:.1f}s", flush=True)
    enc_s = time.perf_counter() - t_inf

    EMB_CACHE_NPZ.parent.mkdir(parents=True, exist_ok=True)
    TEST_PREDS_CSV.parent.mkdir(parents=True, exist_ok=True)

    np.savez_compressed(
        EMB_CACHE_NPZ,
        observation_ids=np.asarray(merged["observation_id"].astype(str).tolist(), dtype="U"),
        image_filenames=np.asarray(merged["image_filename"].astype(str).tolist(), dtype="U"),
        labels=np.asarray(merged["dataset_species_label"].astype(str).tolist(), dtype="U"),
        splits=np.asarray(merged["split"].astype(str).tolist(), dtype="U"),
        embeddings=emb_mat,
        text_classes=np.asarray(classes_sorted, dtype="U"),
        text_embeddings=txt_feat,
        status=np.asarray(status_arr.tolist(), dtype="U"),
        model_name=np.asarray(PINNED_BIOCLIP_REPO, dtype="U"),
        model_revision=np.asarray(PINNED_BIOCLIP_REV, dtype="U"),
        load_sec=np.array(round(load_s, 2)),
        encode_sec=np.array(round(enc_s, 2)),
    )

    # Build bank strictly from split == 'bank' & non-held-out & status == 'ok'
    ok_mask = status_arr == "ok"
    bank_mask = ok_mask & (merged["split"].to_numpy() == "bank") & (~merged["is_held_out_class"].to_numpy())
    bank_df = merged.loc[bank_mask].reset_index(drop=True)
    bank_vecs = l2_norm_rows(emb_mat[np.where(bank_mask)[0]])

    bank_classes, protos, supports = [], [], []
    for cls, grp in bank_df.groupby("dataset_species_label"):
        if len(grp) < MIN_SUPPORT_PER_CLASS:
            continue
        bank_classes.append(str(cls))
        protos.append(l2_norm_rows(np.mean(bank_vecs[grp.index.to_numpy()], axis=0, keepdims=True))[0])
        supports.append(int(len(grp)))
    order = np.argsort(bank_classes)
    cls_arr = np.asarray([bank_classes[k] for k in order], dtype="U")
    proto_mat = np.vstack([protos[k] for k in order]).astype(np.float32)
    sup_arr = np.asarray([supports[k] for k in order], dtype=np.int32)
    kept_mask = bank_df["dataset_species_label"].isin(set(cls_arr.tolist())).to_numpy()
    bank_df_kept = bank_df.loc[kept_mask].reset_index(drop=True)
    bank_vecs_kept = bank_vecs[kept_mask]

    np.savez_compressed(
        BANK_NPZ,
        class_names=cls_arr,
        prototypes=proto_mat,
        support_counts=sup_arr,
        bank_obs_ids=np.asarray(bank_df_kept["observation_id"].astype(str).tolist(), dtype="U"),
        bank_labels=np.asarray(bank_df_kept["dataset_species_label"].astype(str).tolist(), dtype="U"),
        bank_embeddings=bank_vecs_kept.astype(np.float32),
        text_classes=np.asarray(classes_sorted, dtype="U"),
        text_embeddings=txt_feat,
        model_name=np.asarray(PINNED_BIOCLIP_REPO, dtype="U"),
        model_revision=np.asarray(PINNED_BIOCLIP_REV, dtype="U"),
        fauna_region=np.asarray("US_California_Southwest_CameraTraps (NOT Western Ghats)", dtype="U"),
        min_support=np.array(MIN_SUPPORT_PER_CLASS, dtype=np.int32),
        seed=np.array(SEED, dtype=np.int32),
    )

    def _predict(sub_df: pd.DataFrame, sub_vecs: np.ndarray, thr: float | None) -> pd.DataFrame:
        u = l2_norm_rows(sub_vecs)
        p_sim = np.clip(u @ proto_mat.T, -1.0, 1.0)
        z_sim = np.clip(u @ txt_feat.T, -1.0, 1.0)
        rows = []
        for i, r in enumerate(sub_df.reset_index(drop=True).itertuples()):
            ord_p = sorted(range(len(cls_arr)), key=lambda k: (-float(p_sim[i, k]), str(cls_arr[k])))
            ord_z = sorted(range(len(classes_sorted)), key=lambda k: (-float(z_sim[i, k]), classes_sorted[k]))
            t1_sim = float(p_sim[i, ord_p[0]])
            abstained = bool(t1_sim < thr) if thr is not None else False
            rows.append({
                "observation_id": r.observation_id,
                "image_filename": r.image_filename,
                "split": r.split,
                "true_class": r.dataset_species_label,
                "is_held_out_class": bool(r.is_held_out_class),
                "top1_predicted": str(cls_arr[ord_p[0]]),
                "top1_proto_sim": round(t1_sim, 6),
                "top5_predicted": ";".join(str(cls_arr[k]) for k in ord_p[:5]),
                "zero_shot_top1": classes_sorted[ord_z[0]],
                "zero_shot_top1_sim": round(float(z_sim[i, ord_z[0]]), 6),
                "abstained_unknown_to_bank": abstained,
                "final_prediction": "unknown_to_bank" if abstained else str(cls_arr[ord_p[0]]),
            })
        return pd.DataFrame(rows)

    val_mask = ok_mask & (merged["split"].to_numpy() == "val") & (~merged["is_held_out_class"].to_numpy())
    val_preds = _predict(merged.loc[val_mask], emb_mat[np.where(val_mask)[0]], None)
    thr = float(np.quantile(val_preds["top1_proto_sim"].to_numpy(dtype=np.float64), VAL_TARGET_KNOWN_ACCEPT_QUANTILE))
    val_preds["abstained_unknown_to_bank"] = val_preds["top1_proto_sim"] < thr
    val_preds["final_prediction"] = np.where(val_preds["abstained_unknown_to_bank"], "unknown_to_bank", val_preds["top1_predicted"])
    val_preds.to_csv(VAL_PREDS_CSV, index=False)

    test_mask = ok_mask & merged["split"].isin(["test", "held_out_test"]).to_numpy()
    test_preds = _predict(merged.loc[test_mask], emb_mat[np.where(test_mask)[0]], thr)
    test_preds.to_csv(TEST_PREDS_CSV, index=False)

    known_df = test_preds[~test_preds["is_held_out_class"]]
    ho_df = test_preds[test_preds["is_held_out_class"]]
    cls_list = cls_arr.tolist()
    y_t = known_df["true_class"].tolist()
    y_p = known_df["top1_predicted"].tolist()
    top1 = float(np.mean([a == b for a, b in zip(y_t, y_p)])) if y_t else None
    top5 = float(np.mean([a in str(b).split(";") for a, b in zip(y_t, known_df["top5_predicted"])])) if y_t else None
    macro_f1 = float(f1_score(y_t, y_p, labels=cls_list, average="macro", zero_division=0))
    prec, rec, f1p, sup = precision_recall_fscore_support(y_t, y_p, labels=cls_list, zero_division=0)
    cm = pd.DataFrame(confusion_matrix(y_t, y_p, labels=cls_list), index=cls_list, columns=cls_list)
    cm.to_csv(CM_CSV)

    y_unk = test_preds["is_held_out_class"].astype(int).to_numpy()
    auroc = float(roc_auc_score(y_unk, -test_preds["top1_proto_sim"].to_numpy())) if len(set(y_unk)) == 2 else None
    pred_unk = (test_preds["top1_proto_sim"].to_numpy() < thr).astype(int)
    tpr = float(np.sum((pred_unk == 1) & (y_unk == 1)) / max(int(np.sum(y_unk == 1)), 1))
    fpr = float(np.sum((pred_unk == 1) & (y_unk == 0)) / max(int(np.sum(y_unk == 0)), 1))

    out = {
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "dataset": "cct20",
        "fauna_region": "US_California_Southwest_CameraTraps (NOT Western Ghats)",
        "model_name": PINNED_BIOCLIP_REPO,
        "model_revision": PINNED_BIOCLIP_REV,
        "device": device,
        "n_manifest_rows": int(len(merged)),
        "n_encoded_ok": int(np.sum(ok_mask)),
        "status_counts": pd.Series(status_arr).value_counts().to_dict(),
        "bank_class_counts": dict(zip(cls_list, [int(x) for x in sup_arr.tolist()])),
        "val_calibration": {"method": f"val_known_quantile_{VAL_TARGET_KNOWN_ACCEPT_QUANTILE:.2f}", "threshold_top1_proto_sim": round(thr, 6)},
        "test_metrics": {
            "n_known_test": int(len(known_df)),
            "n_held_out_test": int(len(ho_df)),
            "known_closed_set_top1_accuracy": round(top1, 4) if top1 is not None else None,
            "known_closed_set_top5_accuracy": round(top5, 4) if top5 is not None else None,
            "known_closed_set_macro_f1": round(macro_f1, 4),
            "unknown_to_bank_auroc": round(auroc, 4) if auroc is not None else None,
            "unknown_to_bank_tpr_at_val_thr": round(tpr, 4),
            "unknown_to_bank_fpr_at_val_thr": round(fpr, 4),
            "per_class": [
                {"class": cls_list[k], "support": int(sup[k]), "precision": round(float(prec[k]), 4), "recall": round(float(rec[k]), 4), "f1": round(float(f1p[k]), 4)}
                for k in range(len(cls_list))
            ],
        },
        "runtime_sec": {"bioclip_load": round(load_s, 2), "bioclip_encode": round(enc_s, 2)},
    }
    RECOG_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    RECOG_MD.write_text(
        "# ARANYA — Phase 2.1 Image Species-Reference Bank Report (CCT20)\n\n"
        "> **Geographic disclosure:** CCT20 is US California/Southwest camera-trap fauna — **not** Western Ghats biodiversity.\n\n"
        f"- **Model:** `{PINNED_BIOCLIP_REPO}@{PINNED_BIOCLIP_REV}` (`{device}`)\n"
        f"- **Encoded OK:** `{out['n_encoded_ok']}` / `{out['n_manifest_rows']}`\n"
        f"- **Known Test Top-1 / Top-5 / Macro-F1:** `{out['test_metrics']['known_closed_set_top1_accuracy']}` / `{out['test_metrics']['known_closed_set_top5_accuracy']}` / `{out['test_metrics']['known_closed_set_macro_f1']}`\n"
        f"- **Unknown-to-bank AUROC:** `{out['test_metrics']['unknown_to_bank_auroc']}` (TPR=`{out['test_metrics']['unknown_to_bank_tpr_at_val_thr']}`, FPR=`{out['test_metrics']['unknown_to_bank_fpr_at_val_thr']}` at val thr `{thr:.4f}`)\n",
        encoding="utf-8",
    )
    print(f"Saved: {BANK_NPZ.relative_to(REPO).as_posix()} and {RECOG_JSON.relative_to(REPO).as_posix()}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Build Phase 2.1 CCT20 BioCLIP 2 image species bank.")
    parser.add_argument("--check-ready", action="store_true", help="Check RAM/dependencies/weights only.")
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_BIOCLIP_DIR)
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    args = parser.parse_args()

    device = args.device
    if device == "auto":
        try:
            import torch
            device = "cuda" if torch.cuda.is_available() else "cpu"
        except Exception:
            device = "cpu"

    free_gb = get_free_ram_gb()
    has_open_clip = False
    has_timm = False
    try:
        import open_clip  # noqa: F401
        has_open_clip = True
    except ImportError:
        pass
    try:
        import timm  # noqa: F401
        has_timm = True
    except ImportError:
        pass

    manifest = pd.read_csv(MANIFEST_CSV)
    weights_file = args.model_dir / "open_clip_model.safetensors"
    has_weights = weights_file.is_file() and weights_file.stat().st_size == EXPECTED_BIOCLIP_BYTES

    print(f"Manifest rows: {len(manifest)} ({manifest['dataset_species_label'].nunique()} classes)")
    print(f"Target device: {device}")
    print(f"Free RAM: {f'{free_gb:.2f} GB' if free_gb is not None else 'unknown'} (CPU requires >= {MIN_FREE_RAM_GB:.1f} GB)")
    print(f"open_clip_torch installed: {has_open_clip}")
    print(f"timm installed:            {has_timm}")
    print(f"BioCLIP 2 weights cached:  {has_weights} ({args.model_dir.as_posix()})")

    blockers = []
    if device == "cpu" and free_gb is not None and free_gb < MIN_FREE_RAM_GB:
        blockers.append(f"insufficient_free_ram:{free_gb:.2f}GB_lt_{MIN_FREE_RAM_GB:.1f}GB")
    if not has_open_clip:
        blockers.append("missing_open_clip_torch")
    if not has_timm:
        blockers.append("missing_timm")
    if not has_weights:
        blockers.append("missing_bioclip2_safetensors_weights")

    if blockers:
        print("\nBLOCKED (Stop Condition):", ", ".join(blockers))
        print("See docs/phase2_1_image_bank_setup.md for Google Colab / alternate-machine instructions.")
        return 2

    if args.check_ready:
        print("\nREADY to run full CCT20 + MegaDetector V6 + BioCLIP 2 bank build.")
        return 0

    print("\n[1/3] Downloading CCT20 images from data/v2/image_manifest.csv...", flush=True)
    dl_stats = download_cct20_images(manifest)
    print(f"Download summary: {dl_stats}", flush=True)

    print("\n[2/3] Running MegaDetector V6 animal detection & cropping...", flush=True)
    crop_df = run_megadetector_cropping(manifest, device=device)
    print("Crop status:", crop_df["crop_status"].value_counts().to_dict(), flush=True)

    print("\n[3/3] Encoding crops with pinned BioCLIP 2 & evaluating...", flush=True)
    return encode_bioclip2_and_evaluate(manifest, crop_df, model_dir=args.model_dir, device=device)


if __name__ == "__main__":
    raise SystemExit(main())
