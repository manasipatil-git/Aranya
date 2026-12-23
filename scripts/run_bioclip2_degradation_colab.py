"""ARANYA Phase 5.1 — BioCLIP 2 Degradation Evaluation Runner (Google Colab / GPU).

Preserves the exact pinned models & revisions used in Phase 2.1:
    BioCLIP 2:      imageomics/bioclip-2 @ 2957b322090f9cb17ae72c71981c7218a28d81e0
    MegaDetector V6: MDV6-yolov9-c.pt (SHA-256: daa6cd5d2e3fd52754889cd9c702f73c0349a8388318952e6eaf83e0667543e4)

Guarantees:
- Uses ONLY frozen Phase 2.1 bank (`image_species_bank.npz`) and frozen Phase 2/3 thresholds
  (NO test-set threshold tuning!).
- Asserts ZERO overlap with `bank_obs_ids` before scoring (raises ValueError on leakage).
- Keeps ALL synthetic degraded copies strictly in memory / `TemporaryDirectory`,
  tagged `is_synthetic=True`, NEVER entering real banks, calibration sets, or evidence ledgers.
- Reports Top-1, Top-5, unknown acceptance (FPR), unknown rejection (TPR),
  known false rejection, and abstention rate (both conditional on detection and
  end-to-end including detector misses!) at every degradation level.
- Generates `bioclip2_degradation_SHA256.txt` for every deliverable.

Modes:
  1. --manifest-csv  (RECOMMENDED for Phase 5.1): downloads `test` (240 known) +
     `held_out_test` (240 unknown: cat, raccoon) from public LILA CCT20 URLs,
     runs MegaDetector V6 to extract crops, and evaluates clean + all 12 synthetic
     degradation conditions against frozen `image_species_bank.npz`.
  2. --crops-dir     (optional): evaluates pre-cropped JPEGs with a metadata CSV.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata as im
import json
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests
import torch
from PIL import Image, ImageFilter, ImageOps

PINNED_MODEL_NAME = "imageomics/bioclip-2"
PINNED_MODEL_REV = "2957b322090f9cb17ae72c71981c7218a28d81e0"
HF_WEIGHTS_FILENAME = "open_clip_model.safetensors"
EXPECTED_BIOCLIP_BYTES = 1_710_517_724

MD_WEIGHTS_URL = "https://zenodo.org/records/15398270/files/MDV6-yolov9-c.pt?download=1"
MD_WEIGHTS_SHA256 = "daa6cd5d2e3fd52754889cd9c702f73c0349a8388318952e6eaf83e0667543e4"
MD_WEIGHTS_BYTES = 51_572_347
MD_CONF_THRESHOLD = 0.20
MD_IMG_SIZE = 1280
MIN_CROP_SIDE_PX = 8

# Exact frozen thresholds from outputs/v2/open_set/calibration_thresholds.json
FROZEN_P2_PROTO_THR = 0.85655
FROZEN_P3_NN_THR = 0.921625

# Exact Phase 5 degradation grid (3 levels x 4 families = 12 synthetic degraded conditions)
BLUR_RADII = [1.0, 3.0, 6.0]
BRIGHTNESS_FACTORS = [0.50, 0.25, 0.10]
OBSTRUCTION_FRACS = [0.20, 0.40, 0.60]
DOWNSAMPLE_SCALES = [0.50, 0.25, 0.125]


def apply_variant(rgb: np.ndarray, deg_type: str, param: float) -> np.ndarray:
    im = Image.fromarray(np.asarray(rgb, dtype=np.uint8))
    if deg_type == "clean_control":
        return np.asarray(im, dtype=np.uint8)
    if deg_type == "gaussian_blur":
        return np.asarray(im.filter(ImageFilter.GaussianBlur(radius=param)), dtype=np.uint8)
    if deg_type == "brightness_reduction":
        return np.clip(np.asarray(im, dtype=np.float32) * param, 0.0, 255.0).astype(np.uint8)
    if deg_type == "synthetic_obstruction":
        out = np.asarray(im, dtype=np.uint8).copy()
        occ_w = max(1, int(round(out.shape[1] * param)))
        out[:, :occ_w] = 18
        return out
    if deg_type == "downsample_low_res":
        w, h = im.size
        nw = max(8, int(round(w * param)))
        nh = max(8, int(round(h * param)))
        return np.asarray(im.resize((nw, nh), Image.Resampling.BILINEAR), dtype=np.uint8)
    raise ValueError(f"Unknown degradation type: {deg_type}")


def l2_norm_rows(mat: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(mat, axis=1, keepdims=True)
    return (mat / np.where(n > 0, n, 1.0)).astype(np.float32)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def ensure_mdv6_weights(weights_path: Path) -> Path:
    weights_path.parent.mkdir(parents=True, exist_ok=True)
    if not weights_path.is_file() or weights_path.stat().st_size != MD_WEIGHTS_BYTES:
        print(f"Downloading MegaDetector V6 weights to {weights_path}...", flush=True)
        with requests.get(MD_WEIGHTS_URL, stream=True, timeout=120) as r:
            r.raise_for_status()
            with weights_path.open("wb") as f:
                for chunk in r.iter_content(chunk_size=1 << 20):
                    if chunk:
                        f.write(chunk)
    actual = sha256_file(weights_path)
    if actual != MD_WEIGHTS_SHA256:
        raise ValueError(f"MDV6 SHA-256 mismatch: expected {MD_WEIGHTS_SHA256}, got {actual}")
    print(f"MDV6 SHA-256 verified: {actual}", flush=True)
    return weights_path


def download_one(url: str, dst: Path, timeout: int = 45) -> bool:
    if dst.is_file() and dst.stat().st_size > 0:
        return True
    try:
        with requests.get(url, stream=True, timeout=timeout) as r:
            if r.status_code != 200:
                return False
            dst.parent.mkdir(parents=True, exist_ok=True)
            with dst.open("wb") as f:
                for chunk in r.iter_content(chunk_size=1 << 16):
                    if chunk:
                        f.write(chunk)
        return dst.stat().st_size > 0
    except Exception:
        return False


def prepare_crops_from_manifest(
    manifest_csv: Path,
    work_dir: Path,
    md_weights_path: Path,
    bank_obs_ids: set[str],
    device: str,
    max_workers: int = 12,
) -> tuple[pd.DataFrame, list[np.ndarray], dict[str, int]]:
    from ultralytics import YOLO

    man = pd.read_csv(manifest_csv)
    ev = man[man["split"].isin(["test", "held_out_test"])].copy().reset_index(drop=True)
    overlap = set(ev["observation_id"].astype(str)) & bank_obs_ids
    if overlap:
        raise ValueError(f"Leakage blocked: {len(overlap)} manifest eval IDs overlap bank_obs_ids!")

    raw_dir = work_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    print(f"Downloading {len(ev)} CCT20 test/held_out_test images from LILA...", flush=True)
    ok_dl: dict[str, Path] = {}
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futs = {
            pool.submit(download_one, str(r["source_url"]), raw_dir / str(r["image_filename"])): str(r["observation_id"])
            for r in ev.to_dict(orient="records")
        }
        for fut in as_completed(futs):
            oid = futs[fut]
            if fut.result():
                row_fn = ev.loc[ev["observation_id"] == oid, "image_filename"].iloc[0]
                ok_dl[oid] = raw_dir / str(row_fn)
    print(f"Downloaded {len(ok_dl)}/{len(ev)} images in {time.perf_counter() - t0:.1f}s.", flush=True)

    ensure_mdv6_weights(md_weights_path)
    md = YOLO(str(md_weights_path))
    det_rows: list[dict[str, Any]] = []
    base_imgs: list[np.ndarray] = []

    n_total_known = int((ev["split"] == "test").sum())
    n_total_unk = int((ev["split"] == "held_out_test").sum())
    n_no_det_known = 0
    n_no_det_unk = 0
    n_dl_err = 0

    t1 = time.perf_counter()
    for i, r in enumerate(ev.to_dict(orient="records"), start=1):
        oid = str(r["observation_id"])
        is_unk = bool(r["is_held_out_class"])
        if oid not in ok_dl:
            n_dl_err += 1
            continue
        try:
            with Image.open(ok_dl[oid]) as im_raw:
                im = ImageOps.exif_transpose(im_raw).convert("RGB")
                w, h = im.size
                res = md.predict(source=im, conf=MD_CONF_THRESHOLD, imgsz=MD_IMG_SIZE, device=device, verbose=False)
                boxes = res[0].boxes if res and res[0].boxes is not None else []
                best_conf = -1.0
                best_box = None
                for k in range(len(boxes)):
                    if int(boxes.cls[k].item()) != 0:
                        continue
                    c = float(boxes.conf[k].item())
                    if c > best_conf:
                        best_conf = c
                        best_box = boxes.xyxy[k].tolist()
                if best_box is None:
                    if is_unk:
                        n_no_det_unk += 1
                    else:
                        n_no_det_known += 1
                    continue
                x1 = max(0, min(w, int(round(best_box[0]))))
                y1 = max(0, min(h, int(round(best_box[1]))))
                x2 = max(0, min(w, int(round(best_box[2]))))
                y2 = max(0, min(h, int(round(best_box[3]))))
                if (x2 - x1) < MIN_CROP_SIDE_PX or (y2 - y1) < MIN_CROP_SIDE_PX:
                    if is_unk:
                        n_no_det_unk += 1
                    else:
                        n_no_det_known += 1
                    continue
                crop_arr = np.asarray(im.crop((x1, y1, x2, y2)), dtype=np.uint8)
                base_imgs.append(crop_arr)
                det_rows.append(
                    {
                        "observation_id": oid,
                        "true_class": str(r["dataset_species_label"]),
                        "is_held_out_class": is_unk,
                        "split": str(r["split"]),
                        "md_confidence": round(best_conf, 4),
                    }
                )
        except Exception:
            n_dl_err += 1
        if i % 100 == 0 or i == len(ev):
            print(f"  [MegaDetector {i}/{len(ev)}] crops={len(base_imgs)} elapsed={time.perf_counter() - t1:.1f}s", flush=True)

    counts = {
        "n_manifest_test_known": n_total_known,
        "n_manifest_held_out_unknown": n_total_unk,
        "n_detected_known": int(sum(1 for d in det_rows if not d["is_held_out_class"])),
        "n_detected_unknown": int(sum(1 for d in det_rows if d["is_held_out_class"])),
        "n_no_det_known": n_no_det_known,
        "n_no_det_unknown": n_no_det_unk,
        "n_download_or_decode_error": n_dl_err,
    }
    return pd.DataFrame(det_rows), base_imgs, counts


def load_pinned_bioclip2(device: str) -> tuple[Any, Any]:
    import open_clip
    from huggingface_hub import hf_hub_download

    w_path = Path(hf_hub_download(repo_id=PINNED_MODEL_NAME, filename=HF_WEIGHTS_FILENAME, revision=PINNED_MODEL_REV))
    if w_path.stat().st_size != EXPECTED_BIOCLIP_BYTES:
        raise ValueError(f"BioCLIP 2 weight size mismatch: expected {EXPECTED_BIOCLIP_BYTES}, got {w_path.stat().st_size}")
    model_id = f"hf-hub:{PINNED_MODEL_NAME}@{PINNED_MODEL_REV}"
    model, _, preprocess = open_clip.create_model_and_transforms(model_id, precision="fp32", device=device)
    model.eval()
    return model, preprocess


@torch.inference_mode()
def encode_images(images: list[Image.Image], model: Any, preprocess: Any, device: str, batch_size: int = 32) -> np.ndarray:
    chunks: list[np.ndarray] = []
    for start in range(0, len(images), batch_size):
        batch = torch.stack([preprocess(im) for im in images[start : start + batch_size]]).to(device)
        feat = model.encode_image(batch)
        feat = feat / feat.norm(dim=-1, keepdim=True)
        chunks.append(feat.detach().cpu().numpy().astype(np.float32))
    return l2_norm_rows(np.vstack(chunks)) if chunks else np.zeros((0, 768), dtype=np.float32)


def score_batch(vecs: np.ndarray, bank: dict[str, Any]) -> dict[str, np.ndarray]:
    classes = bank["class_names"] if "class_names" in bank else bank["species_codes"]
    protos = l2_norm_rows(bank["prototypes"])
    b_vecs = l2_norm_rows(bank["bank_embeddings"])
    proto_sims = np.clip(vecs @ protos.T, -1.0, 1.0)
    nn_sims = np.clip(vecs @ b_vecs.T, -1.0, 1.0)
    top5_idx = np.argsort(-proto_sims, axis=1)[:, :5]
    top1_idx = top5_idx[:, 0]
    top1_sim = proto_sims[np.arange(len(vecs)), top1_idx]
    nn_max = np.max(nn_sims, axis=1)
    return {
        "top1_cls": np.array([str(classes[i]) for i in top1_idx]),
        "top5_cls": np.array([";".join(str(classes[i]) for i in row) for row in top5_idx]),
        "top1_proto_sim": top1_sim,
        "nn_sim": nn_max,
    }


def _pkg_ver(name: str) -> str:
    try:
        return im.version(name)
    except im.PackageNotFoundError:
        return "not_installed"


def main() -> None:
    parser = argparse.ArgumentParser(description="ARANYA Phase 5.1 BioCLIP 2 degradation evaluation (GPU/Colab).")
    parser.add_argument("--manifest-csv", type=Path, help="data/v2/image_manifest.csv (RECOMMENDED — downloads test+held_out_test and crops with MDV6).")
    parser.add_argument("--md-weights", type=Path, default=Path("/content/MDV6-yolov9-c.pt"))
    parser.add_argument("--crops-dir", type=Path, help="Optional: directory containing pre-cropped animal JPEGs.")
    parser.add_argument("--metadata-csv", type=Path, help="Optional: CSV with observation_id,crop_filename,true_class,is_held_out_class.")
    parser.add_argument("--bank-npz", type=Path, required=True, help="Frozen outputs/v2/banks/image_species_bank.npz.")
    parser.add_argument("--out-dir", type=Path, default=Path("/content/aranya_p51_bioclip2"))
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()

    if bool(args.manifest_csv) == bool(args.crops_dir):
        parser.error("Provide exactly one of --manifest-csv OR --crops-dir.")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        import psutil
        avail_gb = psutil.virtual_memory().available / 1e9
        if avail_gb < 4.0:
            print(f"STOP: CPU free RAM {avail_gb:.2f} GB < 4.0 GB required.", file=sys.stderr)
            sys.exit(2)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    bank = dict(np.load(args.bank_npz, allow_pickle=False))
    bank_rev = str(bank["model_revision"])
    if bank_rev != PINNED_MODEL_REV:
        raise ValueError(f"Bank revision mismatch: expected {PINNED_MODEL_REV}, got {bank_rev}")
    bank_obs_ids = {str(x) for x in bank["bank_obs_ids"]}

    with tempfile.TemporaryDirectory(prefix="aranya_p51_bioclip2_") as tmpdir:
        tmp = Path(tmpdir)
        if args.manifest_csv:
            meta, base_imgs, det_counts = prepare_crops_from_manifest(
                args.manifest_csv, tmp, args.md_weights, bank_obs_ids, device
            )
        else:
            if not args.metadata_csv:
                parser.error("--metadata-csv is required with --crops-dir.")
            meta = pd.read_csv(args.metadata_csv)
            overlap = set(meta["observation_id"].astype(str)) & bank_obs_ids
            if overlap:
                raise ValueError(f"Leakage blocked: {len(overlap)} crop IDs overlap bank_obs_ids!")
            meta = meta[meta["crop_filename"].map(lambda c: (args.crops_dir / Path(str(c)).name).is_file())].reset_index(drop=True)
            base_imgs = [np.asarray(Image.open(args.crops_dir / Path(str(c)).name).convert("RGB")) for c in meta["crop_filename"]]
            det_counts = {
                "n_manifest_test_known": int((~meta["is_held_out_class"].astype(bool)).sum()),
                "n_manifest_held_out_unknown": int(meta["is_held_out_class"].astype(bool).sum()),
                "n_detected_known": int((~meta["is_held_out_class"].astype(bool)).sum()),
                "n_detected_unknown": int(meta["is_held_out_class"].astype(bool).sum()),
                "n_no_det_known": 0,
                "n_no_det_unknown": 0,
                "n_download_or_decode_error": 0,
            }

        if meta.empty:
            print("STOP: Zero valid crops available.", file=sys.stderr)
            sys.exit(3)

        t0 = time.perf_counter()
        print(f"Loading pinned {PINNED_MODEL_NAME}@{PINNED_MODEL_REV} on {device}...", flush=True)
        model, preprocess = load_pinned_bioclip2(device)
        load_s = time.perf_counter() - t0

        grid: list[tuple[str, str, float, bool]] = [("clean_control", "none", 0.0, False)]
        for r in BLUR_RADII:
            grid.append(("gaussian_blur", f"blur_r{int(r)}", r, True))
        for f in BRIGHTNESS_FACTORS:
            grid.append(("brightness_reduction", f"bright_{int(round(f*100))}pct", f, True))
        for wf in OBSTRUCTION_FRACS:
            grid.append(("synthetic_obstruction", f"obs_{int(round(wf*100))}pct", wf, True))
        for sc in DOWNSAMPLE_SCALES:
            grid.append(("downsample_low_res", f"scale_{sc}", sc, True))

        all_rows: list[dict[str, Any]] = []
        summary_levels: list[dict[str, Any]] = []
        t_enc = time.perf_counter()
        n_tk_total = max(1, det_counts["n_manifest_test_known"])
        n_hu_total = max(1, det_counts["n_manifest_held_out_unknown"])

        for deg_type, deg_level, param, is_syn in grid:
            pil_variants = [Image.fromarray(apply_variant(arr, deg_type, param)) for arr in base_imgs]
            vecs = encode_images(pil_variants, model, preprocess, device, batch_size=args.batch_size)
            sc = score_batch(vecs, bank)

            for i, rec in enumerate(meta.to_dict(orient="records")):
                true_cls = str(rec["true_class"])
                is_unk = bool(rec["is_held_out_class"])
                top1 = str(sc["top1_cls"][i])
                top5 = str(sc["top5_cls"][i]).split(";")
                p_sim = float(sc["top1_proto_sim"][i])
                n_sim = float(sc["nn_sim"][i])
                all_rows.append(
                    {
                        "observation_id": str(rec["observation_id"]),
                        "true_class_eval_only": true_cls,
                        "is_held_out_class": is_unk,
                        "degradation_type": deg_type,
                        "degradation_level": deg_level,
                        "degradation_param": param,
                        "is_synthetic": is_syn,
                        "top1_predicted": top1,
                        "top5_predicted": ";".join(top5),
                        "top1_proto_sim": round(p_sim, 6),
                        "nn_sim": round(n_sim, 6),
                        "p2_abstained": bool(p_sim < FROZEN_P2_PROTO_THR),
                        "p3_abstained": bool(n_sim < FROZEN_P3_NN_THR),
                        "top1_correct": bool((not is_unk) and (top1 == true_cls)),
                        "top5_correct": bool((not is_unk) and (true_cls in top5)),
                    }
                )

            sub = pd.DataFrame(all_rows[-len(meta) :])
            k = sub[~sub["is_held_out_class"]]
            u = sub[sub["is_held_out_class"]]
            summary_levels.append(
                {
                    "degradation_type": deg_type,
                    "degradation_level": deg_level,
                    "is_synthetic": is_syn,
                    "n_known_detected": int(len(k)),
                    "n_unknown_detected": int(len(u)),
                    "known_top1_cond_det": round(float(k["top1_correct"].mean()), 4) if len(k) else None,
                    "known_top5_cond_det": round(float(k["top5_correct"].mean()), 4) if len(k) else None,
                    "known_top1_e2e_incl_misses": round(float(k["top1_correct"].sum()) / n_tk_total, 4),
                    "p2_known_false_rejection": round(float(k["p2_abstained"].mean()), 4) if len(k) else None,
                    "p2_unknown_rejection_tpr": round(float(u["p2_abstained"].mean()), 4) if len(u) else None,
                    "p2_unknown_acceptance_fpr": round(float((~u["p2_abstained"]).mean()), 4) if len(u) else None,
                    "p2_overall_abstention_cond_det": round(float(sub["p2_abstained"].mean()), 4),
                    "p3_known_false_rejection": round(float(k["p3_abstained"].mean()), 4) if len(k) else None,
                    "p3_unknown_rejection_tpr": round(float(u["p3_abstained"].mean()), 4) if len(u) else None,
                    "p3_unknown_acceptance_fpr": round(float((~u["p3_abstained"]).mean()), 4) if len(u) else None,
                    "p3_overall_abstention_cond_det": round(float(sub["p3_abstained"].mean()), 4),
                    "p3_unknown_acceptance_e2e": round(float((~u["p3_abstained"]).sum()) / n_hu_total, 4),
                }
            )
            print(f"  done {deg_type}/{deg_level} (n={len(sub)}, top1={summary_levels[-1]['known_top1_cond_det']})", flush=True)
        enc_s = time.perf_counter() - t_enc

    pred_csv = args.out_dir / "bioclip2_degradation_predictions.csv"
    pd.DataFrame(all_rows).to_csv(pred_csv, index=False)

    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    rep_json = args.out_dir / "bioclip2_degradation_metrics.json"
    payload = {
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "environment": {
            "device": device,
            "gpu_name": gpu_name,
            "torch": _pkg_ver("torch"),
            "open_clip_torch": _pkg_ver("open_clip_torch"),
            "timm": _pkg_ver("timm"),
            "ultralytics": _pkg_ver("ultralytics"),
        },
        "model_name": PINNED_MODEL_NAME,
        "model_revision": PINNED_MODEL_REV,
        "megadetector_sha256": MD_WEIGHTS_SHA256 if args.manifest_csv else "pre_cropped_input",
        "fauna_region": "US_California_Southwest_CameraTraps (NOT Western Ghats)",
        "dataset_counts": det_counts,
        "bank_overlap_verified_zero": True,
        "load_sec": round(load_s, 2),
        "encode_sec": round(enc_s, 2),
        "frozen_thresholds": {
            "phase2_val_q10_proto_sim": FROZEN_P2_PROTO_THR,
            "phase3_youden_loso_nn_sim": FROZEN_P3_NN_THR,
        },
        "synthetic_isolation": "All degraded copies processed in-memory inside TemporaryDirectory, tagged is_synthetic=True.",
        "by_level": summary_levels,
    }
    rep_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    # Human-readable summary markdown
    md_lines = [
        "# ARANYA Phase 5.1 — BioCLIP 2 Degradation Evaluation Report (GPU)",
        "",
        f"- **GPU:** `{gpu_name}` (`{device}`)",
        f"- **BioCLIP 2 revision:** `{PINNED_MODEL_REV}`",
        f"- **Dataset counts:** `{json.dumps(det_counts)}` (`0` bank overlap verified)",
        f"- **Runtime:** load `{load_s:.1f}s`, encode `{enc_s:.1f}s` (`{len(all_rows)}` total predictions)",
        "",
        "| Degradation | Level | `is_synthetic` | Top-1 (cond) | Top-5 (cond) | Top-1 (e2e) | P3 Known FRR | P3 Unk Rej (TPR) | P3 Unk Acc (FPR) | P3 Abstain |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in summary_levels:
        md_lines.append(
            f"| `{r['degradation_type']}` | `{r['degradation_level']}` | `{r['is_synthetic']}` | "
            f"{r['known_top1_cond_det']:.2%} | {r['known_top5_cond_det']:.2%} | {r['known_top1_e2e_incl_misses']:.2%} | "
            f"{r['p3_known_false_rejection']:.2%} | {r['p3_unknown_rejection_tpr']:.2%} | {r['p3_unknown_acceptance_fpr']:.2%} | "
            f"{r['p3_overall_abstention_cond_det']:.2%} |"
        )
    rep_md = args.out_dir / "bioclip2_degradation_report.md"
    rep_md.write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    manifest_path = args.out_dir / "bioclip2_degradation_SHA256.txt"
    manifest_lines = [f"{sha256_file(p)}  {p.name}" for p in (pred_csv, rep_json, rep_md)]
    manifest_path.write_text("\n".join(manifest_lines) + "\n", encoding="utf-8")
    print(f"Complete! Outputs saved under {args.out_dir}", flush=True)


if __name__ == "__main__":
    main()
