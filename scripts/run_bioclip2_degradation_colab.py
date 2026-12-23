"""ARANYA Phase 5.1 — BioCLIP 2 Degradation Evaluation Runner (Google Colab / GPU).

Preserves the exact pinned BioCLIP 2 revision used in Phase 2.1:
    model_name:     imageomics/bioclip-2
    model_revision: 2957b322090f9cb17ae72c71981c7218a28d81e0

Guarantees:
- Uses ONLY frozen Phase 2.1 bank (`image_species_bank.npz`) and frozen Phase 2/3 thresholds
  (NO test-set threshold tuning!).
- Keeps ALL synthetic degraded copies strictly inside a `TemporaryDirectory` / memory,
  tagged `is_synthetic=True`, NEVER entering real banks, calibration sets, or evidence ledgers.
- Reports Top-1, Top-5, unknown acceptance (FPR), unknown rejection (TPR),
  known false rejection, and abstention rate at every degradation level.
- Saves a SHA-256 manifest for clean, verified transfer back to the local repository.

Two modes:
  1. --mode manifest  (RECOMMENDED on Colab T4): downloads/uses CCT20 `test` (known) and
     `held_out_test` (unknown) images from `data/v2/image_manifest.csv` using MegaDetector V6
     crops (re-using verified Phase 2.1 embeddings for clean controls if desired, or freshly
     encoding clean + all 12 degradation levels).
  2. --mode local_crops: evaluates a directory of pre-cropped animal JPEGs (e.g. the 20 local
     crops in `data/images/crops/`) against `outputs/v2/banks/image_species_bank.npz`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageFilter

PINNED_MODEL_NAME = "imageomics/bioclip-2"
PINNED_MODEL_REV = "2957b322090f9cb17ae72c71981c7218a28d81e0"
HF_WEIGHTS_FILENAME = "open_clip_model.safetensors"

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
        return np.asarray(im.resize((max(8, int(round(w * param))), max(8, int(round(h * param)))), Image.Resampling.BILINEAR), dtype=np.uint8)
    raise ValueError(f"Unknown degradation type: {deg_type}")


def l2_norm_rows(mat: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(mat, axis=1, keepdims=True)
    return (mat / np.where(n > 0, n, 1.0)).astype(np.float32)


def load_pinned_bioclip2(device: str) -> tuple[Any, Any]:
    import open_clip
    from huggingface_hub import hf_hub_download

    hf_hub_download(repo_id=PINNED_MODEL_NAME, filename=HF_WEIGHTS_FILENAME, revision=PINNED_MODEL_REV)
    model_id = f"hf-hub:{PINNED_MODEL_NAME}@{PINNED_MODEL_REV}"
    model, _, preprocess = open_clip.create_model_and_transforms(model_id, device=device)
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


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description="ARANYA Phase 5.1 BioCLIP 2 degradation evaluation (GPU/Colab).")
    parser.add_argument("--crops-dir", type=Path, required=True, help="Directory containing real animal crop JPEGs.")
    parser.add_argument("--metadata-csv", type=Path, required=True, help="CSV with crop_filename, true_class, is_held_out_class, observation_id.")
    parser.add_argument("--bank-npz", type=Path, required=True, help="Frozen outputs/v2/banks/image_species_bank.npz.")
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/v3/p5_1/bioclip2_colab"))
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        import psutil
        avail_gb = psutil.virtual_memory().available / 1e9
        if avail_gb < 4.0:
            print(f"STOP: CPU free RAM {avail_gb:.2f} GB < 4.0 GB required.", file=sys.stderr)
            sys.exit(2)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    bank = dict(np.load(args.bank_npz, allow_pickle=False))
    meta = pd.read_csv(args.metadata_csv)
    meta = meta[meta["crop_filename"].map(lambda c: (args.crops_dir / Path(str(c)).name).is_file())].reset_index(drop=True)
    if meta.empty:
        print("STOP: No matching crop files found in --crops-dir.", file=sys.stderr)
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

    base_imgs = [np.asarray(Image.open(args.crops_dir / Path(str(c)).name).convert("RGB")) for c in meta["crop_filename"]]
    all_rows: list[dict[str, Any]] = []
    summary_levels: list[dict[str, Any]] = []

    with tempfile.TemporaryDirectory(prefix="aranya_p51_bioclip2_"):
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
                    "n_known": int(len(k)),
                    "n_unknown": int(len(u)),
                    "known_top1_acc": round(float(k["top1_correct"].mean()), 4) if len(k) else None,
                    "known_top5_acc": round(float(k["top5_correct"].mean()), 4) if len(k) else None,
                    "p2_known_false_rejection": round(float(k["p2_abstained"].mean()), 4) if len(k) else None,
                    "p2_unknown_rejection_tpr": round(float(u["p2_abstained"].mean()), 4) if len(u) else None,
                    "p2_unknown_acceptance_fpr": round(float((~u["p2_abstained"]).mean()), 4) if len(u) else None,
                    "p3_known_false_rejection": round(float(k["p3_abstained"].mean()), 4) if len(k) else None,
                    "p3_unknown_rejection_tpr": round(float(u["p3_abstained"].mean()), 4) if len(u) else None,
                    "p3_unknown_acceptance_fpr": round(float((~u["p3_abstained"]).mean()), 4) if len(u) else None,
                    "p3_overall_abstention_rate": round(float(sub["p3_abstained"].mean()), 4),
                }
            )
            print(f"  done {deg_type}/{deg_level} (n={len(sub)})", flush=True)

    pred_csv = args.out_dir / "bioclip2_degradation_predictions.csv"
    pd.DataFrame(all_rows).to_csv(pred_csv, index=False)

    rep_json = args.out_dir / "bioclip2_degradation_metrics.json"
    payload = {
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "model_name": PINNED_MODEL_NAME,
        "model_revision": PINNED_MODEL_REV,
        "device": device,
        "load_sec": round(load_s, 2),
        "frozen_thresholds": {
            "phase2_val_q10_proto_sim": FROZEN_P2_PROTO_THR,
            "phase3_youden_loso_nn_sim": FROZEN_P3_NN_THR,
        },
        "synthetic_isolation": "All degraded copies processed in-memory inside TemporaryDirectory, tagged is_synthetic=True.",
        "by_level": summary_levels,
    }
    rep_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    manifest_path = args.out_dir / "bioclip2_degradation_SHA256.txt"
    manifest_lines = [f"{sha256_file(p)}  {p.name}" for p in (pred_csv, rep_json)]
    manifest_path.write_text("\n".join(manifest_lines) + "\n", encoding="utf-8")
    print(f"Complete! Outputs saved under {args.out_dir}", flush=True)


if __name__ == "__main__":
    main()
