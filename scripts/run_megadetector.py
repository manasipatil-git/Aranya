"""Run Microsoft MegaDetector V6 (MDV6-yolov9-c) on CCT20 sample images.

Follows ARANYA's integration schema (`docs/aranya_integration_schema.md`):
- Deterministic IDs: `IMG:cct20:<image_stem>` and `CROP:cct20:<image_stem>:det<idx>`
- Normalized bounding boxes `[0, 1]`: `bbox_x`, `bbox_y`, `bbox_w`, `bbox_h`
- Keeps original images strictly unchanged (verifies SHA-256 unchanged after run)
- Extracts validated animal crops ONLY (`detection_category == "animal"`)
- Never silently drops empty images or failed images
- Supports `--limit N` for initial 2-image smoke test before full batch

Inputs:
- data/images/sample_image_metadata.csv
- models_cache/megadetector/MDV6-yolov9-c.pt

Outputs:
- data/images/crops/<image_stem>_det<idx>.jpg
- outputs/images/megadetector_detections.csv
- outputs/images/image_metadata.csv
"""

import argparse
import hashlib
import os
from pathlib import Path
import time

# Keep Ultralytics config inside temp/cache rather than AppData Roaming
PROJECT_ROOT = Path(__file__).resolve().parent.parent
os.environ.setdefault("YOLO_CONFIG_DIR", str(PROJECT_ROOT / "models_cache" / "ultralytics"))

import pandas as pd  # noqa: E402
from PIL import Image, ImageOps  # noqa: E402
from ultralytics import YOLO  # noqa: E402

SAMPLE_META_CSV = Path("data/images/sample_image_metadata.csv")
WEIGHTS_PATH = PROJECT_ROOT / "models_cache" / "megadetector" / "MDV6-yolov9-c.pt"
CROPS_DIR = Path("data/images/crops")
OUT_DIR = Path("outputs/images")
DETECTIONS_CSV = OUT_DIR / "megadetector_detections.csv"
IMAGE_META_CSV = OUT_DIR / "image_metadata.csv"

DETECTOR_MODEL_NAME = "MegaDetector-V6-MDV6-yolov9-c"
CLASS_NAMES = {
    0: "animal",
    1: "person",
    2: "vehicle",
}
DEFAULT_CONF_THRESHOLD = 0.20
DEFAULT_IMG_SIZE = 1280
MIN_CROP_SIDE_PX = 8


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 64), b""):
            h.update(chunk)
    return h.hexdigest()


def clamp_norm_bbox(
    x1: float, y1: float, x2: float, y2: float, width: int, height: int
) -> tuple[float, float, float, float, int, int, int, int] | None:
    """Validate & clamp xyxy pixel coordinates to image bounds.

    Returns (bx, by, bw, bh, px1, py1, px2, py2) or None if invalid.
    """
    if width <= 0 or height <= 0:
        return None
    px1 = max(0, min(width, int(round(x1))))
    py1 = max(0, min(height, int(round(y1))))
    px2 = max(0, min(width, int(round(x2))))
    py2 = max(0, min(height, int(round(y2))))
    if px2 <= px1 or py2 <= py1:
        return None

    bx = px1 / width
    by = py1 / height
    bw = (px2 - px1) / width
    bh = (py2 - py1) / height

    if not (0.0 <= bx <= 1.0 and 0.0 <= by <= 1.0 and 0.0 < bw <= 1.0 and 0.0 < bh <= 1.0):
        return None
    if bx + bw > 1.0 + 1e-6 or by + bh > 1.0 + 1e-6:
        return None
    return bx, by, bw, bh, px1, py1, px2, py2


def main() -> None:
    parser = argparse.ArgumentParser(description="Run MegaDetector V6 on CCT20 sample images.")
    parser.add_argument("--conf", type=float, default=DEFAULT_CONF_THRESHOLD, help="Confidence threshold.")
    parser.add_argument("--imgsz", type=int, default=DEFAULT_IMG_SIZE, help="Inference image size.")
    parser.add_argument("--limit", type=int, default=0, help="If >0, run smoke test on first N images only.")
    parser.add_argument("--dry-output", action="store_true", help="Print results without writing final CSVs/crops.")
    args = parser.parse_args()

    if not SAMPLE_META_CSV.exists():
        raise FileNotFoundError(f"Sample image metadata not found: {SAMPLE_META_CSV}")
    if not WEIGHTS_PATH.exists():
        raise FileNotFoundError(f"MegaDetector weights not found: {WEIGHTS_PATH}")

    meta = pd.read_csv(SAMPLE_META_CSV)
    if args.limit > 0:
        meta = meta.head(args.limit).copy()

    if not args.dry_output:
        CROPS_DIR.mkdir(parents=True, exist_ok=True)
        OUT_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Loading {DETECTOR_MODEL_NAME} from {WEIGHTS_PATH.relative_to(PROJECT_ROOT)}...", flush=True)
    t0 = time.perf_counter()
    model = YOLO(str(WEIGHTS_PATH))
    load_s = time.perf_counter() - t0
    print(f"Model loaded in {load_s:.1f}s. Classes={model.names}", flush=True)

    det_rows = []
    img_meta_rows = []
    t_inf_start = time.perf_counter()

    for i, row in meta.iterrows():
        img_filename = str(row["image_filename"])
        img_stem = Path(img_filename).stem
        local_path = Path(str(row["local_path"]))
        img_obs_id = f"IMG:cct20:{img_stem}"
        source_dataset = str(row.get("source_dataset", "cct20"))
        ts = row["capture_timestamp"] if pd.notna(row.get("capture_timestamp")) else None
        loc_id = str(row["location_id"]) if pd.notna(row.get("location_id")) else None
        ds_label = str(row["dataset_species_label"]) if pd.notna(row.get("dataset_species_label")) else None
        expected_sha = str(row["original_sha256"]) if pd.notna(row.get("original_sha256")) else None

        if not local_path.exists():
            det_rows.append(
                {
                    "observation_id": img_obs_id,
                    "parent_image_observation_id": img_obs_id,
                    "image_filename": img_filename,
                    "source_dataset": source_dataset,
                    "detection_index": None,
                    "detection_category": None,
                    "detection_confidence": None,
                    "bbox_x": None,
                    "bbox_y": None,
                    "bbox_w": None,
                    "bbox_h": None,
                    "crop_filename": None,
                    "image_width": None,
                    "image_height": None,
                    "capture_timestamp": ts,
                    "location_id": loc_id,
                    "latitude": None,
                    "longitude": None,
                    "dataset_species_label": ds_label,
                    "detector_model": DETECTOR_MODEL_NAME,
                    "processing_status": "error",
                    "error": f"missing_file:{local_path.as_posix()}",
                }
            )
            img_meta_rows.append(
                {
                    "observation_id": img_obs_id,
                    "image_id": row.get("image_id"),
                    "image_filename": img_filename,
                    "local_path": local_path.as_posix(),
                    "source_dataset": source_dataset,
                    "source_url": row.get("source_url"),
                    "dataset_species_label": ds_label,
                    "capture_timestamp": ts,
                    "location_id": loc_id,
                    "latitude": None,
                    "longitude": None,
                    "seq_id": row.get("seq_id"),
                    "frame_num": row.get("frame_num"),
                    "rights_holder": row.get("rights_holder"),
                    "image_width": None,
                    "image_height": None,
                    "file_size_bytes": 0,
                    "original_sha256": expected_sha,
                    "sha256_unchanged": False,
                    "n_detections": 0,
                    "n_animal_detections": 0,
                    "crop_count": 0,
                    "detector_model": DETECTOR_MODEL_NAME,
                    "processing_status": "error",
                    "error": f"missing_file:{local_path.as_posix()}",
                }
            )
            print(f"[{i+1}/{len(meta)}] ERROR missing: {img_filename}", flush=True)
            continue

        try:
            with Image.open(local_path) as im_raw:
                im = ImageOps.exif_transpose(im_raw).convert("RGB")
                width, height = im.size
                im_copy = im.copy()

            results = model.predict(
                source=im_copy,
                conf=args.conf,
                imgsz=args.imgsz,
                device="cpu",
                verbose=False,
            )
            boxes = results[0].boxes if results and results[0].boxes is not None else []
            n_det = len(boxes)

            if n_det == 0:
                det_rows.append(
                    {
                        "observation_id": img_obs_id,
                        "parent_image_observation_id": img_obs_id,
                        "image_filename": img_filename,
                        "source_dataset": source_dataset,
                        "detection_index": 0,
                        "detection_category": "empty",
                        "detection_confidence": 0.0,
                        "bbox_x": None,
                        "bbox_y": None,
                        "bbox_w": None,
                        "bbox_h": None,
                        "crop_filename": None,
                        "image_width": width,
                        "image_height": height,
                        "capture_timestamp": ts,
                        "location_id": loc_id,
                        "latitude": None,
                        "longitude": None,
                        "dataset_species_label": ds_label,
                        "detector_model": DETECTOR_MODEL_NAME,
                        "processing_status": "no_detection",
                        "error": None,
                    }
                )
                n_animals = 0
                crop_count = 0
                img_status = "no_detection"
            else:
                n_animals = 0
                crop_count = 0
                img_status = "ok"
                for det_idx in range(n_det):
                    cls_id = int(boxes.cls[det_idx].item())
                    conf = float(boxes.conf[det_idx].item())
                    xyxy = boxes.xyxy[det_idx].tolist()
                    category = CLASS_NAMES.get(cls_id, str(model.names.get(cls_id, cls_id)))

                    clamped = clamp_norm_bbox(xyxy[0], xyxy[1], xyxy[2], xyxy[3], width, height)
                    if clamped is None:
                        det_rows.append(
                            {
                                "observation_id": f"DET:cct20:{img_stem}:det{det_idx}",
                                "parent_image_observation_id": img_obs_id,
                                "image_filename": img_filename,
                                "source_dataset": source_dataset,
                                "detection_index": det_idx,
                                "detection_category": category,
                                "detection_confidence": round(conf, 4),
                                "bbox_x": None,
                                "bbox_y": None,
                                "bbox_w": None,
                                "bbox_h": None,
                                "crop_filename": None,
                                "image_width": width,
                                "image_height": height,
                                "capture_timestamp": ts,
                                "location_id": loc_id,
                                "latitude": None,
                                "longitude": None,
                                "dataset_species_label": ds_label,
                                "detector_model": DETECTOR_MODEL_NAME,
                                "processing_status": "invalid_bbox",
                                "error": "bbox_failed_validation",
                            }
                        )
                        continue

                    bx, by, bw, bh, px1, py1, px2, py2 = clamped
                    crop_rel = None
                    det_obs_id = f"DET:cct20:{img_stem}:det{det_idx}"
                    det_status = "ok"
                    det_err = None

                    if category == "animal":
                        n_animals += 1
                        det_obs_id = f"CROP:cct20:{img_stem}:det{det_idx}"
                        cw, ch = px2 - px1, py2 - py1
                        if cw < MIN_CROP_SIDE_PX or ch < MIN_CROP_SIDE_PX:
                            det_status = "crop_skipped_too_small"
                            det_err = f"crop_size_{cw}x{ch}_lt_{MIN_CROP_SIDE_PX}"
                        else:
                            crop_path = CROPS_DIR / f"{img_stem}_det{det_idx}.jpg"
                            crop_rel = crop_path.as_posix()
                            if not args.dry_output:
                                crop_img = im_copy.crop((px1, py1, px2, py2))
                                crop_img.save(crop_path, format="JPEG", quality=95)
                            crop_count += 1

                    det_rows.append(
                        {
                            "observation_id": det_obs_id,
                            "parent_image_observation_id": img_obs_id,
                            "image_filename": img_filename,
                            "source_dataset": source_dataset,
                            "detection_index": det_idx,
                            "detection_category": category,
                            "detection_confidence": round(conf, 4),
                            "bbox_x": round(bx, 6),
                            "bbox_y": round(by, 6),
                            "bbox_w": round(bw, 6),
                            "bbox_h": round(bh, 6),
                            "crop_filename": crop_rel,
                            "image_width": width,
                            "image_height": height,
                            "capture_timestamp": ts,
                            "location_id": loc_id,
                            "latitude": None,
                            "longitude": None,
                            "dataset_species_label": ds_label,
                            "detector_model": DETECTOR_MODEL_NAME,
                            "processing_status": det_status,
                            "error": det_err,
                        }
                    )

            after_sha = sha256_file(local_path)
            sha_ok = (expected_sha is None) or (after_sha == expected_sha)
            img_meta_rows.append(
                {
                    "observation_id": img_obs_id,
                    "image_id": row.get("image_id"),
                    "image_filename": img_filename,
                    "local_path": local_path.as_posix(),
                    "source_dataset": source_dataset,
                    "source_url": row.get("source_url"),
                    "dataset_species_label": ds_label,
                    "capture_timestamp": ts,
                    "location_id": loc_id,
                    "latitude": None,
                    "longitude": None,
                    "seq_id": row.get("seq_id"),
                    "frame_num": row.get("frame_num"),
                    "rights_holder": row.get("rights_holder"),
                    "image_width": width,
                    "image_height": height,
                    "file_size_bytes": local_path.stat().st_size,
                    "original_sha256": after_sha,
                    "sha256_unchanged": bool(sha_ok),
                    "n_detections": n_det,
                    "n_animal_detections": n_animals,
                    "crop_count": crop_count,
                    "detector_model": DETECTOR_MODEL_NAME,
                    "processing_status": img_status,
                    "error": None,
                }
            )
            print(
                f"[{i+1}/{len(meta)}] {img_status:12s} | label={str(ds_label):10s} | "
                f"dets={n_det} (animals={n_animals}, crops={crop_count}) | {img_filename}",
                flush=True,
            )

        except Exception as exc:
            err_msg = f"{type(exc).__name__}: {exc}"
            det_rows.append(
                {
                    "observation_id": img_obs_id,
                    "parent_image_observation_id": img_obs_id,
                    "image_filename": img_filename,
                    "source_dataset": source_dataset,
                    "detection_index": None,
                    "detection_category": None,
                    "detection_confidence": None,
                    "bbox_x": None,
                    "bbox_y": None,
                    "bbox_w": None,
                    "bbox_h": None,
                    "crop_filename": None,
                    "image_width": None,
                    "image_height": None,
                    "capture_timestamp": ts,
                    "location_id": loc_id,
                    "latitude": None,
                    "longitude": None,
                    "dataset_species_label": ds_label,
                    "detector_model": DETECTOR_MODEL_NAME,
                    "processing_status": "error",
                    "error": err_msg,
                }
            )
            img_meta_rows.append(
                {
                    "observation_id": img_obs_id,
                    "image_id": row.get("image_id"),
                    "image_filename": img_filename,
                    "local_path": local_path.as_posix(),
                    "source_dataset": source_dataset,
                    "source_url": row.get("source_url"),
                    "dataset_species_label": ds_label,
                    "capture_timestamp": ts,
                    "location_id": loc_id,
                    "latitude": None,
                    "longitude": None,
                    "seq_id": row.get("seq_id"),
                    "frame_num": row.get("frame_num"),
                    "rights_holder": row.get("rights_holder"),
                    "image_width": None,
                    "image_height": None,
                    "file_size_bytes": local_path.stat().st_size if local_path.exists() else 0,
                    "original_sha256": expected_sha,
                    "sha256_unchanged": None,
                    "n_detections": 0,
                    "n_animal_detections": 0,
                    "crop_count": 0,
                    "detector_model": DETECTOR_MODEL_NAME,
                    "processing_status": "error",
                    "error": err_msg,
                }
            )
            print(f"[{i+1}/{len(meta)}] ERROR {img_filename} -> {err_msg}", flush=True)

    infer_s = time.perf_counter() - t_inf_start
    det_df = pd.DataFrame(det_rows)
    img_df = pd.DataFrame(img_meta_rows)

    print(
        f"\nFinished {len(meta)} images in {infer_s:.1f}s (model load {load_s:.1f}s, "
        f"conf={args.conf}, imgsz={args.imgsz})."
    )
    print(f"Total detection rows: {len(det_df)}")
    if len(det_df) > 0:
        print("Category counts:", det_df["detection_category"].value_counts(dropna=False).to_dict())
        print("Status counts:  ", det_df["processing_status"].value_counts(dropna=False).to_dict())
    print(f"Animal crops generated: {int(img_df['crop_count'].sum())}")

    if args.dry_output:
        print("\n[dry-output] Sample rows:")
        cols = ["observation_id", "dataset_species_label", "detection_category", "detection_confidence", "bbox_x", "bbox_y", "bbox_w", "bbox_h", "processing_status"]
        print(det_df[cols].to_string(index=False))
    else:
        det_df.to_csv(DETECTIONS_CSV, index=False)
        img_df.to_csv(IMAGE_META_CSV, index=False)
        print(f"Saved: {DETECTIONS_CSV}")
        print(f"Saved: {IMAGE_META_CSV}")


if __name__ == "__main__":
    main()
