# ARANYA — Person 2 Image Detection Smoke Test Report

## Status Summary

- **Dataset:** CCT20 / Caltech Camera Traps (LILA Science official metadata `caltech_images_20210113.json` + Azure Blob mirror `caltech-unzipped/cct_images/`).
- **Sample downloaded:** `25 / 25` individual JPEG images (`8.65 MB` total, `0` failures) — `20` animal-labeled (`2` each across `10` categories: `bobcat`, `coyote`, `raccoon`, `opossum`, `squirrel`, `rabbit`, `deer`, `fox`, `skunk`, `bird`), `3` `car`, and `2` `empty`.
- **Model:** **Microsoft MegaDetector V6 (`MDV6-yolov9-c`)**, loaded from official Zenodo weights (`MDV6-yolov9-c.pt`, `51,572,347 bytes`, cached in `models_cache/megadetector/`).
  - Classes: `{0: "animal", 1: "person", 2: "vehicle"}`.
  - MegaDetector detects **object categories only** — it does **not** identify animal species.
- **Inference settings:** CPU only, `imgsz=1280`, `conf=0.20`.
- **Original images preserved:** `25 / 25` SHA-256 checksums verified unchanged after inference.
- **Person 1 untouched:** Frozen backup `backups/person1_audio_completed/` verified (`22` files, `0` SHA-256 mismatches).

---

## Processing Times & Package Installation

| Stage | Time | Notes |
|---|---:|---|
| Minimal package install (`torchvision 0.22.1`, `ultralytics 8.4.250`, `PytorchWildlife 1.3.1`, `--no-deps`) | `11 s` | `~3.4 MB` total; avoided downloading redundant `torch 2.16` (`132 MB`), `gradio`, `torchaudio`, and downgrading `protobuf` |
| CCT20 JSON metadata download (`caltech_camera_traps.json.zip`) | `~10 s` | `9.0 MB` zip (`243,100` image records) |
| Individual CCT20 sample download (`25` JPEGs) | `1m 32s` | `8.65 MB` total, `0` failures |
| MegaDetector V6 weights download (`MDV6-yolov9-c.pt`) | `91.5 s` | `51.6 MB` from Zenodo record `15398270` |
| 2-image smoke test (`--limit 2 --dry-output`) | `5.2 s` | Model load `0.2 s`, `4` animal detections |
| Full 25-image batch + crop extraction | `57.8 s` | Model load `0.2 s`, `28` detection rows, `20` crops |

---

## Detection & Crop Results

- **Images processed:** `25 / 25` (`0` errors)
- **Image-level status:** `22` `ok` (≥1 detection `>= 0.20`), `3` `no_detection`
- **Total detection rows in `megadetector_detections.csv`:** `28`
  - `animal`: **`20`** (`20` validated crops saved to `data/images/crops/`)
  - `vehicle`: **`3`** (all `3` `car`-labeled images correctly detected as `vehicle`; `0` animal crops generated)
  - `person`: **`2`** (both inside `empty`-labeled image `5a2af647-23d2-11e8-a6a3-ec086b02610b.jpg`)
  - `empty`: **`3`** (no-detection rows recorded explicitly, not dropped)
- **Crop dimensions (verified via `PIL`):**
  - Width: `min=123 px`, `median=254 px`, `max=591 px`
  - Height: `min=68 px`, `median=252 px`, `max=693 px`
- **Coordinates:** Normalized `[0, 1]` top-left format (`bbox_x`, `bbox_y`, `bbox_w`, `bbox_h`); all verified strictly within image bounds.
- **Location / timestamps:** `capture_timestamp` and `location_id` taken directly from CCT20 JSON. **`latitude` and `longitude` are `null` on every row** (not provided by CCT20 metadata — never invented).

---

## Notable Findings for ARANYA's Falsification Engine

1. **Dataset labels ≠ ground truth:**
   - `empty`-labeled image `5a2af647-23d2-11e8-a6a3-ec086b02610b.jpg` produced **`2` `person` detections** (`0.5463`, `0.5342`) — non-wildlife human triggers.
   - `empty`-labeled image `5911d8c4-23d2-11e8-a6a3-ec086b02610b.jpg` produced **`1` low-confidence `animal` detection** (`0.3051`, crop saved for human/BioCLIP review — could be a false positive or an animal missed by the CCT20 labeler).
2. **Multi-detection image:** `bobcat` image `593735c1-23d2-11e8-a6a3-ec086b02610b.jpg` yielded `3` `animal` detections (`0.8077`, `0.3758`, `0.3413`) with unique IDs `:det0`, `:det1`, `:det2`.
3. **Missed detections at `conf=0.20` (recorded, not dropped):**
   - `5998cc31-23d2-11e8-a6a3-ec086b02610b.jpg` (`deer`) → `no_detection`
   - `597b4739-23d2-11e8-a6a3-ec086b02610b.jpg` (`skunk`) → `no_detection`
   - `59929177-23d2-11e8-a6a3-ec086b02610b.jpg` (`skunk`) → `no_detection`
4. **Vehicle filtering worked:** All `3` `car`-labeled images were classified `vehicle` (`0.8367`, `0.6678`, `0.2001`) and excluded from animal crops.
5. **No cross-modal linking:** CCT20 photos are independent of BirdCLEF 2024 audio recordings; Person 3 and the central engine must keep `linked_observation_ids = []`.

---

## Software Versions

- Python: `3.13.4` (CPU only)
- `torch`: `2.7.1`
- `torchvision`: `0.22.1`
- `ultralytics`: `8.4.250`
- `PytorchWildlife`: `1.3.1` *(emits a deprecation notice recommending `sparrow-engine` for future non-PyTorch migration)*
- `pillow`: `11.2.1`
- `opencv-python`: `5.0.0.93`
- `pandas`: `2.3.0`
- `numpy`: `2.5.4`
- `requests`: `2.32.3`

---

## Errors & Limitations

1. **Installation note:** Full `pip install megadetector` would have downgraded `protobuf` (`3.20.1`) and pulled a redundant `torch 2.16` (`132 MB`); full `pip install PytorchWildlife` pulls `gradio` and `torchaudio`. We installed only `torchvision==0.22.1`, `ultralytics`, and `PytorchWildlife==1.3.1` (`--no-deps`) and ran the official `MDV6-yolov9-c.pt` checkpoint directly via `ultralytics.YOLO`.
2. **Deprecation notice:** `PytorchWildlife 1.3.1` prints a `FutureWarning` that it is no longer maintained and points to `sparrow-engine` for future deployments.
3. **Detection threshold trade-off:** At `conf=0.20`, `3/20` animal-labeled images (`1` `deer`, `2` `skunk`) were missed; lowering `--conf` to `0.10` may recover faint/nighttime animals at the cost of extra false positives.
4. **Small sample size (`N=25`):** Intended as a reproducible smoke test and Person 3 handoff, not a benchmark accuracy evaluation.

---

## Output Files (Handover to Person 3)

| File | Description |
|---|---|
| `outputs/images/megadetector_detections.csv` | `28` rows, deterministic `CROP:` / `DET:` / `IMG:` IDs, normalized bboxes, `crop_filename`, model & status |
| `outputs/images/image_metadata.csv` | `25` rows, original CCT20 metadata, SHA-256 unchanged check, detection & crop counts |
| `outputs/images/image_download_log.csv` | `25` rows, download URLs, byte sizes, SHA-256 hashes, status |
| `data/images/crops/` | `20` validated JPEG animal crops (`<image_stem>_det<idx>.jpg`) |
| `data/images/raw/` | `25` unchanged original CCT20 JPEG images |
| `outputs/images/image_detection_smoke_test.md` | This report |
