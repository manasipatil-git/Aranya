"""Select and download a small 25-image sample from CCT20 (Caltech Camera Traps).

Uses the official LILA Science JSON metadata already downloaded to:
  data/images/caltech_images_20210113.json

Downloads ONLY 25 individual JPEGs from the official Azure Blob mirror:
  https://lilawildlife.blob.core.windows.net/lila-wildlife/caltech-unzipped/cct_images/

Sample composition (reproducible, single-annotation images across diverse locations):
- 20 animal images: 2 each from 10 distinct animal categories
  (bobcat, coyote, raccoon, opossum, squirrel, rabbit, deer, fox, skunk, bird)
- 3 vehicle images (category 'car')
- 2 empty camera-trap images (category 'empty')

Keeps original image bytes unchanged and saves:
- data/images/raw/<file_name>
- data/images/sample_image_metadata.csv
- outputs/images/image_download_log.csv
"""

from collections import Counter
import hashlib
import json
from pathlib import Path
import time
import pandas as pd
import requests

METADATA_JSON = Path("data/images/caltech_images_20210113.json")
RAW_DIR = Path("data/images/raw")
SAMPLE_META_CSV = Path("data/images/sample_image_metadata.csv")
DOWNLOAD_LOG_CSV = Path("outputs/images/image_download_log.csv")

BASE_URL = "https://lilawildlife.blob.core.windows.net/lila-wildlife/caltech-unzipped/cct_images/"
SEED = 42

ANIMAL_TARGETS = [
    ("bobcat", 2),
    ("coyote", 2),
    ("raccoon", 2),
    ("opossum", 2),
    ("squirrel", 2),
    ("rabbit", 2),
    ("deer", 2),
    ("fox", 2),
    ("skunk", 2),
    ("bird", 2),
]
EXTRA_TARGETS = [
    ("car", 3),
    ("empty", 2),
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 64), b""):
            h.update(chunk)
    return h.hexdigest()


def download_image(url: str, dest: Path, max_attempts: int = 2) -> tuple[bool, str, str]:
    if dest.exists() and dest.stat().st_size > 0:
        return True, "skipped_exists", ""
    dest.parent.mkdir(parents=True, exist_ok=True)
    last_err = ""
    for attempt in range(1, max_attempts + 1):
        try:
            r = requests.get(url, timeout=30)
            if r.status_code == 200 and len(r.content) > 1000:
                dest.write_bytes(r.content)
                return True, "downloaded", ""
            last_err = f"HTTP {r.status_code}, bytes={len(r.content)}"
        except Exception as exc:
            last_err = f"{type(exc).__name__}: {exc}"
        if attempt < max_attempts:
            time.sleep(1.0)
    return False, "failed", last_err


def main() -> None:
    if not METADATA_JSON.exists():
        raise FileNotFoundError(f"CCT20 metadata JSON not found: {METADATA_JSON}")

    with METADATA_JSON.open("r", encoding="utf-8") as f:
        data = json.load(f)

    cat_map = {c["id"]: c["name"] for c in data["categories"]}
    ann_counts = Counter(a["image_id"] for a in data["annotations"])
    img_cat = {}
    for a in data["annotations"]:
        img_id = a["image_id"]
        if img_id not in img_cat:
            img_cat[img_id] = cat_map.get(a["category_id"], str(a["category_id"]))

    rows = []
    for im in data["images"]:
        iid = im["id"]
        # Prefer single-annotation images for unambiguous sample metadata
        if ann_counts.get(iid, 0) != 1:
            continue
        rows.append(
            {
                "image_id": iid,
                "image_filename": im["file_name"],
                "dataset_species_label": img_cat[iid],
                "capture_timestamp": im.get("date_captured"),
                "location_id": str(im.get("location")) if im.get("location") is not None else None,
                "seq_id": im.get("seq_id"),
                "frame_num": im.get("frame_num"),
                "seq_num_frames": im.get("seq_num_frames"),
                "orig_width": im.get("width"),
                "orig_height": im.get("height"),
                "rights_holder": im.get("rights_holder"),
                "source_dataset": "cct20",
            }
        )

    df = pd.DataFrame(rows)
    selected_parts = []
    for label, k in ANIMAL_TARGETS + EXTRA_TARGETS:
        sub = df[df["dataset_species_label"] == label].copy()
        if len(sub) < k:
            print(f"WARNING: category '{label}' has only {len(sub)} single-annotation images")
            picked = sub
        else:
            # Prefer distinct camera locations and daytime-friendly diversity
            sub_shuf = sub.sample(frac=1.0, random_state=SEED)
            distinct_locs = sub_shuf.drop_duplicates(subset=["location_id"])
            if len(distinct_locs) >= k:
                picked = distinct_locs.head(k)
            else:
                picked = sub_shuf.head(k)
        selected_parts.append(picked)

    selected = pd.concat(selected_parts, ignore_index=True).drop_duplicates(subset=["image_filename"])
    selected["observation_id"] = selected["image_filename"].apply(
        lambda fn: f"IMG:cct20:{Path(fn).stem}"
    )
    selected["source_url"] = BASE_URL + selected["image_filename"]
    selected["local_path"] = selected["image_filename"].apply(
        lambda fn: (RAW_DIR / fn).as_posix()
    )

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    SAMPLE_META_CSV.parent.mkdir(parents=True, exist_ok=True)
    DOWNLOAD_LOG_CSV.parent.mkdir(parents=True, exist_ok=True)

    logs = []
    hashes = []
    ok_indices = []
    print(f"Downloading {len(selected)} individual CCT20 images from LILA Azure mirror...", flush=True)
    for idx, row in selected.iterrows():
        dest = Path(row["local_path"])
        ok, status, err = download_image(row["source_url"], dest)
        size_b = dest.stat().st_size if dest.exists() else 0
        sha = sha256_file(dest) if ok else ""
        hashes.append(sha)
        logs.append(
            {
                "observation_id": row["observation_id"],
                "image_filename": row["image_filename"],
                "dataset_species_label": row["dataset_species_label"],
                "source_url": row["source_url"],
                "local_path": row["local_path"],
                "status": status,
                "size_bytes": size_b,
                "sha256": sha,
                "error": err,
            }
        )
        if ok:
            ok_indices.append(idx)
            print(
                f"[{idx+1}/{len(selected)}] OK ({status}, {size_b:,} B) "
                f"{row['dataset_species_label']:10s} {row['image_filename']}",
                flush=True,
            )
        else:
            print(f"[{idx+1}/{len(selected)}] FAILED {row['image_filename']} -> {err}", flush=True)

    selected["original_sha256"] = hashes
    selected_ok = selected.loc[ok_indices].reset_index(drop=True)
    selected_ok.to_csv(SAMPLE_META_CSV, index=False)
    pd.DataFrame(logs).to_csv(DOWNLOAD_LOG_CSV, index=False)

    total_mb = sum(x["size_bytes"] for x in logs if x["status"] != "failed") / (1024 ** 2)
    print(
        f"\nDone: {len(ok_indices)}/{len(selected)} succeeded, "
        f"{len(selected) - len(ok_indices)} failed. Total size: {total_mb:.2f} MB"
    )
    print(f"Saved sample metadata: {SAMPLE_META_CSV}")
    print(f"Saved download log:    {DOWNLOAD_LOG_CSV}")


if __name__ == "__main__":
    main()
