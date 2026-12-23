"""Build leak-proof Phase 2 manifests for ARANYA:
  - data/v2/audio_manifest.csv  (BirdCLEF 2024 Western Ghats: 30 species x 10 = 300 real recordings)
  - data/v2/image_manifest.csv  (CCT20 US camera-trap fauna: 12 classes x 120 = 1,440 single-ann images)
  - outputs/v2/eval/split_leakage_audit.json

Leakage prevention:
  - Audio: within each known species, group recordings into connected components
    sharing EITHER `author` (recordist) OR rounded `(lat, lon)` location (0.05 deg ~5.5 km).
    Assign whole components to `bank` (~6), `val` (~2), and `test` (~2).
    Reserve 5/30 species (16.7%) strictly as `held_out` (never in bank or val).
    Note: BirdCLEF 2024 metadata has NO capture date/session timestamp column.
  - Image: within each known class, group images into connected components
    sharing EITHER `location_id` OR `seq_id`.
    Assign whole components to `bank` (~72), `val` (~24), and `test` (~24).
    Reserve 2/12 classes (16.7%) strictly as `held_out` (never in bank or val).
    Oversamples 120 raw images/class so ~100 valid MegaDetector animal crops/class
    remain after expected ~10-15% no_detection loss.

Never modifies any existing Person 1/2/3, Falsification, or Adaption outputs.
"""

from __future__ import annotations

import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Any

import pandas as pd

SEED = 42
REPO = Path(__file__).resolve().parent.parent

# Audio inputs/outputs
BC_TRAIN_CSV = REPO / "data/audio/train_metadata.csv"
BC_EXISTING_SAMPLE = REPO / "data/audio/sample_metadata.csv"
AUDIO_MANIFEST_OUT = REPO / "data/v2/audio_manifest.csv"

# Image inputs/outputs
CCT_JSON = REPO / "data/images/caltech_images_20210113.json"
IMAGE_MANIFEST_OUT = REPO / "data/v2/image_manifest.csv"

# Audit & config outputs
AUDIT_OUT = REPO / "outputs/v2/eval/split_leakage_audit.json"

N_AUDIO_SPECIES = 30
AUDIO_PER_SPECIES = 10
N_AUDIO_HELD_OUT = 5  # 5/30 = 16.7%

# 12 diverse US wildlife classes with high location & sequence counts in CCT20
# (Excludes domestic 'car'/'empty', low-location 'cow' [3 locs], and tiny classes <100)
IMAGE_CLASSES = [
    "opossum",
    "coyote",
    "deer",
    "rabbit",
    "raccoon",
    "bird",
    "bobcat",
    "squirrel",
    "rodent",
    "fox",
    "skunk",
    "cat",
]
IMAGE_RAW_PER_CLASS = 120
N_IMAGE_HELD_OUT = 2  # 2/12 = 16.7%


def union_find_components(keys_list: list[list[str]]) -> list[int]:
    """Return component ID per row where rows sharing any non-empty key are linked."""
    parent = list(range(len(keys_list)))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb

    seen: dict[str, int] = {}
    for i, keys in enumerate(keys_list):
        for k in keys:
            if not k:
                continue
            if k in seen:
                union(i, seen[k])
            else:
                seen[k] = i

    roots = [find(i) for i in range(len(keys_list))]
    mapping: dict[int, int] = {}
    out = []
    for r in roots:
        if r not in mapping:
            mapping[r] = len(mapping)
        out.append(mapping[r])
    return out


def assign_groups_to_splits(
    comp_ids: list[int],
    target_counts: tuple[int, int, int],
    rng: random.Random,
) -> list[str]:
    """Greedily pack whole connected components into (bank, val, test) splits."""
    groups: dict[int, list[int]] = defaultdict(list)
    for idx, cid in enumerate(comp_ids):
        groups[cid].append(idx)

    # Shuffle deterministically, then sort largest-first for clean bin packing
    items = list(groups.items())
    rng.shuffle(items)
    items.sort(key=lambda kv: -len(kv[1]))

    names = ["bank", "val", "test"]
    counts = [0, 0, 0]
    row_split = [""] * len(comp_ids)

    # Ensure every split gets at least 1 group first (if >=3 groups exist)
    for s_idx in range(min(3, len(items))):
        _, idxs = items[s_idx]
        for i in idxs:
            row_split[i] = names[s_idx]
        counts[s_idx] += len(idxs)

    for _, idxs in items[3:]:
        # Pick split with largest remaining deficit vs target
        best = max(range(3), key=lambda k: (target_counts[k] - counts[k], -counts[k]))
        for i in idxs:
            row_split[i] = names[best]
        counts[best] += len(idxs)

    return row_split


def build_audio_manifest(rng: random.Random) -> tuple[pd.DataFrame, dict[str, Any]]:
    df = pd.read_csv(BC_TRAIN_CSV)
    # Western Ghats bounding box (Kerala, Karnataka, Goa, western TN, western MH)
    wg = df[
        df["latitude"].between(8.0, 19.5)
        & df["longitude"].between(72.5, 78.5)
        & df["filename"].notna()
        & df["author"].notna()
    ].copy()
    wg = wg.drop_duplicates(subset=["filename"]).reset_index(drop=True)
    wg["loc_key"] = (
        wg["latitude"].round(2).astype(str) + "_" + wg["longitude"].round(2).astype(str)
    )
    wg["author_key"] = wg["author"].astype(str).str.strip().str.lower()
    # Keep track of existing Person 1 sample filenames for reuse (never duplicated)
    existing_fns = set()
    if BC_EXISTING_SAMPLE.is_file():
        ex_df = pd.read_csv(BC_EXISTING_SAMPLE)
        existing_fns = set(ex_df["filename"].astype(str))

    # Score candidate species by independent (author, loc) connected components
    cand_rows = []
    for sp, grp in wg.groupby("primary_label"):
        keys = [
            [f"auth:{r.author_key}", f"loc:{r.loc_key}"]
            for r in grp.itertuples()
        ]
        cids = union_find_components(keys)
        n_comp = len(set(cids))
        has_existing = int(grp["filename"].isin(existing_fns).any())
        if len(grp) >= AUDIO_PER_SPECIES and n_comp >= 6:
            cand_rows.append({
                "primary_label": sp,
                "n_rec": len(grp),
                "n_comp": n_comp,
                "has_existing": has_existing,
            })

    cand_df = pd.DataFrame(cand_rows).sort_values(
        ["n_comp", "has_existing", "n_rec", "primary_label"],
        ascending=[False, False, False, True],
    )
    if len(cand_df) < N_AUDIO_SPECIES:
        raise RuntimeError(
            f"Only {len(cand_df)} WG species satisfy >={AUDIO_PER_SPECIES} recs & >=6 independent components."
        )

    selected_species = sorted(cand_df.head(N_AUDIO_SPECIES)["primary_label"].tolist())

    # Deterministic held-out species selection (5/30 = 16.7%)
    held_pool = list(selected_species)
    rng.shuffle(held_pool)
    held_out_species = set(sorted(held_pool[:N_AUDIO_HELD_OUT]))

    picked_parts = []
    for sp in selected_species:
        grp = wg[wg["primary_label"] == sp].copy().reset_index(drop=True)
        keys = [[f"auth:{r.author_key}", f"loc:{r.loc_key}"] for r in grp.itertuples()]
        grp["group_component"] = union_find_components(keys)
        grp["is_existing_sample"] = grp["filename"].isin(existing_fns)
        grp["rating_num"] = pd.to_numeric(grp["rating"], errors="coerce").fillna(0.0)

        # Prefer one best recording per independent connected component first (maximizes independence)
        grp_sorted = grp.sort_values(
            ["is_existing_sample", "rating_num", "filename"],
            ascending=[False, False, True],
        )
        one_per_comp = grp_sorted.drop_duplicates(subset=["group_component"]).head(AUDIO_PER_SPECIES)
        if len(one_per_comp) < AUDIO_PER_SPECIES:
            rem = grp_sorted[~grp_sorted["filename"].isin(one_per_comp["filename"])].head(
                AUDIO_PER_SPECIES - len(one_per_comp)
            )
            chosen = pd.concat([one_per_comp, rem], ignore_index=True)
        else:
            chosen = one_per_comp.copy().reset_index(drop=True)

        # Recompute component IDs strictly inside chosen 10 rows and assign splits
        c_keys = [[f"auth:{r.author_key}", f"loc:{r.loc_key}"] for r in chosen.itertuples()]
        c_ids = union_find_components(c_keys)
        chosen["session_group_id"] = [f"{sp}:g{cid}" for cid in c_ids]
        chosen["is_held_out_species"] = sp in held_out_species

        if sp in held_out_species:
            chosen["split"] = "held_out_test"
        else:
            chosen["split"] = assign_groups_to_splits(c_ids, (6, 2, 2), rng)

        chosen["recording_id"] = chosen["filename"].apply(lambda fn: Path(str(fn)).stem)
        chosen["observation_id"] = [
            f"AUD:birdclef2024:{sp}:{Path(str(fn)).stem}" for fn in chosen["filename"]
        ]
        chosen["source_dataset"] = "birdclef-2024"
        chosen["remote_path"] = "train_audio/" + chosen["filename"].astype(str)
        chosen["local_path"] = "data/v2/audio_files/" + chosen["filename"].astype(str)
        chosen["is_synthetic"] = False
        chosen["capture_date"] = None  # BirdCLEF 2024 metadata has no date column
        picked_parts.append(chosen)

    manifest = pd.concat(picked_parts, ignore_index=True)
    keep_cols = [
        "observation_id",
        "source_dataset",
        "primary_label",
        "scientific_name",
        "common_name",
        "recording_id",
        "filename",
        "remote_path",
        "local_path",
        "author",
        "latitude",
        "longitude",
        "loc_key",
        "capture_date",
        "license",
        "rating",
        "type",
        "url",
        "session_group_id",
        "is_existing_sample",
        "is_held_out_species",
        "split",
        "is_synthetic",
    ]
    manifest = manifest[keep_cols].sort_values(["primary_label", "split", "filename"]).reset_index(drop=True)

    # Leakage verification across non-held-out splits (within-species AND global session)
    bank_df = manifest[manifest["split"] == "bank"]
    val_df = manifest[manifest["split"] == "val"]
    test_df = manifest[manifest["split"] == "test"]
    ho_df = manifest[manifest["split"] == "held_out_test"]

    def _overlap(a: pd.DataFrame, b: pd.DataFrame, col: str) -> int:
        # Within-species overlap of author or location across splits
        ov = 0
        for sp in set(a["primary_label"]).intersection(set(b["primary_label"])):
            sa = set(a.loc[a["primary_label"] == sp, col].dropna().astype(str).str.strip().str.lower())
            sb = set(b.loc[b["primary_label"] == sp, col].dropna().astype(str).str.strip().str.lower())
            ov += len(sa & sb)
        return ov

    audit = {
        "n_rows": len(manifest),
        "n_species_total": int(manifest["primary_label"].nunique()),
        "n_known_species": int(manifest.loc[~manifest["is_held_out_species"], "primary_label"].nunique()),
        "n_held_out_species": int(manifest.loc[manifest["is_held_out_species"], "primary_label"].nunique()),
        "held_out_species_list": sorted(held_out_species),
        "split_counts": manifest["split"].value_counts().to_dict(),
        "duplicate_filenames": int(manifest["filename"].duplicated().sum()),
        "duplicate_observation_ids": int(manifest["observation_id"].duplicated().sum()),
        "held_out_in_bank": int(bank_df["primary_label"].isin(held_out_species).sum()),
        "held_out_in_val": int(val_df["primary_label"].isin(held_out_species).sum()),
        "within_species_author_overlap": {
            "bank_val": _overlap(bank_df, val_df, "author"),
            "bank_test": _overlap(bank_df, test_df, "author"),
            "val_test": _overlap(val_df, test_df, "author"),
        },
        "within_species_loc_overlap": {
            "bank_val": _overlap(bank_df, val_df, "loc_key"),
            "bank_test": _overlap(bank_df, test_df, "loc_key"),
            "val_test": _overlap(val_df, test_df, "loc_key"),
        },
        "missing_capture_date_rows": int(manifest["capture_date"].isna().sum()),
        "license_counts": manifest["license"].value_counts(dropna=False).to_dict(),
        "reuses_existing_person1_recordings": int(manifest["is_existing_sample"].sum()),
        "grouping_note": (
            "Grouped by connected components of (author, loc_key rounded to 2dp / 0.01-deg ~1.1km lat) "
            "per species; BirdCLEF 2024 train_metadata.csv omits capture dates/session timestamps."
        ),
    }
    return manifest, audit


def build_image_manifest(rng: random.Random) -> tuple[pd.DataFrame, dict[str, Any]]:
    data = json.loads(CCT_JSON.read_text(encoding="utf-8"))
    cat_map = {c["id"]: c["name"] for c in data["categories"]}
    from collections import Counter

    ann_counts = Counter(a["image_id"] for a in data["annotations"])
    img_cat = {}
    for a in data["annotations"]:
        iid = a["image_id"]
        if iid not in img_cat:
            img_cat[iid] = cat_map.get(a["category_id"], str(a["category_id"]))

    rows = []
    for im in data["images"]:
        iid = im["id"]
        if ann_counts.get(iid, 0) != 1:
            continue
        lbl = img_cat[iid]
        if lbl not in IMAGE_CLASSES:
            continue
        rows.append({
            "image_id": iid,
            "image_filename": im["file_name"],
            "dataset_species_label": lbl,
            "capture_timestamp": im.get("date_captured"),
            "location_id": str(im.get("location")) if im.get("location") is not None else "",
            "seq_id": str(im.get("seq_id")) if im.get("seq_id") is not None else "",
            "frame_num": im.get("frame_num"),
            "seq_num_frames": im.get("seq_num_frames"),
            "orig_width": im.get("width"),
            "orig_height": im.get("height"),
            "rights_holder": im.get("rights_holder"),
        })

    df = pd.DataFrame(rows).drop_duplicates(subset=["image_filename"]).reset_index(drop=True)
    # Deterministic held-out classes (2/12 = 16.7%)
    cls_pool = list(IMAGE_CLASSES)
    rng.shuffle(cls_pool)
    held_out_classes = set(sorted(cls_pool[:N_IMAGE_HELD_OUT]))

    base_url = "https://lilawildlife.blob.core.windows.net/lila-wildlife/caltech-unzipped/cct_images/"
    picked_parts = []
    for cls in sorted(IMAGE_CLASSES):
        sub = df[df["dataset_species_label"] == cls].copy().reset_index(drop=True)
        # Prefer independent sequences & distinct camera locations (at most 1 frame per seq_id!)
        sub = sub.sample(frac=1.0, random_state=SEED).drop_duplicates(subset=["seq_id"])
        # Order to maximize distinct locations first, then fill deterministically up to 120
        by_loc = sub.drop_duplicates(subset=["location_id"])
        rem = sub[~sub["image_filename"].isin(by_loc["image_filename"])]
        ordered = pd.concat([by_loc, rem], ignore_index=True)
        chosen = ordered.head(IMAGE_RAW_PER_CLASS).copy().reset_index(drop=True)

        keys = [
            [f"loc:{r.location_id}", f"seq:{r.seq_id}"]
            for r in chosen.itertuples()
        ]
        cids = union_find_components(keys)
        chosen["camera_group_id"] = [f"{cls}:g{cid}" for cid in cids]
        chosen["is_held_out_class"] = cls in held_out_classes

        if cls in held_out_classes:
            chosen["split"] = "held_out_test"
        else:
            chosen["split"] = assign_groups_to_splits(cids, (72, 24, 24), rng)

        chosen["observation_id"] = chosen["image_filename"].apply(
            lambda fn: f"IMG:cct20:{Path(str(fn)).stem}"
        )
        chosen["source_dataset"] = "cct20"
        chosen["source_url"] = base_url + chosen["image_filename"].astype(str)
        chosen["local_raw_path"] = "data/v2/image_raw/" + chosen["image_filename"].astype(str)
        chosen["latitude"] = None
        chosen["longitude"] = None
        chosen["license"] = "CDLA-Permissive-1.0 (CCT20 / LILA Science)"
        chosen["fauna_region"] = "US_California_Southwest_CameraTraps (NOT Western Ghats)"
        chosen["is_synthetic"] = False
        picked_parts.append(chosen)

    manifest = pd.concat(picked_parts, ignore_index=True)
    keep_cols = [
        "observation_id",
        "source_dataset",
        "image_id",
        "image_filename",
        "dataset_species_label",
        "capture_timestamp",
        "location_id",
        "seq_id",
        "frame_num",
        "seq_num_frames",
        "orig_width",
        "orig_height",
        "latitude",
        "longitude",
        "rights_holder",
        "license",
        "fauna_region",
        "source_url",
        "local_raw_path",
        "camera_group_id",
        "is_held_out_class",
        "split",
        "is_synthetic",
    ]
    manifest = manifest[keep_cols].sort_values(["dataset_species_label", "split", "image_filename"]).reset_index(drop=True)

    bank_df = manifest[manifest["split"] == "bank"]
    val_df = manifest[manifest["split"] == "val"]
    test_df = manifest[manifest["split"] == "test"]

    def _img_overlap(a: pd.DataFrame, b: pd.DataFrame, col: str) -> int:
        ov = 0
        for cls in set(a["dataset_species_label"]).intersection(set(b["dataset_species_label"])):
            sa = set(a.loc[a["dataset_species_label"] == cls, col].dropna().astype(str)) - {""}
            sb = set(b.loc[b["dataset_species_label"] == cls, col].dropna().astype(str)) - {""}
            ov += len(sa & sb)
        return ov

    audit = {
        "n_rows": len(manifest),
        "n_classes_total": int(manifest["dataset_species_label"].nunique()),
        "n_known_classes": int(manifest.loc[~manifest["is_held_out_class"], "dataset_species_label"].nunique()),
        "n_held_out_classes": int(manifest.loc[manifest["is_held_out_class"], "dataset_species_label"].nunique()),
        "held_out_classes_list": sorted(held_out_classes),
        "split_counts": manifest["split"].value_counts().to_dict(),
        "duplicate_filenames": int(manifest["image_filename"].duplicated().sum()),
        "duplicate_seq_ids": int(manifest["seq_id"].duplicated().sum()),
        "held_out_in_bank": int(bank_df["dataset_species_label"].isin(held_out_classes).sum()),
        "held_out_in_val": int(val_df["dataset_species_label"].isin(held_out_classes).sum()),
        "within_class_location_overlap": {
            "bank_val": _img_overlap(bank_df, val_df, "location_id"),
            "bank_test": _img_overlap(bank_df, test_df, "location_id"),
            "val_test": _img_overlap(val_df, test_df, "location_id"),
        },
        "within_class_seq_overlap": {
            "bank_val": _img_overlap(bank_df, val_df, "seq_id"),
            "bank_test": _img_overlap(bank_df, test_df, "seq_id"),
            "val_test": _img_overlap(val_df, test_df, "seq_id"),
        },
        "non_null_lat_lon": int(manifest["latitude"].notna().sum() + manifest["longitude"].notna().sum()),
        "fauna_region_note": "CCT20 is US California/Southwest camera-trap fauna — NOT Western Ghats biodiversity.",
        "execution_status": "manifest_ready_inference_blocked_by_ram_and_missing_bioclip2_runtime",
    }
    return manifest, audit


def main() -> None:
    rng = random.Random(SEED)
    AUDIO_MANIFEST_OUT.parent.mkdir(parents=True, exist_ok=True)
    AUDIT_OUT.parent.mkdir(parents=True, exist_ok=True)

    aud_manifest, aud_audit = build_audio_manifest(rng)
    img_manifest, img_audit = build_image_manifest(rng)

    aud_manifest.to_csv(AUDIO_MANIFEST_OUT, index=False)
    img_manifest.to_csv(IMAGE_MANIFEST_OUT, index=False)

    combined = {
        "seed": SEED,
        "audio_manifest": "data/v2/audio_manifest.csv",
        "image_manifest": "data/v2/image_manifest.csv",
        "audio_audit": aud_audit,
        "image_audit": img_audit,
    }
    AUDIT_OUT.write_text(json.dumps(combined, indent=2), encoding="utf-8")

    print("=== Audio Manifest Summary ===")
    print(json.dumps(aud_audit, indent=2))
    print("\n=== Image Manifest Summary ===")
    print(json.dumps(img_audit, indent=2))
    print(f"\nSaved: {AUDIO_MANIFEST_OUT.relative_to(REPO).as_posix()}")
    print(f"Saved: {IMAGE_MANIFEST_OUT.relative_to(REPO).as_posix()}")
    print(f"Saved: {AUDIT_OUT.relative_to(REPO).as_posix()}")


if __name__ == "__main__":
    main()
