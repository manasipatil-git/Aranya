"""Select a small, diverse sample of BirdCLEF 2024 recordings for ARANYA Phase 2.

Selection criteria:
- Prioritise Western Ghats region (approx. lat 8.0-20.5 N, lon 72.5-78.5 E),
  with extra preference for recordings closer to the Nilgiris / Ooty area.
- Valid, unique filenames ending in .ogg (or supported audio extension).
- 20 distinct primary_label values (one recording per species).
- Prefer higher xeno-canto quality ratings (>= 4.0) and single-species labels.

Outputs:
- data/audio/sample_metadata.csv
"""

from pathlib import Path
import pandas as pd

DATA_DIR = Path("data/audio")
INPUT_CSV = DATA_DIR / "train_metadata.csv"
OUTPUT_CSV = DATA_DIR / "sample_metadata.csv"
TARGET_COUNT = 20
RANDOM_SEED = 42

# Approximate Ooty / Nilgiris coordinates for subtle regional ranking
OOTY_LAT, OOTY_LON = 11.41, 76.70


def main() -> None:
    if not INPUT_CSV.exists():
        raise FileNotFoundError(f"Metadata file not found: {INPUT_CSV}")

    df = pd.read_csv(INPUT_CSV)

    # Keep rows with valid, unique filenames pointing to .ogg audio
    df = df.dropna(subset=["primary_label", "filename"]).copy()
    df["filename"] = df["filename"].astype(str).str.strip()
    df = df[df["filename"].str.lower().str.endswith(".ogg")]
    df = df.drop_duplicates(subset=["filename"]).copy()

    # Western Ghats bounding box
    wg = df[
        df["latitude"].between(8.0, 20.5)
        & df["longitude"].between(72.5, 78.5)
    ].copy()

    # Score candidates: higher rating, single-species label, closer to Nilgiris
    wg["is_clean_label"] = wg["secondary_labels"].astype(str).str.strip().eq("[]")
    wg["dist_ooty_deg"] = (
        (wg["latitude"] - OOTY_LAT) ** 2 + (wg["longitude"] - OOTY_LON) ** 2
    ) ** 0.5
    wg["rating_num"] = pd.to_numeric(wg["rating"], errors="coerce").fillna(0.0)

    # Pick the single best recording per species first
    wg_sorted = wg.sort_values(
        by=["is_clean_label", "rating_num", "dist_ooty_deg", "filename"],
        ascending=[False, False, True, True],
    )
    per_species = wg_sorted.drop_duplicates(subset=["primary_label"]).copy()

    # Prioritise high-rated, clean, Nilgiris-nearby species, then take a
    # reproducible sample from the top pool to keep taxonomic variety
    pool = per_species[
        (per_species["rating_num"] >= 4.0) & (per_species["is_clean_label"])
    ].copy()
    if len(pool) < TARGET_COUNT:
        pool = per_species.copy()

    # Sort by distance to Ooty and pick the closest 40, then sample 20
    top_pool = pool.sort_values(by=["dist_ooty_deg", "primary_label"]).head(40)
    if len(top_pool) >= TARGET_COUNT:
        selected = top_pool.sample(n=TARGET_COUNT, random_state=RANDOM_SEED)
    else:
        selected = pool.head(TARGET_COUNT)

    selected = selected.sort_values(by=["primary_label"]).reset_index(drop=True)

    # Add the verified remote Kaggle path column without altering original columns
    original_cols = [c for c in df.columns]
    selected = selected[original_cols].copy()
    selected["remote_path"] = "train_audio/" + selected["filename"]

    OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    selected.to_csv(OUTPUT_CSV, index=False)

    print(f"Saved {len(selected)} recordings across {selected['primary_label'].nunique()} species to {OUTPUT_CSV}")
    print(
        selected[
            ["primary_label", "common_name", "latitude", "longitude", "rating", "filename"]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()
