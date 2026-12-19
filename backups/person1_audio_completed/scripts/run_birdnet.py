"""Run BirdNET v2.4 (LiteRT/TFLite fp16) inference on ARANYA sample audio.

Uses a low-RAM, single-worker configuration suitable for CPU-only machines.
Caches model files locally inside `models_cache/birdnet` (gitignored).

Inputs:
- outputs/audio/audio_metadata.csv

Outputs:
- outputs/audio/birdnet_results.csv    (one summary row per recording)
- outputs/audio/birdnet_segments.csv   (all segment-level detections)
"""

import os
import time
from pathlib import Path

# Keep BirdNET model cache inside the project directory (relative & gitignored)
PROJECT_ROOT = Path(__file__).resolve().parent.parent
CACHE_DIR = PROJECT_ROOT / "models_cache" / "birdnet"
CACHE_DIR.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("BIRDNET_APP_DATA", str(CACHE_DIR))

import birdnet  # noqa: E402
import pandas as pd  # noqa: E402

METADATA_CSV = Path("outputs/audio/audio_metadata.csv")
RESULTS_CSV = Path("outputs/audio/birdnet_results.csv")
SEGMENTS_CSV = Path("outputs/audio/birdnet_segments.csv")

MODEL_VERSION = "2.4"
MODEL_BACKEND = "tf"
MODEL_PRECISION = "fp16"
CONF_THRESHOLD = 0.05
TOP_K = 5


def split_species_label(label: str) -> tuple[str, str]:
    """Split BirdNET 'Scientific name_Common name' string safely."""
    if not label or not isinstance(label, str):
        return "", ""
    if "_" in label:
        sci, com = label.split("_", 1)
        return sci.strip(), com.strip()
    return label.strip(), label.strip()


def norm_text(val: object) -> str:
    return str(val).strip().lower() if pd.notna(val) else ""


def main() -> None:
    if not METADATA_CSV.exists():
        raise FileNotFoundError(f"Audio metadata not found: {METADATA_CSV}")

    meta = pd.read_csv(METADATA_CSV)
    file_paths = [Path(str(p)) for p in meta["local_path"]]

    print(
        f"Loading BirdNET v{MODEL_VERSION} ({MODEL_BACKEND}, {MODEL_PRECISION}) "
        f"[cache: {CACHE_DIR.relative_to(PROJECT_ROOT)}]...",
        flush=True,
    )
    t0 = time.perf_counter()
    model = birdnet.load(
        "acoustic",
        MODEL_VERSION,
        MODEL_BACKEND,
        precision=MODEL_PRECISION,
        library="litert",
    )
    load_s = time.perf_counter() - t0
    print(f"Model ready in {load_s:.1f}s ({model.n_species} known species).", flush=True)

    # Also inspect one quick note about BirdNET expectations
    print(
        f"Model sample rate: {model.get_sample_rate()} Hz, "
        f"segment: {model.get_segment_size_s()} s, "
        f"embedding dim: {model.get_embeddings_dim()}",
        flush=True,
    )

    print(f"Running predictions on {len(file_paths)} recordings (threshold={CONF_THRESHOLD})...", flush=True)
    t1 = time.perf_counter()
    result = model.predict(
        file_paths,
        top_k=TOP_K,
        default_confidence_threshold=CONF_THRESHOLD,
        n_producers=1,
        n_workers=1,
        batch_size=1,
        device="CPU",
    )
    infer_s = time.perf_counter() - t1
    print(f"Inference finished in {infer_s:.1f}s.", flush=True)

    seg_df = result.to_dataframe()
    print(f"Segment-level detections returned: {len(seg_df)} rows; columns={seg_df.columns.tolist()}", flush=True)

    if len(seg_df) > 0 and "species_name" in seg_df.columns:
        parsed = seg_df["species_name"].apply(split_species_label)
        seg_df["scientific_name"] = parsed.apply(lambda t: t[0])
        seg_df["common_name"] = parsed.apply(lambda t: t[1])

    # Map resolved absolute paths back to project-relative filenames
    path_to_filename = {
        str(Path(str(row["local_path"])).resolve()).lower(): str(row["filename"])
        for _, row in meta.iterrows()
    }
    if len(seg_df) > 0 and "input" in seg_df.columns:
        seg_df["filename"] = seg_df["input"].apply(
            lambda p: path_to_filename.get(str(Path(str(p)).resolve()).lower(), str(p))
        )

    SEGMENTS_CSV.parent.mkdir(parents=True, exist_ok=True)
    seg_df.to_csv(SEGMENTS_CSV, index=False)

    # Track any unprocessable inputs reported by BirdNET
    unproc_raw = getattr(result, "unprocessable_inputs", None)
    unproc_list = list(unproc_raw) if unproc_raw is not None and len(unproc_raw) > 0 else []
    unproc_set = {
        str(Path(str(p)).resolve()).lower()
        for p in unproc_list
    }

    summary_rows = []
    for _, row in meta.iterrows():
        filename = str(row["filename"])
        abs_key = str(Path(str(row["local_path"])).resolve()).lower()
        dataset_label = str(row["primary_label"])
        dataset_sci = str(row["scientific_name"])
        dataset_com = str(row["common_name"])

        if abs_key in unproc_set:
            summary_rows.append(
                {
                    "filename": filename,
                    "primary_label": dataset_label,
                    "dataset_scientific_name": dataset_sci,
                    "dataset_common_name": dataset_com,
                    "predicted_common_name": "",
                    "predicted_scientific_name": "",
                    "birdnet_raw_label": "",
                    "max_confidence": None,
                    "mean_top_confidence": None,
                    "n_detections": 0,
                    "n_unique_predicted_species": 0,
                    "top3_predictions": "",
                    "matches_dataset_scientific": False,
                    "matches_dataset_common": False,
                    "model_name": f"BirdNET-v{MODEL_VERSION}-{MODEL_PRECISION}-litert",
                    "confidence_threshold": CONF_THRESHOLD,
                    "processing_status": "unprocessable",
                }
            )
            continue

        file_segs = (
            seg_df[seg_df["filename"] == filename].copy()
            if len(seg_df) > 0 and "filename" in seg_df.columns
            else pd.DataFrame()
        )
        if len(file_segs) == 0:
            summary_rows.append(
                {
                    "filename": filename,
                    "primary_label": dataset_label,
                    "dataset_scientific_name": dataset_sci,
                    "dataset_common_name": dataset_com,
                    "predicted_common_name": "",
                    "predicted_scientific_name": "",
                    "birdnet_raw_label": "",
                    "max_confidence": 0.0,
                    "mean_top_confidence": 0.0,
                    "n_detections": 0,
                    "n_unique_predicted_species": 0,
                    "top3_predictions": "none_above_threshold",
                    "matches_dataset_scientific": False,
                    "matches_dataset_common": False,
                    "model_name": f"BirdNET-v{MODEL_VERSION}-{MODEL_PRECISION}-litert",
                    "confidence_threshold": CONF_THRESHOLD,
                    "processing_status": "no_detection_above_threshold",
                }
            )
            continue

        # Aggregate per species using max confidence (and mean across segments where detected)
        sp_agg = (
            file_segs.groupby("species_name", as_index=False)["confidence"]
            .agg(max_conf="max", mean_conf="mean", count="count")
            .sort_values(by=["max_conf", "count"], ascending=[False, False])
        )
        best = sp_agg.iloc[0]
        raw_label = str(best["species_name"])
        pred_sci, pred_com = split_species_label(raw_label)

        top3_parts = []
        for _, sp in sp_agg.head(3).iterrows():
            _, sp_com = split_species_label(str(sp["species_name"]))
            top3_parts.append(f"{sp_com} ({sp['max_conf']:.3f}, n={int(sp['count'])})")

        match_sci = norm_text(pred_sci) == norm_text(dataset_sci)
        match_com = norm_text(pred_com) == norm_text(dataset_com)

        summary_rows.append(
            {
                "filename": filename,
                "primary_label": dataset_label,
                "dataset_scientific_name": dataset_sci,
                "dataset_common_name": dataset_com,
                "predicted_common_name": pred_com,
                "predicted_scientific_name": pred_sci,
                "birdnet_raw_label": raw_label,
                "max_confidence": round(float(best["max_conf"]), 4),
                "mean_top_confidence": round(float(best["mean_conf"]), 4),
                "n_detections": int(len(file_segs)),
                "n_unique_predicted_species": int(len(sp_agg)),
                "top3_predictions": " | ".join(top3_parts),
                "matches_dataset_scientific": bool(match_sci),
                "matches_dataset_common": bool(match_com),
                "model_name": f"BirdNET-v{MODEL_VERSION}-{MODEL_PRECISION}-litert",
                "confidence_threshold": CONF_THRESHOLD,
                "processing_status": "ok",
            }
        )

    out_df = pd.DataFrame(summary_rows)
    out_df.to_csv(RESULTS_CSV, index=False)

    n_ok = int((out_df["processing_status"] == "ok").sum())
    n_match_sci = int(out_df["matches_dataset_scientific"].sum())
    print(f"\nProcessed {len(out_df)} files ({n_ok} with detections >= {CONF_THRESHOLD}).")
    print(f"Top-1 scientific name matches dataset label: {n_match_sci}/{len(out_df)}")
    print(
        f"Total runtime: load={load_s:.1f}s, inference={infer_s:.1f}s "
        f"(total={load_s + infer_s:.1f}s)"
    )
    print("\nSummary table:")
    show_cols = [
        "primary_label",
        "dataset_common_name",
        "predicted_common_name",
        "max_confidence",
        "n_detections",
        "matches_dataset_scientific",
        "processing_status",
    ]
    print(out_df[show_cols].to_string(index=False))
    print(f"\nSaved: {RESULTS_CSV}")
    print(f"Saved: {SEGMENTS_CSV}")


if __name__ == "__main__":
    main()
