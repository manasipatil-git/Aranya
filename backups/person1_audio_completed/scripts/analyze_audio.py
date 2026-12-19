"""Phase 4 audio analysis & Falsification Engine evidence preparation for ARANYA.

Uses:
- outputs/audio/audio_metadata.csv
- outputs/audio/audio_quality_report.csv
- outputs/audio/birdnet_results.csv
- outputs/audio/audio_embedding_index.csv
- outputs/audio/birdnet_embeddings.npy (or perch_embeddings.npy if present/selected)

Outputs:
- outputs/audio/audio_similarity_matrix.csv
- outputs/audio/audio_hdbscan_sensitivity.csv
- outputs/audio/audio_investigation_queue.csv  (preliminary queue + 8 falsification fields)
"""

from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.cluster import HDBSCAN

OUT_DIR = Path("outputs/audio")
META_CSV = OUT_DIR / "audio_metadata.csv"
QUAL_CSV = OUT_DIR / "audio_quality_report.csv"
BIRDNET_CSV = OUT_DIR / "birdnet_results.csv"
INDEX_CSV = OUT_DIR / "audio_embedding_index.csv"

SIM_CSV = OUT_DIR / "audio_similarity_matrix.csv"
SENS_CSV = OUT_DIR / "audio_hdbscan_sensitivity.csv"
QUEUE_CSV = OUT_DIR / "audio_investigation_queue.csv"

KNOWN_CONF_HIGH = 0.70
KNOWN_CONF_MOD = 0.40


def load_aligned_inputs() -> tuple[pd.DataFrame, np.ndarray, str]:
    idx_df = pd.read_csv(INDEX_CSV).sort_values("embedding_row").reset_index(drop=True)
    emb_path = Path(str(idx_df["embedding_file"].iloc[0]))
    emb = np.load(emb_path)

    if emb.shape[0] != len(idx_df):
        raise ValueError(
            f"Row mismatch: {emb_path} has {emb.shape[0]} rows, "
            f"{INDEX_CSV} has {len(idx_df)} rows."
        )
    if emb.ndim != 2 or emb.shape[1] < 2:
        raise ValueError(f"Unexpected embedding matrix shape: {emb.shape}")

    meta_df = pd.read_csv(META_CSV)
    qual_df = pd.read_csv(QUAL_CSV)
    bnet_df = pd.read_csv(BIRDNET_CSV)

    # Merge strictly on filename
    merged = idx_df.merge(
        meta_df[["filename", "latitude", "longitude", "rating", "type", "url"]],
        on="filename",
        how="left",
    ).merge(
        qual_df[
            [
                "filename",
                "sample_rate_hz",
                "channels",
                "duration_sec",
                "peak_amplitude",
                "rms_amplitude",
                "clipping_ratio",
                "silence_ratio",
                "technically_usable",
                "quality_flags",
            ]
        ],
        on="filename",
        how="left",
    ).merge(
        bnet_df[
            [
                "filename",
                "predicted_common_name",
                "predicted_scientific_name",
                "max_confidence",
                "mean_top_confidence",
                "n_detections",
                "n_unique_predicted_species",
                "top3_predictions",
                "matches_dataset_scientific",
                "matches_dataset_common",
                "model_name",
                "processing_status",
            ]
        ],
        on="filename",
        how="left",
    )
    if len(merged) != len(idx_df):
        raise ValueError("Merge changed row count; check duplicate filenames.")

    return merged, emb.astype(np.float32), emb_path.as_posix()


def main() -> None:
    df, emb, emb_file = load_aligned_inputs()
    n = len(df)

    # Ensure unit-length rows for cosine similarity
    norms = np.linalg.norm(emb, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)
    emb_unit = emb / norms

    sim = np.clip(emb_unit @ emb_unit.T, -1.0, 1.0)
    dist = np.clip(1.0 - sim, 0.0, 2.0).astype(np.float64)
    np.fill_diagonal(dist, 0.0)

    # Save similarity matrix
    sim_df = pd.DataFrame(sim, index=df["filename"], columns=df["filename"]).round(4)
    sim_df.to_csv(SIM_CSV)

    # Nearest-neighbor & mean similarity (excluding self)
    sim_no_diag = sim.copy()
    np.fill_diagonal(sim_no_diag, -np.inf)
    nn_idx = np.argmax(sim_no_diag, axis=1)
    nn_sim = sim_no_diag[np.arange(n), nn_idx]
    nn_file = [str(df["filename"].iloc[j]) for j in nn_idx]
    nn_species = [str(df["common_name"].iloc[j]) for j in nn_idx]

    mean_sim = (sim.sum(axis=1) - 1.0) / max(n - 1, 1)

    # HDBSCAN parameter sensitivity across small-sample settings
    param_grid = [
        (2, 1),
        (2, 2),
        (3, 1),
        (3, 2),
    ]
    sens_rows = []
    labels_by_param = {}
    for mcs, ms in param_grid:
        clusterer = HDBSCAN(
            min_cluster_size=mcs,
            min_samples=ms,
            metric="precomputed",
            copy=True,
        )
        labels = clusterer.fit_predict(dist)
        labels_by_param[(mcs, ms)] = labels
        uniq = sorted([int(c) for c in set(labels) if c != -1])
        n_outliers = int(np.sum(labels == -1))
        cluster_sizes = {c: int(np.sum(labels == c)) for c in uniq}
        sens_rows.append(
            {
                "min_cluster_size": mcs,
                "min_samples": ms,
                "n_clusters": len(uniq),
                "n_outliers": n_outliers,
                "outlier_fraction": round(n_outliers / n, 3),
                "cluster_sizes": str(cluster_sizes),
            }
        )

    sens_df = pd.DataFrame(sens_rows)
    sens_df.to_csv(SENS_CSV, index=False)

    # Primary setting for small N=20 smoke test: (min_cluster_size=2, min_samples=1)
    primary_labels = labels_by_param[(2, 1)]
    alt_labels = labels_by_param[(2, 2)]

    # Check co-membership stability between (2,1) and (2,2) per point
    stable_flags = []
    for i in range(n):
        c1 = int(primary_labels[i])
        c2 = int(alt_labels[i])
        if c1 == -1 and c2 == -1:
            stable_flags.append("both_outlier")
        elif c1 != -1 and c2 != -1:
            peers1 = {j for j in range(n) if j != i and primary_labels[j] == c1}
            peers2 = {j for j in range(n) if j != i and alt_labels[j] == c2}
            jaccard = len(peers1 & peers2) / max(len(peers1 | peers2), 1)
            stable_flags.append("stable_cluster" if jaccard >= 0.5 else "unstable_cluster")
        else:
            stable_flags.append("unstable_border")

    # Assemble structured investigation queue + 8 Falsification Engine evidence fields
    out_rows = []
    for i, row in df.iterrows():
        usable = bool(row["technically_usable"])
        status = str(row["processing_status"])
        conf = float(row["max_confidence"]) if pd.notna(row["max_confidence"]) else 0.0
        matches_sci = bool(row["matches_dataset_scientific"]) if pd.notna(row["matches_dataset_scientific"]) else False
        q_flags = str(row["quality_flags"]) if pd.notna(row["quality_flags"]) else ""
        dur = float(row["duration_sec"]) if pd.notna(row["duration_sec"]) else 0.0
        sil = float(row["silence_ratio"]) if pd.notna(row["silence_ratio"]) else 0.0
        peak = float(row["peak_amplitude"]) if pd.notna(row["peak_amplitude"]) else 0.0
        clip = float(row["clipping_ratio"]) if pd.notna(row["clipping_ratio"]) else 0.0
        cid = int(primary_labels[i])
        is_outlier = cid == -1

        # Possible noise / artefact flags (conservative heuristic screening)
        artefact_notes = []
        if not usable:
            artefact_notes.append("unusable_audio")
        if q_flags and q_flags != "ok":
            artefact_notes.append(f"quality:{q_flags}")
        if dur < 6.0:
            artefact_notes.append("short_clip_lt_6s")
        if sil > 0.40:
            artefact_notes.append("high_silence_gt_40pct")
        if peak < 0.10:
            artefact_notes.append("quiet_recording")
        if clip > 0.0:
            artefact_notes.append("minor_vorbis_peak_overshoot")
        possible_noise = len(artefact_notes) > 0

        recognizes_known = status == "ok" and conf >= KNOWN_CONF_MOD
        if conf >= KNOWN_CONF_HIGH:
            conf_tier = "high"
        elif conf >= KNOWN_CONF_MOD:
            conf_tier = "moderate"
        elif status == "ok":
            conf_tier = "low"
        else:
            conf_tier = "none"

        # Preliminary ARANYA 4-verdict screening (never claims a new species!)
        if not usable:
            verdict = "noise_or_artefact"
            priority = "low_recheck_audio"
            reason = "Audio failed technical usability checks."
        elif recognizes_known and matches_sci and conf >= KNOWN_CONF_HIGH:
            verdict = "known_species"
            priority = "low_routine"
            reason = f"High-confidence BirdNET match agrees with dataset label ({conf:.3f})."
        elif recognizes_known and matches_sci:
            verdict = "known_species"
            priority = "low_review"
            reason = f"Moderate-confidence BirdNET match agrees with dataset label ({conf:.3f})."
        elif recognizes_known and not matches_sci:
            verdict = "ambiguous_insufficient_evidence"
            priority = "high_label_mismatch"
            reason = (
                f"BirdNET predicted {row['predicted_common_name']} ({conf:.3f}), "
                f"disagreeing with dataset label {row['common_name']}; check for multi-species "
                f"background or misclassification."
            )
        else:
            verdict = "ambiguous_insufficient_evidence"
            priority = "high_no_or_low_detection"
            reason = (
                "No confident BirdNET detection; repeatability untested (1 recording/species), "
                "so check audio quality/coverage before escalating."
            )

        out_rows.append(
            {
                "embedding_row": int(row["embedding_row"]),
                "filename": row["filename"],
                "primary_label": row["primary_label"],
                "dataset_common_name": row["common_name"],
                "dataset_scientific_name": row["scientific_name"],
                "birdnet_prediction": row["predicted_common_name"] if pd.notna(row["predicted_common_name"]) else "",
                "birdnet_predicted_scientific": row["predicted_scientific_name"] if pd.notna(row["predicted_scientific_name"]) else "",
                "birdnet_confidence": round(conf, 4),
                "birdnet_confidence_tier": conf_tier,
                "birdnet_matches_dataset_label": matches_sci,
                "n_detections": int(row["n_detections"]) if pd.notna(row["n_detections"]) else 0,
                "embedding_model": row["embedding_model"],
                "embedding_file": emb_file,
                "is_perch": bool(row["is_perch"]),
                # Section 11: 8 Falsification Engine evidence items
                "ev1_audio_technically_usable": usable,
                "ev2_birdnet_recognizes_known_species": recognizes_known,
                "ev3_birdnet_confidence": round(conf, 4),
                "ev4_nearest_neighbor_similarity": round(float(nn_sim[i]), 4),
                "ev4_mean_similarity_to_others": round(float(mean_sim[i]), 4),
                "ev4_nearest_neighbor_file": nn_file[i],
                "ev4_nearest_neighbor_species": nn_species[i],
                "ev5_hdbscan_cluster_id": cid,
                "ev5_cluster_stability_flag": stable_flags[i],
                "ev6_is_hdbscan_outlier": bool(is_outlier),
                "ev7_repeatability_status": "untested_single_recording_per_species",
                "ev8_possible_noise_or_artefact": bool(possible_noise),
                "ev8_artefact_notes": ";".join(artefact_notes) if artefact_notes else "none",
                # Screening metadata
                "duration_sec": round(dur, 3),
                "silence_ratio": round(sil, 5),
                "peak_amplitude": round(peak, 5),
                "preliminary_verdict": verdict,
                "investigation_priority": priority,
                "investigation_reason": reason,
            }
        )

    queue_df = pd.DataFrame(out_rows)
    # Sort so high-priority items appear first, then lowest NN similarity
    priority_order = {
        "high_no_or_low_detection": 0,
        "high_label_mismatch": 1,
        "low_review": 2,
        "low_routine": 3,
        "low_recheck_audio": 4,
    }
    queue_df["_sort_p"] = queue_df["investigation_priority"].map(priority_order).fillna(9)
    queue_df = (
        queue_df.sort_values(by=["_sort_p", "ev4_nearest_neighbor_similarity"])
        .drop(columns=["_sort_p"])
        .reset_index(drop=True)
    )
    queue_df.to_csv(QUEUE_CSV, index=False)

    print("=== Known-Species Comparison (Dataset Label vs BirdNET Top-1) ===")
    print(f"Matches: {int(queue_df['birdnet_matches_dataset_label'].sum())}/{n}")
    print("\n=== Embedding Similarity Summary (Cosine) ===")
    off_diag = sim[~np.eye(n, dtype=bool)]
    print(
        f"Off-diagonal pairwise similarity: min={off_diag.min():.4f}, "
        f"median={np.median(off_diag):.4f}, max={off_diag.max():.4f}"
    )
    print("Most isolated 5 recordings (lowest nearest-neighbor similarity):")
    iso = queue_df.sort_values("ev4_nearest_neighbor_similarity").head(5)
    print(
        iso[
            [
                "primary_label",
                "dataset_common_name",
                "ev4_nearest_neighbor_similarity",
                "ev4_nearest_neighbor_species",
                "ev3_birdnet_confidence",
            ]
        ].to_string(index=False)
    )

    print("\n=== HDBSCAN Parameter Sensitivity ===")
    print(sens_df.to_string(index=False))

    print("\n=== Preliminary Verdict Counts ===")
    print(queue_df["preliminary_verdict"].value_counts().to_string())

    print("\n=== Top Investigation Queue Items ===")
    print(
        queue_df.head(6)[
            [
                "primary_label",
                "dataset_common_name",
                "birdnet_prediction",
                "ev3_birdnet_confidence",
                "ev5_hdbscan_cluster_id",
                "ev4_nearest_neighbor_similarity",
                "preliminary_verdict",
                "investigation_priority",
            ]
        ].to_string(index=False)
    )
    print(f"\nSaved: {SIM_CSV}")
    print(f"Saved: {SENS_CSV}")
    print(f"Saved: {QUEUE_CSV}")


if __name__ == "__main__":
    main()
