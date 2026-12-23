"""Evidence Collector for ARANYA's Central Falsification Engine.

Reads the frozen Person 1 (audio) and Person 2 (camera-trap image) outputs,
and integrates Person 3 (BioCLIP 2) embeddings automatically when present.

Strict guarantees:
- Never modifies source files in outputs/audio/ or outputs/images/.
- Never invents missing metadata, coordinates, timestamps, or confidence scores.
- Never links independent BirdCLEF audio recordings to CCT20 camera-trap images.
- Explicitly validates observation IDs and embedding matrix/index alignment.
- Records missing, invalid, and incomplete evidence instead of dropping rows.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .models import EvidenceRecord, is_valid_observation_id


def _is_missing(val: Any) -> bool:
    if val is None:
        return True
    if isinstance(val, (list, tuple, dict, np.ndarray)):
        return False
    try:
        return bool(pd.isna(val))
    except TypeError:
        return False


def _opt_str(val: Any) -> str | None:
    if _is_missing(val):
        return None
    s = str(val).strip()
    return s if s else None


def _opt_float(val: Any) -> float | None:
    if _is_missing(val):
        return None
    try:
        f = float(val)
        return f if np.isfinite(f) else None
    except (TypeError, ValueError):
        return None


def _opt_int(val: Any) -> int | None:
    if _is_missing(val):
        return None
    try:
        return int(val)
    except (TypeError, ValueError):
        return None


def _opt_bool(val: Any) -> bool | None:
    if _is_missing(val):
        return None
    if isinstance(val, (bool, np.bool_)):
        return bool(val)
    s = str(val).strip().lower()
    if s in {"true", "1", "yes"}:
        return True
    if s in {"false", "0", "no"}:
        return False
    return None


def _derive_audio_obs_id(primary_label: str, filename: str) -> str:
    stem = Path(filename).stem
    return f"AUD:birdclef2024:{primary_label}:{stem}"


class EvidenceCollector:
    """Loads, validates, and normalizes audio + image evidence into EvidenceRecord objects."""

    def __init__(self, project_root: Path | str = ".") -> None:
        self.project_root = Path(project_root)
        self.audio_dir = self.project_root / "outputs" / "audio"
        self.image_dir = self.project_root / "outputs" / "images"
        self.data_warnings: list[str] = []
        self.audio_embedding_status: dict[str, Any] = {}
        self.bioclip_status: dict[str, Any] = {}
        self.hdbscan_sensitivity: list[dict[str, Any]] = []
        self.audio_segments_df: pd.DataFrame | None = None
        self.audio_similarity_df: pd.DataFrame | None = None

    def _read_csv_optional(self, path: Path) -> pd.DataFrame | None:
        if not path.exists():
            self.data_warnings.append(f"Missing file: {path.as_posix()}")
            return None
        try:
            return pd.read_csv(path)
        except Exception as exc:
            self.data_warnings.append(f"Failed to read {path.as_posix()}: {type(exc).__name__}: {exc}")
            return None

    def _normalize_rel_path(self, path: Path) -> str:
        """Normalize a path relative to project_root for reproducible cross-machine outputs."""
        try:
            return path.resolve().relative_to(self.project_root.resolve()).as_posix()
        except ValueError:
            return path.as_posix()

    def _validate_embeddings(
        self,
        npy_path: Path,
        index_df: pd.DataFrame | None,
        expected_key_col: str,
        label: str,
    ) -> tuple[np.ndarray | None, dict[str, Any]]:
        """Validate a 2D float32 embedding matrix against its CSV index."""
        status: dict[str, Any] = {
            "label": label,
            "available": False,
            "npy_path": self._normalize_rel_path(npy_path),
            "shape": None,
            "dtype": None,
            "all_finite": None,
            "row_count_matches_index": None,
            "contiguous_rows": None,
            "is_l2_normalized": None,
            "issues": [],
        }
        if not npy_path.exists() or index_df is None:
            status["issues"].append("embedding_file_or_index_missing")
            return None, status

        try:
            arr = np.load(npy_path)
        except Exception as exc:
            status["issues"].append(f"failed_to_load_npy:{type(exc).__name__}:{exc}")
            return None, status

        status["shape"] = list(arr.shape)
        status["dtype"] = str(arr.dtype)

        if arr.ndim != 2:
            status["issues"].append(f"invalid_embedding_ndim:{arr.ndim}")
            return None, status
        if arr.shape[1] < 2:
            status["issues"].append(f"invalid_embedding_dim:{arr.shape[1]}")
            return None, status
        if arr.dtype != np.float32:
            status["issues"].append(f"unexpected_dtype:{arr.dtype}")

        all_finite = bool(np.all(np.isfinite(arr)))
        status["all_finite"] = all_finite
        if not all_finite:
            status["issues"].append("non_finite_values_in_embeddings")
            return None, status

        row_match = arr.shape[0] == len(index_df)
        status["row_count_matches_index"] = row_match
        if not row_match:
            status["issues"].append(
                f"row_mismatch:npy_rows={arr.shape[0]}_vs_index_rows={len(index_df)}"
            )
            return None, status

        if "embedding_row" not in index_df.columns:
            status["issues"].append("missing_embedding_row_column")
            return None, status

        try:
            rows = sorted(int(x) for x in index_df["embedding_row"].tolist())
            contiguous = rows == list(range(len(index_df)))
        except Exception:
            contiguous = False
        status["contiguous_rows"] = contiguous
        if not contiguous:
            status["issues"].append("non_contiguous_embedding_row_index")
            return None, status

        if expected_key_col not in index_df.columns:
            status["issues"].append(f"missing_key_column:{expected_key_col}")
            return None, status

        if index_df[expected_key_col].duplicated().any():
            status["issues"].append(f"duplicate_keys_in_index:{expected_key_col}")
            return None, status

        norms = np.linalg.norm(arr, axis=1)
        status["is_l2_normalized"] = bool(np.allclose(norms, 1.0, atol=1e-3))
        status["available"] = True
        return arr.astype(np.float32), status

    def _compute_cosine_nn(self, arr: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Compute nearest-neighbor index, NN cosine similarity, and mean similarity."""
        n = arr.shape[0]
        if n < 2:
            return (
                np.full(n, -1, dtype=int),
                np.full(n, np.nan, dtype=np.float32),
                np.full(n, np.nan, dtype=np.float32),
            )
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        norms = np.where(norms == 0, 1.0, norms)
        unit = arr / norms
        sim = np.clip(unit @ unit.T, -1.0, 1.0)
        mean_sim = (sim.sum(axis=1) - 1.0) / (n - 1)
        sim_no_diag = sim.copy()
        np.fill_diagonal(sim_no_diag, -np.inf)
        nn_idx = np.argmax(sim_no_diag, axis=1)
        nn_sim = sim_no_diag[np.arange(n), nn_idx]
        return nn_idx, nn_sim, mean_sim

    def collect_audio_records(self) -> list[EvidenceRecord]:
        """Load and combine all frozen Person 1 audio outputs without mutating them."""
        queue_df = self._read_csv_optional(self.audio_dir / "audio_investigation_queue.csv")
        meta_df = self._read_csv_optional(self.audio_dir / "audio_metadata.csv")
        qual_df = self._read_csv_optional(self.audio_dir / "audio_quality_report.csv")
        bnet_df = self._read_csv_optional(self.audio_dir / "birdnet_results.csv")
        seg_df = self._read_csv_optional(self.audio_dir / "birdnet_segments.csv")
        idx_df = self._read_csv_optional(self.audio_dir / "audio_embedding_index.csv")
        sens_df = self._read_csv_optional(self.audio_dir / "audio_hdbscan_sensitivity.csv")
        sim_df = self._read_csv_optional(self.audio_dir / "audio_similarity_matrix.csv")

        self.audio_segments_df = seg_df
        self.audio_similarity_df = sim_df

        sensitivity_consistent: bool | None = None
        if sens_df is not None and len(sens_df) > 0:
            self.hdbscan_sensitivity = sens_df.to_dict(orient="records")
            if {"n_clusters", "n_outliers"}.issubset(sens_df.columns):
                sensitivity_consistent = bool(
                    sens_df["n_clusters"].nunique() == 1 and sens_df["n_outliers"].nunique() == 1
                )

        # Validate audio embedding file referenced by index (BirdNET fallback or Perch v2)
        audio_emb_path = self.audio_dir / "birdnet_embeddings.npy"
        if idx_df is not None and "embedding_file" in idx_df.columns and len(idx_df) > 0:
            candidate = _opt_str(idx_df["embedding_file"].iloc[0])
            if candidate:
                audio_emb_path = self.project_root / candidate

        audio_emb_arr, self.audio_embedding_status = self._validate_embeddings(
            audio_emb_path, idx_df, "filename", "audio"
        )
        # Keep quick lookup dicts keyed strictly by filename
        meta_map = (
            {str(r["filename"]): r for r in meta_df.to_dict(orient="records")}
            if meta_df is not None and "filename" in meta_df.columns
            else {}
        )
        qual_map = (
            {str(r["filename"]): r for r in qual_df.to_dict(orient="records")}
            if qual_df is not None and "filename" in qual_df.columns
            else {}
        )
        bnet_map = (
            {str(r["filename"]): r for r in bnet_df.to_dict(orient="records")}
            if bnet_df is not None and "filename" in bnet_df.columns
            else {}
        )
        idx_map = (
            {str(r["filename"]): r for r in idx_df.to_dict(orient="records")}
            if idx_df is not None and "filename" in idx_df.columns
            else {}
        )
        seg_counts: dict[str, int] = {}
        seg_species_counts: dict[str, int] = {}
        if seg_df is not None and "filename" in seg_df.columns:
            seg_counts = seg_df.groupby("filename").size().to_dict()
            if "species_name" in seg_df.columns:
                seg_species_counts = seg_df.groupby("filename")["species_name"].nunique().to_dict()

        if queue_df is None:
            return []

        records: list[EvidenceRecord] = []
        species_counts = queue_df["primary_label"].value_counts().to_dict() if "primary_label" in queue_df.columns else {}

        for row in queue_df.to_dict(orient="records"):
            filename = _opt_str(row.get("filename")) or ""
            primary_label = _opt_str(row.get("primary_label")) or "unknown"
            obs_id = _derive_audio_obs_id(primary_label, filename)

            meta = meta_map.get(filename, {})
            qual = qual_map.get(filename, {})
            bnet = bnet_map.get(filename, {})
            eidx = idx_map.get(filename, {})

            missing: list[str] = []
            issues: list[str] = []

            if not is_valid_observation_id(obs_id):
                issues.append(f"invalid_observation_id:{obs_id}")
            if not meta:
                missing.append("audio_metadata_row_missing")
            if not qual:
                missing.append("audio_quality_report_row_missing")
            if not bnet:
                missing.append("birdnet_results_row_missing")
            if not eidx:
                missing.append("audio_embedding_index_row_missing")
            if not self.audio_embedding_status.get("available"):
                issues.extend(self.audio_embedding_status.get("issues", []))
                missing.append("audio_embeddings_unavailable_or_invalid")

            is_perch = _opt_bool(row.get("is_perch"))
            if is_perch is False:
                missing.append("embedding_is_birdnet_fallback_not_perch_v2")

            lat = _opt_float(meta.get("latitude"))
            lon = _opt_float(meta.get("longitude"))
            if lat is None or lon is None:
                missing.append("missing_geolocation")
            missing.append("missing_capture_timestamp")
            missing.append("no_linked_camera_trap_observation")

            rep_status = _opt_str(row.get("ev7_repeatability_status"))
            n_obs_for_species = int(species_counts.get(primary_label, 1))
            if rep_status == "untested_single_recording_per_species" or n_obs_for_species < 2:
                missing.append("repeatability_untested_single_recording")
                repeatable = None
            else:
                repeatable = True  # only if multiple independent recordings actually exist

            proc_status = _opt_str(bnet.get("processing_status"))
            pred_common = _opt_str(row.get("birdnet_prediction")) or _opt_str(bnet.get("predicted_common_name"))
            pred_sci = _opt_str(row.get("birdnet_predicted_scientific")) or _opt_str(bnet.get("predicted_scientific_name"))
            if proc_status == "no_detection_above_threshold" or (pred_common is None and pred_sci is None):
                missing.append("no_birdnet_detection_above_threshold")

            # Use explicit quality_flags/error from audio_quality_report.csv
            q_flags = _opt_str(qual.get("quality_flags"))
            q_err = _opt_str(qual.get("error"))
            if q_err:
                issues.append(f"audio_decode_error:{q_err}")

            # Verify BirdNET segments consistency without modifying predictions
            n_det_csv = _opt_int(row.get("n_detections"))
            n_det_seg = int(seg_counts.get(filename, 0)) if seg_df is not None else None
            if n_det_csv is not None and n_det_seg is not None and n_det_csv != n_det_seg:
                issues.append(f"segment_count_mismatch:summary={n_det_csv}_vs_segments={n_det_seg}")

            # Audio embedding row check
            emb_row = _opt_int(row.get("embedding_row"))
            if emb_row is not None and audio_emb_arr is not None:
                if emb_row < 0 or emb_row >= audio_emb_arr.shape[0]:
                    issues.append(f"embedding_row_out_of_bounds:{emb_row}")

            # Determine known-species similarity availability (none separately indexed yet)
            missing.append("known_species_reference_index_unavailable")

            rec = EvidenceRecord(
                observation_id=obs_id,
                modality="audio",
                source_dataset="birdclef-2024",
                source_filename=filename,
                source_url_or_ref=_opt_str(meta.get("url")),
                parent_observation_id=None,
                linked_observation_ids=[],
                link_status="unlinked_independent_dataset",
                dataset_context={
                    "primary_label": primary_label,
                    "dataset_label": _opt_str(row.get("dataset_scientific_name")),
                    "dataset_common_name": _opt_str(row.get("dataset_common_name")),
                    "label_is_ground_truth": False,
                    "vocalization_type": _opt_str(meta.get("type")),
                    "rating": _opt_float(meta.get("rating")),
                    "author": _opt_str(meta.get("author")),
                    "license": _opt_str(meta.get("license")),
                    "location": {
                        "latitude": lat,
                        "longitude": lon,
                        "location_id": None,
                    },
                    "capture_timestamp": None,
                },
                quality_evidence={
                    "audio_technically_usable": _opt_bool(row.get("ev1_audio_technically_usable")),
                    "readable": _opt_bool(qual.get("readable")),
                    "format": _opt_str(qual.get("format")),
                    "subtype": _opt_str(qual.get("subtype")),
                    "sample_rate_hz": _opt_int(qual.get("sample_rate_hz")),
                    "channels": _opt_int(qual.get("channels")),
                    "audio_quality_flags": q_flags,
                    "duration_sec": _opt_float(row.get("duration_sec")),
                    "silence_ratio": _opt_float(row.get("silence_ratio")),
                    "peak_amplitude": _opt_float(row.get("peak_amplitude")),
                    "rms_amplitude": _opt_float(qual.get("rms_amplitude")),
                    "clipping_ratio": _opt_float(qual.get("clipping_ratio")),
                    "is_short_lt_3s": _opt_bool(qual.get("is_short_lt_3s")),
                    "is_clipped": _opt_bool(qual.get("is_clipped")),
                    "is_mostly_silent": _opt_bool(qual.get("is_mostly_silent")),
                    "error": q_err,
                    # Image-only fields intentionally null
                    "image_detection_quality": None,
                    "image_detection_category": None,
                    "image_detection_confidence": None,
                },
                model_predictions={
                    "classifier_name": _opt_str(bnet.get("model_name")),
                    "confidence_threshold": _opt_float(bnet.get("confidence_threshold")),
                    "predicted_common_name": pred_common,
                    "predicted_scientific_name": pred_sci,
                    "birdnet_raw_label": _opt_str(bnet.get("birdnet_raw_label")),
                    "confidence": _opt_float(row.get("ev3_birdnet_confidence")),
                    "mean_top_confidence": _opt_float(bnet.get("mean_top_confidence")),
                    "confidence_tier": _opt_str(row.get("birdnet_confidence_tier")),
                    "recognizes_known_species": _opt_bool(row.get("ev2_birdnet_recognizes_known_species")),
                    "n_detections": n_det_csv,
                    "n_unique_predicted_species": _opt_int(bnet.get("n_unique_predicted_species"))
                    or seg_species_counts.get(filename),
                    "top3_predictions": _opt_str(bnet.get("top3_predictions")),
                    "matches_dataset_label": _opt_bool(row.get("birdnet_matches_dataset_label")),
                    "matches_dataset_common": _opt_bool(bnet.get("matches_dataset_common")),
                    "processing_status": proc_status,
                },
                embedding_evidence={
                    "embedding_file": _opt_str(row.get("embedding_file")),
                    "embedding_row": emb_row,
                    "embedding_model": _opt_str(row.get("embedding_model")),
                    "embedding_dim": _opt_int(eidx.get("embedding_dim")),
                    "is_perch": is_perch,
                    "is_l2_normalized": _opt_bool(eidx.get("is_l2_normalized")),
                    "n_segments_pooled": _opt_int(eidx.get("n_segments_pooled")),
                    "known_species_similarity": None,
                    "nearest_neighbor_similarity": _opt_float(row.get("ev4_nearest_neighbor_similarity")),
                    "mean_similarity_to_others": _opt_float(row.get("ev4_mean_similarity_to_others")),
                    "nearest_neighbor_ref": _opt_str(row.get("ev4_nearest_neighbor_file")),
                    "nearest_neighbor_species": _opt_str(row.get("ev4_nearest_neighbor_species")),
                },
                clustering_and_stability={
                    "algorithm": "HDBSCAN" if _opt_int(row.get("ev5_hdbscan_cluster_id")) is not None else None,
                    "cluster_id": _opt_int(row.get("ev5_hdbscan_cluster_id")),
                    "is_outlier": _opt_bool(row.get("ev6_is_hdbscan_outlier")),
                    "cluster_stability_flag": _opt_str(row.get("ev5_cluster_stability_flag")),
                    "sensitivity_consistent": sensitivity_consistent,
                    "sensitivity_runs": len(self.hdbscan_sensitivity),
                },
                repeatability_evidence={
                    "status": rep_status or "not_available",
                    "n_same_species_or_pattern_obs": n_obs_for_species,
                    "repeatable": repeatable,
                },
                noise_and_artefact_evidence={
                    "possible_noise_or_artefact": _opt_bool(row.get("ev8_possible_noise_or_artefact")),
                    "artefact_notes": _opt_str(row.get("ev8_artefact_notes")) or "none",
                },
                source_trace={
                    "audio_investigation_queue": "outputs/audio/audio_investigation_queue.csv",
                    "audio_metadata": "outputs/audio/audio_metadata.csv",
                    "audio_quality_report": "outputs/audio/audio_quality_report.csv",
                    "birdnet_results": "outputs/audio/birdnet_results.csv",
                    "birdnet_segments": "outputs/audio/birdnet_segments.csv",
                    "audio_embedding_index": "outputs/audio/audio_embedding_index.csv",
                    "audio_hdbscan_sensitivity": "outputs/audio/audio_hdbscan_sensitivity.csv",
                    "source_preliminary_verdict": _opt_str(row.get("preliminary_verdict")),
                    "source_investigation_reason": _opt_str(row.get("investigation_reason")),
                },
                missing_or_insufficient_evidence=sorted(set(missing)),
                validation_issues=sorted(set(issues)),
            )
            records.append(rec)

        return records

    def collect_image_records(self) -> list[EvidenceRecord]:
        """Load MegaDetector detection records, image metadata, and optional BioCLIP 2 embeddings."""
        det_df = self._read_csv_optional(self.image_dir / "megadetector_detections.csv")
        img_meta_df = self._read_csv_optional(self.image_dir / "image_metadata.csv")

        bioclip_npy = self.image_dir / "bioclip_embeddings.npy"
        bioclip_idx_path = self.image_dir / "image_embedding_index.csv"
        bioclip_idx_df = (
            pd.read_csv(bioclip_idx_path) if bioclip_idx_path.exists() else None
        )
        if not bioclip_npy.exists() or bioclip_idx_df is None:
            self.bioclip_status = {
                "label": "bioclip",
                "available": False,
                "npy_path": "outputs/images/bioclip_embeddings.npy",
                "index_path": "outputs/images/image_embedding_index.csv",
                "shape": None,
                "dtype": None,
                "all_finite": None,
                "row_count_matches_index": None,
                "contiguous_rows": None,
                "is_l2_normalized": None,
                "model_name": None,
                "model_version": None,
                "issues": ["bioclip_embeddings_not_generated_yet"],
            }
            bioclip_arr = None
        else:
            bioclip_arr, self.bioclip_status = self._validate_embeddings(
                bioclip_npy, bioclip_idx_df, "crop_filename", "bioclip"
            )
            if len(bioclip_idx_df) > 0:
                self.bioclip_status["model_name"] = _opt_str(bioclip_idx_df["model_name"].iloc[0]) if "model_name" in bioclip_idx_df.columns else None
                self.bioclip_status["model_version"] = _opt_str(bioclip_idx_df["model_version"].iloc[0]) if "model_version" in bioclip_idx_df.columns else None

        bioclip_map: dict[str, dict[str, Any]] = {}
        bioclip_nn: dict[str, dict[str, Any]] = {}
        if bioclip_arr is not None and bioclip_idx_df is not None:
            idx_sorted = bioclip_idx_df.sort_values("embedding_row").reset_index(drop=True)
            nn_idx, nn_sim, mean_sim = self._compute_cosine_nn(bioclip_arr)
            crop_keys = [str(x) for x in idx_sorted["crop_filename"].tolist()]
            for i, row in enumerate(idx_sorted.to_dict(orient="records")):
                ck = str(row["crop_filename"])
                bioclip_map[ck] = row
                if nn_idx[i] >= 0:
                    bioclip_nn[ck] = {
                        "nearest_neighbor_similarity": round(float(nn_sim[i]), 4),
                        "mean_similarity_to_others": round(float(mean_sim[i]), 4),
                        "nearest_neighbor_ref": crop_keys[int(nn_idx[i])],
                    }

        meta_map = (
            {str(r["image_filename"]): r for r in img_meta_df.to_dict(orient="records")}
            if img_meta_df is not None and "image_filename" in img_meta_df.columns
            else {}
        )

        if det_df is None:
            return []

        records: list[EvidenceRecord] = []
        # Count distinct images per camera location and label for honest context
        loc_counts: dict[str, int] = {}
        if img_meta_df is not None and "location_id" in img_meta_df.columns:
            loc_counts = img_meta_df["location_id"].astype(str).value_counts().to_dict()
        seq_counts: dict[str, int] = {}
        if img_meta_df is not None and "seq_id" in img_meta_df.columns:
            seq_counts = img_meta_df["seq_id"].astype(str).value_counts().to_dict()
        label_img_counts: dict[str, int] = {}
        if img_meta_df is not None and "dataset_species_label" in img_meta_df.columns:
            label_img_counts = img_meta_df["dataset_species_label"].astype(str).value_counts().to_dict()

        for row in det_df.to_dict(orient="records"):
            obs_id = _opt_str(row.get("observation_id")) or ""
            parent_id = _opt_str(row.get("parent_image_observation_id"))
            img_filename = _opt_str(row.get("image_filename")) or ""
            crop_filename = _opt_str(row.get("crop_filename"))
            im_meta = meta_map.get(img_filename, {})

            missing: list[str] = []
            issues: list[str] = []

            if not is_valid_observation_id(obs_id):
                issues.append(f"invalid_observation_id:{obs_id}")
            if not im_meta:
                missing.append("image_metadata_row_missing")

            lat = _opt_float(row.get("latitude"))
            lon = _opt_float(row.get("longitude"))
            loc_id = _opt_str(row.get("location_id"))
            ts = _opt_str(row.get("capture_timestamp"))
            if lat is None or lon is None:
                missing.append("missing_geolocation")
            if ts is None:
                missing.append("missing_capture_timestamp")
            if loc_id is None:
                missing.append("missing_location_id")

            category = _opt_str(row.get("detection_category"))
            det_conf = _opt_float(row.get("detection_confidence"))
            proc_status = _opt_str(row.get("processing_status"))
            det_err = _opt_str(row.get("error"))
            if det_err:
                issues.append(f"image_detection_error:{det_err}")

            img_w = _opt_int(row.get("image_width"))
            img_h = _opt_int(row.get("image_height"))
            bx = _opt_float(row.get("bbox_x"))
            by = _opt_float(row.get("bbox_y"))
            bw = _opt_float(row.get("bbox_w"))
            bh = _opt_float(row.get("bbox_h"))

            bbox_valid: bool | None = None
            if all(v is not None for v in (bx, by, bw, bh)):
                bbox_valid = bool(
                    0.0 <= bx <= 1.0
                    and 0.0 <= by <= 1.0
                    and 0.0 < bw <= 1.0
                    and 0.0 < bh <= 1.0
                    and bx + bw <= 1.0 + 1e-5
                    and by + bh <= 1.0 + 1e-5
                )
                if not bbox_valid:
                    issues.append("invalid_bbox_bounds")

            # Crop existence check (non-destructive)
            crop_exists: bool | None = None
            if crop_filename:
                crop_exists = (self.project_root / crop_filename).exists()
                if not crop_exists:
                    missing.append("crop_file_not_present_on_disk")

            # BioCLIP 2 integration (strictly when verified & available)
            bc_row = bioclip_map.get(crop_filename) if crop_filename else None
            bc_nn = bioclip_nn.get(crop_filename, {}) if crop_filename else {}
            if not self.bioclip_status.get("available"):
                missing.append("bioclip_embeddings_not_available")
                if category == "animal":
                    missing.append("image_species_classifier_not_available")
            elif category == "animal" and bc_row is None:
                missing.append("crop_missing_from_bioclip_index")

            missing.append("no_linked_audio_observation")

            # Count independent observations across distinct images for the dataset label
            ds_label = _opt_str(row.get("dataset_species_label"))
            n_label_imgs = int(label_img_counts.get(ds_label, 0)) if ds_label else 0
            seq_id = _opt_str(im_meta.get("seq_id"))
            n_seq_imgs = int(seq_counts.get(seq_id, 1)) if seq_id else 1

            # Determine detection quality descriptor honestly
            if proc_status == "error":
                det_quality = "error"
            elif proc_status == "no_detection" or category == "empty":
                det_quality = "no_detection"
            elif det_conf is not None and det_conf >= 0.70:
                det_quality = "high"
            elif det_conf is not None and det_conf >= 0.40:
                det_quality = "moderate"
            elif det_conf is not None:
                det_quality = "low"
            else:
                det_quality = "unknown"

            # Flag possible artefact/non-biological cues
            artefact_notes: list[str] = []
            if category in {"person", "vehicle", "empty"}:
                artefact_notes.append(f"non_wildlife_or_empty:{category}")
            if det_conf is not None and category == "animal" and det_conf < 0.40:
                artefact_notes.append("low_confidence_animal_detection")
            if ds_label == "empty" and category != "empty":
                artefact_notes.append("dataset_label_empty_vs_model_detection")
            if ds_label not in {None, "empty", "car"} and category == "empty":
                artefact_notes.append("dataset_label_animal_vs_no_detection")

            rec = EvidenceRecord(
                observation_id=obs_id,
                modality="image",
                source_dataset=_opt_str(row.get("source_dataset")) or "cct20",
                source_filename=crop_filename or img_filename,
                source_url_or_ref=_opt_str(im_meta.get("source_url")),
                parent_observation_id=parent_id,
                linked_observation_ids=[],
                link_status="unlinked_independent_dataset",
                dataset_context={
                    "image_filename": img_filename,
                    "crop_filename": crop_filename,
                    "detection_index": _opt_int(row.get("detection_index")),
                    "dataset_label": ds_label,
                    "dataset_common_name": ds_label,
                    "label_is_ground_truth": False,
                    "seq_id": seq_id,
                    "frame_num": _opt_int(im_meta.get("frame_num")),
                    "rights_holder": _opt_str(im_meta.get("rights_holder")),
                    "location": {
                        "latitude": lat,
                        "longitude": lon,
                        "location_id": loc_id,
                    },
                    "capture_timestamp": ts,
                    "n_images_at_location": int(loc_counts.get(loc_id, 0)) if loc_id else 0,
                },
                quality_evidence={
                    "audio_technically_usable": None,
                    "audio_quality_flags": None,
                    "duration_sec": None,
                    "silence_ratio": None,
                    "peak_amplitude": None,
                    "image_detection_quality": det_quality,
                    "image_detection_category": category,
                    "image_detection_confidence": det_conf,
                    "image_width": img_w,
                    "image_height": img_h,
                    "bbox_x": bx,
                    "bbox_y": by,
                    "bbox_w": bw,
                    "bbox_h": bh,
                    "bbox_valid": bbox_valid,
                    "crop_exists_on_disk": crop_exists,
                    "sha256_unchanged": _opt_bool(im_meta.get("sha256_unchanged")),
                    "n_detections_in_image": _opt_int(im_meta.get("n_detections")),
                    "n_animal_detections_in_image": _opt_int(im_meta.get("n_animal_detections")),
                    "error": det_err,
                },
                model_predictions={
                    "classifier_name": _opt_str(row.get("detector_model")),
                    "is_species_classifier": False,
                    "detection_category": category,
                    "detection_confidence": det_conf,
                    # Species prediction stays null until BioCLIP 2 zero-shot / classifier runs
                    "predicted_common_name": _opt_str(bc_row.get("top_taxonomic_prediction")) if bc_row else None,
                    "predicted_scientific_name": _opt_str(bc_row.get("top_taxonomic_prediction")) if bc_row else None,
                    "confidence": _opt_float(bc_row.get("top_prediction_confidence")) if bc_row else None,
                    "confidence_tier": None,
                    "matches_dataset_label": None,
                    "processing_status": proc_status,
                },
                embedding_evidence={
                    "embedding_file": "outputs/images/bioclip_embeddings.npy" if bc_row else None,
                    "embedding_row": _opt_int(bc_row.get("embedding_row")) if bc_row else None,
                    "embedding_model": _opt_str(bc_row.get("model_name")) if bc_row else None,
                    "embedding_model_version": _opt_str(bc_row.get("model_version")) if bc_row else None,
                    "embedding_dim": _opt_int(bc_row.get("embedding_dim")) if bc_row else None,
                    "is_perch": None,
                    "is_l2_normalized": _opt_bool(bc_row.get("is_l2_normalized")) if bc_row else None,
                    "known_species_similarity": None,
                    "nearest_neighbor_similarity": bc_nn.get("nearest_neighbor_similarity"),
                    "mean_similarity_to_others": bc_nn.get("mean_similarity_to_others"),
                    "nearest_neighbor_ref": bc_nn.get("nearest_neighbor_ref"),
                    "nearest_neighbor_species": None,
                },
                clustering_and_stability={
                    "algorithm": None,
                    "cluster_id": None,
                    "is_outlier": None,
                    "cluster_stability_flag": "not_available",
                    "sensitivity_consistent": None,
                    "sensitivity_runs": 0,
                },
                repeatability_evidence={
                    "status": "independent_embedding_clustering_not_available",
                    "n_same_species_or_pattern_obs": n_label_imgs,
                    "n_frames_in_sequence": n_seq_imgs,
                    "repeatable": None,
                },
                noise_and_artefact_evidence={
                    "possible_noise_or_artefact": len(artefact_notes) > 0,
                    "artefact_notes": ";".join(artefact_notes) if artefact_notes else "none",
                },
                source_trace={
                    "megadetector_detections": "outputs/images/megadetector_detections.csv",
                    "image_metadata": "outputs/images/image_metadata.csv",
                    "image_embedding_index": "outputs/images/image_embedding_index.csv" if bc_row else None,
                },
                missing_or_insufficient_evidence=sorted(set(missing)),
                validation_issues=sorted(set(issues)),
            )
            records.append(rec)

        return records

    def collect_all(self) -> list[EvidenceRecord]:
        """Collect all audio and image evidence records independently (zero fabricated links)."""
        self.data_warnings = []
        audio_records = self.collect_audio_records()
        image_records = self.collect_image_records()
        return audio_records + image_records

    def get_system_status(self, records: list[EvidenceRecord]) -> dict[str, Any]:
        """Summarize real pipeline readiness and data availability for dashboard & reports."""
        audio_recs = [r for r in records if r.modality == "audio"]
        image_recs = [r for r in records if r.modality == "image"]
        return {
            "audio_observations": len(audio_recs),
            "image_observations": len(image_recs),
            "total_observations": len(records),
            "cross_modal_links": sum(len(r.linked_observation_ids) for r in records),
            "audio_embedding_status": self.audio_embedding_status,
            "audio_embedding_is_perch": bool(
                any(r.embedding_evidence.get("is_perch") is True for r in audio_recs)
            ),
            "bioclip_status": self.bioclip_status,
            "hdbscan_sensitivity": self.hdbscan_sensitivity,
            "data_warnings": self.data_warnings,
            "validation_issue_count": sum(len(r.validation_issues) for r in records),
        }


def collect_project_evidence(project_root: Path | str = ".") -> tuple[list[EvidenceRecord], dict[str, Any]]:
    """Convenience helper returning (records, system_status)."""
    collector = EvidenceCollector(project_root)
    records = collector.collect_all()
    return records, collector.get_system_status(records)
