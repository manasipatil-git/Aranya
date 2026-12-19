"""Six modular falsification tests for ARANYA's Central Falsification Engine.

Each test returns a FalsificationTestResult with status in:
  {"passed", "failed", "inconclusive", "not_available"}

Semantics (consistent across all 6 tests):
- passed:        Evidence clearly satisfies this check.
- failed:        Evidence clearly violates this check (e.g., unusable signal, non-wildlife trigger, unstable cluster).
- inconclusive:  Mixed, borderline, low-confidence, or contradictory evidence.
- not_available: Required upstream evidence does not exist yet (NEVER treated as failed).
"""

from __future__ import annotations

from .models import (
    STATUS_FAILED,
    STATUS_INCONCLUSIVE,
    STATUS_NOT_AVAILABLE,
    STATUS_PASSED,
    EvidenceRecord,
    FalsificationTestResult,
)

# Thresholds used strictly for transparent screening rules (not composite scores)
AUDIO_MIN_USABLE_SEC = 1.0
AUDIO_SHORT_WARN_SEC = 6.0
AUDIO_HIGH_SILENCE_RATIO = 0.40
AUDIO_QUIET_PEAK = 0.10
AUDIO_CONF_HIGH = 0.70
AUDIO_CONF_MOD = 0.40

IMAGE_CONF_HIGH = 0.70
IMAGE_CONF_MOD = 0.40

# Western Ghats broad bounding box used only when real coordinates are available
WG_LAT_RANGE = (8.0, 20.5)
WG_LON_RANGE = (72.5, 78.5)


def test_signal_quality(record: EvidenceRecord) -> FalsificationTestResult:
    """Test 1: Signal Quality (audio usability/duration OR image detection reliability)."""
    q = record.quality_evidence
    if record.modality == "audio":
        usable = q.get("audio_technically_usable")
        readable = q.get("readable")
        dur = q.get("duration_sec")
        flags = q.get("audio_quality_flags")
        err = q.get("error")
        sil = q.get("silence_ratio")
        peak = q.get("peak_amplitude")
        examined = {
            "audio_technically_usable": usable,
            "readable": readable,
            "duration_sec": dur,
            "sample_rate_hz": q.get("sample_rate_hz"),
            "channels": q.get("channels"),
            "silence_ratio": sil,
            "peak_amplitude": peak,
            "quality_flags": flags,
            "error": err,
        }
        lims = ["Automated amplitude/silence metrics do not measure biological call SNR directly."]
        if usable is None and readable is None:
            return FalsificationTestResult(
                test_name="signal_quality",
                status=STATUS_NOT_AVAILABLE,
                evidence_examined=examined,
                explanation="Audio quality report metrics are missing for this observation.",
                data_limitations=lims + ["audio_quality_report_missing"],
            )
        if err or readable is False or usable is False or (dur is not None and dur < AUDIO_MIN_USABLE_SEC):
            return FalsificationTestResult(
                test_name="signal_quality",
                status=STATUS_FAILED,
                evidence_examined=examined,
                explanation="Recording failed technical usability checks (unreadable, decode error, or too short).",
                data_limitations=lims,
            )
        warnings = []
        if dur is not None and dur < AUDIO_SHORT_WARN_SEC:
            warnings.append(f"short clip ({dur:.2f}s < {AUDIO_SHORT_WARN_SEC:.0f}s)")
        if sil is not None and sil > AUDIO_HIGH_SILENCE_RATIO:
            warnings.append(f"high silence ({sil * 100:.1f}%)")
        if peak is not None and peak < AUDIO_QUIET_PEAK:
            warnings.append(f"quiet peak ({peak:.3f})")
        if flags and flags != "ok":
            warnings.append(f"quality flag: {flags}")
        if warnings:
            return FalsificationTestResult(
                test_name="signal_quality",
                status=STATUS_INCONCLUSIVE,
                evidence_examined=examined,
                explanation=f"Audio is technically readable/usable, with quality cautions: {'; '.join(warnings)}.",
                data_limitations=lims,
            )
        return FalsificationTestResult(
            test_name="signal_quality",
            status=STATUS_PASSED,
            evidence_examined=examined,
            explanation=(
                f"Audio is readable and usable ({dur:.2f}s, {q.get('sample_rate_hz')} Hz mono, no major quality cautions)."
                if dur is not None
                else "Audio is readable and passed technical usability checks."
            ),
            data_limitations=lims,
        )

    # Image modality
    cat = q.get("image_detection_category")
    conf = q.get("image_detection_confidence")
    bbox_valid = q.get("bbox_valid")
    proc_status = record.model_predictions.get("processing_status")
    err = q.get("error")
    examined = {
        "processing_status": proc_status,
        "detection_category": cat,
        "detection_confidence": conf,
        "image_width": q.get("image_width"),
        "image_height": q.get("image_height"),
        "bbox_valid": bbox_valid,
        "crop_exists_on_disk": q.get("crop_exists_on_disk"),
        "error": err,
    }
    lims = [
        "Image blur, occlusion, and night-IR illumination metrics are not yet computed.",
        "MegaDetector confidence reflects object detection reliability, not species identity.",
    ]
    if proc_status == "error" or err:
        return FalsificationTestResult(
            test_name="signal_quality",
            status=STATUS_FAILED,
            evidence_examined=examined,
            explanation=f"Image detection failed with processing error: {err or 'unknown error'}.",
            data_limitations=lims,
        )
    if proc_status is None and cat is None:
        return FalsificationTestResult(
            test_name="signal_quality",
            status=STATUS_NOT_AVAILABLE,
            evidence_examined=examined,
            explanation="MegaDetector detection output is unavailable for this image record.",
            data_limitations=lims + ["detection_output_missing"],
        )
    if proc_status == "no_detection" or cat == "empty":
        return FalsificationTestResult(
            test_name="signal_quality",
            status=STATUS_FAILED,
            evidence_examined=examined,
            explanation="No object was detected above MegaDetector's threshold (empty/no_detection).",
            data_limitations=lims + ["missed_detection_possible_at_conf_0.20"],
        )
    if bbox_valid is False:
        return FalsificationTestResult(
            test_name="signal_quality",
            status=STATUS_FAILED,
            evidence_examined=examined,
            explanation="Detection bounding box failed boundary validation.",
            data_limitations=lims,
        )
    if conf is None:
        return FalsificationTestResult(
            test_name="signal_quality",
            status=STATUS_INCONCLUSIVE,
            evidence_examined=examined,
            explanation="Detection category is present, but confidence score is missing.",
            data_limitations=lims + ["image_detection_confidence_missing"],
        )
    if conf < IMAGE_CONF_MOD:
        return FalsificationTestResult(
            test_name="signal_quality",
            status=STATUS_INCONCLUSIVE,
            evidence_examined=examined,
            explanation=f"Low MegaDetector detection confidence ({conf:.4f} < {IMAGE_CONF_MOD:.2f}); object presence needs visual check.",
            data_limitations=lims,
        )
    if conf < IMAGE_CONF_HIGH:
        return FalsificationTestResult(
            test_name="signal_quality",
            status=STATUS_INCONCLUSIVE,
            evidence_examined=examined,
            explanation=f"Moderate MegaDetector detection confidence ({conf:.4f}); reliable enough for screening but verify crop visually.",
            data_limitations=lims,
        )
    return FalsificationTestResult(
        test_name="signal_quality",
        status=STATUS_PASSED,
        evidence_examined=examined,
        explanation=f"Strong MegaDetector detection ({cat}, conf={conf:.4f}) with valid bounding box.",
        data_limitations=lims,
    )


def test_known_species(record: EvidenceRecord) -> FalsificationTestResult:
    """Test 2: Known-Species Explanation (BirdNET / embeddings / BioCLIP when available)."""
    mp = record.model_predictions
    emb = record.embedding_evidence
    ds_label = record.dataset_context.get("dataset_label")
    ds_common = record.dataset_context.get("dataset_common_name")

    if record.modality == "audio":
        pred_common = mp.get("predicted_common_name")
        pred_sci = mp.get("predicted_scientific_name")
        conf = mp.get("confidence")
        matches_label = mp.get("matches_dataset_label")
        proc_status = mp.get("processing_status")
        nn_sim = emb.get("nearest_neighbor_similarity")
        known_sim = emb.get("known_species_similarity")
        is_perch = emb.get("is_perch")
        examined = {
            "classifier_name": mp.get("classifier_name"),
            "processing_status": proc_status,
            "predicted_common_name": pred_common,
            "predicted_scientific_name": pred_sci,
            "birdnet_confidence": conf,
            "dataset_scientific_name": ds_label,
            "dataset_common_name": ds_common,
            "matches_dataset_label": matches_label,
            "embedding_model": emb.get("embedding_model"),
            "is_perch": is_perch,
            "nearest_neighbor_similarity": nn_sim,
            "known_species_similarity": known_sim,
        }
        lims = [
            "Dataset labels (BirdCLEF/Xeno-canto) are not independent scientific ground truth.",
            "No separate known-species embedding reference bank is indexed yet.",
        ]
        if is_perch is False:
            lims.append("Audio embeddings are BirdNET v2.4 fallback (is_perch=False), not Google Perch v2.")

        if proc_status is None and pred_common is None and conf is None:
            return FalsificationTestResult(
                test_name="known_species",
                status=STATUS_NOT_AVAILABLE,
                evidence_examined=examined,
                explanation="BirdNET prediction record is missing for this recording.",
                data_limitations=lims + ["birdnet_results_missing"],
            )
        if proc_status == "no_detection_above_threshold" or (pred_common is None and pred_sci is None):
            return FalsificationTestResult(
                test_name="known_species",
                status=STATUS_INCONCLUSIVE,
                evidence_examined=examined,
                explanation=(
                    "BirdNET produced no species detection above threshold. "
                    "Absence of a detection does NOT confirm an unknown species (may reflect short clip, distance, or model coverage)."
                ),
                data_limitations=lims + ["no_birdnet_detection_above_threshold"],
            )
        if conf is not None and conf >= AUDIO_CONF_MOD and matches_label is True:
            return FalsificationTestResult(
                test_name="known_species",
                status=STATUS_PASSED,
                evidence_examined=examined,
                explanation=(
                    f"BirdNET predicted {pred_common} ({conf:.4f}), matching dataset label {ds_common}; "
                    f"observation is well explained by a known species."
                ),
                data_limitations=lims,
            )
        if conf is not None and conf >= AUDIO_CONF_MOD and matches_label is False:
            return FalsificationTestResult(
                test_name="known_species",
                status=STATUS_INCONCLUSIVE,
                evidence_examined=examined,
                explanation=(
                    f"Contradiction: BirdNET predicted {pred_common} ({conf:.4f}), disagreeing with "
                    f"dataset label {ds_common}. Could reflect background species or misclassification — not an unknown species."
                ),
                data_limitations=lims,
            )
        return FalsificationTestResult(
            test_name="known_species",
            status=STATUS_INCONCLUSIVE,
            evidence_examined=examined,
            explanation=(
                f"Low-confidence BirdNET prediction ({pred_common}, conf={conf:.4f}); insufficient to confirm or rule out a known species."
                if conf is not None
                else "BirdNET confidence score is missing."
            ),
            data_limitations=lims,
        )

    # Image modality: strictly separate MegaDetector detection from BioCLIP species identity!
    cat = record.quality_evidence.get("image_detection_category")
    bc_model = emb.get("embedding_model")
    bc_nn = emb.get("nearest_neighbor_similarity")
    bc_pred = mp.get("predicted_common_name")
    bc_conf = mp.get("confidence")
    examined = {
        "detector_model": mp.get("classifier_name"),
        "is_species_classifier": False,
        "detection_category": cat,
        "dataset_label": ds_label,
        "bioclip_embedding_model": bc_model,
        "bioclip_nearest_neighbor_similarity": bc_nn,
        "bioclip_top_prediction": bc_pred,
        "bioclip_top_confidence": bc_conf,
    }
    lims = [
        "MegaDetector detects animal/person/vehicle presence only — it cannot identify species.",
        "CCT20 dataset labels are treated as metadata context, not verified ground truth.",
    ]
    if cat in {"person", "vehicle", "empty"}:
        return FalsificationTestResult(
            test_name="known_species",
            status=STATUS_NOT_AVAILABLE,
            evidence_examined=examined,
            explanation=f"Known wildlife species check is not applicable because detection category is '{cat}'.",
            data_limitations=lims,
        )
    if bc_model is None:
        return FalsificationTestResult(
            test_name="known_species",
            status=STATUS_NOT_AVAILABLE,
            evidence_examined=examined,
            explanation=(
                "BioCLIP 2 image embeddings are not available yet (Person 3 pending). "
                "MegaDetector alone cannot determine whether this animal is a known or unusual species."
            ),
            data_limitations=lims + ["bioclip_embeddings_not_available"],
        )
    if bc_pred is not None and bc_conf is not None and bc_conf >= IMAGE_CONF_HIGH:
        return FalsificationTestResult(
            test_name="known_species",
            status=STATUS_PASSED,
            evidence_examined=examined,
            explanation=f"BioCLIP taxonomic prediction ({bc_pred}, conf={bc_conf:.4f}) supports a known species.",
            data_limitations=lims,
        )
    return FalsificationTestResult(
        test_name="known_species",
        status=STATUS_INCONCLUSIVE,
        evidence_examined=examined,
        explanation=(
            f"BioCLIP embeddings are available (nearest-neighbor cosine sim={bc_nn}), "
            "but similarity alone cannot establish or rule out species identity."
        ),
        data_limitations=lims + ["no_verified_taxonomic_reference_bank"],
    )


def test_noise_and_artefact(record: EvidenceRecord) -> FalsificationTestResult:
    """Test 3: Noise, Recording Artefacts, and Non-Biological Detections."""
    na = record.noise_and_artefact_evidence
    q = record.quality_evidence
    possible = na.get("possible_noise_or_artefact")
    notes = na.get("artefact_notes") or "none"

    if record.modality == "audio":
        examined = {
            "audio_technically_usable": q.get("audio_technically_usable"),
            "is_clipped": q.get("is_clipped"),
            "clipping_ratio": q.get("clipping_ratio"),
            "is_mostly_silent": q.get("is_mostly_silent"),
            "silence_ratio": q.get("silence_ratio"),
            "peak_amplitude": q.get("peak_amplitude"),
            "duration_sec": q.get("duration_sec"),
            "possible_noise_or_artefact": possible,
            "artefact_notes": notes,
        }
        lims = ["Automated checks detect clipping/silence/level/duration flags, not wind, rain, or insect noise."]
        if q.get("audio_technically_usable") is False or q.get("is_clipped") is True or q.get("is_mostly_silent") is True:
            return FalsificationTestResult(
                test_name="noise_and_artefact",
                status=STATUS_FAILED,
                evidence_examined=examined,
                explanation=f"Major recording quality/artefact issue detected ({notes}).",
                data_limitations=lims,
            )
        if possible is True and notes != "none":
            return FalsificationTestResult(
                test_name="noise_and_artefact",
                status=STATUS_INCONCLUSIVE,
                evidence_examined=examined,
                explanation=f"Minor artefact/quality cautions flagged ({notes}); recording remains usable but inspect spectrogram if escalated.",
                data_limitations=lims,
            )
        return FalsificationTestResult(
            test_name="noise_and_artefact",
            status=STATUS_PASSED,
            evidence_examined=examined,
            explanation="No technical clipping, silence, or duration artefacts detected.",
            data_limitations=lims,
        )

    # Image modality
    cat = q.get("image_detection_category")
    conf = q.get("image_detection_confidence")
    ds_label = record.dataset_context.get("dataset_label")
    examined = {
        "detection_category": cat,
        "detection_confidence": conf,
        "dataset_label": ds_label,
        "artefact_notes": notes,
    }
    lims = ["Empty/false-positive camera-trap triggers cannot be definitively separated from faint animals without human visual review."]
    if cat in {"person", "vehicle"}:
        return FalsificationTestResult(
            test_name="noise_and_artefact",
            status=STATUS_FAILED,
            evidence_examined=examined,
            explanation=f"Non-wildlife detection ('{cat}', conf={conf}) explains this camera-trap trigger.",
            data_limitations=lims,
        )
    if cat == "empty" and ds_label == "empty":
        return FalsificationTestResult(
            test_name="noise_and_artefact",
            status=STATUS_FAILED,
            evidence_examined=examined,
            explanation="Both dataset label and MegaDetector agree the frame is empty (non-biological/blank trigger).",
            data_limitations=lims,
        )
    if cat == "empty" and ds_label not in {None, "empty", "car"}:
        return FalsificationTestResult(
            test_name="noise_and_artefact",
            status=STATUS_INCONCLUSIVE,
            evidence_examined=examined,
            explanation=(
                f"Contradiction: MegaDetector found no object above threshold, but CCT20 label is '{ds_label}'. "
                "Possible missed animal (low light/occlusion) rather than confirmed artefact."
            ),
            data_limitations=lims,
        )
    if cat == "animal" and ds_label == "empty":
        return FalsificationTestResult(
            test_name="noise_and_artefact",
            status=STATUS_INCONCLUSIVE,
            evidence_examined=examined,
            explanation=(
                f"Contradiction: MegaDetector detected 'animal' (conf={conf}) in an image labeled 'empty'. "
                "Could be a false positive (vegetation/shadow) OR an animal missed by the original labeler."
            ),
            data_limitations=lims,
        )
    if cat == "animal" and conf is not None and conf < IMAGE_CONF_MOD:
        return FalsificationTestResult(
            test_name="noise_and_artefact",
            status=STATUS_INCONCLUSIVE,
            evidence_examined=examined,
            explanation=f"Low-confidence animal detection ({conf:.4f}); false-positive trigger cannot be ruled out without visual inspection.",
            data_limitations=lims,
        )
    if cat == "animal":
        return FalsificationTestResult(
            test_name="noise_and_artefact",
            status=STATUS_PASSED,
            evidence_examined=examined,
            explanation=f"Detection is biological ('animal', conf={conf:.4f}) with no non-wildlife artefact flag.",
            data_limitations=lims,
        )
    return FalsificationTestResult(
        test_name="noise_and_artefact",
        status=STATUS_NOT_AVAILABLE,
        evidence_examined=examined,
        explanation="Insufficient detection data to evaluate non-biological artefact explanations.",
        data_limitations=lims,
    )


def test_repeatability(record: EvidenceRecord) -> FalsificationTestResult:
    """Test 4: Repeatability across independent observations."""
    rep = record.repeatability_evidence
    n_obs = rep.get("n_same_species_or_pattern_obs")
    status_str = rep.get("status")
    repeatable = rep.get("repeatable")
    examined = {
        "repeatability_status": status_str,
        "n_same_species_or_pattern_obs": n_obs,
        "n_detections_in_single_recording": record.model_predictions.get("n_detections"),
        "n_frames_in_sequence": rep.get("n_frames_in_sequence"),
        "repeatable": repeatable,
    }
    lims = [
        "Multiple segment detections within a single recording are NOT independent repeatability.",
        "Multiple frames from the same burst sequence (seq_id) are NOT independent encounters.",
    ]
    if record.modality == "audio":
        if status_str == "untested_single_recording_per_species" or (n_obs is not None and n_obs < 2):
            return FalsificationTestResult(
                test_name="repeatability",
                status=STATUS_NOT_AVAILABLE,
                evidence_examined=examined,
                explanation=(
                    "Only 1 recording exists per species in the current sample; independent repeatability cannot be evaluated."
                ),
                data_limitations=lims + ["requires_multiple_independent_recordings"],
            )
        if repeatable is True:
            return FalsificationTestResult(
                test_name="repeatability",
                status=STATUS_PASSED,
                evidence_examined=examined,
                explanation=f"Supported by {n_obs} recordings for this label in the dataset.",
                data_limitations=lims,
            )
        return FalsificationTestResult(
            test_name="repeatability",
            status=STATUS_INCONCLUSIVE,
            evidence_examined=examined,
            explanation="Multiple records exist, but independent cross-recording repeatability has not been verified.",
            data_limitations=lims,
        )

    # Image modality
    if record.embedding_evidence.get("embedding_model") is None:
        return FalsificationTestResult(
            test_name="repeatability",
            status=STATUS_NOT_AVAILABLE,
            evidence_examined=examined,
            explanation=(
                "Cannot assess visual repeatability of an unusual pattern because BioCLIP 2 embeddings are not yet available "
                "(dataset-label image counts alone do not verify visual similarity)."
            ),
            data_limitations=lims + ["bioclip_embeddings_not_available"],
        )
    return FalsificationTestResult(
        test_name="repeatability",
        status=STATUS_INCONCLUSIVE,
        evidence_examined=examined,
        explanation=(
            f"BioCLIP embeddings are present ({n_obs} images share dataset label), "
            "but independent cross-location recurrence clustering has not yet been evaluated."
        ),
        data_limitations=lims,
    )


def test_cluster_stability(record: EvidenceRecord) -> FalsificationTestResult:
    """Test 5: HDBSCAN Cluster Stability across parameter sensitivity runs."""
    cl = record.clustering_and_stability
    alg = cl.get("algorithm")
    cid = cl.get("cluster_id")
    is_outlier = cl.get("is_outlier")
    flag = cl.get("cluster_stability_flag")
    consistent = cl.get("sensitivity_consistent")
    n_runs = cl.get("sensitivity_runs")

    examined = {
        "algorithm": alg,
        "cluster_id": cid,
        "is_outlier": is_outlier,
        "cluster_stability_flag": flag,
        "sensitivity_consistent": consistent,
        "sensitivity_runs": n_runs,
    }
    lims = [
        "HDBSCAN outliers are NOT automatically unknown species — unique known species often appear as outliers when N=1 per species.",
    ]
    if alg is None or cid is None:
        return FalsificationTestResult(
            test_name="cluster_stability",
            status=STATUS_NOT_AVAILABLE,
            evidence_examined=examined,
            explanation="Clustering has not been executed for this modality yet.",
            data_limitations=lims + ["clustering_not_available_for_modality"],
        )
    if flag == "stable_cluster" and consistent is True:
        return FalsificationTestResult(
            test_name="cluster_stability",
            status=STATUS_PASSED,
            evidence_examined=examined,
            explanation=f"Assigned consistently to HDBSCAN cluster {cid} across {n_runs} parameter configurations.",
            data_limitations=lims,
        )
    if flag == "both_outlier" or is_outlier is True:
        return FalsificationTestResult(
            test_name="cluster_stability",
            status=STATUS_INCONCLUSIVE,
            evidence_examined=examined,
            explanation=(
                f"Consistently labeled HDBSCAN outlier (-1) across {n_runs} parameter settings. "
                "Because the sample has only 1 recording per species, isolation alone does not imply an unknown species."
            ),
            data_limitations=lims,
        )
    if flag in {"unstable_cluster", "unstable_border"} or consistent is False:
        return FalsificationTestResult(
            test_name="cluster_stability",
            status=STATUS_FAILED,
            evidence_examined=examined,
            explanation=f"Cluster membership was unstable across HDBSCAN parameters (flag={flag}).",
            data_limitations=lims,
        )
    return FalsificationTestResult(
        test_name="cluster_stability",
        status=STATUS_INCONCLUSIVE,
        evidence_examined=examined,
        explanation=f"Clustering result available (cluster={cid}, flag={flag}), but parameter stability is incomplete.",
        data_limitations=lims,
    )


def test_ecological_plausibility(record: EvidenceRecord) -> FalsificationTestResult:
    """Test 6: Ecological Plausibility using ONLY real metadata (zero invented range maps)."""
    ctx = record.dataset_context
    loc = ctx.get("location") or {}
    lat = loc.get("latitude")
    lon = loc.get("longitude")
    loc_id = loc.get("location_id")
    ts = ctx.get("capture_timestamp")
    examined = {
        "source_dataset": record.source_dataset,
        "latitude": lat,
        "longitude": lon,
        "location_id": loc_id,
        "capture_timestamp": ts,
        "dataset_label": ctx.get("dataset_label"),
        "birdnet_predicted_scientific": record.model_predictions.get("predicted_scientific_name"),
    }
    lims = [
        "No external species distribution / habitat range database (e.g., eBird/GBIF/IUCN) is connected yet.",
        "Ecological plausibility cannot be verified from coordinates or camera IDs alone.",
    ]
    if record.modality == "audio":
        if lat is None or lon is None:
            return FalsificationTestResult(
                test_name="ecological_plausibility",
                status=STATUS_NOT_AVAILABLE,
                evidence_examined=examined,
                explanation="Geographic coordinates and capture timestamp are missing; ecological context cannot be checked.",
                data_limitations=lims + ["missing_geolocation", "missing_capture_timestamp"],
            )
        in_wg = WG_LAT_RANGE[0] <= lat <= WG_LAT_RANGE[1] and WG_LON_RANGE[0] <= lon <= WG_LON_RANGE[1]
        note = (
            f"Coordinates ({lat:.4f}, {lon:.4f}) lie within the Western Ghats reference region."
            if in_wg
            else f"Coordinates ({lat:.4f}, {lon:.4f}) lie outside the Western Ghats reference box."
        )
        return FalsificationTestResult(
            test_name="ecological_plausibility",
            status=STATUS_INCONCLUSIVE,
            evidence_examined=examined,
            explanation=(
                f"{note} Capture timestamp is missing and no external species range layer is connected, "
                "so seasonal/habitat plausibility remains inconclusive."
            ),
            data_limitations=lims + ["missing_capture_timestamp"],
        )

    # Image modality (CCT20 has location_id and capture_timestamp, NO lat/lon)
    if loc_id is None and ts is None and lat is None:
        return FalsificationTestResult(
            test_name="ecological_plausibility",
            status=STATUS_NOT_AVAILABLE,
            evidence_examined=examined,
            explanation="Location ID, coordinates, and capture timestamp are all missing.",
            data_limitations=lims,
        )
    return FalsificationTestResult(
        test_name="ecological_plausibility",
        status=STATUS_INCONCLUSIVE,
        evidence_examined=examined,
        explanation=(
            f"Camera station '{loc_id}' and timestamp '{ts}' are recorded, but geographic coordinates (lat/lon) "
            "and external species habitat layers are unavailable."
        ),
        data_limitations=lims + ["missing_geolocation"],
    )


def run_all_falsification_tests(record: EvidenceRecord) -> list[FalsificationTestResult]:
    """Execute all 6 falsification tests in canonical order."""
    return [
        test_signal_quality(record),
        test_known_species(record),
        test_noise_and_artefact(record),
        test_repeatability(record),
        test_cluster_stability(record),
        test_ecological_plausibility(record),
    ]
