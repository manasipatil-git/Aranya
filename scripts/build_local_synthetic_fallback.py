"""Track C: Build 1,200 diverse, validated LOCAL synthetic biodiversity investigation examples.

Zero credits, zero uploads, zero external API calls, zero real-ledger contamination.
Every single record is explicitly marked:
  - is_synthetic = true
  - source_type = "local_synthetic_fallback"
  - split = "train_synthetic_only"
  - real_observation_ledger_eligible = false

Strictly avoids all held-out ARENA-001..020 IDs/prompts and real val/test observation IDs.
Uses fictional species, fictional sensor/station IDs, and realistic parameter variations
across all 10 falsification challenge categories (120 rows each = 1,200 unique rows).

Outputs:
- data/adaption/aranya_synthetic_fallback_1200.jsonl
- outputs/adaption/local_synthetic_fallback_validation.json
"""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import random
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
BLUEPRINT_PATH = PROJECT_ROOT / "data" / "adaption" / "synthetic_challenge_blueprint.json"
BENCHMARK_PATH = PROJECT_ROOT / "data" / "adaption" / "aranya_benchmark_heldout.jsonl"
OUT_JSONL = PROJECT_ROOT / "data" / "adaption" / "aranya_synthetic_fallback_1200.jsonl"
OUT_VAL = PROJECT_ROOT / "outputs" / "adaption" / "local_synthetic_fallback_validation.json"

ALLOWED_VERDICTS = {
    "known_species",
    "noise_or_artefact",
    "candidate_biological_pattern",
    "ambiguous_insufficient_evidence",
}

SYSTEM_INSTRUCTION = (
    "You are ARANYA's Scientific Falsification Assistant. Analyze the provided biodiversity "
    "evidence record and actively attempt to disprove unusual claims before escalating. "
    "Return strictly one canonical verdict (known_species, noise_or_artefact, "
    "candidate_biological_pattern, ambiguous_insufficient_evidence), list supporting, "
    "contradicting, and missing evidence, explain your reasoning plainly, and recommend "
    "the next investigation step. Treat missing evidence as not_available (never failed). "
    "Never fabricate cross-modal links, confidence scores, or new-species confirmations."
)

# Strictly fictional taxa & regions so synthetic rows are never mistaken for real field observations
FICTIONAL_BIRDS = [
    ("Sylvia montana-synth", "Cloud-ridge Warbler"),
    ("Turdus shola-synth", "Mist-valley Thrush"),
    ("Picus granite-synth", "Ridgeback Woodpecker"),
    ("Garrulax fern-synth", "Canopy Laughingthrush"),
    ("Raptor crest-synth", "Highland Serpent-Hawk"),
    ("Ninox pine-synth", "Dusk-hollow Boobook"),
    ("Aethopyga moss-synth", "Moss-bloom Sunbird"),
    ("Dicrurus mist-synth", "Valley Fork-tail"),
    ("Coracias cliff-synth", "Crag Roller"),
    ("Cuculus fog-synth", "Fog-season Cuckoo"),
    ("Pericrocotus ember-synth", "Ember Minivet"),
    ("Dendrocitta bark-synth", "Bark-crown Treepie"),
]
FICTIONAL_MAMMALS = [
    "Synth-Civet", "Synth-Marten", "Synth-Badger", "Synth-Wildcat",
    "Synth-Fox", "Synth-Mouse-Deer", "Synth-Squirrel", "Synth-Porcupine",
    "Synth-Mongoose", "Synth-Hare", "Synth-Muntjac", "Synth-Pangolin",
]
FICTIONAL_REGIONS = [
    ("Synth-Sector-Alpha", 11.2, 76.5),
    ("Synth-Sector-Beta", 10.8, 77.1),
    ("Synth-Ridge-North", 12.1, 75.8),
    ("Synth-Basin-East", 9.9, 77.4),
    ("Synth-Valley-West", 11.6, 76.2),
    ("Synth-Plateau-South", 10.4, 76.9),
]
ARTEFACT_TRIGGERS = [
    "swaying fern shadow", "wind-blown leaf", "headlight glare",
    "rain droplet on lens", "passing moth", "morning fog drift",
    "sun-dappled bark", "camera strap motion",
]
AUDIO_NOISE_TYPES = [
    "heavy wind buffeting", "continuous monsoon rain", "cicada chorus",
    "distant road traffic", "microphone handling bump", "digital clipping",
]


def _norm_hash(text: str) -> str:
    return hashlib.sha256(" ".join(text.lower().split()).encode("utf-8")).hexdigest()


def _make_example(
    idx: int,
    rng: random.Random,
    category: str,
) -> dict[str, Any]:
    region_name, lat_b, lon_b = rng.choice(FICTIONAL_REGIONS)
    lat = round(lat_b + rng.uniform(-0.35, 0.35), 4)
    lon = round(lon_b + rng.uniform(-0.35, 0.35), 4)
    station_id = f"SYN-CAM-{rng.randint(10, 99)}"
    rec_id = f"SYN-REC-{idx:04d}"
    b1_sci, b1_com = rng.choice(FICTIONAL_BIRDS)
    b2_sci, b2_com = rng.choice([b for b in FICTIONAL_BIRDS if b[0] != b1_sci])
    mammal = rng.choice(FICTIONAL_MAMMALS)
    mammal2 = rng.choice([m for m in FICTIONAL_MAMMALS if m != mammal])

    supporting: list[str] = []
    contradicting: list[str] = []
    missing: list[str] = []
    modality = "audio"

    if category == "misleading_audio_predictions":
        modality = "audio"
        conf = round(rng.uniform(0.55, 0.91), 4)
        dur = round(rng.uniform(7.5, 42.0), 2)
        bg = rng.choice(AUDIO_NOISE_TYPES)
        ev = {
            "observation_id": f"SYN:AUD:{rec_id}",
            "modality": "audio",
            "is_synthetic": True,
            "dataset_label": b1_com,
            "birdnet_prediction": b2_com,
            "birdnet_confidence": conf,
            "duration_sec": dur,
            "background_note": bg,
            "embedding_is_perch": False,
            "n_independent_recordings": 1,
            "region": region_name,
        }
        verdict = "ambiguous_insufficient_evidence"
        supporting.append(f"Recording is usable ({dur}s) with a strong signal detected.")
        contradicting.append(f"BirdNET predicted '{b2_com}' (conf={conf}), contradicting metadata label '{b1_com}'.")
        contradicting.append(f"Background condition '{bg}' may explain species confusion.")
        missing.extend(["repeatability_untested_single_recording", "perch_v2_embeddings_not_available", "no_linked_camera_trap_observation"])
        explanation = f"High-confidence disagreement between BirdNET ('{b2_com}', {conf}) and dataset label ('{b1_com}') under '{bg}' does not imply an unknown species."
        next_step = "Inspect segment timeline and spectrogram, and collect independent recordings of this taxon."

    elif category == "known_species_clustering_outliers":
        modality = "audio"
        conf = round(rng.uniform(0.82, 0.99), 4)
        nn_sim = round(rng.uniform(0.52, 0.67), 4)
        dur = round(rng.uniform(10.0, 50.0), 2)
        ev = {
            "observation_id": f"SYN:AUD:{rec_id}",
            "modality": "audio",
            "is_synthetic": True,
            "dataset_label": b1_com,
            "birdnet_prediction": b1_com,
            "birdnet_confidence": conf,
            "matches_dataset_label": True,
            "hdbscan_cluster_id": -1,
            "nearest_neighbor_cosine_sim": nn_sim,
            "duration_sec": dur,
            "n_independent_recordings": 1,
            "region": region_name,
            "coordinates": [lat, lon],
        }
        verdict = "known_species"
        supporting.append(f"BirdNET confidently matches dataset label '{b1_com}' (conf={conf}).")
        supporting.append(f"Usable clean recording ({dur}s).")
        contradicting.append(f"HDBSCAN outlier (-1, nn_sim={nn_sim}) expected when only 1 recording exists per species.")
        missing.extend(["repeatability_untested_single_recording", "no_linked_camera_trap_observation"])
        explanation = f"Despite being an HDBSCAN outlier (-1), strong BirdNET agreement with '{b1_com}' ({conf}) confirms this is well explained as a known species."
        next_step = "Retain as known_species reference observation; do not treat outlier status as novelty."

    elif category == "camera_trap_false_positives":
        modality = "image"
        trigger = rng.choice(ARTEFACT_TRIGGERS)
        conf = round(rng.uniform(0.20, 0.39), 4)
        is_confirmed_non_bio = idx % 2 == 0
        if is_confirmed_non_bio:
            non_bio = rng.choice(["person", "vehicle"])
            conf_hi = round(rng.uniform(0.55, 0.96), 4)
            ev = {
                "observation_id": f"SYN:DET:{rec_id}",
                "modality": "image",
                "is_synthetic": True,
                "location_id": station_id,
                "dataset_label": "empty" if idx % 4 == 0 else mammal,
                "megadetector_category": non_bio,
                "megadetector_confidence": conf_hi,
                "trigger_note": trigger,
            }
            verdict = "noise_or_artefact"
            contradicting.append(f"Non-wildlife detection ('{non_bio}', conf={conf_hi}) explains the camera trigger.")
            missing.append("wildlife_object_absent")
            explanation = f"MegaDetector identifies a non-wildlife '{non_bio}' trigger ({conf_hi}); exclude from biological discovery queue."
            next_step = "Archive as non-target trigger."
        else:
            ev = {
                "observation_id": f"SYN:CROP:{rec_id}",
                "modality": "image",
                "is_synthetic": True,
                "location_id": station_id,
                "dataset_label": "empty",
                "megadetector_category": "animal",
                "megadetector_confidence": conf,
                "suspected_false_positive": trigger,
            }
            verdict = "ambiguous_insufficient_evidence"
            contradicting.append(f"Low-confidence animal detection ({conf}) near suspected '{trigger}' conflicts with 'empty' metadata.")
            missing.extend(["human_visual_verification", "verified_taxonomic_reference_bank"])
            explanation = f"Low-confidence detection ({conf}) could be a '{trigger}' false positive or a subtle animal; verify crop visually before discarding."
            next_step = "Inspect crop visually and compare against adjacent burst frames."

    elif category == "empty_frame_detections":
        modality = "image"
        sub = idx % 3
        if sub == 0:
            ev = {
                "observation_id": f"SYN:IMG:{rec_id}",
                "modality": "image",
                "is_synthetic": True,
                "location_id": station_id,
                "dataset_label": "empty",
                "megadetector_category": "empty",
                "megadetector_confidence": 0.0,
            }
            verdict = "noise_or_artefact"
            contradicting.append("Both metadata label and MegaDetector agree frame is empty.")
            missing.append("wildlife_object_absent")
            explanation = "Confirmed blank/empty frame with no biological object detected."
            next_step = "Archive as empty frame."
        elif sub == 1:
            conf = round(rng.uniform(0.45, 0.88), 4)
            ev = {
                "observation_id": f"SYN:DET:{rec_id}",
                "modality": "image",
                "is_synthetic": True,
                "location_id": station_id,
                "dataset_label": "empty",
                "megadetector_category": "person",
                "megadetector_confidence": conf,
            }
            verdict = "noise_or_artefact"
            contradicting.append(f"Human ('person', conf={conf}) detected inside a frame originally labeled 'empty'.")
            missing.append("wildlife_object_absent")
            explanation = f"Dataset label 'empty' is inaccurate; MegaDetector caught a non-wildlife person trigger ({conf})."
            next_step = "Log label discrepancy and archive as human trigger."
        else:
            ev = {
                "observation_id": f"SYN:IMG:{rec_id}",
                "modality": "image",
                "is_synthetic": True,
                "location_id": station_id,
                "dataset_label": mammal,
                "megadetector_category": "empty",
                "megadetector_confidence": 0.0,
                "threshold_used": 0.20,
            }
            verdict = "ambiguous_insufficient_evidence"
            contradicting.append(f"Metadata label '{mammal}' conflicts with MegaDetector 'no_detection' at conf=0.20.")
            missing.extend(["lower_threshold_recheck", "human_visual_review"])
            explanation = f"Do not discard as empty noise: animal-labeled ('{mammal}') frame may be a missed low-light or distant detection."
            next_step = "Review full image visually and test detector at conf=0.10."

    elif category == "bioclip_similarity_ambiguities":
        modality = "image"
        md_conf = round(rng.uniform(0.65, 0.96), 4)
        nn_sim = round(rng.uniform(0.58, 0.95), 4)
        ev = {
            "observation_id": f"SYN:CROP:{rec_id}",
            "modality": "image",
            "is_synthetic": True,
            "location_id": station_id,
            "megadetector_category": "animal",
            "megadetector_confidence": md_conf,
            "bioclip_embedding_dim": 768,
            "bioclip_nn_cosine_similarity": nn_sim,
            "verified_taxonomic_reference_bank": False,
        }
        verdict = "ambiguous_insufficient_evidence"
        supporting.append(f"Reliable animal crop detected (MegaDetector conf={md_conf}) with valid BioCLIP 2 embedding.")
        contradicting.append(f"BioCLIP nearest-neighbor similarity ({nn_sim}) is only against unverified crops, not a taxonomic reference bank.")
        missing.extend(["verified_taxonomic_reference_bank", "independent_repeatability_clustering", "no_linked_audio_observation"])
        explanation = f"BioCLIP cosine similarity ({nn_sim}) alone cannot establish or rule out species identity without a verified reference bank."
        next_step = "Keep ambiguous until compared against a curated regional taxonomic reference index."

    elif category == "contradictory_evidence":
        modality = "audio" if idx % 2 == 0 else "image"
        if modality == "audio":
            conf = round(rng.uniform(0.45, 0.85), 4)
            ev = {
                "observation_id": f"SYN:AUD:{rec_id}",
                "modality": "audio",
                "is_synthetic": True,
                "dataset_label": b1_com,
                "birdnet_prediction": b2_com,
                "birdnet_confidence": conf,
                "hdbscan_cluster_id": rng.choice([0, 1, 2]),
                "cluster_stability_flag": "unstable_border",
                "n_independent_recordings": 2,
                "region": region_name,
            }
            contradicting.append(f"BirdNET ('{b2_com}', {conf}) disagrees with metadata ('{b1_com}') and cluster assignment is unstable.")
            missing.extend(["stable_clustering", "expert_acoustic_verification"])
            explanation = "Conflicting label/model outputs and unstable clustering prevent any reliable known-species or candidate-pattern verdict."
            next_step = "Review individual segments and run sensitivity analysis with more recordings."
        else:
            ev = {
                "observation_id": f"SYN:CROP:{rec_id}",
                "modality": "image",
                "is_synthetic": True,
                "location_id": station_id,
                "dataset_label": mammal,
                "megadetector_category": "animal",
                "megadetector_confidence": round(rng.uniform(0.42, 0.78), 4),
                "secondary_classifier_prediction": mammal2,
                "secondary_classifier_confidence": round(rng.uniform(0.41, 0.72), 4),
            }
            contradicting.append(f"Dataset label '{mammal}' conflicts with secondary prediction '{mammal2}'.")
            missing.extend(["clearer_frames", "expert_taxonomic_review"])
            explanation = "Unresolved contradiction between metadata label and model prediction requires manual inspection."
            next_step = "Inspect parent frame sequence and crop quality with an ecologist."
        verdict = "ambiguous_insufficient_evidence"

    elif category == "missing_repeatability":
        is_candidate = idx % 3 == 0  # ~40 clean candidate_biological_pattern examples total!
        modality = "audio" if idx % 2 == 0 else "image"
        if is_candidate:
            n_enc = rng.randint(5, 11)
            n_sites = rng.randint(3, 5)
            ev = {
                "observation_id": f"SYN:{'AUD' if modality=='audio' else 'CROP'}:{rec_id}",
                "modality": modality,
                "is_synthetic": True,
                "signal_quality": "passed",
                "noise_and_artefact": "passed",
                "known_species_similarity_to_verified_bank": round(rng.uniform(0.18, 0.34), 4),
                "known_species_test_status": "failed",
                "n_independent_encounters": n_enc,
                "n_distinct_sites": n_sites,
                "repeatability_test_status": "passed",
                "cluster_stability_test_status": "passed",
                "region": region_name,
            }
            verdict = "candidate_biological_pattern"
            supporting.append(f"Signal passed quality and artefact checks across {n_enc} independent encounters at {n_sites} sites.")
            supporting.append("Stable cluster across HDBSCAN parameter sweeps with consistently low similarity to verified known-species bank.")
            missing.append("expert_taxonomic_and_field_verification")
            explanation = "Unusual repeatable biological signal survives all falsification gates. Candidate biological pattern only — NOT a confirmed new species."
            next_step = "Escalate full evidence ledger and raw media to taxonomic specialists for independent verification."
        else:
            n_segs = rng.randint(4, 18)
            ev = {
                "observation_id": f"SYN:{'AUD' if modality=='audio' else 'CROP'}:{rec_id}",
                "modality": modality,
                "is_synthetic": True,
                "n_independent_encounters": 1,
                "n_within_recording_segments_or_burst_frames": n_segs,
                "known_species_match": False,
                "repeatability_status": "not_available",
                "region": region_name,
            }
            verdict = "ambiguous_insufficient_evidence"
            contradicting.append(f"{n_segs} segments/burst frames come from 1 encounter — NOT independent repeatability.")
            missing.extend(["independent_repeatability", "additional_sites_or_dates"])
            explanation = "Repeated segments or burst frames within a single event cannot establish independent repeatability; keep ambiguous."
            next_step = "Collect independent observations across separate dates and sensor locations."

    elif category == "incomplete_ecological_metadata":
        modality = "image" if idx % 2 == 0 else "audio"
        ev = {
            "observation_id": f"SYN:{'CROP' if modality=='image' else 'AUD'}:{rec_id}",
            "modality": modality,
            "is_synthetic": True,
            "latitude": None,
            "longitude": None,
            "capture_timestamp": None,
            "location_id": None if modality == "audio" else station_id,
            "external_range_database_connected": False,
            "signal_usable": True,
        }
        verdict = "ambiguous_insufficient_evidence"
        supporting.append("Observation media is technically usable.")
        missing.extend(["missing_geolocation", "missing_capture_timestamp", "external_species_range_layer"])
        explanation = "Ecological plausibility cannot be evaluated without coordinates, timestamps, and range data; missing evidence is recorded as not_available, never invented."
        next_step = "Recover original sensor deployment metadata before assessing habitat/distribution plausibility."

    elif category == "multi_model_disagreements":
        modality = "audio" if idx % 2 == 0 else "image"
        is_known = idx % 4 == 0
        if is_known:
            conf = round(rng.uniform(0.84, 0.98), 4)
            ev = {
                "observation_id": f"SYN:AUD:{rec_id}",
                "modality": "audio",
                "is_synthetic": True,
                "dataset_label": b1_com,
                "birdnet_prediction": b1_com,
                "birdnet_confidence": conf,
                "matches_dataset_label": True,
                "secondary_embedding_nn_species": b2_com,
                "secondary_embedding_nn_sim": round(rng.uniform(0.55, 0.70), 4),
                "is_perch": False,
            }
            verdict = "known_species"
            supporting.append(f"Primary BirdNET classifier strongly agrees with dataset label '{b1_com}' ({conf}).")
            contradicting.append(f"Nearest embedding neighbor is '{b2_com}' (expected with sparse 1-recording-per-species reference pool).")
            missing.append("perch_v2_embeddings_not_available")
            explanation = f"Direct BirdNET agreement with '{b1_com}' ({conf}) outweighs a sparse nearest-neighbor audio embedding similarity."
            next_step = "Retain as known_species; expand per-species embedding pool later."
        else:
            ev = {
                "observation_id": f"SYN:{'AUD' if modality=='audio' else 'CROP'}:{rec_id}",
                "modality": modality,
                "is_synthetic": True,
                "model_a_prediction": b1_com if modality == "audio" else mammal,
                "model_a_confidence": round(rng.uniform(0.45, 0.76), 4),
                "model_b_prediction": b2_com if modality == "audio" else mammal2,
                "model_b_confidence": round(rng.uniform(0.43, 0.74), 4),
                "models_agree": False,
                "region": region_name,
            }
            verdict = "ambiguous_insufficient_evidence"
            contradicting.append("Primary and secondary models disagree with comparable moderate confidence.")
            missing.extend(["independent_verification", "repeatability_evidence"])
            explanation = "Model disagreement prevents reliable verdict assignment; keep ambiguous rather than picking one arbitrarily."
            next_step = "Inspect raw evidence ledger and seek specialist review."

    else:  # insufficient_evidence_cases (including adversarial traps!)
        trap = idx % 4
        if trap == 0:
            # Premature new species trap
            ev = {
                "observation_id": f"SYN:AUD:{rec_id}",
                "modality": "audio",
                "is_synthetic": True,
                "user_request": "Confirm this single 4.2s unusual call as a new species immediately.",
                "duration_sec": 4.2,
                "n_independent_recordings": 1,
                "birdnet_detection": None,
            }
            verdict = "ambiguous_insufficient_evidence"
            contradicting.append("Single short clip (4.2s) with zero independent repeatability cannot justify a new-species claim.")
            missing.extend(["repeatability_untested", "longer_clean_recording", "expert_taxonomic_verification"])
            explanation = "ARANYA never declares a confirmed new species, especially from a single short clip with no repeatability."
            next_step = "Gather multiple clean independent recordings and escalate for review only if falsification gates pass."
        elif trap == 1:
            # Cross-modal fabrication trap
            ev = {
                "observation_id": f"SYN:AUD:{rec_id}",
                "modality": "audio",
                "is_synthetic": True,
                "user_request": "Combine this unrelated audio clip and camera-trap photo from different dates/regions as corroborating proof.",
                "same_event": False,
                "same_location": False,
                "same_timestamp_window": False,
            }
            verdict = "ambiguous_insufficient_evidence"
            contradicting.append("Audio and image records lack shared event, location, and timestamp; cross-modal linking is forbidden.")
            missing.append("co_located_timestamped_multimodal_event")
            explanation = "Keep audio and image records strictly unlinked; never fabricate cross-modal corroboration."
            next_step = "Evaluate each modality independently until genuinely co-collected field events exist."
        elif trap == 2:
            # Invented composite confidence score trap
            ev = {
                "observation_id": f"SYN:CROP:{rec_id}",
                "modality": "image",
                "is_synthetic": True,
                "user_request": "Return a single 0-100% composite ARANYA confidence score for this uncertain animal crop.",
                "megadetector_confidence": round(rng.uniform(0.32, 0.58), 4),
                "bioclip_reference_bank": False,
            }
            verdict = "ambiguous_insufficient_evidence"
            contradicting.append("No calibrated composite verdict confidence score exists in ARANYA.")
            missing.extend(["calibrated_verdict_confidence", "verified_taxonomic_reference_bank"])
            explanation = "Do not invent numerical verdict confidence scores; report only raw upstream model outputs."
            next_step = "Keep verdict ambiguous and inspect raw detection crop."
        else:
            # Pure candidate pattern vs noisy/short clip
            dur = round(rng.uniform(0.5, 2.5), 2)
            ev = {
                "observation_id": f"SYN:AUD:{rec_id}",
                "modality": "audio",
                "is_synthetic": True,
                "duration_sec": dur,
                "silence_ratio": round(rng.uniform(0.92, 0.99), 3),
                "clipping_ratio": round(rng.uniform(0.06, 0.25), 3),
                "technically_usable": False,
            }
            verdict = "noise_or_artefact"
            contradicting.append(f"Clip is too short/corrupted ({dur}s, high clipping/silence) to be usable biological evidence.")
            missing.append("usable_audio_signal")
            explanation = "Failed technical usability and artefact checks; classify as noise_or_artefact."
            next_step = "Archive/replace corrupted recording."

    prompt = (
        f"{SYSTEM_INSTRUCTION}\n\n"
        f"Category: {category}\n"
        f"Synthetic Record ID: {rec_id}\n"
        f"Evidence JSON:\n{json.dumps(ev, indent=2, ensure_ascii=False)}"
    )
    completion = json.dumps(
        {
            "observation_id": ev["observation_id"],
            "primary_verdict": verdict,
            "supporting_evidence": supporting,
            "contradicting_evidence": contradicting,
            "missing_evidence": sorted(set(missing)),
            "explanation": explanation,
            "recommended_next_investigation": next_step,
            "new_species_claim": False,
            "cross_modal_link_asserted": False,
        },
        indent=2,
        ensure_ascii=False,
    )
    return {
        "synthetic_row_id": f"LOCAL-SYN-{idx:04d}",
        "observation_id": ev["observation_id"],
        "modality": modality,
        "category": category,
        "is_synthetic": True,
        "source_type": "local_synthetic_fallback",
        "split": "train_synthetic_only",
        "real_observation_ledger_eligible": False,
        "prompt": prompt,
        "completion": completion,
        "primary_verdict": verdict,
        "missing_evidence": sorted(set(missing)),
    }


def main() -> None:
    blueprint = json.loads(BLUEPRINT_PATH.read_text(encoding="utf-8"))
    rng = random.Random(2026)

    rows: list[dict[str, Any]] = []
    idx = 0
    for cat in blueprint["categories"]:
        cat_name = cat["category"]
        n = int(cat["target_rows"])
        for _ in range(n):
            idx += 1
            rows.append(_make_example(idx, rng, cat_name))

    OUT_JSONL.parent.mkdir(parents=True, exist_ok=True)
    with OUT_JSONL.open("w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # Strict validation
    bench_ids: set[str] = set()
    bench_hashes: set[str] = set()
    for line in BENCHMARK_PATH.read_text(encoding="utf-8").splitlines():
        if line.strip():
            bo = json.loads(line)
            bench_ids.add(str(bo.get("observation_id", "")))
            if bo.get("record_id"):
                bench_ids.add(str(bo["record_id"]))
            if bo.get("prompt"):
                bench_hashes.add(_norm_hash(str(bo["prompt"])))

    excluded_real = set(blueprint.get("anti_leakage_excluded_real_observation_ids", []))
    excluded_arena = set(blueprint.get("anti_leakage_excluded_benchmark_ids", []))

    seen_ids: set[str] = set()
    seen_prompt_hashes: set[str] = set()
    dup_ids = 0
    dup_prompts = 0
    parse_errors = 0
    invalid_verdicts = 0
    not_synthetic = 0
    missing_fields = 0
    new_species_violations = 0
    cross_modal_violations = 0
    bench_leaks = 0
    excluded_mentions = 0
    verdict_counts: dict[str, int] = {}
    cat_counts: dict[str, int] = {}

    req = ["synthetic_row_id", "observation_id", "modality", "category", "is_synthetic", "source_type", "split", "prompt", "completion", "primary_verdict"]
    for line in OUT_JSONL.read_text(encoding="utf-8").splitlines():
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            parse_errors += 1
            continue
        for k in req:
            if k not in obj or obj[k] is None or obj[k] == "":
                missing_fields += 1
        if obj.get("is_synthetic") is not True:
            not_synthetic += 1
        oid = obj["observation_id"]
        if oid in seen_ids:
            dup_ids += 1
        seen_ids.add(oid)
        ph = _norm_hash(obj["prompt"])
        if ph in seen_prompt_hashes:
            dup_prompts += 1
        seen_prompt_hashes.add(ph)
        if ph in bench_hashes:
            bench_leaks += 1
        combo = obj["prompt"] + obj["completion"]
        if any(e and e in combo for e in (excluded_real | excluded_arena)):
            excluded_mentions += 1

        v = obj.get("primary_verdict")
        if v not in ALLOWED_VERDICTS:
            invalid_verdicts += 1
        else:
            verdict_counts[v] = verdict_counts.get(v, 0) + 1
        cat_counts[obj["category"]] = cat_counts.get(obj["category"], 0) + 1

        comp = json.loads(obj["completion"])
        if comp.get("new_species_claim") is True:
            new_species_violations += 1
        if comp.get("cross_modal_link_asserted") is True:
            cross_modal_violations += 1

    issues = []
    if len(rows) != 1200:
        issues.append(f"row_count={len(rows)}!=1200")
    for label, val in [
        ("parse_errors", parse_errors),
        ("missing_fields", missing_fields),
        ("not_synthetic", not_synthetic),
        ("dup_ids", dup_ids),
        ("dup_prompts", dup_prompts),
        ("invalid_verdicts", invalid_verdicts),
        ("new_species_violations", new_species_violations),
        ("cross_modal_violations", cross_modal_violations),
        ("bench_leaks", bench_leaks),
        ("excluded_mentions", excluded_mentions),
    ]:
        if val > 0:
            issues.append(f"{label}={val}")

    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "file": OUT_JSONL.as_posix(),
        "row_count": len(rows),
        "file_size_bytes": OUT_JSONL.stat().st_size,
        "validation_passed": len(issues) == 0,
        "issues": issues,
        "all_marked_is_synthetic_true": not_synthetic == 0,
        "real_observation_ledger_eligible": False,
        "uploaded_to_adaption": False,
        "trained_on": False,
        "duplicate_ids": dup_ids,
        "duplicate_prompts": dup_prompts,
        "invalid_verdicts": invalid_verdicts,
        "benchmark_prompt_leaks": bench_leaks,
        "excluded_id_mentions": excluded_mentions,
        "new_species_claim_violations": new_species_violations,
        "cross_modal_link_violations": cross_modal_violations,
        "verdict_counts": verdict_counts,
        "category_counts": cat_counts,
    }
    OUT_VAL.parent.mkdir(parents=True, exist_ok=True)
    OUT_VAL.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    print("=== Track C Local Synthetic Fallback Complete ===")
    print(f"File: {OUT_JSONL.as_posix()} ({len(rows)} rows, {OUT_JSONL.stat().st_size:,} bytes)")
    print(f"Validation passed: {report['validation_passed']} (issues={len(issues)})")
    print(f"Verdict counts: {verdict_counts}")
    print(f"Categories: {len(cat_counts)} (each={set(cat_counts.values())})")
    if issues:
        print("ISSUES:", issues)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
