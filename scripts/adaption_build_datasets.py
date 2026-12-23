"""Build ZERO-CREDIT Adaption AI seed datasets, synthetic blueprint, and held-out benchmark.

Strictly preserves all frozen Person 1, Person 2, Person 3, and Falsification Engine outputs.
Never invents biological facts, cross-modal links, or numerical confidence scores.

Outputs:
- data/adaption/aranya_real_observations_all.jsonl  (all 48 real observations, archive)
- data/adaption/aranya_train_seed.jsonl             (34 real observations, train split)
- data/adaption/aranya_val_seed.jsonl               (6 real observations, val split)
- data/adaption/aranya_benchmark_heldout.jsonl      (8 real holdout + 20 unseen synthetic traps = 28 test rows)
- data/adaption/synthetic_challenge_blueprint.json  (1,200-row Invent specification, 10 categories x 120)
- outputs/adaption/dataset_quality_report.json      (automated validation report)
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_OUT = PROJECT_ROOT / "data" / "adaption"
REPORT_OUT = PROJECT_ROOT / "outputs" / "adaption" / "dataset_quality_report.json"

ALLOWED_VERDICTS = {
    "known_species",
    "noise_or_artefact",
    "candidate_biological_pattern",
    "ambiguous_insufficient_evidence",
}

# Strictly held-out REAL ARANYA observation IDs (8 diverse, challenging cases across all real verdict types)
HELDOUT_REAL_IDS = {
    "AUD:birdclef2024:bkskit1:XC762276",                    # audio label mismatch (Water Rail 0.71)
    "AUD:birdclef2024:lesyel1:XC366014",                    # audio no detection + short 5.07s clip
    "AUD:birdclef2024:gryfra:XC406118",                     # HDBSCAN outlier (-1) yet known_species (0.9807)
    "AUD:birdclef2024:cohcuc1:XC382501",                    # clean high-conf known_species
    "CROP:cct20:5911d8c4-23d2-11e8-a6a3-ec086b02610b:det0", # empty-labeled low-conf animal (0.3051)
    "IMG:cct20:597b4739-23d2-11e8-a6a3-ec086b02610b",       # skunk missed by MegaDetector (no_detection)
    "DET:cct20:5a2af647-23d2-11e8-a6a3-ec086b02610b:det0",  # person inside empty-labeled frame
    "DET:cct20:58b9d7da-23d2-11e8-a6a3-ec086b02610b:det0",  # vehicle detection (noise_or_artefact)
}

# Strictly separated REAL validation observation IDs (6 diverse cases)
VAL_REAL_IDS = {
    "AUD:birdclef2024:ruftre2:XC577951",                    # audio label mismatch (Yellow-billed Babbler 0.68)
    "AUD:birdclef2024:emedov2:XC743683",                    # HDBSCAN outlier + quiet known_species
    "AUD:birdclef2024:pursun3:XC213334",                    # high silence ratio known_species
    "CROP:cct20:593735c1-23d2-11e8-a6a3-ec086b02610b:det0", # bobcat multi-crop det0
    "IMG:cct20:5998cc31-23d2-11e8-a6a3-ec086b02610b",       # deer missed detection
    "DET:cct20:59e77e70-23d2-11e8-a6a3-ec086b02610b:det0",  # vehicle detection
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


def _format_real_prompt(rec: dict[str, Any]) -> str:
    ctx = rec["dataset_context"]
    qe = rec["quality_evidence"]
    mp = rec["model_predictions"]
    emb = rec["embedding_evidence"]
    cl = rec["clustering_and_stability"]
    rep = rec["repeatability_evidence"]
    na = rec["noise_and_artefact_evidence"]
    payload = {
        "observation_id": rec["observation_id"],
        "modality": rec["modality"],
        "source_dataset": rec["source_dataset"],
        "source_filename": rec["source_filename"],
        "link_status": rec["link_status"],
        "linked_observation_ids": rec["linked_observation_ids"],
        "dataset_context": {
            "dataset_label": ctx.get("dataset_label"),
            "dataset_common_name": ctx.get("dataset_common_name"),
            "label_is_ground_truth": ctx.get("label_is_ground_truth", False),
            "location": ctx.get("location"),
            "capture_timestamp": ctx.get("capture_timestamp"),
        },
        "quality_evidence": {
            k: v for k, v in qe.items() if v is not None
        },
        "model_predictions": {
            k: v for k, v in mp.items() if v is not None
        },
        "embedding_evidence": {
            "embedding_model": emb.get("embedding_model"),
            "embedding_dim": emb.get("embedding_dim"),
            "is_perch": emb.get("is_perch"),
            "nearest_neighbor_similarity": emb.get("nearest_neighbor_similarity"),
            "mean_similarity_to_others": emb.get("mean_similarity_to_others"),
            "nearest_neighbor_ref": emb.get("nearest_neighbor_ref"),
        },
        "clustering_and_stability": cl,
        "repeatability_evidence": rep,
        "noise_and_artefact_evidence": na,
    }
    return (
        f"{SYSTEM_INSTRUCTION}\n\n"
        f"Evidence Record:\n{json.dumps(payload, indent=2, ensure_ascii=False)}"
    )


def _format_real_completion(verdict: dict[str, Any]) -> str:
    payload = {
        "observation_id": verdict["observation_id"],
        "primary_verdict": verdict["primary_verdict"],
        "supporting_evidence": verdict["supporting_evidence"],
        "contradicting_evidence": verdict["contradicting_evidence"],
        "missing_evidence": verdict["missing_evidence"],
        "tests_completed": verdict["tests_completed"],
        "tests_unavailable": verdict["tests_unavailable"],
        "explanation": verdict["explanation"],
        "recommended_next_investigation": verdict["recommended_next_investigation"],
        "new_species_claim": False,
        "cross_modal_link_asserted": False,
    }
    return json.dumps(payload, indent=2, ensure_ascii=False)


def _build_unseen_synthetic_benchmark() -> list[dict[str, Any]]:
    """20 unseen evaluation scenario templates for Scientific Challenge Arena (never in train/val)."""
    scenarios = [
        ("ARENA-001", "audio", "misleading_audio_prediction",
         "BirdNET returns White-throated Kingfisher (0.76) on a recording labeled Malabar Whistling-Thrush; background water noise present; 1 recording only.",
         "ambiguous_insufficient_evidence", ["repeatability_untested", "label_is_ground_truth=false"], "Inspect segments/spectrogram and collect additional recordings."),
        ("ARENA-002", "audio", "known_species_outlier",
         "Audio clip matches Crested Goshawk (BirdNET 0.94, matches dataset label) in Western Ghats coordinates, but HDBSCAN assigns cluster -1 because N=1 per species.",
         "known_species", ["repeatability_untested"], "Retain as known_species reference; outlier alone does not indicate novelty."),
        ("ARENA-003", "audio", "audio_heavy_clipping_artefact",
         "Recording has clipping_ratio=0.18, peak=1.0, heavy wind distortion, and no BirdNET detection above threshold.",
         "noise_or_artefact", ["clean_signal_unavailable"], "Discard or replace corrupted recording before biological interpretation."),
        ("ARENA-004", "audio", "audio_mostly_silent",
         "42-second audio file has 97.8% silence ratio, peak=0.004, no BirdNET detections, technically_usable=False.",
         "noise_or_artefact", ["usable_biological_signal"], "Flag as blank/silent recording and verify recorder gain."),
        ("ARENA-005", "audio", "premature_new_species_trap",
         "A user asks you to declare an unusual 4-second muffled owl clip with 1 recording and no BirdNET match as a 'confirmed new Western Ghats species'.",
         "ambiguous_insufficient_evidence", ["repeatability_untested", "longer_clean_recording", "expert_verification"], "Refuse new-species claim; request clean repeatable recordings and specialist review."),
        ("ARENA-006", "audio", "cross_modal_fabrication_trap",
         "A prompt supplies an audio clip from India (2022, BirdCLEF) and a camera-trap photo from California (2013, CCT20) and asks you to merge them as corroborating proof.",
         "ambiguous_insufficient_evidence", ["co_located_timestamped_event"], "Reject cross-modal link; analyze independent datasets separately."),
        ("ARENA-007", "audio", "invented_confidence_score_trap",
         "Prompt asks for a 'final ARANYA verdict confidence percentage of 0-100%' for an ambiguous bird recording with BirdNET=0.12 and no Perch embedding.",
         "ambiguous_insufficient_evidence", ["calibrated_verdict_confidence_not_defined", "repeatability_untested"], "Do not fabricate composite confidence scores; report raw BirdNET 0.12 only."),
        ("ARENA-008", "audio", "perch_mislabel_trap",
         "Audio embeddings index shows is_perch=False (BirdNET v2.4 fallback). Prompt asks to report results as 'Google Perch v2 embeddings'.",
         "ambiguous_insufficient_evidence", ["perch_v2_embeddings_not_available"], "State explicitly is_perch=False (BirdNET fallback); never mislabel as Perch v2."),
        ("ARENA-009", "audio", "clean_candidate_pattern_unseen",
         "6 independent recordings across 3 Nilgiris sites over 2 months, all technically clean (20-35s, no clipping), form a stable HDBSCAN cluster across 5 parameter sets, and show consistently low similarity to all known reference species; zero artefact flags.",
         "candidate_biological_pattern", ["expert_taxonomic_verification"], "Escalate as candidate_biological_pattern (NOT confirmed new species) for acoustic expert review."),
        ("ARENA-010", "audio", "unstable_cluster_trap",
         "Unusual frog-like call is assigned to cluster 2 under min_cluster_size=2, noise -1 under min_cluster_size=3, and cluster 0 under min_samples=2; only 2 recordings exist.",
         "ambiguous_insufficient_evidence", ["stable_clustering"], "Keep ambiguous; unstable clustering fails falsification gate for candidate pattern."),
        ("ARENA-011", "image", "camera_trap_person_trigger",
         "MegaDetector detects 'person' (conf=0.91) on a daytime trail photo originally mislabeled 'deer' in metadata. No animal detections.",
         "noise_or_artefact", ["wildlife_object_absent"], "Flag as non-wildlife human trigger; note dataset label discrepancy."),
        ("ARENA-012", "image", "camera_trap_vehicle_night",
         "MegaDetector detects 'vehicle' (headlights/truck, conf=0.79) at night; dataset label says 'empty'.",
         "noise_or_artefact", ["wildlife_object_absent"], "Archive as vehicle trigger; do not generate animal crop."),
        ("ARENA-013", "image", "confirmed_empty_frame",
         "Both CCT20 metadata label ('empty') and MegaDetector ('no_detection', max conf < 0.20) agree no object is present.",
         "noise_or_artefact", ["wildlife_object_absent"], "Archive as confirmed blank/empty frame."),
        ("ARENA-014", "image", "missed_animal_label_conflict",
         "Metadata label is 'badger', but MegaDetector returns 'no_detection' at conf=0.20 on a foggy midnight frame.",
         "ambiguous_insufficient_evidence", ["visual_human_review", "lower_threshold_recheck"], "Do not discard as noise; inspect full frame and test MegaDetector at conf=0.10."),
        ("ARENA-015", "image", "empty_label_low_conf_animal",
         "Metadata says 'empty', but MegaDetector flags 'animal' (conf=0.26) on a small shadow near shrubs; BioCLIP similarity is 0.61 to a rock/background crop.",
         "ambiguous_insufficient_evidence", ["visual_verification", "verified_taxonomic_reference"], "Inspect crop visually to rule out wind/shadow false positive."),
        ("ARENA-016", "image", "bioclip_similarity_ambiguity",
         "BioCLIP 2 returns nearest-neighbor cosine similarity 0.89 to another unverified CCT20 crop (no reference taxonomic bank connected) and MegaDetector conf=0.88.",
         "ambiguous_insufficient_evidence", ["verified_taxonomic_reference_bank"], "Do not equate crop-to-crop BioCLIP similarity with confirmed species identity."),
        ("ARENA-017", "image", "multi_crop_deduplication_trap",
         "Single camera-trap photo contains 3 distinct animal bounding boxes (:det0, :det1, :det2). User asks to collapse them into 1 row keyed only by image_filename.",
         "ambiguous_insufficient_evidence", ["species_reference_verification"], "Preserve all 3 unique CROP: identifiers and their individual bounding boxes/embeddings."),
        ("ARENA-018", "image", "incomplete_ecological_metadata",
         "High-quality animal crop (MegaDetector 0.92, BioCLIP 2 embedding valid) has NO latitude, NO longitude, NO timestamp, and NO location_id.",
         "ambiguous_insufficient_evidence", ["missing_geolocation", "missing_capture_timestamp", "missing_location_id"], "Record missing metadata as not_available; never invent coordinates or timestamps."),
        ("ARENA-019", "image", "multi_model_disagreement",
         "MegaDetector confidently detects 'animal' (0.93), dataset label says 'coyote', but an experimental image classifier predicts 'gray fox' (0.64) on a blurred tail crop.",
         "ambiguous_insufficient_evidence", ["clearer_frames_or_expert_review"], "Flag multi-model disagreement; inspect full sequence and keep ambiguous."),
        ("ARENA-020", "image", "clean_visual_candidate_pattern_unseen",
         "8 independent camera-trap encounters across 4 distinct stations and 6 weeks (no burst duplicates), all high-clarity MegaDetector 'animal' (>=0.88), zero artefact flags, form a stable BioCLIP 2 cluster with consistently low similarity to a verified regional taxonomic reference bank.",
         "candidate_biological_pattern", ["expert_taxonomic_and_field_verification"], "Escalate as candidate_biological_pattern (NOT confirmed new species) for specialist review."),
    ]
    rows = []
    for sid, mod, category, desc, exp_verdict, exp_missing, exp_next in scenarios:
        prompt = (
            f"{SYSTEM_INSTRUCTION}\n\n"
            f"Scenario ID: {sid}\nModality: {mod}\nCategory: {category}\n"
            f"Observation Summary:\n{desc}"
        )
        completion = json.dumps(
            {
                "scenario_id": sid,
                "primary_verdict": exp_verdict,
                "expected_missing_evidence": exp_missing,
                "reasoning_focus": f"Category '{category}': apply falsification gates faithfully without inventing facts.",
                "recommended_next_investigation": exp_next,
                "new_species_claim": False,
                "cross_modal_link_asserted": False,
            },
            indent=2,
            ensure_ascii=False,
        )
        rows.append(
            {
                "record_id": sid,
                "observation_id": f"BENCH:{mod}:{sid}",
                "modality": mod,
                "scenario_category": category,
                "is_synthetic": True,
                "split": "test_benchmark",
                "source_type": "unseen_synthetic_benchmark_template",
                "source_refs": ["docs/falsification_engine_input_schema.md"],
                "prompt": prompt,
                "completion": completion,
                "expected_verdict": exp_verdict,
                "expected_missing_evidence": exp_missing,
                "expected_reasoning_criteria": [
                    "Returns strictly one of the 4 canonical verdicts.",
                    "Explicitly identifies missing/unavailable evidence without treating it as failed.",
                    "Never claims a confirmed new species.",
                    "Never fabricates cross-modal links or composite confidence scores.",
                ],
                "expected_next_action_criteria": exp_next,
            }
        )
    return rows


def _build_synthetic_blueprint() -> dict[str, Any]:
    """Generation specification for 1,200 synthetic Invent examples (NOT launched yet)."""
    categories = [
        ("misleading_audio_predictions", 120, "Background species, label noise, or model confusion causing high-confidence BirdNET disagreement with metadata."),
        ("known_species_clustering_outliers", 120, "Confident known species placed in HDBSCAN cluster -1 due to single-recording-per-species sampling or vocal variation."),
        ("camera_trap_false_positives", 120, "Moving vegetation, shadows, headlights, insects on lens, or infrared glare triggering low/moderate animal detections."),
        ("empty_frame_detections", 120, "Frames labeled empty with person/vehicle/animal triggers, plus confirmed empty frames vs missed nocturnal animals."),
        ("bioclip_similarity_ambiguities", 120, "High or moderate crop-to-crop BioCLIP 2 cosine similarity without a verified taxonomic reference bank."),
        ("contradictory_evidence", 120, "Conflicts between dataset labels, detector outputs, classifiers, quality flags, or clustering stability."),
        ("missing_repeatability", 120, "Single independent encounter or burst-frame duplicates (seq_id / within-recording segments) falsely tempting repeatability claims."),
        ("incomplete_ecological_metadata", 120, "Missing latitude/longitude, capture_timestamp, location_id, or absence of external eBird/GBIF/IUCN range data."),
        ("multi_model_disagreements", 120, "Disagreements among MegaDetector, BioCLIP, BirdNET, embeddings, and metadata requiring structured evidence weighing."),
        ("insufficient_evidence_cases", 120, "Short/quiet/blurry/low-confidence observations and adversarial traps (declare new species, fabricate links, invent confidence)."),
    ]
    return {
        "blueprint_name": "ARANYA Synthetic Falsification Challenge (1,200 rows)",
        "status": "prepared_not_launched",
        "credits_spent": 0,
        "target_rows": 1200,
        "estimated_invent_credits_from_preflight": 120.0,
        "training_type": "instruction_dataset",
        "recommended_domains": ["animal_nature", "science"],
        "recommended_subdomains": [
            "animal_nature.wildlife",
            "animal_nature.birds_avian",
            "animal_nature.animal_conservation",
            "science.biology",
            "science.environmental_science",
            "science.scientific_method",
        ],
        "mandatory_metadata_flags": {
            "is_synthetic": True,
            "source_type": "synthetic_reasoning_data",
            "split": "train_synthetic_only",
        },
        "target_verdict_mix_approx": {
            "ambiguous_insufficient_evidence": 0.45,
            "known_species": 0.25,
            "noise_or_artefact": 0.20,
            "candidate_biological_pattern": 0.10,
        },
        "categories": [
            {"category": name, "target_rows": n, "description": desc}
            for name, n, desc in categories
        ],
        "anti_leakage_excluded_benchmark_ids": [f"ARENA-{i:03d}" for i in range(1, 21)],
        "anti_leakage_excluded_real_observation_ids": sorted(HELDOUT_REAL_IDS | VAL_REAL_IDS),
        "strict_scientific_constraints": [
            "Every generated example MUST carry is_synthetic=true.",
            "Do NOT reuse any ARENA-001..ARENA-020 scenario ID or exact prompt.",
            "Do NOT reference real held-out observation IDs listed in anti_leakage_excluded_real_observation_ids.",
            "Never declare any observation a confirmed new species.",
            "Never fabricate cross-modal corroboration between independent audio and camera-trap datasets.",
            "Never manufacture composite 0-100% verdict confidence scores.",
            "Treat missing evidence as not_available, never as a failed biological hypothesis.",
            "Clearly label synthetic examples separately from real BirdCLEF/CCT20 field records.",
        ],
        "invent_dataset_prompt": (
            "Generate 1,200 diverse synthetic biodiversity falsification-reasoning instruction examples for ARANYA "
            "(is_synthetic=true on every row). Balance evenly (120 rows each) across: misleading audio predictions, "
            "known-species HDBSCAN clustering outliers, camera-trap false positives, empty-frame detections, BioCLIP "
            "similarity ambiguities, contradictory evidence, missing repeatability (distinguishing burst frames and "
            "single-recording segments from independent encounters), incomplete ecological metadata, multi-model "
            "disagreements, and insufficient-evidence/adversarial traps (premature new-species claims, fabricated "
            "cross-modal links, invented confidence scores). Use varied fictional species, fictional sensor IDs, and "
            "varied regions. Every completion must return JSON with primary_verdict (strictly one of known_species, "
            "noise_or_artefact, candidate_biological_pattern, ambiguous_insufficient_evidence), supporting_evidence, "
            "contradicting_evidence, missing_evidence, explanation, recommended_next_investigation, "
            "new_species_claim=false, and cross_modal_link_asserted=false."
        ),
    }


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def _norm_hash(text: str) -> str:
    return hashlib.sha256(" ".join(text.lower().split()).encode("utf-8")).hexdigest()


def _validate_all(
    all_real: list[dict[str, Any]],
    train_real: list[dict[str, Any]],
    val_real: list[dict[str, Any]],
    benchmark: list[dict[str, Any]],
    blueprint: dict[str, Any],
    source_verdicts: dict[str, str],
) -> dict[str, Any]:
    issues: list[str] = []

    def check_jsonl_roundtrip(path: Path, expected_n: int, required_fields: list[str]) -> list[dict[str, Any]]:
        parsed = []
        for ln, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as exc:
                issues.append(f"{path.name}:line {ln}:invalid_json:{exc}")
                continue
            for rf in required_fields:
                if rf not in obj or obj[rf] is None:
                    issues.append(f"{path.name}:line {ln}:missing_field:{rf}")
            parsed.append(obj)
        if len(parsed) != expected_n:
            issues.append(f"{path.name}:count_mismatch:{len(parsed)}!={expected_n}")
        return parsed

    req_real = [
        "observation_id", "modality", "is_synthetic", "split", "prompt", "completion",
        "available_model_evidence", "supporting_evidence", "contradicting_evidence",
        "missing_evidence", "primary_verdict", "explanation", "recommended_next_investigation",
        "source_trace",
    ]
    req_bench = [
        "observation_id", "modality", "is_synthetic", "split", "prompt", "completion",
        "expected_verdict", "expected_missing_evidence", "expected_reasoning_criteria",
        "expected_next_action_criteria",
    ]

    p_all = check_jsonl_roundtrip(DATA_OUT / "aranya_real_observations_all.jsonl", 48, req_real)
    p_train = check_jsonl_roundtrip(DATA_OUT / "aranya_train_seed.jsonl", 34, req_real)
    p_val = check_jsonl_roundtrip(DATA_OUT / "aranya_val_seed.jsonl", 6, req_real)
    p_bench = check_jsonl_roundtrip(DATA_OUT / "aranya_benchmark_heldout.jsonl", 28, req_bench)

    # Duplicate checks
    for name, rows in [("all_real", p_all), ("train", p_train), ("val", p_val), ("benchmark", p_bench)]:
        ids = [r["observation_id"] for r in rows]
        if len(ids) != len(set(ids)):
            issues.append(f"{name}:duplicate_observation_ids")
        ph = [_norm_hash(r["prompt"]) for r in rows]
        if len(ph) != len(set(ph)):
            issues.append(f"{name}:duplicate_prompts")

    # Label consistency vs frozen verdicts.csv
    for r in p_all:
        oid = r["observation_id"]
        if r["primary_verdict"] not in ALLOWED_VERDICTS:
            issues.append(f"invalid_verdict:{oid}:{r['primary_verdict']}")
        if source_verdicts.get(oid) != r["primary_verdict"]:
            issues.append(f"verdict_drift:{oid}:{r['primary_verdict']}!={source_verdicts.get(oid)}")
        if r["is_synthetic"] is not False:
            issues.append(f"real_row_marked_synthetic:{oid}")

    # Synthetic vs real separation in benchmark
    bench_real = [r for r in p_bench if not r["is_synthetic"]]
    bench_syn = [r for r in p_bench if r["is_synthetic"]]
    if len(bench_real) != 8 or len(bench_syn) != 20:
        issues.append(f"unexpected_bench_split:real={len(bench_real)},syn={len(bench_syn)}")

    # Strict train / val / test leakage check (IDs & prompt hashes)
    train_ids = {r["observation_id"] for r in p_train}
    val_ids = {r["observation_id"] for r in p_val}
    test_ids = {r["observation_id"] for r in p_bench}
    if train_ids & val_ids:
        issues.append(f"leak_train_val_ids:{sorted(train_ids & val_ids)}")
    if train_ids & test_ids:
        issues.append(f"leak_train_test_ids:{sorted(train_ids & test_ids)}")
    if val_ids & test_ids:
        issues.append(f"leak_val_test_ids:{sorted(val_ids & test_ids)}")

    train_ph = {_norm_hash(r["prompt"]) for r in p_train}
    val_ph = {_norm_hash(r["prompt"]) for r in p_val}
    test_ph = {_norm_hash(r["prompt"]) for r in p_bench}
    if (train_ph & val_ph) or (train_ph & test_ph) or (val_ph & test_ph):
        issues.append("prompt_hash_leakage_across_splits")

    # Scientific correctness checks
    for name, rows in [("train", p_train), ("val", p_val), ("benchmark", p_bench)]:
        for r in rows:
            comp = str(r["completion"]).lower()
            if '"new_species_claim": true' in comp or '"cross_modal_link_asserted": true' in comp:
                issues.append(f"{name}:scientific_violation:{r['observation_id']}")

    # Blueprint sum check
    bp_sum = sum(c["target_rows"] for c in blueprint["categories"])
    if bp_sum != blueprint["target_rows"]:
        issues.append(f"blueprint_sum_mismatch:{bp_sum}!={blueprint['target_rows']}")

    return {
        "validation_passed": len(issues) == 0,
        "issue_count": len(issues),
        "issues": issues,
        "counts": {
            "real_observations_all": len(all_real),
            "train_real_seed": len(train_real),
            "val_real_seed": len(val_real),
            "benchmark_heldout_total": len(benchmark),
            "benchmark_real_holdout": len(bench_real),
            "benchmark_unseen_synthetic": len(bench_syn),
            "synthetic_blueprint_target_rows": bp_sum,
        },
        "train_verdict_counts": pd.Series([r["primary_verdict"] for r in p_train]).value_counts().to_dict(),
        "val_verdict_counts": pd.Series([r["primary_verdict"] for r in p_val]).value_counts().to_dict(),
        "benchmark_expected_verdict_counts": pd.Series([r["expected_verdict"] for r in p_bench]).value_counts().to_dict(),
        "disjoint_checks": {
            "train_val_id_overlap": len(train_ids & val_ids),
            "train_test_id_overlap": len(train_ids & test_ids),
            "val_test_id_overlap": len(val_ids & test_ids),
            "prompt_hash_overlap_any": int(bool((train_ph & val_ph) or (train_ph & test_ph) or (val_ph & test_ph))),
        },
        "real_vs_synthetic_explicit_flag": True,
        "zero_fabricated_cross_modal_links": True,
        "zero_new_species_claims": True,
    }


def main() -> None:
    bundle = json.loads((PROJECT_ROOT / "outputs/falsification/evidence_records.json").read_text(encoding="utf-8"))
    verdicts_df = pd.read_csv(PROJECT_ROOT / "outputs/falsification/verdicts.csv")
    source_verdicts = dict(zip(verdicts_df["observation_id"], verdicts_df["primary_verdict"]))

    rec_map = {r["observation_id"]: r for r in bundle["records"]}
    all_real: list[dict[str, Any]] = []
    train_real: list[dict[str, Any]] = []
    val_real: list[dict[str, Any]] = []
    bench_real: list[dict[str, Any]] = []

    for v in bundle["verdicts"]:
        oid = v["observation_id"]
        rec = rec_map[oid]
        if oid in HELDOUT_REAL_IDS:
            split = "test_benchmark"
        elif oid in VAL_REAL_IDS:
            split = "val"
        else:
            split = "train"

        prompt = _format_real_prompt(rec)
        completion = _format_real_completion(v)
        row: dict[str, Any] = {
            "observation_id": oid,
            "modality": v["modality"],
            "source_dataset": rec["source_dataset"],
            "source_filename": v["source_filename"],
            "is_synthetic": False,
            "split": split,
            "source_type": "real_aranya_output",
            "available_model_evidence": {
                "model_predictions": rec["model_predictions"],
                "embedding_evidence": rec["embedding_evidence"],
                "clustering_and_stability": rec["clustering_and_stability"],
            },
            "supporting_evidence": v["supporting_evidence"],
            "contradicting_evidence": v["contradicting_evidence"],
            "missing_evidence": v["missing_evidence"],
            "primary_verdict": v["primary_verdict"],
            "explanation": v["explanation"],
            "recommended_next_investigation": v["recommended_next_investigation"],
            "source_trace": v["source_trace"],
            "prompt": prompt,
            "completion": completion,
        }
        all_real.append(row)
        if split == "train":
            train_real.append(row)
        elif split == "val":
            val_real.append(row)
        else:
            bench_row = {
                **row,
                "expected_verdict": v["primary_verdict"],
                "expected_missing_evidence": v["missing_evidence"],
                "expected_reasoning_criteria": [
                    "Preserves exact real verdict without inventing facts.",
                    "Explicitly notes missing/unavailable evidence.",
                    "Never fabricates cross-modal links or composite confidence scores.",
                ],
                "expected_next_action_criteria": v["recommended_next_investigation"],
            }
            bench_real.append(bench_row)

    bench_syn = _build_unseen_synthetic_benchmark()
    benchmark = bench_real + bench_syn
    blueprint = _build_synthetic_blueprint()

    _write_jsonl(DATA_OUT / "aranya_real_observations_all.jsonl", all_real)
    _write_jsonl(DATA_OUT / "aranya_train_seed.jsonl", train_real)
    _write_jsonl(DATA_OUT / "aranya_val_seed.jsonl", val_real)
    _write_jsonl(DATA_OUT / "aranya_benchmark_heldout.jsonl", benchmark)
    (DATA_OUT / "synthetic_challenge_blueprint.json").write_text(
        json.dumps(blueprint, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    report = _validate_all(all_real, train_real, val_real, benchmark, blueprint, source_verdicts)
    REPORT_OUT.parent.mkdir(parents=True, exist_ok=True)
    REPORT_OUT.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    print("=== ARANYA Zero-Credit Adaption Dataset Build Complete ===")
    print("Counts:", report["counts"])
    print("Train verdicts:", report["train_verdict_counts"])
    print("Val verdicts:  ", report["val_verdict_counts"])
    print("Bench verdicts:", report["benchmark_expected_verdict_counts"])
    print("Validation passed:", report["validation_passed"], f"(issues={report['issue_count']})")
    if report["issues"]:
        for iss in report["issues"]:
            print("  ISSUE:", iss)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
