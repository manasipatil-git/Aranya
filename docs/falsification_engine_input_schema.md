# ARANYA — Falsification Engine Input Schema

**Purpose:** Define the modality-neutral evidence record that the central ARANYA Falsification Engine accepts from **Person 1 (Audio)**, **Person 2 (Image Detection)**, and **Person 3 (Image Embeddings)** — without modifying any frozen pipeline outputs.

> **Core scientific rule:** ARANYA **never** declares a confirmed new species. An unusual signal that survives falsification checks is labeled **`candidate_biological_pattern`** (requiring expert field/taxonomic review).

---

## 1. Allowed System Verdicts (Exact 4-Value Enum)

| Verdict ID | Label | Meaning |
|---|---|---|
| `known_species` | **Known species** | Available evidence sufficiently resembles a recognized species (and is not contradicted by serious quality/artefact issues). |
| `noise_or_artefact` | **Noise / artefact** | Observation is likely explained by poor recording/image quality, interference, non-biological detection, clipping, silence, or equipment artefacts. |
| `candidate_biological_pattern` | **Candidate biological pattern** | An unusual biological signal **remains** after relevant quality, known-species, repeatability, stability, and artefact falsification checks. **Never** call this a confirmed new species. |
| `ambiguous_insufficient_evidence` | **Ambiguous / insufficient evidence** | Evidence conflicts, is incomplete (e.g., single recording, missing modality, untested repeatability), or cannot reliably support the other three verdicts. |

---

## 2. Unified Evidence Record Structure (JSON Contract)

Each observation submitted to the Falsification Engine uses this structure:

```json
{
  "observation_id": "AUD:birdclef2024:bkskit1:XC762276",
  "modality": "audio",
  "source_dataset": "birdclef-2024",
  "source_filename": "bkskit1/XC762276.ogg",
  "source_url_or_ref": "https://xeno-canto.org/762276",
  "linked_observation_ids": [],
  "link_status": "unlinked_independent_dataset",

  "dataset_context": {
    "dataset_label": "Elanus caeruleus",
    "dataset_common_name": "Black-winged Kite",
    "label_is_ground_truth": false,
    "location": { "latitude": 11.5971, "longitude": 76.119, "location_id": null },
    "capture_timestamp": null
  },

  "quality_evidence": {
    "audio_technically_usable": true,
    "audio_quality_flags": "ok",
    "duration_sec": 8.472,
    "silence_ratio": 0.019,
    "peak_amplitude": 0.67665,
    "image_detection_quality": null,
    "image_detection_category": null,
    "image_detection_confidence": null
  },

  "model_predictions": {
    "classifier_name": "BirdNET-v2.4-fp16-litert",
    "predicted_common_name": "Water Rail",
    "predicted_scientific_name": "Rallus aquaticus",
    "confidence": 0.71,
    "confidence_tier": "high",
    "n_detections": 4,
    "matches_dataset_label": false,
    "processing_status": "ok"
  },

  "embedding_evidence": {
    "embedding_file": "outputs/audio/birdnet_embeddings.npy",
    "embedding_row": 0,
    "embedding_model": "BirdNET-v2.4-fp16-litert-fallback",
    "embedding_dim": 1024,
    "is_perch": false,
    "is_l2_normalized": true,
    "known_species_similarity": null,
    "nearest_neighbor_similarity": 0.6335,
    "mean_similarity_to_others": 0.5759,
    "nearest_neighbor_ref": "goflea1/XC537761.ogg"
  },

  "clustering_and_stability": {
    "algorithm": "HDBSCAN",
    "cluster_id": -1,
    "is_outlier": true,
    "cluster_stability_flag": "both_outlier",
    "sensitivity_consistent": true
  },

  "repeatability_evidence": {
    "status": "untested_single_recording_per_species",
    "n_same_species_or_pattern_obs": 1,
    "repeatable": null
  },

  "noise_and_artefact_evidence": {
    "possible_noise_or_artefact": false,
    "artefact_notes": "none"
  },

  "missing_or_insufficient_evidence": [
    "repeatability_untested_single_recording",
    "embedding_is_birdnet_fallback_not_perch_v2",
    "no_linked_camera_trap_observation"
  ],

  "evidence_ledger": {
    "supporting_unusual_pattern": [
      "BirdNET Top-1 (Water Rail, 0.710) disagrees with dataset label (Black-winged Kite)",
      "HDBSCAN outlier (-1) across tested parameter settings"
    ],
    "challenging_unusual_pattern": [
      "Dataset labels are not independent ground truth; recording may contain background species or model confusion",
      "Repeatability across multiple recordings is untested (n=1)"
    ]
  },

  "verdict": "ambiguous_insufficient_evidence",
  "verdict_rationale": "BirdNET predicted Water Rail (0.710), disagreeing with dataset label Black-winged Kite; check for multi-species background or misclassification."
}
```

---

## 3. Field Mapping from Frozen Person 1 Audio Files

| Engine Section / Field | Exact Frozen Source File & Column |
|---|---|
| `source_filename` | `audio_investigation_queue.csv` → `filename` |
| `dataset_context.dataset_label` | `audio_investigation_queue.csv` → `dataset_scientific_name` |
| `dataset_context.dataset_common_name` | `audio_investigation_queue.csv` → `dataset_common_name` |
| `dataset_context.location` | `audio_metadata.csv` → `latitude`, `longitude` (join on `filename`) |
| `source_url_or_ref` | `audio_metadata.csv` → `url` (join on `filename`) |
| `quality_evidence.audio_technically_usable` | `audio_investigation_queue.csv` → `ev1_audio_technically_usable` |
| `quality_evidence.audio_quality_flags` | `audio_quality_report.csv` → `quality_flags` |
| `quality_evidence.duration_sec` / `silence_ratio` / `peak_amplitude` | `audio_investigation_queue.csv` → `duration_sec`, `silence_ratio`, `peak_amplitude` |
| `model_predictions.predicted_common_name` | `audio_investigation_queue.csv` → `birdnet_prediction` |
| `model_predictions.predicted_scientific_name` | `audio_investigation_queue.csv` → `birdnet_predicted_scientific` |
| `model_predictions.confidence` / `confidence_tier` | `audio_investigation_queue.csv` → `ev3_birdnet_confidence`, `birdnet_confidence_tier` |
| `model_predictions.matches_dataset_label` | `audio_investigation_queue.csv` → `birdnet_matches_dataset_label` |
| `model_predictions.classifier_name` / `processing_status` | `birdnet_results.csv` → `model_name`, `processing_status` |
| `embedding_evidence.embedding_file` / `embedding_row` / `embedding_model` / `is_perch` | `audio_embedding_index.csv` → `embedding_file`, `embedding_row`, `embedding_model`, `is_perch` |
| `embedding_evidence.embedding_dim` / `is_l2_normalized` | `audio_embedding_index.csv` → `embedding_dim`, `is_l2_normalized` |
| `embedding_evidence.nearest_neighbor_similarity` / `mean_similarity_to_others` / `nearest_neighbor_ref` | `audio_investigation_queue.csv` → `ev4_nearest_neighbor_similarity`, `ev4_mean_similarity_to_others`, `ev4_nearest_neighbor_file` |
| `clustering_and_stability.cluster_id` / `is_outlier` / `cluster_stability_flag` | `audio_investigation_queue.csv` → `ev5_hdbscan_cluster_id`, `ev6_is_hdbscan_outlier`, `ev5_cluster_stability_flag` |
| `clustering_and_stability.sensitivity_consistent` | `audio_hdbscan_sensitivity.csv` (all 4 runs gave `2` clusters, `11` outliers) |
| `repeatability_evidence.status` | `audio_investigation_queue.csv` → `ev7_repeatability_status` |
| `noise_and_artefact_evidence.possible_noise_or_artefact` / `artefact_notes` | `audio_investigation_queue.csv` → `ev8_possible_noise_or_artefact`, `ev8_artefact_notes` |
| `verdict` (preliminary) / `verdict_rationale` | `audio_investigation_queue.csv` → `preliminary_verdict`, `investigation_reason` |

*(For `modality="image"`, Person 2 populates `quality_evidence.image_detection_*` and `dataset_context`, and Person 3 populates `embedding_evidence.*` with `is_perch=null` and `embedding_model` set to the BioCLIP 2 identifier; audio-only fields remain `null`.)*

---

## 4. Minimum Falsification Decision Rules (Guideline for Central Engine)

Evaluate checks in order so easy explanations disprove unusual patterns **before** escalating:

1. **Technical / artefact gate → `noise_or_artefact`:**  
   Unusable audio, decode error, heavy clipping/silence, or non-biological image detection (`person`, `vehicle`, `empty`).
2. **Known-species check → `known_species`:**  
   Confident known-species prediction (agreeing with reference similarity / metadata when available) and no serious contradicting evidence.  
   *(Important demo rule: an **HDBSCAN outlier** that is confidently recognized — e.g., `gryfra` at `0.9807` or `emedov2` at `0.9211` — stays **`known_species`**.)*
3. **Missing / conflicting evidence gate → `ambiguous_insufficient_evidence`:**  
   Low/no detection, label mismatch, untested repeatability (`n=1`), or unstable clustering.  
   *(All 3 flagged cases in Person 1's frozen 20-recording milestone correctly stop here: `lesyel1`, `bkskit1`, `ruftre2`.)*
4. **Surviving unusual signal → `candidate_biological_pattern`:**  
   Only when **all** of the following hold:
   - Technically usable & free of major noise/artefact explanations.
   - Low similarity to known species (not explained by a recognized taxon).
   - Repeatable across multiple independent observations (`repeatable == true`).
   - Forms a stable cluster across parameter sensitivity checks.
   - Recorded with explicit supporting & challenging evidence for human review.
   - **Never labeled a confirmed new species.**

---

## 5. Handling Missing Evidence

- Never substitute `0` or `false` for unknown/missing values — use `null` and add a concise reason code to `missing_or_insufficient_evidence`.
- Examples of valid missing-evidence flags:
  - `repeatability_untested_single_recording`
  - `embedding_is_birdnet_fallback_not_perch_v2`
  - `no_linked_camera_trap_observation`
  - `missing_capture_timestamp`
  - `missing_geolocation`
  - `image_detection_confidence_missing`
  - `known_species_reference_index_unavailable`
