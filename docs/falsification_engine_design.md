# ARANYA — Central Falsification Engine Design

**OOTY HACKS 2026** · Mission 02: *Beyond the Canopy — Multimodal AI for Biodiversity Discovery & Unknown Species Recognition*

---

## 1. Architecture & Data Flow

```text
Person 1 (Frozen Audio Pipeline)        Person 2 (Camera-Trap Detection)      Person 3 (Pending)
  outputs/audio/*.csv, *.npy              outputs/images/*.csv                  outputs/images/bioclip_*
              │                                       │                                    │
              └───────────────────┬───────────────────┴──────────────────┬─────────────────┘
                                  ▼                                      ▼
                  [A] Evidence Collector (`src/falsification_engine/evidence_collector.py`)
                        • Reads real files only (never modifies upstream outputs)
                        • Validates observation IDs, bboxes, embedding dims/finiteness/alignment
                        • Keeps BirdCLEF audio & CCT20 images strictly unlinked
                                  │
                                  ▼
                  [B] Falsification Test Engine (`src/falsification_engine/falsification_tests.py`)
                        1. signal_quality        4. repeatability
                        2. known_species         5. cluster_stability
                        3. noise_and_artefact    6. ecological_plausibility
                        Statuses: passed | failed | inconclusive | not_available
                                  │
                                  ▼
                  [C] Verdict Generator & [D] Investigation Queue (`verdict_generator.py`)
                        Verdicts: known_species | noise_or_artefact |
                                  candidate_biological_pattern | ambiguous_insufficient_evidence
                        Outputs: outputs/falsification/{evidence_records.json,
                                 falsification_results.csv, verdicts.csv,
                                 investigation_queue.csv, system_status.json}
                                  │
                                  ▼
                  [E] Streamlit Dashboard (`src/dashboard/app.py`)
                        9 interactive sections using real data only
```

---

## 2. Scientific Assumptions & Core Rules

1. **Active falsification before discovery:** Unusual signals are challenged against known species, signal quality, artefacts/non-wildlife triggers, repeatability, cluster stability, and ecological context **before** escalation.
2. **Never claim a new species:** The strongest unusual verdict is **`candidate_biological_pattern`** (requiring expert field and taxonomic review), never a confirmed new species.
3. **Dataset labels ≠ ground truth:** BirdCLEF/Xeno-canto and CCT20 labels are metadata context (`label_is_ground_truth=False`). Real contradictions in our data (`empty`-labeled image with `2` `person` detections; `bkskit1` predicted *Water Rail*) demonstrate why.
4. **Missing evidence ≠ failed hypothesis:** `not_available` (e.g., pending BioCLIP 2 embeddings, single-recording repeatability) never fails a biological hypothesis — it safely yields `ambiguous_insufficient_evidence`.
5. **No fabricated links or scores:**
   - BirdCLEF 2024 audio and CCT20 camera-trap images are independent datasets (`cross_modal_links = 0`).
   - Verdicts never manufacture composite numerical confidence scores; only raw upstream model scores are displayed.
   - Audio embeddings remain explicitly labeled **`is_perch=False`** (`BirdNET-v2.4-fp16-litert-fallback`).
6. **Outlier ≠ unknown species:** Confident known species that sit as HDBSCAN outliers (`gryfra` `0.9807`, `emedov2` `0.9211`) remain **`known_species`**.

---

## 3. Verdict Definitions

| Verdict | Criteria |
|---|---|
| `known_species` | `known_species == passed`, signal/artefact checks not failed, zero blocking validation issues. |
| `noise_or_artefact` | Unusable/corrupted audio, major audio artefacts, non-wildlife detection (`person`/`vehicle`), or confirmed empty frame (`empty` + `empty`). |
| `candidate_biological_pattern` | `signal_quality == passed`, `noise_and_artefact == passed`, `known_species == failed`, `repeatability == passed`, `cluster_stability == passed`, and zero validation issues. **NOT a confirmed new species.** |
| `ambiguous_insufficient_evidence` | Default when evidence conflicts, is incomplete, awaits BioCLIP 2, or lacks repeatability. |

---

## 4. Current Real-Data Results (`48` Observations)

- **Audio (`20`):** `17` `known_species`, `3` `ambiguous_insufficient_evidence` (`lesyel1`, `bkskit1`, `ruftre2`).
- **Image (`28`):** `5` `noise_or_artefact` (`3` `vehicle`, `2` `person`), `23` `ambiguous_insufficient_evidence` (`19` animal crops awaiting BioCLIP 2, `1` `empty`-labeled low-conf `animal`, `3` animal-labeled `no_detection`).
- **Candidate patterns:** `0` *(scientifically honest — repeatability is untested and BioCLIP 2 is pending).*
- **Cross-modal links:** `0` · **Validation issues:** `0`.

---

## 5. BioCLIP 2 Integration (When Person 3 Pushes)

`EvidenceCollector.collect_image_records()` automatically detects:
- `outputs/images/bioclip_embeddings.npy`
- `outputs/images/image_embedding_index.csv`

When both exist, it validates dtype, 2D shape, finiteness, contiguous `embedding_row`, and unique `crop_filename` alignment, then attaches cosine nearest-neighbor similarity directly to each `CROP:` record and updates `system_status.json` + the dashboard banner automatically.

---

## 6. How to Run

### Run the Central Falsification Engine
```powershell
python -m src.falsification_engine.pipeline
```

### Run the Automated Tests (stdlib `unittest`, also `pytest`-compatible)
```powershell
python -m unittest discover -s tests -v
```

### Launch the Streamlit Dashboard
```powershell
streamlit run src/dashboard/app.py
```

---

## 7. Known Limitations

1. **BioCLIP 2 pending (Person 3):** Species-level image checks remain `not_available`.
2. **Audio embeddings fallback:** BirdNET v2.4 (`is_perch=False`) instead of Google Perch v2.
3. **Single recording per audio species:** Independent audio repeatability is `not_available`.
4. **No external range database:** Ecological plausibility lacks eBird/GBIF/IUCN range layers and audio capture timestamps.
5. **Independent datasets:** Audio and image records cannot corroborate one another without genuinely co-collected field events.
