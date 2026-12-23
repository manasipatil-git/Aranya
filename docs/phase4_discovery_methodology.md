# ARANYA — Phase 4 Discovery & Candidate Biological Patterns Methodology

**Branch:** `m2/p4-discovery`  
**Base commit (Phase 3.1):** `afbaedfaa4518ea6011465aa9ace3de87ea9a3da`  
**Outputs directory:** `outputs/v3/p4/`

---

## 1. Objective & Scope

Identify **recurring, unfamiliar biological patterns** using unsupervised clustering, multi-resample stability testing, and cluster-level falsification — keeping BirdCLEF 2024 Western Ghats **audio** and CCT20 US camera-trap **images** strictly independent (`0` cross-modal links).

- **Zero label leakage:** Dataset species labels, held-out flags, and splits are **never** passed into clustering, resampling stability, cluster falsification, or candidate verdict generation. They are used **strictly post-hoc** to compute purity and NMI for evaluation.
- **Zero new-species claims:** A `candidate_biological_pattern` means a recurring, stable, artefact-free cluster **unknown to our reference bank** warranting specialist review — **never** a confirmed new species.
- **Zero forced discoveries:** Returning **`0` genuine candidates** on the current dataset is explicitly acceptable and reported honestly.

---

## 2. Workstream Architecture (`src/discovery_v3/`)

1. **Unsupervised Pattern Discovery (`clustering.py`):**
   - Primary algorithm: `sklearn.cluster.HDBSCAN(metric="precomputed")` on cosine distance `D = clip(1 - U U^T, 0, 2)` over L2-normalized real embeddings (`BirdNET v2.4` `1024`-dim `is_perch=False` for audio; `BioCLIP 2` `768`-dim `imageomics/bioclip-2@2957b322090f9cb17ae72c71981c7218a28d81e0` for images).
   - Secondary unsupervised comparator: Agglomerative average-linkage cosine clustering (for structural sanity comparison).
   - Parameter sensitivity grid evaluated independently per modality; ARI computed across parameter settings (no labels used).
   - Records cluster IDs, membership, noise/outliers (`-1`), cluster sizes, intra-cluster mean cosine similarity, and exact seed/parameters.

2. **Cluster Stability (`clustering.py`):**
   - **`25` reproducible resampling runs** (`seed=42`, uniform `80%` subsampling without replacement — never stratified by labels!).
   - Measures per cluster:
     - **Persistence:** mean best Jaccard overlap of each full-data cluster's subsampled members against resample clusters.
     - **Membership consistency:** mean co-clustering probability among pairs of members present in the same resample.
     - **Size variation:** mean, std, min, and max matched resample cluster size.
     - **Noise assignment consistency:** fraction of resamples where a full-data outlier (`-1`) stays `-1`.

3. **Cluster-Level Falsification (`cluster_falsification.py`):**
   - Excludes any record with `is_synthetic=True` before entering the real evidence ledger.
   - Checks:
     - **Source independence:** distinct `(author, loc_key)` for audio; distinct `location_id` (and `seq_id`) for image. Flags single-source concentration (`max_single_source_share > 0.60` or `n_independent_sources < 3`).
     - **Time-of-day concentration:** where real timestamps exist (CCT20 images), flags `>= 80%` of observations falling inside a single 2-hour window (sun-glare / scheduled vehicle / shadow proxy). Audio `capture_date` is missing in BirdCLEF 2024 metadata and is explicitly marked `not_available` (never fabricated).
     - **Quality & artefact checks:** fraction of usable biological signals vs `confirmed_artefact`, `corrupt_signal`, `confirmed_non_wildlife_trigger`, or quality cautions.
     - **Reference-bank rejection:** fraction of cluster members marked `unknown_to_bank` by frozen Phase 3.1 label-free open-set outputs (`proto_margin @ 0.0365` audio, `nn_sim @ 0.9216` image).

4. **7-Gate `candidate_biological_pattern` Verdict Rule:**
   A cluster receives `candidate_biological_pattern` **only if all 7 gates pass**:
   1. **Usable biological signal** (`usable_bio_fraction >= 0.80`).
   2. **Reference-bank rejection** (`unknown_to_bank_fraction >= 0.70`).
   3. **No convincing artefact explanation** (passes artefact, quality, and time-window glare checks).
   4. **At least `3` independent sources** (`n_independent_sources >= 3` and `max_single_source_share <= 0.60`).
   5. **Stable cluster membership** (`persistence >= 0.60` and `membership_consistency >= 0.60` across `>= 20` resamples).
   6. **Sufficient evidence** (`cluster_size >= 3` real observations with finite embeddings).
   7. **No unresolved critical contradiction** (`validation_issue_count == 0`).

   - Single observations, isolated outliers (`cluster_id == -1`), and single-source clusters **can never** become candidates.
   - Artefact-dominated clusters (`artefact_fraction >= 0.50`) become `noise_or_artefact`.
   - Bank-matched clean clusters (`bank_matched_fraction >= 0.70` and `usable_bio_fraction >= 0.80`) become `known_species`.
   - Everything else retains `ambiguous_insufficient_evidence`.

5. **Post-Hoc Evaluation Only (`scripts/run_phase4_discovery.py`):**
   - After clusters, stability, falsification, and verdicts are frozen, computes cluster **purity**, **NMI**, **noise share**, and held-out species composition strictly for reporting — never fed back into clustering or verdicts.
   - Evaluated on the **unseen open-set query streams** (`audio: n=100` test+held-out; `image: n=394` test+held-out valid crops) — the realistic discovery scenario where bank embeddings are not mixed in — plus exploratory clustering stats across the full encoded manifests (`audio: n=300`, `image: n=1,187`).

---

## 3. Protected Files & Scientific Safeguards

- Untouched: `backups/`, `outputs/{audio,images,falsification,adaption}/`, `outputs/v2/`, `data/{audio,images,adaption,v2}/`, `requirements.txt`.
- Zero paid Adaption calls (`0` credits spent).
- All Phase 4 outputs live strictly under `outputs/v3/p4/`.
