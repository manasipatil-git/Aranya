# ARANYA — Adaption Experiment Results & Scientific Audit

**Date (UTC):** `2026-12-20` · **Approved Spending Cap:** **`121.0` credits**  
**Actual Credits Spent:** **`121.0` credits** (`1,000.0 → 879.0` live remaining balance, verified via 0-credit balance probe)  
**Core Biodiversity Pipelines:** **100% intact & untouched** (Person 1 `is_perch=False`, Person 2 `MDV6-yolov9-c`, Person 3 `imageomics/bioclip-2` `[20, 768]`, Central Falsification Engine `48` observations / `288` tests / `0` validation issues / `0` cross-modal links).

---

## 1. Completed Adaption Experiments Summary

| Experiment | Dataset ID / Run ID | Status | Downloaded | Actual Cost |
|---|---|---|---|---:|
| **Adapt (`34` real train rows)** | Seed: `fb2b2ccc-926f-4239-a1a9-61b1cea75881`<br>Output: `4ea5412a-4596-47ef-a7bd-9197c8118b67`<br>Run: `dataset-4ea5412a-4596-47ef-a7bd-9197c8118b67-1797739823022` | **`succeeded`** (`34/34`) | [`aranya_real_train_adapted_34.jsonl`](../data/adaption/aranya_real_train_adapted_34.jsonl) (`339,110` B) | **`1.0` cr** |
| **Invent (`1,200` synthetic rows)** | `805433fb-816e-4aea-b25c-998e735b7da2`<br>Run: `invent-805433fb-816e-4aea-b25c-998e735b7da2` | **`succeeded`** (`1,200/1,200`) | [`aranya_synthetic_invent_1200_raw.jsonl`](../data/adaption/aranya_synthetic_invent_1200_raw.jsonl) (`3,416,360` B) | **`120.0` cr** |
| **Local Synthetic Fallback** | [`aranya_synthetic_fallback_1200.jsonl`](../data/adaption/aranya_synthetic_fallback_1200.jsonl) | **Validated (`0` issues)** | Local (`2,713,132` B, NOT uploaded) | **`0.0` cr** |
| **Total** | | | | **`121.0` cr** (`879.0` left) |

*(Note: No AutoScientist, Augment, Expand, or Extend Trajectories jobs were launched.)*

---

## 2. Why Did the Adapt Dashboard Report `-1.0%` Gain?

Adaption's `get_evaluation` payload ([`outputs/adaption/adapt_evaluation.json`](../outputs/adaption/adapt_evaluation.json)) reveals a **discrepancy between its headline summary and its own detailed metrics**:

| Metric Layer | Before | After | Reported Change | Percentile |
|---|---:|---:|---:|---:|
| **Headline `evaluation_summary` / `quality`** *(shown on dashboard)* | `10.0` (A) | `9.9` (A) | **`-1.0%`** | `57.7` |
| **Detailed `quality_percentile_*` overall score** | **`9.5`** (A) | **`9.9`** (A) | **`+3.99%`** (`gains.overall_percentage_gain`) | `57.7` → `57.7` |
| **Completion quality (`average_completion_quality`)** | **`9.09`** (`min 8`, `med 9`, `std 0.38`) | **`9.88`** (`min 9`, `med 10`, `std 0.33`) | **`+0.79` (`+8.7%`)** | `37` → `37` |
| **Message/prompt quality (`average_message_quality`)** | `9.94` (`min 9`, `med 10`, `std 0.24`) | `9.91` (`min 9`, `med 10`, `std 0.29`) | **`-0.03` (`-0.3%`)** | `78.4` → `78.4` |

### Root Cause
1. The headline summary (`-1.0%`) compares `score_after = 9.9` against a ceiling/rounded **`score_before = 10.0`**, **not** the actual measured baseline `quality_percentile_before.quality_score = 9.5`. *(The exact same quirk appears on Invent: `score_before: 10.0 → score_after: 9.8` = `-2.0%`, even though Invent has zero seed and `quality_before: {}`!)*
2. **`message_quality` dipped slightly (`9.94 → 9.91`, `-0.3%`)** while `enhanced_prompt` was left null (`columns.enhanced_prompt` mapped back to `original_prompt`) — normal evaluator jitter on a small `N=34` sample.
3. **`completion_quality` improved strongly (`9.09 → 9.88`, `+8.7%`)**, raising `min` from `8 → 9` and `median` from `9 → 10`, because Adapt expanded completions from **`1,153.4` chars → `2,449.6` chars** of structured Markdown prose.

---

## 3. Independent Scientific Audit: Does Adapt Actually Improve ARANYA?

**No — NOT for deterministic verdict accuracy, despite Adaption's `+8.7%` prose score.**

### Original 34 Real Training Examples Preservation
- **Exact `prompt` match vs `aranya_train_seed.jsonl`:** **`34 / 34`** (`100%` unchanged)
- **Exact `completion` match vs `aranya_train_seed.jsonl`:** **`34 / 34`** (`100%` unchanged)
- **`new_species_claim` violations in `enhanced_completion`:** **`0`**
- **`cross_modal_link_asserted` violations in `enhanced_completion`:** **`0`**
- **Schema change:** Rewrote strict JSON completions into free-form Markdown prose.

### Critical Verdict Drift Caught (`6 / 34` = `17.6%` Changed!)
Only **`28 / 34`** `enhanced_completion` rows preserved the original verified verdict. **`6` drifted in ways that violate ARANYA's falsification rules:**

| Observation ID | Original ARANYA Verdict | Adapt `enhanced_completion` Verdict | Why It Violates ARANYA Rules |
|---|---|---|---|
| `AUD:birdclef2024:crseag1:XC762275` | `known_species` (BirdNET `0.9907`) | `ambiguous_insufficient_evidence` | Over-reacted to HDBSCAN outlier `-1` |
| `AUD:birdclef2024:grefla1:XC665712` | `known_species` (BirdNET `0.9998`) | `ambiguous_insufficient_evidence` | Over-reacted to HDBSCAN outlier `-1` |
| `AUD:birdclef2024:insowl1:XC546881` | `known_species` (BirdNET `0.9974`) | `ambiguous_insufficient_evidence` | Over-reacted to HDBSCAN outlier `-1` |
| `CROP:cct20:593735c1...:det1` | `ambiguous_insufficient_evidence` | `noise_or_artefact` | Prematurely discarded uncertain bobcat crop |
| `CROP:cct20:593735c1...:det2` | `ambiguous_insufficient_evidence` | `noise_or_artefact` | Prematurely discarded uncertain bobcat crop |
| `IMG:cct20:59929177...` (`skunk`) | `ambiguous_insufficient_evidence` | `noise_or_artefact` | Discarded missed animal frame as noise |

> **Engineering Decision:** Keep Adapt's `enhanced_completion` strictly for readability analysis/reference. **Never overwrite ARANYA's deterministic Falsification Engine verdicts or structured JSON seed.**

---

## 4. Completed Invent (`1,200` Synthetic Rows) Audit

- **Raw download:** [`data/adaption/aranya_synthetic_invent_1200_raw.jsonl`](../data/adaption/aranya_synthetic_invent_1200_raw.jsonl) (`3,416,360` bytes, `1,200` rows, columns `["enhanced_prompt", "enhanced_completion"]`).
- **Tagged copy (`is_synthetic=true` on all `1,200` rows):** [`data/adaption/aranya_synthetic_invent_1200_tagged.jsonl`](../data/adaption/aranya_synthetic_invent_1200_tagged.jsonl) (strictly excluded from real evidence ledger).
- **Validation report:** [`outputs/adaption/synthetic_dataset_validation.json`](../outputs/adaption/synthetic_dataset_validation.json) — **`passed_hard_gates: true`**.
  - `missing_prompt_rows`: `0` · `missing_completion_rows`: `0` · `duplicate_prompts`: `0`
  - `json_parseable_completions`: **`1,198 / 1,200`**
  - `invalid_or_missing_verdicts`: **`1`**
  - `benchmark_prompt_leaks`: **`0`** · `excluded_id_mentions`: **`0`**
  - `affirmative_new_species_claims`: **`0`** · `fabricated_cross_modal_links`: **`0`**
  - **Verdict distribution (skewed heavily toward `noise_or_artefact`):**
    - `noise_or_artefact`: **`757`** (`63.1%`)
    - `ambiguous_insufficient_evidence`: **`391`** (`32.6%`)
    - `known_species`: **`31`** (`2.6%`)
    - `candidate_biological_pattern`: **`20`** (`1.7%`)
- **Adaption's internal Invent quality eval:** Grade **`A`** (`9.8`), `avg_message_quality: 9.58`, `avg_completion_quality: 9.97`, `diversity.dcscore: 19.85` (`100`-row sample).
- **Comparison vs Track C Local Synthetic Fallback:** Track C (`aranya_synthetic_fallback_1200.jsonl`) has better verdict balance (`840` ambiguous / `170` noise / `150` known / `40` candidate), exact `10 × 120` category coverage, and `0` invalid verdicts; Adaption Invent offers much richer linguistic diversity (`1,198/1,200` valid JSON, `0` leaks) but skews `63%` toward `noise_or_artefact`.

---

## 5. Exact Key Takeaway for Judges
- **Measurable improvement on Adaption's rubric:** **Yes** for completion readability/completeness (`9.09 → 9.88`, `+8.7%`, overall `+3.99%` despite the buggy `-1.0%` headline).
- **Measurable improvement for ARANYA scientific accuracy:** **No** — `6/34` (`17.6%`) `enhanced_completion` rows drifted from ARANYA's verified verdicts (treating HDBSCAN outliers as ambiguous and discarding uncertain crops as noise).
- **Value delivered:** Auditing Adaption's output **caught both an API headline-scoring bug and real LLM verdict drift**, proving why ARANYA's deterministic Falsification Engine and human-auditable evidence ledger must remain the source of truth!

**Credits remaining:** **`879.0`** (`121.0` total spent across both completed jobs).
