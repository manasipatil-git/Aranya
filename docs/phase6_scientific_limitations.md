# ARANYA Phase 6 — Scientific Limitations & Evidence Boundaries

This document distinguishes **measured results**, **methodological limitations**, and **future research requirements**. It makes **no claim** of discovering a new species or achieving genuine multimodal corroboration.

## 1. Ten Explicit Limitations

1. **Independent datasets (no multimodal pairing):** BirdCLEF 2024 audio recordings and CCT20 camera-trap images come from completely separate studies, locations, equipment, and collection protocols.
2. **Geographic mismatch:** CCT20 represents **US California/Southwest camera-trap fauna** — **not** Western Ghats biodiversity. BirdCLEF 2024 covers Western Ghats, India bird recordings.
3. **Previously inspected BirdCLEF test set:** BirdCLEF's existing test partition was inspected during earlier development iterations (e.g., Phase 2–3 diagnostic reporting and Phase 5 degradation selection). Although thresholds were calibrated on validation/bank data (`val_known_vs_bank_LOSO_pseudo_unknown`), test-set results must be interpreted with awareness of prior exposure.
4. **Pretrained encoder exposure:** Held-out reference-bank species (`5` Western Ghats bird species; `2` CCT20 US classes: `cat`, `raccoon`) may already be represented inside pretrained **BirdNET v2.4** (`30/30` species appear in BirdNET `en_us.txt`; see [encoder_exposure.md](encoder_exposure.md)) and **BioCLIP 2**. Therefore, "unknown to our reference bank" does **not** mean "unknown to science" or truly novel to the backbone encoder.
5. **Unreliable image reference-bank matching:** BioCLIP 2 CCT20 open-set performance (`AUROC = 0.6505`, clean `FRR = 37.17%–38.22%`, `Unk FPR = 37.17%–38.92%`) and degradation collapse (`blur_r6` Top-1 `28.27%` cond / `22.50%` e2e; FRR `95.81%`) justify downgrading **every** image `matched_known_bank` result to `ambiguous_insufficient_evidence` (`reference_match_unconfirmed`), exposing `top1_predicted` solely as `possible_match`.
6. **Unavailable image quality metadata:** Local pixel-level image quality exists for only **`5 / 480`** integrated Stage 2 image observations (25 local raw frames / 20 crops). The remaining **`475 / 480`** observations explicitly carry `quality_status = "not_available"` and `quality_tier = "not_available"` — never assumed `clean` or `good`.
7. **Zero genuine cross-modal corroboration:** Stage 3 established **`0`** real cross-modal links because BirdCLEF lacks shared physical observation station IDs and matching capture timestamps with CCT20.
8. **Zero qualifying candidate biological patterns:** **`0`** of `16` clusters (`3` audio, `13` image) passed all seven Phase 4 candidate-promotion gates.
9. **Policy cutoffs, not universal biological constants:** All seven candidate-promotion thresholds (`MIN_CLUSTER_SIZE=3`, `MIN_INDEPENDENT_SOURCES=3`, `MAX_SINGLE_SOURCE_SHARE=0.60`, `MIN_USABLE_BIO_FRACTION=0.80`, `MIN_UNKNOWN_TO_BANK_FRACTION=0.70`, `ARTEFACT_DOMINANCE_FRACTION=0.50`, `MAX_TIME_WINDOW_CONCENTRATION=0.80`) are conservative policy cutoffs — **not** scientifically validated universal biological laws.
10. **Cannot establish new-species discovery:** ARANYA is an investigation-prioritisation and falsification prototype. Outputs never confirm a species new to science.

## 2. Measured Results vs Limitations vs Future Work

| Category | Measured Result (Verified) | Methodological Limitation | Future Research Requirement |
| --- | --- | --- | --- |
| Audio recognition (Phase 2/3) | BirdNET v2.4 (`is_perch=False`), `proto_margin @ 0.036451`, `AUROC 0.8816`, `38` `known_species` preserved in Phase 6 | Prior test-set inspection; `30/30` species in BirdNET labels; no standalone wind/rain/insect/speech corpus | Acquire fresh blind field recordings + licensed environmental-noise corpus |
| Image recognition (Phase 2.1/3/5.1) | BioCLIP 2 (`2957b322`), clean cond Top-1 `68.59%` vs e2e `54.58%` (`49` known misses); `blur_r6` cond `28.27%` | US CCT20 fauna only; high FRR/FPR trade-off; `475/480` missing local pixel quality | Build genuine Western Ghats camera-trap reference bank + compute pixel quality on full dataset |
| Cross-modal linkage (Stage 3) | **`0`** real cross-modal links (`independent: 1` dataset pair) | No co-located microphones/cameras, no shared `station_id`, no matching timestamps | Deploy synchronised co-located audio + camera-trap stations with NTP-verified UTC timestamps |
| Pattern discovery (Phase 4/6) | **`0`** `candidate_biological_pattern` verdicts across `16` clusters | Policy cutoffs; small sample size (`300` audio, `1,440` image manifest) | Scale multi-season monitoring and validate gates with domain ecologists |
