# ARANYA Phase 6 — Stage 1 Report (Unified Evidence Integration & Downgrade Ledger)

- **Generated (UTC):** `2026-12-24T04:55:53Z`
- **Branch:** `m2/p6-evidence-integration`
- **Prior outputs modified?** **No** (Phase 3, 4, 5, 5.1 read strictly read-only).
- **Dataset labels used for verdicts?** `False`
- **Thresholds modified?** `False`
- **Cross-modal links fabricated?** `0`
- **All 7 candidate-promotion gates unchanged?** `True`

## 1. Audio Observations (`n = 100`, Western Ghats BirdCLEF 2024)

Image-specific `reference_match_unconfirmed` rule was **NOT** applied to audio.

| Verdict | Original (Phase 3) | Integrated (Stage 1) |
| --- | ---: | ---: |
| `known_species` | 38 | 38 |
| `ambiguous_insufficient_evidence` | 62 | 60 |
| `noise_or_artefact` | 0 | 2 |
| `candidate_biological_pattern` | 0 | 0 |

- **Audio quality coverage:** `100 / 100` available (`0` `not_available`).
- **Downgraded rows:** `2` (objective Phase 5.1 `corrupt_signal` / `flat_noise_no_events` → `noise_or_artefact`).

## 2. Image Observations (`n = 480`, CCT20 US Fauna — NOT Western Ghats)

- **Detected (`ok`):** `394`
- **Detector misses (`no_animal_detection`):** `86`

| Verdict | Original (Phase 3 + misses) | Integrated (Stage 1) |
| --- | ---: | ---: |
| `known_species` | 205 | **0** |
| `ambiguous_insufficient_evidence` | 275 | **480** |
| `noise_or_artefact` | 0 | 0 |
| `candidate_biological_pattern` | 0 | 0 |

- **Image `matched_known_bank` downgraded (`reference_match_unconfirmed`):** **`205`** (matched class name preserved separately as `possible_match`, never confirmed).
- **Image quality coverage:** `5 / 480` available; **`475 / 480`** explicitly marked **`not_available`** (NEVER `clean`).

## 3. Clusters (`3` audio, `13` image — All 7 Candidate Gates Unchanged)

| Modality | Original (Phase 4) | Integrated (Stage 1) | Downgraded |
| --- | --- | --- | ---: |
| `audio` | `ambiguous: 3` | `ambiguous: 3` | 0 |
| `image` | `{"ambiguous_insufficient_evidence": 4, "known_species": 9}` | `{"ambiguous_insufficient_evidence": 13}` | **9** (`reference_match_unconfirmed`) |

## 4. Audit Trail

- `outputs/v3/p6/stage1/downgrade_audit_trail.csv`: **216** complete before/after audit records.
