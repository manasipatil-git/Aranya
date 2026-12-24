# ARANYA Phase 6 — Stage 2 Report (Falsification Checks, Final Verdicts & Queue)

- **Branch:** `m2/p6-evidence-integration`
- **Determinism:** Output files are strictly sorted and omit run timestamps for byte-for-byte reproducibility.
- **Check order:** `provenance_validation -> observation_quality -> detection_status -> reference_bank_matcher_reliability -> geographic_plausibility -> evidence_linkage_status`
- **Dataset labels used in decision logic:** `False`
- **Thresholds modified:** `False`
- **Cross-modal links created:** `0` (`unlinked_independent_dataset`)
- **Synthetic records in real ledger:** `0`
- **All 7 Phase 4 candidate-promotion gates unchanged:** `True`
- **Prior Stage 1 and protected outputs modified:** `False`

## 1. Verdict Summary (Original vs Final Stage 2)

| Scope | `known_species` | `ambiguous_insufficient_evidence` | `noise_or_artefact` | `candidate_biological_pattern` | Changed |
| --- | ---: | ---: | ---: | ---: | ---: |
| Audio obs (`n=100`, orig) | 38 | 62 | 0 | 0 | — |
| **Audio obs (`n=100`, final)** | **38** | **60** | **2** | **0** | 2 |
| Image obs (`n=480`, orig) | 205 | 275 | 0 | 0 | — |
| **Image obs (`n=480`, final)** | **0** | **480** | **0** | **0** | 205 |
| Audio clusters (`n=3`, final) | 0 | 3 | 0 | 0 | 0 |
| Image clusters (`n=13`, orig) | 9 | 4 | 0 | 0 | — |
| **Image clusters (`n=13`, final)** | **0** | **13** | **0** | **0** | 9 |

## 2. Quality & Geographic Safeguards

- **Audio quality coverage:** `100 / 100` available (`0` `not_available`).
- **Image quality coverage:** `5 / 480` available; **`475 / 480`** explicitly marked **`not_available`** (never assumed `clean`).
- **Geographic disclosure:** CCT20 represents US California/Southwest camera-trap fauna (**NOT Western Ghats**); flagged as `review_flag` only, never triggering automatic verdict changes.
- **Image `possible_match` separation:** All `205` downgraded image observations expose `top1_predicted` separately as `possible_match` (`possible_match_unconfirmed`).

## 3. Prioritised Investigation Queue (`candidate_queue.csv`, `n=596`)

| Priority | Count |
| --- | ---: |
| `critical` (1) | 6 |
| `high` (2) | 72 |
| `medium` (3) | 478 |
| `low` (4) | 40 |

## 4. Deliverables

- `outputs/v3/p6/stage2/records.json` (`596` records)
- `outputs/v3/p6/stage2/verdicts.csv` (`596` rows)
- `outputs/v3/p6/stage2/changes.csv` (`216` changed rows)
- `outputs/v3/p6/stage2/candidate_queue.csv` (`596` rows)
- `outputs/v3/p6/stage2/input_hashes.json` (`11` SHA-256 entries)
- `outputs/v3/p6/stage2/report.md`
