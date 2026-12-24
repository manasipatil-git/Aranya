# ARANYA Phase 6 — Stage 5 Final Scientific Audit Report

- **Branch:** `m2/p6-evidence-integration`
- **Overall audit status:** **`PASS`**
- **New-species discovery claimed?** `False`
- **Multimodal corroboration claimed?** `False`

## 1. Scientific Integrity Checks

| Check | Result | Details |
| --- | --- | --- |
| **Label-deletion/scrambling invariance** | **PASS** | `596` records compared, `0` mismatches |
| **Two-run determinism & saved hash match** | **PASS** | SHA-256 `26fcd09b54f4180f...` matches saved Stage 2 |
| **Provenance & input hash integrity** | **PASS** | `11` input SHA-256 hashes verified, `0` mismatches |
| **Synthetic isolation** | **PASS** | `0` synthetic records in Stage 2 |
| **Cross-modal linkage honesty** | **PASS** | `0` real cross-modal links |
| **End-to-end traceability** | **PASS** | `9` representative observations/clusters verified across all 7 layers |

## 2. Final Verdict Counts

- **Audio observations (`100`):** `{'known_species': 38, 'ambiguous_insufficient_evidence': 60, 'noise_or_artefact': 2, 'candidate_biological_pattern': 0}`
- **Image observations (`480`):** `{'known_species': 0, 'ambiguous_insufficient_evidence': 480, 'noise_or_artefact': 0, 'candidate_biological_pattern': 0}`
- **Clusters (`16`):** `{'known_species': 0, 'ambiguous_insufficient_evidence': 16, 'noise_or_artefact': 0, 'candidate_biological_pattern': 0}`
- **Qualifying `candidate_biological_pattern` verdicts:** **`0`**

## 3. Failed Candidate-Promotion Gates Summary (`16` clusters)

| Gate | Failed Clusters |
| --- | ---: |
| `bank_rejected` | 14 / 16 |
| `min_independent_sources` | 3 / 16 |
| `no_artefact_explanation` | 1 / 16 |
| `stable_cluster` | 7 / 16 |
| `sufficient_evidence` | 2 / 16 |

## 4. Key Limitations (Full List in `docs/phase6_scientific_limitations.md`)

- BirdCLEF 2024 and CCT20 (US fauna, NOT Western Ghats) are independent datasets (`0` cross-modal links).
- Image quality is unavailable (`not_available`) for **`475 / 480`** image observations.
- All image `matched_known_bank` matches are downgraded to `ambiguous_insufficient_evidence` (`reference_match_unconfirmed`).
- Current outputs cannot establish new-species discovery.
