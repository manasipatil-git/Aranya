# ARANYA Mission 12 (The Ghost Population) — Stage 1 Data Quality Report

- **Source archive:** `PS2_THE_GHOST_POPULATION_Datasets_Final.zip` (`data/ghost/raw/`, preserved unchanged)
- **CAL / BLIND labels accessed?** **`False`** (`reference_occupancy.csv` quarantined — SHA-256 recorded only)
- **Species presence / occupancy estimated?** **`False`** (deferred to later stages)
- **All detector outputs tagged synthetic?** **`True`** (`is_synthetic_detector_output = True`)
- **Is `event_count` animal abundance?** **`False`** (`event_count_is_abundance = False`)

## 1. Record Reconciliation

| Entity | Expected | Raw | Exact Dupes Removed | Cleaned Actual | Conflicts | Match? |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Sites | 120 | 120 | 0 | **120** | 0 | `True` |
| Regions | 3 | 3 | 0 | **3** | 0 | `True` |
| Species | 10 | 10 | 0 | **10** | 0 | `True` |
| Survey waves | 4 | 4 | 0 | **4** | 0 | `True` |
| Surveys | 5760 | 5864 | 104 | **5760** | 0 | `True` |
| Detector outputs | 57600 | 58637 | 1037 | **57600** | 0 | `True` |
| Habitat records | 480 | 492 | 12 | **480** | 0 | `True` |

- **Orphaned detector `survey_id` values after standardisation:** `0`

## 2. Survey Effort & Duration Audit (`n = 5760`)

| Effort Status | Count | Treatment |
| --- | ---: | --- |
| `excessive_duration_gt_scheduled` | 15 | Explicitly unknown / flagged |
| `invalid_negative_effort` | 19 | Explicitly unknown / flagged |
| `missing_effort_unknown` | 57 | Explicitly unknown / flagged |
| `valid` | 5226 | Usable |
| `zero_effort_no_information` | 443 | No information (NOT absence) |

- **Modalities:** `{'audio': 2880, 'camera': 2880}`
- **Firmwares:** `{'F1': 4160, 'F2': 1600}`
- **Time of day:** `{'night': 1920, 'dawn': 1920, 'day': 1920}`
- **Scheduled minutes:** `{60: 2880, 240: 2880}`

## 3. Detector Score & Event Count Audit (`n = 57600`)

| Score Status | Count |
| --- | ---: |
| `invalid_error_code_1.14` | 85 |
| `invalid_error_code_neg_0.12` | 110 |
| `missing` | 5078 |
| `valid` | 52327 |

| Score Format | Count |
| --- | ---: |
| `decimal` | 52067 |
| `decimal_error_code` | 195 |
| `missing` | 5078 |
| `percent_converted` | 260 |

- **`reported_detection` status:** `{'valid_binary': 52687, 'missing': 4702, 'valid_boolean_converted': 211}`
- **`event_count` status:** `{'valid': 52770, 'missing': 4695, 'invalid_negative_sentinel': 135}` *(never treated as animal abundance)*
- **Rows valid for detection (`score_status == 'valid'` AND `effort_status == 'valid'`):** **`51424` / `57600`**

## 4. CAL / BLIND Partition Boundary Note

No partition/split column exists in sites.csv, surveys.csv, habitat_by_wave.csv, or detector_outputs.csv. CAL/BLIND partition boundaries likely reside in reference_occupancy.csv, which was strictly quarantined and NOT opened in Stage 1.

## 5. Audit Trail

- `outputs/ghost/cleaning_audit.csv`: **`2359`** logged cleaning decisions (every duplicate removal, identifier standardisation, percent conversion, invalid score, effort anomaly, and out-of-range environmental index).
