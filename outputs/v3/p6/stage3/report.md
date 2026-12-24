# ARANYA Phase 6 — Stage 3 Report (Evidence Linkage Audit)

- **Branch:** `m2/p6-evidence-integration`
- **Determinism:** Output files omit run timestamps for byte-for-byte reproducibility.
- **Real audio observations:** `100` (BirdCLEF 2024, Western Ghats, India; capture dates present: `0`)
- **Real image observations:** `480` (CCT20, US California/Southwest — **NOT Western Ghats**; capture timestamps present: `480`)
- **Shared verified physical stations:** `0`
- **Real cross-modal links created:** **`0`** *(honest expected result — independent datasets)*
- **Synthetic linkage fixtures in real ledger:** **`0`** (isolated strictly under `tests/fixtures/p6_synthetic_linked.json`)
- **Stage 1 / Stage 2 / protected outputs modified:** `False`

## Relationship Counts (Real Data)

| Relationship | Count |
| --- | ---: |
| `independent` | 1 |
| `related` | 0 |
| `corroboration` | 0 |
| `co_occurrence` | 0 |
| `conflict` | 0 |
| `insufficient` | 0 |

## Interpretation

BirdCLEF 2024 (Indian Xeno-canto audio) and CCT20 (US camera-trap images) share zero verified physical stations, zero geographic overlap, and no common event timestamps. Therefore, **zero cross-modal links** are established. Synthetic linkage fixtures execute exclusively in `tests/test_phase6_linkage.py` under `allow_synthetic_test_mode=True`.
