# ARANYA — Phase 4 Automated Test Report

**Command:** `.\.venv\Scripts\python.exe -m pytest -v`  
**Result:** **`47 passed in 11.84s`** (`39` prior tests + `8` new Phase 4 tests; `0` failed, `0` errors)

## Phase 4 Tests (`tests/test_phase4_discovery.py`)

| Test | Safeguard Verified | Result |
| --- | --- | :---: |
| `test_clustering_api_accepts_zero_labels` | Clustering/stability APIs & `ClusterObservation` accept zero species labels | PASS |
| `test_single_observation_and_outlier_cannot_become_candidate` | Single observation and noise/outlier (`-1`) never become candidates | PASS |
| `test_single_source_cluster_rejected` | Single-camera / single-source cluster rejected & flagged | PASS |
| `test_unstable_cluster_cannot_become_candidate` | Unstable cluster (`persistence < 0.60` / `consistency < 0.60`) rejected | PASS |
| `test_artefact_dominated_and_narrow_time_window_rejected` | Artefact-dominated cluster → `noise_or_artefact`; narrow 2h window flagged | PASS |
| `test_three_independent_sources_and_controlled_fixture_reach_candidate` | Controlled fixture through real HDBSCAN + 25-resample stability + 7-gate falsification reaches `candidate_biological_pattern` (with `"NOT a confirmed new species"`) | PASS |
| `test_synthetic_observations_excluded_from_real_ledger` | `is_synthetic=True` rejected/excluded before entering real evidence ledger | PASS |
| `test_saved_phase4_outputs_independence_and_verdict_validity` | `cross_modal_links == 0`, canonical 4 verdicts, zero new-species claims | PASS |

## Backup Manifest & Safety Checks

- `backups/person1_audio_completed/MANIFEST_SHA256.txt`: **`22` OK, `0` BAD**
- `backups/baseline_v1/MANIFEST_SHA256.txt`: **`87` OK, `0` BAD**
- `outputs/v2/image_bank_colab_SHA256.txt`: **`7` OK, `0` BAD**
- Privacy/secret scan across all `16` Phase 4 files: **`0` hits**
- Protected files diff: **empty (`0` changes)**
