# ARANYA — Phase 4 Discovery Metrics & Evaluation

- **Runtime:** `0.85 s` | **Resamples:** `25` | **Seed:** `42` | **Cross-modal links:** `0`

| Modality (Unseen Stream) | Clusters | Noise Share | Purity (non-noise) | NMI (all) | Candidates |
| --- | ---: | ---: | ---: | ---: | ---: |
| Audio (`n=100`, WG BirdCLEF) | 2 | 0.07 | 0.129 | 0.1824 | **`0`** |
| Image (`n=394`, CCT20 US fauna) | 12 | 0.5482 | 0.8034 | 0.3715 | **`0`** |

> Total `candidate_biological_pattern` clusters: **`0`** (`5` unfamiliar clusters inspected and rejected/held as ambiguous).

**Note:** All purity/NMI scores are strictly post-hoc; dataset labels never entered clustering or verdict generation. CCT20 is US fauna, not Western Ghats.
