# ARANYA Mission 12 — Stage 5 Ghost Ledger & Uncertainty Engine Report

- **Total ledger records:** **`4,800`** (`2,400` `CAL` OOF + `2,400` `BLIND` inference only)
- **Model version:** `ghost_dynamic_hmm_fp_v1.0` (bootstrap refits: **`B=200`** CAL site-level refits, `seed=42`)
- **CAL-calibrated classification thresholds:** `thr_low = 0.35`, `thr_high = 0.65` *(decisive coverage=92.58%, high-prob precision=0.954, low-prob NPV=0.929)*
- **BLIND labels accessed / accuracy computed?** **`False`**
- **Synthetic detector outputs tagged?** **`True`** (`is_synthetic = True`)
- **Stage 1–4 outputs modified?** **`False`**

## 1. Four-Component Uncertainty Decomposition (Mean by Partition & Region)

| Partition | Region | State SD | Param SD (`B=200`) | Two-Spec Model Sens | Miss Risk | False-Rep Risk | Log-Lik Evid. Contrast |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `BLIND` | `CENTRAL` | 0.1846 | 0.0298 | 0.0272 | 0.0632 | 0.4089 | 5.411 |
| `BLIND` | `NORTH` | 0.2030 | 0.0313 | 0.0319 | 0.1145 | 0.3760 | 4.395 |
| `BLIND` | `SOUTH` | 0.1609 | 0.0260 | 0.0210 | 0.0310 | 0.4826 | 6.279 |
| `CAL` | `CENTRAL` | 0.1867 | 0.0319 | 0.0249 | 0.0609 | 0.3995 | 5.391 |
| `CAL` | `NORTH` | 0.2124 | 0.0345 | 0.0341 | 0.1087 | 0.3741 | 4.405 |
| `CAL` | `SOUTH` | 0.1812 | 0.0310 | 0.0228 | 0.0369 | 0.5034 | 5.933 |

## 2. Ecological Status Distribution

| Partition | Region | Status | Count |
| --- | --- | --- | ---: |
| `BLIND` | `CENTRAL` | `ghost_report_suspect` | 136 |
| `BLIND` | `CENTRAL` | `likely_local_loss` | 228 |
| `BLIND` | `CENTRAL` | `likely_persisting` | 375 |
| `BLIND` | `CENTRAL` | `silent_survivor_suspect` | 12 |
| `BLIND` | `CENTRAL` | `unresolved` | 49 |
| `BLIND` | `NORTH` | `ghost_report_suspect` | 123 |
| `BLIND` | `NORTH` | `likely_local_loss` | 257 |
| `BLIND` | `NORTH` | `likely_persisting` | 338 |
| `BLIND` | `NORTH` | `silent_survivor_suspect` | 28 |
| `BLIND` | `NORTH` | `unresolved` | 54 |
| `BLIND` | `SOUTH` | `ghost_report_suspect` | 168 |
| `BLIND` | `SOUTH` | `likely_local_loss` | 199 |
| `BLIND` | `SOUTH` | `likely_persisting` | 387 |
| `BLIND` | `SOUTH` | `silent_survivor_suspect` | 8 |
| `BLIND` | `SOUTH` | `unresolved` | 38 |
| `CAL` | `CENTRAL` | `ghost_report_suspect` | 154 |
| `CAL` | `CENTRAL` | `likely_local_loss` | 253 |
| `CAL` | `CENTRAL` | `likely_persisting` | 327 |
| `CAL` | `CENTRAL` | `silent_survivor_suspect` | 6 |
| `CAL` | `CENTRAL` | `unresolved` | 60 |
| `CAL` | `NORTH` | `ghost_report_suspect` | 125 |
| `CAL` | `NORTH` | `likely_local_loss` | 276 |
| `CAL` | `NORTH` | `likely_persisting` | 308 |
| `CAL` | `NORTH` | `silent_survivor_suspect` | 24 |
| `CAL` | `NORTH` | `unresolved` | 67 |
| `CAL` | `SOUTH` | `ghost_report_suspect` | 173 |
| `CAL` | `SOUTH` | `likely_local_loss` | 178 |
| `CAL` | `SOUTH` | `likely_persisting` | 390 |
| `CAL` | `SOUTH` | `silent_survivor_suspect` | 8 |
| `CAL` | `SOUTH` | `unresolved` | 51 |

## 3. Sample Plain-English Explanations (`CAL`)

- **`likely_persisting`** (`SITE-002|SP02|W0`): Estimated presence is high (0.99) supported by 11 usable visit(s) and 2 valid positive report(s) (parameter SD=0.00). Likely persisting; not abundance.
- **`likely_local_loss`** (`SITE-002|SP01|W1`): Low estimated presence (0.02) with 0 positive reports across 11 usable visit(s) (miss risk=0.11). Suspected local absence/loss — NOT confirmed extinction.
- **`silent_survivor_suspect`** (`SITE-002|SP02|W3`): Zero positive detector reports across 9 usable visits, yet estimated presence is 0.88 with miss risk=0.38. Possible undetected ('silent') presence.
- **`ghost_report_suspect`** (`SITE-002|SP01|W0`): 1 positive detector report(s) occurred, but the false-positive-aware model assigns low presence probability (0.13; false-report risk=0.39). Suspected phantom/false report.
- **`unresolved`** (`SITE-002|SP07|W1`): Intermediate presence probability (0.44) with 11 usable visit(s), 2 positive report(s), miss risk=0.05, false-report risk=0.43. Retained as unresolved for review.

## 4. Scientific Safeguards & Limitations

- `sqrt(p*(1-p))` is reported strictly as **state uncertainty**, separated from **parameter uncertainty** (`B=200` site-level bootstrap refits — for `CAL`, out-of-bag draws only; for `BLIND`, all `200` draws are strictly out-of-sample), **two-specification model sensitivity** (`|p_habitat - p_compact|`; does not capture full structural model uncertainty), and **observation uncertainty** (miss risk, false-report risk under conditional independence, and `log_likelihood_evidence_contrast` — NOT KL divergence; stored in column `monitoring_information` for schema compatibility).
- These four uncertainty components are **never** combined into an unsupported single total uncertainty score.
- Suspected local losses (`likely_local_loss`) are **never** described as confirmed extinctions.
