# ARANYA Mission 12 — Stage 3 Ghost Observation Engine Report

- **Partition:** **`CAL` only (`60` sites, `0` BLIND labels accessed)**
- **Valid survey-species observations modelled:** **`25653`** (`Model A` present `n=12762`, `pos_rate=0.2561`; `Model B` absent `n=12891`, `pos_rate=0.0527`)
- **Cross-validation:** Exact Stage 2 `5`-fold region-stratified, site-grouped (`seed=42`); all imputers/scalers/encoders fit inside training folds only.
- **Calibration plot generated:** `outputs/ghost/calibration_plot_stage3.png` (`True`)
- **Stage 1 & 2 outputs modified?** `False`

## 1. Best Penalised Logistic Models (5-Fold OOF CAL Metrics)

| Model | Best Spec | `C` | Brier (95% Site CI) | Log Loss | ROC-AUC | Precision@0.5 | Recall@0.5 | ECE (10-bin) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Model A: $P(\text{det} \mid \text{present})$** | `interaction` | `0.1` | `0.1664` (`[0.1605, 0.1719]`) | `0.5070` | `0.7224` | `0.615` | `0.211` | `0.0108` |
| **Model B: $P(\text{false report} \mid \text{absent})$** | `interaction` | `0.1` | `0.0489` (`[0.0451, 0.0523]`) | `0.1980` | `0.6569` | `0.000` | `0.000` | `0.0012` |

### Top Drivers (Standardised Log-Odds Coefficients — Observational, NOT Causal!)

- **Model A (True Detection):** `[{'feature': 'num__audio_x_audio_suit', 'coef': 0.8398, 'odds_ratio': 2.316}, {'feature': 'num__camera_x_camera_suit', 'coef': 0.6227, 'odds_ratio': 1.864}, {'feature': 'num__camera_x_obstruction', 'coef': -0.5052, 'odds_ratio': 0.6034}, {'feature': 'num__effort_ratio', 'coef': 0.3792, 'odds_ratio': 1.4611}, {'feature': 'num__audio_x_noise', 'coef': -0.3609, 'odds_ratio': 0.697}, {'feature': 'cat__firmware_F1', 'coef': -0.2843, 'odds_ratio': 0.7526}]`
- **Model B (False Positive):** `[{'feature': 'num__audio_x_noise', 'coef': 0.4858, 'odds_ratio': 1.6255}, {'feature': 'cat__species_id_SP08', 'coef': -0.4139, 'odds_ratio': 0.6611}, {'feature': 'num__camera_x_obstruction', 'coef': 0.4022, 'odds_ratio': 1.4952}, {'feature': 'cat__firmware_F1', 'coef': -0.3059, 'odds_ratio': 0.7365}, {'feature': 'cat__firmware_F2', 'coef': 0.2919, 'odds_ratio': 1.339}, {'feature': 'cat__modality_audio', 'coef': -0.2708, 'odds_ratio': 0.7628}]`

### Leave-One-Region-Out Coefficient Stability

- **Model A:** `{'CENTRAL': {'cat__firmware_F2': 0.2681, 'cat__time_of_day_night': -0.0377, 'num__f2_x_night': -0.0032, 'cat__modality_camera': -0.0068, 'num__noise_index_clean': -0.1462, 'num__obstruction_index_clean': -0.0414, 'num__rain_index_clean': -0.2604, 'num__effort_ratio': 0.3455}, 'NORTH': {'cat__firmware_F2': 0.2686, 'cat__time_of_day_night': -0.0173, 'num__f2_x_night': -0.0239, 'cat__modality_camera': -0.109, 'num__noise_index_clean': -0.1243, 'num__obstruction_index_clean': -0.0209, 'num__rain_index_clean': -0.2616, 'num__effort_ratio': 0.3445}, 'SOUTH': {'cat__firmware_F2': 0.0531, 'cat__time_of_day_night': -0.0482, 'num__f2_x_night': 0.1552, 'cat__modality_camera': 0.0694, 'num__noise_index_clean': -0.1058, 'num__obstruction_index_clean': -0.0284, 'num__rain_index_clean': -0.2535, 'num__effort_ratio': 0.4413}}`
- **Model B:** `{'CENTRAL': {'cat__firmware_F2': 0.29, 'cat__time_of_day_night': -0.0539, 'num__f2_x_night': 0.134, 'cat__modality_camera': 0.1661, 'num__noise_index_clean': 0.0297, 'num__obstruction_index_clean': 0.0099, 'num__rain_index_clean': 0.1026, 'num__effort_ratio': 0.0746}, 'NORTH': {'cat__firmware_F2': 0.2833, 'cat__time_of_day_night': -0.1001, 'num__f2_x_night': 0.0873, 'cat__modality_camera': 0.1883, 'num__noise_index_clean': 0.013, 'num__obstruction_index_clean': -0.0466, 'num__rain_index_clean': -0.0166, 'num__effort_ratio': 0.1324}, 'SOUTH': {'cat__firmware_F2': 0.0886, 'cat__time_of_day_night': -0.0157, 'num__f2_x_night': 0.237, 'cat__modality_camera': 0.2231, 'num__noise_index_clean': 0.0263, 'num__obstruction_index_clean': 0.0352, 'num__rain_index_clean': 0.0053, 'num__effort_ratio': 0.1633}}`

## 2. Continuous `model_score_clean` Diagnostic (`TP` vs `FP` vs `TN` vs `FN`)

```json
{'TP': {'n': 3268, 'mean': 0.755, 'median': 0.7515, 'p90': 0.9182}, 'FN': {'n': 9494, 'mean': 0.1876, 'median': 0.1602, 'p90': 0.4014}, 'FP': {'n': 679, 'mean': 0.7525, 'median': 0.7473, 'p90': 0.9298}, 'TN': {'n': 12212, 'mean': 0.1665, 'median': 0.1466, 'p90': 0.3358}}
```

## 3. Firmware × Night-Time Confounding & SOUTH Transition to `F2`

- **Early waves (`W0–W1`) `F1` night rows (`n=6` groups):** mean FP rate = **`0.0364`**, mean true det rate = **`0.2550`**.
- **SOUTH wave × firmware false-positive rates** (see full table in `outputs/ghost/firmware_confounding_analysis.csv`):

| Wave | Firmware | Time of Day | `n_absent` | FP Rate | `n_present` | True Det Rate |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| `W0` | `F1` | `dawn` | 348 | **0.035** | 411 | 0.336 |
| `W0` | `F1` | `day` | 330 | **0.036** | 386 | 0.267 |
| `W0` | `F1` | `night` | 332 | **0.021** | 389 | 0.293 |
| `W1` | `F1` | `dawn` | 315 | **0.064** | 408 | 0.260 |
| `W1` | `F1` | `day` | 318 | **0.053** | 402 | 0.224 |
| `W1` | `F1` | `night` | 287 | **0.052** | 365 | 0.238 |
| `W2` | `F2` | `dawn` | 331 | **0.082** | 375 | 0.387 |
| `W2` | `F2` | `day` | 337 | **0.098** | 373 | 0.338 |
| `W2` | `F2` | `night` | 342 | **0.108** | 376 | 0.338 |
| `W3` | `F2` | `dawn` | 361 | **0.136** | 395 | 0.304 |
| `W3` | `F2` | `day` | 346 | **0.072** | 373 | 0.241 |
| `W3` | `F2` | `night` | 348 | **0.083** | 388 | 0.317 |

> **Confounding & non-causal safeguard:** Firmware rollout (`F1` → `F2`) is strongly correlated with wave, region (`SOUTH W2–W3`), and night-time observations. Observational associations below show *where* false positives concentrate — they do **NOT** prove firmware alone *causes* the change. We do **NOT** claim the `SOUTH` phantom surge is resolved until Stage 4's full false-positive-correcting occupancy model is validated out-of-fold.

## 4. Stage 2 Integrity Check #8 (Brier == ECE Verification)

- **Baseline A Brier:** `0.25458` · **ECE (5-bin):** `0.25458` · **Diff:** `0.0`
- **Finding:** EXACT MATHEMATICAL IDENTITY (not a bug): For binary {0, 1} predictions, Brier = (FP+FN)/n, and ECE = (n0/n)*|0 - FN/n0| + (n1/n)*|1 - TP/n1| = (FN+FP)/n. So Brier == ECE == misclassification rate for every deterministic binary baseline (A, B k=2/3/4), while continuous Baseline C correctly differs (Brier=0.2487 vs ECE=0.2355).
- **Regional CAL reference occupancy independently verified:** `{'CENTRAL_W0': 0.51, 'CENTRAL_W1': 0.515, 'CENTRAL_W2': 0.44, 'CENTRAL_W3': 0.415, 'NORTH_W0': 0.5, 'NORTH_W1': 0.505, 'NORTH_W2': 0.48, 'NORTH_W3': 0.455, 'SOUTH_W0': 0.54, 'SOUTH_W1': 0.555, 'SOUTH_W2': 0.525, 'SOUTH_W3': 0.525}`

## 5. Limitations & Next Step (Stage 4)

- This stage models observation probabilities **only** (conditioned on known `occupied` in `CAL`); it does **not** yet infer latent occupancy $z$ without labels (required for `BLIND` sites!).
- Stage 4 must combine **Model A ($p_{11}$)** and **Model B ($p_{10}$)** inside a proper **false-positive-aware occupancy likelihood** (Royle-Link / Bayesian hierarchical model) with dynamic habitat covariates across waves `W0–W3`!
