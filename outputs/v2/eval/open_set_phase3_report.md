# ARANYA — Phase 3: Label-Free, Open-Set Verdict Evaluation

**Generated (UTC):** `2026-12-23T19:56:35Z`  
**Bootstrap:** `n_boot=2000`, stratified (`known` & `held_out` resampled separately), `seed=42`  
**Note on spec:** No standalone Phase 3 specification document existed in `docs/`; this implementation enforces the standing scientific safeguards (`docs/falsification_engine_input_schema.md`, `docs/encoder_exposure.md`) and strictly label-free, zero-leakage open-set evaluation.

## Standing Validation Limitations (Identified Before Threshold Selection)

1. **Zero held-out species in `val`:** Both `audio_manifest.csv` (`val=50`) and `image_manifest.csv` (`val=202`) contain *only* known classes in `val`. Calibration therefore uses **leave-one-species-out (LOSO) pseudo-unknowns inside `bank`** vs known `val` observations — never `test` or `held_out_test`.
2. **Encoder exposure:** All `5/5` held-out audio species are present in BirdNET v2.4's `6,522`-class label list; `cat` and `raccoon` are ubiquitous taxa likely exposed in BioCLIP 2. `unknown_to_bank` measures **reference-bank abstention**, never novel-to-science discovery.
3. **Modest test sample sizes:** Audio (`n=50` known, `n=50` held-out) yields wide 95% CIs (~±0.09–0.12).
4. **Independent modalities:** BirdCLEF 2024 Western Ghats audio and CCT20 US camera-trap images remain strictly unlinked (`0` cross-modal links).

## AUDIO — `Western_Ghats_BirdCLEF2024`

- **Model:** `BirdNET-v2.4-fp16-litert-fallback` (`is_perch=False`)
- **Counts:** `bank=150` (`25` classes), `val=50`, `test_known=50`, `test_held_out=50`
- **Non-OK manifest rows:** `0` (`technical_status={}` → **`verdicts={}`**; detector misses are never classified as `noise_or_artefact`)
- **Calibration-selected score (`val_known` vs `bank_LOSO`):** **`proto_margin`** @ `0.0365` (never tuned on test)

| Operating Point | Score | Thr | AUROC (95% CI) | TPR Unknown (95% CI) | FPR Known (95% CI) | Bal. Acc (95% CI) | Sel. Known Top-1 |
| --- | --- | ---: | --- | --- | --- | --- | ---: |
| Phase 2 baseline (`val_q10`) | `top1_proto_sim` | `0.7251` | `0.7904` `[0.6912, 0.8728]` | `0.1200` `[0.04, 0.22]` | `0.0400` `[0.0, 0.1]` | `0.5400` `[0.49, 0.59]` | `0.9167` |
| Phase 3 selected (`youden_loso`) | `proto_margin` | `0.0365` | `0.8816` `[0.8084, 0.9484]` | `0.9800` `[0.92, 1.0]` | `0.2600` `[0.14, 0.38]` | `0.8600` `[0.8, 0.92]` | `1.0` |

- **Paired delta vs Phase 2 baseline:** ΔAUROC = **`+0.0912`** `95% CI [0.0092, 0.1816]` (clear gain: `True`), ΔBal.Acc = **`+0.3200`** `95% CI [0.24, 0.39]` (clear gain: `True`).

### All Pre-Specified Scores & Operating Points (No Cherry-Picking)

| Score | Operating Point | Thr | AUROC (95% CI) | TPR Unknown | Unk. Accept (1−TPR) | FPR / False Rej. | Bal. Acc |
| --- | --- | ---: | --- | ---: | ---: | ---: | ---: |
| `top1_proto_sim` | `val_q10` | `0.7251` | `0.7904` `[0.6912, 0.8728]` | `0.1200` | `0.8800` | `0.0400` | `0.5400` |
| `top1_proto_sim` | `val_q20` | `0.7628` | `0.7904` `[0.6912, 0.8728]` | `0.5000` | `0.5000` | `0.2000` | `0.6500` |
| `top1_proto_sim` | `youden_loso` | `0.7914` | `0.7904` `[0.6912, 0.8728]` | `0.7600` | `0.2400` | `0.3200` | `0.7200` |
| `nn_sim` | `val_q10` | `0.7076` | `0.7012` `[0.5968, 0.7988]` | `0.2200` | `0.7800` | `0.1000` | `0.5600` |
| `nn_sim` | `val_q20` | `0.7357` | `0.7012` `[0.5968, 0.7988]` | `0.5000` | `0.5000` | `0.2800` | `0.6100` |
| `nn_sim` | `youden_loso` | `0.7712` | `0.7012` `[0.5968, 0.7988]` | `0.7600` | `0.2400` | `0.4600` | `0.6500` |
| `proto_margin` | `val_q10` | `0.0113` | `0.8816` `[0.8084, 0.9484]` | `0.6400` | `0.3600` | `0.1400` | `0.7500` |
| `proto_margin` | `val_q20` | `0.0246` | `0.8816` `[0.8084, 0.9484]` | `0.9400` | `0.0600` | `0.2200` | `0.8600` |
| `proto_margin` | `youden_loso` | `0.0365` | `0.8816` `[0.8084, 0.9484]` | `0.9800` | `0.0200` | `0.2600` | `0.8600` |
| `top1_zscore` | `val_q10` | `-2.1738` | `0.7044` `[0.5888, 0.8036]` | `0.2000` | `0.8000` | `0.0600` | `0.5700` |
| `top1_zscore` | `val_q20` | `-0.9404` | `0.7044` `[0.5888, 0.8036]` | `0.5200` | `0.4800` | `0.2200` | `0.6500` |
| `top1_zscore` | `youden_loso` | `-0.2157` | `0.7044` `[0.5888, 0.8036]` | `0.6800` | `0.3200` | `0.3400` | `0.6700` |

### Test-Set Label-Free Verdict Breakdown

- `known` → **`ambiguous_insufficient_evidence`**: `13`
- `known` → **`known_species`**: `37`
- `held_out (unknown_to_bank)` → **`ambiguous_insufficient_evidence`**: `49`
- `held_out (unknown_to_bank)` → **`known_species`**: `1`

## IMAGE — `US_California_Southwest_CameraTraps (NOT Western Ghats)`

- **Model:** `imageomics/bioclip-2`
- **Counts:** `bank=591` (`10` classes), `val=202`, `test_known=191`, `test_held_out=203`
- **Non-OK manifest rows:** `253` (`technical_status={'detector_no_detection': 253}` → **`verdicts={'ambiguous_insufficient_evidence': 253}`**; detector misses are never classified as `noise_or_artefact`)
- **Calibration-selected score (`val_known` vs `bank_LOSO`):** **`nn_sim`** @ `0.9216` (never tuned on test)

| Operating Point | Score | Thr | AUROC (95% CI) | TPR Unknown (95% CI) | FPR Known (95% CI) | Bal. Acc (95% CI) | Sel. Known Top-1 |
| --- | --- | ---: | --- | --- | --- | --- | ---: |
| Phase 2 baseline (`val_q10`) | `top1_proto_sim` | `0.8566` | `0.6663` `[0.6114, 0.7209]` | `0.1330` `[0.0887, 0.1823]` | `0.0838` `[0.0471, 0.1257]` | `0.5246` `[0.4946, 0.5573]` | `0.7257` |
| Phase 3 selected (`youden_loso`) | `nn_sim` | `0.9216` | `0.6505` `[0.5951, 0.7055]` | `0.5813` `[0.5171, 0.6502]` | `0.3717` `[0.3037, 0.4398]` | `0.6048` `[0.5567, 0.653]` | `0.7667` |

- **Paired delta vs Phase 2 baseline:** ΔAUROC = **`-0.0158`** `95% CI [-0.0655, 0.034]` (clear gain: `False`), ΔBal.Acc = **`+0.0802`** `95% CI [0.032, 0.1288]` (clear gain: `True`).

### All Pre-Specified Scores & Operating Points (No Cherry-Picking)

| Score | Operating Point | Thr | AUROC (95% CI) | TPR Unknown | Unk. Accept (1−TPR) | FPR / False Rej. | Bal. Acc |
| --- | --- | ---: | --- | ---: | ---: | ---: | ---: |
| `top1_proto_sim` | `val_q10` | `0.8566` | `0.6663` `[0.6114, 0.7209]` | `0.1330` | `0.8670` | `0.0838` | `0.5246` |
| `top1_proto_sim` | `val_q20` | `0.8724` | `0.6663` `[0.6114, 0.7209]` | `0.2365` | `0.7635` | `0.1780` | `0.5292` |
| `top1_proto_sim` | `youden_loso` | `0.9179` | `0.6663` `[0.6114, 0.7209]` | `0.8571` | `0.1429` | `0.5445` | `0.6563` |
| `nn_sim` | `val_q10` | `0.8816` | `0.6505` `[0.5951, 0.7055]` | `0.2414` | `0.7586` | `0.1099` | `0.5657` |
| `nn_sim` | `val_q20` | `0.9023` | `0.6505` `[0.5951, 0.7055]` | `0.4039` | `0.5961` | `0.2408` | `0.5816` |
| `nn_sim` | `youden_loso` | `0.9216` | `0.6505` `[0.5951, 0.7055]` | `0.5813` | `0.4187` | `0.3717` | `0.6048` |
| `proto_margin` | `val_q10` | `0.0039` | `0.7643` `[0.7127, 0.8084]` | `0.2315` | `0.7685` | `0.0890` | `0.5713` |
| `proto_margin` | `val_q20` | `0.0105` | `0.7643` `[0.7127, 0.8084]` | `0.4877` | `0.5123` | `0.1832` | `0.6522` |
| `proto_margin` | `youden_loso` | `0.0284` | `0.7643` `[0.7127, 0.8084]` | `0.9212` | `0.0788` | `0.4974` | `0.7119` |
| `top1_zscore` | `val_q10` | `-0.9677` | `0.6672` `[0.6142, 0.7203]` | `0.1281` | `0.8719` | `0.0628` | `0.5326` |
| `top1_zscore` | `val_q20` | `-0.4657` | `0.6672` `[0.6142, 0.7203]` | `0.3300` | `0.6700` | `0.1780` | `0.5760` |
| `top1_zscore` | `youden_loso` | `-0.1733` | `0.6672` `[0.6142, 0.7203]` | `0.5271` | `0.4729` | `0.2513` | `0.6379` |

### Test-Set Label-Free Verdict Breakdown

- `known` → **`ambiguous_insufficient_evidence`**: `71`
- `known` → **`known_species`**: `120`
- `held_out (unknown_to_bank)` → **`ambiguous_insufficient_evidence`**: `118`
- `held_out (unknown_to_bank)` → **`known_species`**: `85`
