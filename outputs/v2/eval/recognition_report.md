# ARANYA — Phase 2 Species-Reference Bank & Recognition Report

## Summary

| Modality | Reference Bank | Status | Key Outcome |
| --- | --- | --- | --- |
| **Audio (BirdCLEF 2024 WG)** | `outputs/v2/banks/audio_species_bank.npz` | **COMPLETE** | `25` species (`150` bank recs), **`5` held-out**, Top-1 **`0.900`**, Top-5 **`0.980`**, Macro-F1 **`0.883`**, Unknown-to-bank AUROC **`0.790`** |
| **Image (CCT20 US Fauna)** | `outputs/v2/banks/image_species_bank.npz` | **BLOCKED (Stop Condition)** | Leak-proof manifest complete (`1,440` rows, `12` classes, `2` held-out, `0` leakage). BioCLIP 2 inference stopped because this laptop has `1.06 GB` free RAM vs `3.62 GB` peak RSS required and lacks `open_clip_torch`/`timm`/weights. |

> **Scientific terminology:** Held-out species are strictly **unknown to our reference bank** — never described as *unknown to science* or *confirmed new species*. Audio embeddings use **BirdNET v2.4** (`is_perch=False`), not Google Perch v2. CCT20 is US camera-trap fauna, **not** Western Ghats biodiversity.

## Audio Reference Bank & Leak-Proof Evaluation (BirdCLEF 2024 Western Ghats)

- **Encoder:** `BirdNET-v2.4-fp16-litert-fallback` (`is_perch=False`, `1024`-dim, L2-normalized)
- **Recordings encoded:** `300` / `300` (`0` failed/missing)
- **Splits (0 author overlap, 0 location overlap within species):** `bank=150`, `val=50`, `test=50`, `held_out_test=50`
- **Held-out species (`5`):** `grejun2, indpit1, mawthr1, rewbul, tibfly3`
- **Known species minimum support:** `>= 3` bank recordings
- **Runtime:** model load `0.03` s, encode `530.51` s

### Validation-Only Threshold Calibration

- **Rule:** `val_known_quantile_0.10` (never inspected `test` or `held_out_test`)
- **Threshold (`top1_proto_sim`):** `0.725101`
- **Val known sim range:** min `0.6960`, median `0.8220`, max `0.9191`
- **Val known accept rate:** `0.900` (`n=50`)

### Held-Out Test Metrics

- **Known test queries:** `n=50`
- **Prototype Top-1 accuracy (closed-set):** **`0.9000`**
- **Prototype Top-5 accuracy (closed-set):** **`0.9800`**
- **Prototype Macro-F1 (closed-set):** **`0.8827`**
- **Nearest-neighbor Top-1 accuracy (closed-set):** `0.8000`
- **Unknown-to-bank queries (`held_out_test`):** `n=50`
- **Unknown-to-bank AUROC (`-top1_proto_sim`):** **`0.7904`**
- **Mean top-1 prototype similarity:** known **`0.8131`** vs held-out **`0.7633`**
- **At val-calibrated threshold `0.7251`:** TPR (held-out abstained) = `0.1200` (`6/50`), FPR (known falsely abstained) = `0.0400` (`2/50`), selective known Top-1 = `0.9167`

### Per-Species Known Test Precision / Recall / F1

| Species | Support | Precision | Recall | F1 |
| --- | ---: | ---: | ---: | ---: |
| `ashpri1` | 2 | 1.000 | 1.000 | 1.000 |
| `asikoe2` | 2 | 1.000 | 1.000 | 1.000 |
| `bkcbul1` | 2 | 0.000 | 0.000 | 0.000 |
| `blhori1` | 2 | 1.000 | 1.000 | 1.000 |
| `brcful1` | 2 | 1.000 | 1.000 | 1.000 |
| `brnhao1` | 2 | 1.000 | 1.000 | 1.000 |
| `cohcuc1` | 2 | 1.000 | 1.000 | 1.000 |
| `comior1` | 2 | 1.000 | 0.500 | 0.667 |
| `comtai1` | 2 | 1.000 | 1.000 | 1.000 |
| `grecou1` | 2 | 1.000 | 1.000 | 1.000 |
| `grewar3` | 2 | 1.000 | 1.000 | 1.000 |
| `grtdro1` | 2 | 0.500 | 1.000 | 0.667 |
| `gybpri1` | 2 | 1.000 | 1.000 | 1.000 |
| `insbab1` | 2 | 0.667 | 1.000 | 0.800 |
| `junbab2` | 2 | 1.000 | 1.000 | 1.000 |
| `junowl1` | 2 | 1.000 | 1.000 | 1.000 |
| `maghor2` | 2 | 1.000 | 0.500 | 0.667 |
| `placuc3` | 2 | 1.000 | 1.000 | 1.000 |
| `putbab1` | 2 | 0.667 | 1.000 | 0.800 |
| `rewlap1` | 2 | 1.000 | 1.000 | 1.000 |
| `ruftre2` | 2 | 1.000 | 1.000 | 1.000 |
| `stbkin1` | 2 | 1.000 | 0.500 | 0.667 |
| `whbbul2` | 2 | 1.000 | 1.000 | 1.000 |
| `whcbar1` | 2 | 1.000 | 1.000 | 1.000 |
| `whtkin2` | 2 | 0.667 | 1.000 | 0.800 |

## Image Reference Bank Status (CCT20 + BioCLIP 2)

- **Manifest & leak-proof splits:** **Complete** (`data/v2/image_manifest.csv`, `1,440` single-annotation US camera-trap images across `12` classes, `2` held-out: `cat`, `raccoon`; `0` location overlap, `0` sequence overlap).
- **Why paused (Stop Condition — CPU/memory constraints):**
  - Free RAM measured at `1.06 GB / 11.70 GB` vs BioCLIP 2 peak RSS `3.62 GB` (Person 3 verified smoke test).
  - `open_clip_torch`, `timm`, and `models_cache/bioclip-2` (`1.71 GB`) are not installed on this laptop.
  - Running MegaDetector V6 on `1,440` images on CPU takes ~`60–70` minutes on this machine.
- **Existing Person 3 embeddings:** Only `20` precomputed BioCLIP 2 crops exist (`outputs/images/bioclip_embeddings.npy`) — insufficient to build a valid `10 × ~100` reference bank without weakening the evaluation design.
- **Ready-to-run script:** Execute `scripts/build_image_species_bank_v2.py` on a machine with `>= 4 GB` free RAM, `open_clip_torch`, `timm`, and cached BioCLIP 2 weights.

## Limitations

- BirdCLEF 2024 metadata omits recording dates/session timestamps, so audio grouping uses connected components of `(author, rounded location)` per species.
- Small test support (`2` test recordings per known species, `50` known + `50` held-out) yields coarse per-species precision/recall steps (`0.0`, `0.5`, `1.0`).
- See `docs/encoder_exposure.md` for pretrained BirdNET v2.4 & BioCLIP 2 exposure analysis on held-out classes.
