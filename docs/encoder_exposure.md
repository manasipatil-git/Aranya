# ARANYA — Pretrained Encoder Exposure Analysis

**Date:** 2026-12-23  
**Phase:** Phase 2 (`m2/p2-species-banks`)  
**Models examined:**
- **Audio encoder:** BirdNET v2.4 (`fp16` LiteRT, `1024`-dim embeddings, **`is_perch=False`**)
- **Image encoder:** BioCLIP 2 (`imageomics/bioclip-2 @ 2957b322090f9cb17ae72c71981c7218a28d81e0`, `768`-dim embeddings)

---

## Core Scientific Interpretation

Holding a species out of ARANYA's **local reference bank** only makes it **unknown to our reference bank** — it does **not** make the species unknown to the pretrained encoder, and it **never** establishes discovery of a novel species unknown to science.

---

## 1. Audio Encoder — BirdNET v2.4 (`6,522` Pretrained Labels)

Verified directly against the cached label file `models_cache/birdnet/acoustic-models/v2.4/tf/labels/en_us.txt` (`6,522` total classes).

### Known Exposure Summary

- **Total Phase 2 Western Ghats species (`data/v2/audio_manifest.csv`):** `30`
- **Present in BirdNET v2.4 label list:** **`30 / 30` (100%)**
- **Held-out from ARANYA's reference bank (`5 / 30`):** **`5 / 5` (100%) ARE ALREADY in BirdNET v2.4**

### Exact Held-Out Audio Species Verification

| BirdCLEF Code | Scientific Name | Role in Phase 2 | In BirdNET v2.4 (`en_us.txt`) | Interpretation |
| --- | --- | --- | :---: | --- |
| `grejun2` | *Gallus sonneratii* | `held_out_test` | **Yes** | Known to BirdNET v2.4; **only** unknown to ARANYA's 25-species bank |
| `indpit1` | *Pitta brachyura* | `held_out_test` | **Yes** | Known to BirdNET v2.4; **only** unknown to ARANYA's 25-species bank |
| `mawthr1` | *Myophonus horsfieldii* | `held_out_test` | **Yes** | Known to BirdNET v2.4; **only** unknown to ARANYA's 25-species bank |
| `rewbul` | *Pycnonotus jocosus* | `held_out_test` | **Yes** | Known to BirdNET v2.4; **only** unknown to ARANYA's 25-species bank |
| `tibfly3` | *Cyornis tickelliae* | `held_out_test` | **Yes** | Known to BirdNET v2.4; **only** unknown to ARANYA's 25-species bank |

All `25` bank species (`ashpri1`, `asikoe2`, `bkcbul1`, `blhori1`, `brcful1`, `brnhao1`, `cohcuc1`, `comior1`, `comtai1`, `grecou1`, `grewar3`, `grtdro1`, `gybpri1`, `insbab1`, `junbab2`, `junowl1`, `maghor2`, `placuc3`, `putbab1`, `rewlap1`, `ruftre2`, `stbkin1`, `whbbul2`, `whcbar1`, `whtkin2`) are likewise present in `en_us.txt`.

### What Is Known vs Unknown vs Unverifiable (BirdNET v2.4)

- **Known:** All `30/30` species (including all `5/5` held-out species) were explicitly included as supervised classification targets in BirdNET v2.4. Embedding geometry for those `5` species is therefore *well-structured* relative to truly unseen vocalizations or non-bird taxa.
- **Implication for metrics:** Unknown-to-bank AUROC/TPR/FPR on these `5` held-out species likely **overestimates** how cleanly ARANYA's prototype threshold would reject genuinely unfamiliar taxa or novel bioacoustic signals not covered by BirdNET v2.4.
- **Unverifiable locally:** BirdNET v2.4 does not distribute a recording-level Xeno-Canto training manifest, so whether specific BirdCLEF 2024 audio files (originating from Xeno-Canto) appeared verbatim in BirdNET v2.4's training data cannot be verified from the repository.
- **Note on dates/sessions:** BirdCLEF 2024 `train_metadata.csv` has no recording date or session timestamp; grouping prevents within-species `author` and rounded `location` leakage, not same-day acoustic-survey correlation across different authors at distant coordinates.

---

## 2. Image Encoder — BioCLIP 2 (`imageomics/bioclip-2`)

**Revision pinned in Person 3 outputs:** `2957b322090f9cb17ae72c71981c7218a28d81e0`  
**Phase 2 image manifest (`data/v2/image_manifest.csv`):** `12` US camera-trap classes (`1,440` single-annotation images; CCT20 is **US California/Southwest fauna**, **not** Western Ghats biodiversity).

### Held-Out Image Classes (`2 / 12`)

| CCT20 Class | Common Taxon | Role in Phase 2 Manifest | Expected BioCLIP 2 Exposure | Basis |
| --- | --- | --- | --- | --- |
| `cat` | *Felis catus* | `held_out_test` | **High likelihood (known taxon)** | Ubiquitous domestic/feral mammal represented heavily in web & biodiversity corpora |
| `raccoon` | *Procyon lotor* | `held_out_test` | **High likelihood (known taxon)** | Common North American mammal well represented in iNaturalist / biodiversity image corpora |

### What Is Known vs Unknown vs Unverifiable (BioCLIP 2)

- **Known:** BioCLIP 2 is a large-scale biological vision-language foundation model trained on broad biodiversity image-text corpora (including TreeOfLife-200M-scale sources derived from GBIF/iNaturalist/EOL/BioScan). Both `cat` and `raccoon` (and the 10 bank classes: `bird`, `bobcat`, `coyote`, `deer`, `fox`, `opossum`, `rabbit`, `skunk`, `squirrel`, `rodent`) are widespread taxa; broad label categories like `bird` and `rodent` aggregate many distinct species.
- **Unknown / Unverifiable locally:** Exact image-level membership of individual CCT20 frames in BioCLIP 2's pretraining corpus cannot be checked without the model's full training-set image manifest. Likewise, Phase 2's full 1,440-image BioCLIP 2 inference was **not executed on this laptop** due to the stop condition (`1.06 GB` free RAM observed at preflight vs `3.62 GB` peak RSS required, plus missing `open_clip_torch`, `timm`, and `1.71 GB` weights).
- **Implication:** Even after Phase 2's CCT20 image bank is executed on a machine with `>= 4 GB` free RAM, rejecting `cat` or `raccoon` measures **open-set abstention relative to our 10-class prototype bank**, NOT novel-species recognition by BioCLIP 2.

---

## 3. Recommended Safeguards for Downstream Falsification Engine (Phase 3+)

1. Always label abstentions as **`unknown_to_bank`** ("unknown to our reference bank"), never "unknown species" or "novel taxon".
2. Treat BirdNET v2.4's `6,522`-class pretraining list as a known-exposure baseline and test future abstention logic against **genuinely out-of-vocabulary sounds** (e.g., non-avian fauna, wind/rain/insect/equipment noise, or species absent from `en_us.txt`) before drawing generalization conclusions.
3. Keep CCT20 (US fauna) and BirdCLEF 2024 (Western Ghats birds) strictly separate — **zero** cross-modal corroboration claims.
