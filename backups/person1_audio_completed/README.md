# ARANYA — Person 1: Audio Pipeline

OOTY HACKS 2026 — Mission 02: *Beyond the Canopy — Multimodal AI for Biodiversity Discovery & Unknown Species Recognition*

This folder contains the **working Person 1 (Audio Pipeline)** demonstration using **20 Western Ghats / Nilgiris recordings** from BirdCLEF 2024.

## Project Structure

```text
Aranya/
├── data/
│   └── audio/
│       ├── train_metadata.csv          # BirdCLEF 2024 metadata (gitignored)
│       ├── sample_metadata.csv         # Selected 20 Western Ghats species
│       └── sample_audio/               # 20 individual .ogg recordings (gitignored)
├── outputs/
│   └── audio/
│       ├── audio_metadata.csv
│       ├── audio_quality_report.csv
│       ├── birdnet_results.csv
│       ├── birdnet_segments.csv
│       ├── birdnet_embeddings.npy      # Fallback embeddings (is_perch=False)
│       ├── audio_embedding_index.csv
│       ├── audio_similarity_matrix.csv
│       ├── audio_hdbscan_sensitivity.csv
│       ├── audio_investigation_queue.csv
│       ├── download_log.csv
│       └── audio_smoke_test.md
├── scripts/
│   ├── select_sample_audio.py          # Pick 20 diverse Nilgiris/WG recordings
│   ├── download_sample_audio.py        # Per-file Kaggle CLI downloader
│   ├── audio_quality_check.py          # Format, SR, duration, clip, silence check
│   ├── run_birdnet.py                  # BirdNET v2.4 fp16 predictions
│   ├── generate_embeddings.py          # BirdNET fallback or Perch v2 embeddings
│   ├── analyze_audio.py                # Cosine similarity, HDBSCAN, queue + evidence
│   └── verify_audio_outputs.py         # Row alignment & integrity verification
├── models_cache/                       # Local BirdNET cache (gitignored)
├── requirements.txt
└── README.md
```

## Quick Start (Windows PowerShell)

All commands run from the `Aranya` folder. Never commit Kaggle credentials or paste API tokens into chat.

### 1. Kaggle authentication (one-time)
```powershell
kaggle auth login
kaggle competitions list -s birdclef-2024
```
Make sure you have accepted the competition rules at https://www.kaggle.com/competitions/birdclef-2024/rules.

### 2. Download metadata only (not the 23 GB archive)
```powershell
kaggle competitions download -c birdclef-2024 -f train_metadata.csv -p data/audio
Expand-Archive -Path data\audio\train_metadata.csv.zip -DestinationPath data\audio -Force
```

### 3. Run the full audio pipeline
```powershell
# Phase 2: Select & download 20 individual recordings
python scripts/select_sample_audio.py
python scripts/download_sample_audio.py

# Audio quality report
.\.venv\Scripts\python.exe scripts/audio_quality_check.py

# Phase 3: BirdNET v2.4 predictions & embeddings (uses cached model after 1st run)
.\.venv\Scripts\python.exe scripts/run_birdnet.py
.\.venv\Scripts\python.exe scripts/generate_embeddings.py --model birdnet

# Phase 4 & 5: Similarity, HDBSCAN, investigation queue, and integrity verification
.\.venv\Scripts\python.exe scripts/analyze_audio.py
.\.venv\Scripts\python.exe scripts/verify_audio_outputs.py
```

### Optional: Switch to Google Perch v2 embeddings
```powershell
.\.venv\Scripts\python.exe -m pip install "tensorflow>=2.20"
.\.venv\Scripts\python.exe scripts/generate_embeddings.py --model perch_v2
.\.venv\Scripts\python.exe scripts/analyze_audio.py
```
This writes `outputs/audio/perch_embeddings.npy` and sets `is_perch=True` in `audio_embedding_index.csv`.

See [`outputs/audio/audio_smoke_test.md`](outputs/audio/audio_smoke_test.md) for verified results, model details, limitations, and the Falsification Engine handoff schema.
