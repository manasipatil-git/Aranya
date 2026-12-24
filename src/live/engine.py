"""Live analysis of a single upload, reusing the project's frozen science.

Reused unchanged: quality_v3 checks, v2 reference banks, calibrated thresholds,
generate_label_free_verdict, the Phase 6 conservative integration rules and the
investigation-queue ranking. Nothing here tunes a threshold or writes to outputs/v*.
"""

from __future__ import annotations

import base64
import hashlib
import importlib.util
import io
import json
import os
import time
from functools import lru_cache
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[2]
os.environ.setdefault("BIRDNET_APP_DATA", str(REPO / "models_cache" / "birdnet"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("YOLO_OFFLINE", "true")
os.environ.setdefault("YOLO_CONFIG_DIR", str(REPO / "models_cache" / "ultralytics"))

import numpy as np
import pandas as pd
import soundfile as sf
from PIL import Image, ImageOps

from src.falsification_engine.open_set_v2 import (
    LabelFreeObservationInput,
    ReferenceBankModel,
    generate_label_free_verdict,
    score_queries_label_free,
)
from src.integration_v3.evidence_integrator import integrate_audio_row, integrate_image_row
from src.integration_v3.queue import build_investigation_queue
from src.quality_v3.audio_activity import assess_audio_activity_array
from src.quality_v3.image_quality import assess_image_array

AUDIO_SUFFIXES = {".wav", ".flac", ".ogg", ".mp3"}
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}
MAX_AUDIO_SEC = 600.0
MD_WEIGHTS = REPO / "models_cache/megadetector/MDV6-yolov9-c.pt"
BIOCLIP_DIR = REPO / "models_cache/bioclip-2"
MD_CONF, MD_IMGSZ, MIN_CROP_PX = 0.20, 1280, 8  # same as build_image_species_bank_v2.py


class ModelUnavailable(RuntimeError):
    """A model or its weights are not installed; never replaced by a made-up result."""


def _precision() -> str:
    return os.environ.get("ARANYA_BIRDNET_PRECISION", "fp16")


@lru_cache(maxsize=None)
def _bank(modality: str) -> ReferenceBankModel:
    return ReferenceBankModel.from_npz(REPO / f"outputs/v2/banks/{modality}_species_bank.npz", modality=modality)


@lru_cache(maxsize=None)
def _threshold(modality: str) -> tuple[str, float]:
    cal = json.loads((REPO / "outputs/v2/open_set/calibration_thresholds.json").read_text(encoding="utf-8"))
    return str(cal[modality]["selected_score_name"]), float(cal[modality]["selected_threshold"])


@lru_cache(maxsize=None)
def _common_names() -> dict[str, str]:
    m = pd.read_csv(REPO / "data/v2/audio_manifest.csv")
    return dict(zip(m["primary_label"].astype(str), m["common_name"].astype(str)))


@lru_cache(maxsize=None)
def _manifest_filenames(modality: str) -> frozenset[str]:
    path, col = {"audio": ("data/v2/audio_manifest.csv", "filename"),
                 "image": ("data/v2/image_manifest.csv", "image_filename")}[modality]
    rows = pd.read_csv(REPO / path)
    rows = rows[rows["split"].isin(["bank", "val"])]  # test splits never built or calibrated anything
    return frozenset(Path(str(v)).name.lower() for v in rows[col])


# ---------------------------------------------------------------- models

@lru_cache(maxsize=None)
def _birdnet():
    try:
        import birdnet

        return birdnet.load("acoustic", "2.4", "tf", precision=_precision(), library="litert")
    except Exception as exc:  # missing package or weights
        raise ModelUnavailable(f"BirdNET v2.4 could not be loaded ({type(exc).__name__}: {exc})") from exc


@lru_cache(maxsize=None)
def _pool_function():
    """The exact segment pooling used to build the audio reference bank."""
    spec = importlib.util.spec_from_file_location("aranya_audio_bank", REPO / "scripts/build_audio_species_bank_v2.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.pool_embeddings_for_file


def run_audio_model(path: Path) -> tuple[list[dict[str, Any]], np.ndarray, int]:
    model = _birdnet()
    opts = dict(n_producers=1, n_workers=1, batch_size=1, device="CPU")
    frame = model.predict([path], top_k=5, default_confidence_threshold=0.05, **opts).to_dataframe()
    detections = [
        {
            "start": float(r.start_time),
            "end": float(r.end_time),
            "scientific": str(r.species_name).split("_", 1)[0],
            "label": str(r.species_name).split("_", 1)[-1],
            "confidence": round(float(r.confidence), 4),
        }
        for r in frame.itertuples()
    ]
    vector, n_segments, _ = _pool_function()(model.encode([path], **opts), 0)
    return detections, vector, n_segments


@lru_cache(maxsize=None)
def _megadetector():
    if not MD_WEIGHTS.is_file():
        raise ModelUnavailable(f"MegaDetector weights missing: {MD_WEIGHTS.name} (expected in models_cache/megadetector)")
    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise ModelUnavailable("Python package 'ultralytics' is not installed") from exc
    return YOLO(str(MD_WEIGHTS))


def run_detector(image: Image.Image) -> list[dict[str, Any]]:
    boxes = _megadetector().predict(source=image, conf=MD_CONF, imgsz=MD_IMGSZ, device="cpu", verbose=False)[0].boxes
    names = {0: "animal", 1: "person", 2: "vehicle"}
    out = []
    for k in range(0 if boxes is None else len(boxes)):
        out.append({
            "category": names.get(int(boxes.cls[k].item()), "other"),
            "confidence": round(float(boxes.conf[k].item()), 4),
            "xyxy": [float(v) for v in boxes.xyxy[k].tolist()],
        })
    return out


@lru_cache(maxsize=None)
def _bioclip():
    if not (BIOCLIP_DIR / "open_clip_model.safetensors").is_file():
        raise ModelUnavailable(f"BioCLIP 2 weights missing in {BIOCLIP_DIR.relative_to(REPO).as_posix()}")
    try:
        import open_clip
        import torch
    except ImportError as exc:
        raise ModelUnavailable("Python packages 'open_clip_torch' and 'torch' are not installed") from exc
    model, _, preprocess = open_clip.create_model_and_transforms(
        f"local-dir:{BIOCLIP_DIR.as_posix()}", precision="fp32", device="cpu")
    model.eval()
    return model, preprocess, torch


def run_image_encoder(crop: Image.Image) -> np.ndarray:
    model, preprocess, torch = _bioclip()
    with torch.inference_mode():
        vec = model.encode_image(preprocess(crop).unsqueeze(0)).squeeze(0).cpu().numpy().astype(np.float32)
    return vec


def model_status() -> dict[str, Any]:
    """Cheap presence check (no model is loaded)."""
    has = lambda name: importlib.util.find_spec(name) is not None
    birdnet_file = Path(os.environ["BIRDNET_APP_DATA"]) / f"acoustic-models/v2.4/tf/model-{_precision()}.tflite"
    return {
        "audio": {"model": f"BirdNET v2.4 {_precision()}", "ready": has("birdnet") and birdnet_file.is_file()},
        "detector": {"model": "MegaDetector V6", "ready": has("ultralytics") and MD_WEIGHTS.is_file()},
        "encoder": {"model": "BioCLIP 2", "ready": has("open_clip") and has("torch")
                    and (BIOCLIP_DIR / "open_clip_model.safetensors").is_file()},
    }


# ---------------------------------------------------------------- signal pictures

def _png_b64(array: np.ndarray) -> str:
    buf = io.BytesIO()
    Image.fromarray(array).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def spectrogram_png(y: np.ndarray, sr: int, width: int = 900, height: int = 160) -> tuple[str, float]:
    n_fft = 1024
    if len(y) < n_fft:
        y = np.pad(y, (0, n_fft - len(y)))
    max_hz = min(12000.0, sr / 2)
    keep = int(max_hz / (sr / n_fft)) + 1
    starts = np.linspace(0, len(y) - n_fft, width).astype(int)
    window = np.hanning(n_fft)
    spec = np.stack([np.abs(np.fft.rfft(y[s:s + n_fft] * window))[:keep] for s in starts], axis=1)
    db = 20 * np.log10(spec + 1e-6)
    lo, hi = np.percentile(db, [30, 99.5])
    img = (np.clip((db - lo) / max(hi - lo, 1e-6), 0, 1) * 255).astype(np.uint8)[::-1]
    img = np.asarray(Image.fromarray(img).resize((width, height)))
    dark, light = np.array([26, 27, 23]), np.array([238, 233, 216])
    rgb = (dark + (img[..., None] / 255.0) * (light - dark)).astype(np.uint8)
    return _png_b64(rgb), max_hz


# ---------------------------------------------------------------- verdict assembly

def _check(name: str, status: str, detail: str) -> dict[str, str]:
    return {"name": name, "status": status, "detail": detail}


def _finalise(result: dict[str, Any], row: dict[str, Any]) -> dict[str, Any]:
    result["verdict"] = row["integrated_verdict"]
    result["engine_verdict"] = row["original_verdict"]
    result["downgrade_reason"] = row["downgrade_reason"]
    result["possible_match"] = row["possible_match"]
    queued = build_investigation_queue([{
        "entity_id": result["id"], "entity_type": "observation", "modality": result["modality"],
        "final_verdict": row["integrated_verdict"], "bank_status": row["bank_status"],
        "technical_status": row["technical_status"], "possible_match": row["possible_match"],
        "quality_status": row["quality_status"], "quality_tier": row["quality_tier"],
        "change_reasons": [r for r in row["downgrade_reason"].split(";") if r],
    }])[0]
    result["priority"] = queued["priority_label"]
    result["next_action"] = queued["recommended_next_action"]
    return result


def _base(data: bytes, filename: str, modality: str) -> dict[str, Any]:
    digest = hashlib.sha256(data).hexdigest()
    notes = []
    if Path(filename).name.lower() in _manifest_filenames(modality):
        notes.append("This file was used to build or calibrate the reference bank, so it is not an independent test.")
    return {"id": f"LIVE:{modality}:{digest[:12]}", "filename": Path(filename).name, "sha256": digest,
            "modality": modality, "live": True, "notes": notes, "checks": []}


def analyse_audio(path: Path, data: bytes, filename: str) -> dict[str, Any]:
    started = time.perf_counter()
    result = _base(data, filename, "audio")
    info = sf.info(str(path))
    if info.duration > MAX_AUDIO_SEC:
        raise ValueError(f"Recording is {info.duration:.0f} s; the limit is {MAX_AUDIO_SEC:.0f} s.")
    y, sr = sf.read(str(path), dtype="float32", always_2d=True)
    y = y.mean(axis=1)
    quality = assess_audio_activity_array(y, sr)
    result["duration_sec"] = quality["duration_sec"]
    result["quality"] = {k: quality[k] for k in ("quality_tier", "technical_status", "quality_flags",
                                                  "snr_p95_p10_db", "active_duration_sec", "clipping_ratio")}
    result["spectrogram_png"], result["spectrogram_max_hz"] = spectrogram_png(np.nan_to_num(y), sr)
    result["checks"].append(_check("Signal quality", quality["quality_tier"],
                                   ", ".join(quality["quality_flags"]) or "no problems flagged"))

    score_name, threshold = _threshold("audio")
    tech = quality["technical_status"]
    artefact = tech in ("corrupt_signal", "confirmed_artefact")
    scores, detections = None, []
    if not artefact:
        detections, vector, n_segments = run_audio_model(path)
        if n_segments:
            scores = score_queries_label_free(vector[None, :], _bank("audio"))[0]
            result["_vector"] = vector
        top = max(detections, key=lambda d: d["confidence"], default=None)
        result["checks"].append(_check(
            "BirdNET classifier", "detections" if top else "nothing above 0.05",
            f"strongest: {top['label']} at {top['confidence']:.2f} (model score, not a probability of truth)"
            if top else "no class reached the 0.05 score floor"))
    result["detections"] = detections

    verdict = generate_label_free_verdict(
        LabelFreeObservationInput(
            observation_id=result["id"], modality="audio", signal_usable=not artefact,
            technical_status=tech if artefact else "ok", is_non_biological_trigger=artefact,
            non_bio_reason=f"Audio quality gate: {', '.join(quality['quality_flags'])}" if artefact else None,
            quality_caution=tech == "low_signal_quality", quality_note="very low signal quality",
            has_embedding=scores is not None),
        scores, score_name, threshold)
    if scores is not None:
        names = _common_names()
        result["reference_match"] = {
            "closest": names.get(scores["top1_predicted"], scores["top1_predicted"]),
            "score_name": score_name, "score": round(float(scores[score_name]), 4), "threshold": threshold,
            "inside_bank": bool(scores[score_name] >= threshold),
            "bank": f"{len(_bank('audio').class_names)} Western Ghats bird species",
        }
        result["checks"].append(_check(
            "Reference bank", "matched" if scores[score_name] >= threshold else "unknown to our bank",
            f"{score_name} {scores[score_name]:.3f} against threshold {threshold:.3f}"))
    result["explanation"] = verdict.explanation
    top1 = result.get("reference_match", {}).get("closest", "") if verdict.bank_status == "matched_known_bank" else ""
    row = integrate_audio_row(
        observation_id=result["id"], original_verdict=verdict.primary_verdict, bank_status=verdict.bank_status,
        top1_predicted=top1, score_name=score_name, score_value=verdict.score_value, threshold_used=threshold,
        technical_status=verdict.technical_status, quality_info=quality)
    result["elapsed_sec"] = round(time.perf_counter() - started, 2)
    return _finalise(result, row)


def best_animal(detections: list[dict[str, Any]], width: int, height: int) -> dict[str, Any] | None:
    """Clamp boxes in place and pick the crop exactly as the reference bank was built."""
    for d in detections:
        x1, y1, x2, y2 = d.pop("xyxy")
        x1, x2 = (max(0, min(width, int(round(v)))) for v in (x1, x2))
        y1, y2 = (max(0, min(height, int(round(v)))) for v in (y1, y2))
        d["pixels"] = [x1, y1, x2, y2]
        d["box"] = [x1 / width, y1 / height, (x2 - x1) / width, (y2 - y1) / height]
    animals = [d for d in detections if d["category"] == "animal"
               and d["pixels"][2] - d["pixels"][0] >= MIN_CROP_PX and d["pixels"][3] - d["pixels"][1] >= MIN_CROP_PX]
    return max(animals, key=lambda d: d["confidence"], default=None)


def analyse_image(path: Path, data: bytes, filename: str) -> dict[str, Any]:
    started = time.perf_counter()
    result = _base(data, filename, "image")
    with Image.open(path) as raw:
        if raw.width * raw.height > 40_000_000:
            raise ValueError("Image is larger than 40 megapixels.")
        image = ImageOps.exif_transpose(raw).convert("RGB")
    width, height = image.size
    result.update(width=width, height=height)
    preview = image.copy()
    preview.thumbnail((1400, 1400))
    result["preview_png"] = _png_b64(np.asarray(preview))

    detections = run_detector(image)
    best = best_animal(detections, width, height)
    result["detections"] = detections
    result["checks"].append(_check(
        "MegaDetector", f"{len(detections)} box(es)",
        ", ".join(f"{d['category']} {d['confidence']:.2f}" for d in detections) or "no box above 0.20"))

    score_name, threshold = _threshold("image")
    quality = assess_image_array(np.asarray(image.crop(best["pixels"]) if best else image),
                                 bbox_norm=tuple(best["box"]) if best else None,
                                 md_confidence=best["confidence"] if best else None)
    result["quality"] = {k: quality[k] for k in ("quality_tier", "technical_status", "quality_flags")}
    result["checks"].append(_check("Image quality", quality["quality_tier"],
                                   ", ".join(quality["quality_flags"]) or "no problems flagged"))

    trigger_only = best is None and any(d["category"] in ("person", "vehicle") for d in detections)
    scores = None
    if best is not None:
        try:
            vector = run_image_encoder(image.crop(best["pixels"]))
            scores = score_queries_label_free(vector[None, :], _bank("image"))[0]
            result["_vector"] = vector
        except ModelUnavailable as exc:
            result["notes"].append(f"{exc}. Detection ran; species comparison did not.")
    tech = "ok"
    if best is None and not trigger_only:
        tech = "detector_no_detection"
    elif best is not None and quality["technical_status"] != "ok":
        tech = quality["technical_status"]
    verdict = generate_label_free_verdict(
        LabelFreeObservationInput(
            observation_id=result["id"], modality="image", signal_usable=best is not None,
            technical_status=tech, is_non_biological_trigger=trigger_only,
            non_bio_reason="Only a person or vehicle was detected." if trigger_only else None,
            has_embedding=scores is not None),
        scores, score_name, threshold)
    if scores is not None:
        result["reference_match"] = {
            "closest": scores["top1_predicted"], "score_name": score_name,
            "score": round(float(scores[score_name]), 4), "threshold": threshold,
            "inside_bank": bool(scores[score_name] >= threshold),
            "bank": f"{len(_bank('image').class_names)} California / US Southwest camera-trap classes",
        }
        result["checks"].append(_check(
            "Reference bank", "possible match" if scores[score_name] >= threshold else "unknown to our bank",
            f"{score_name} {scores[score_name]:.3f} against threshold {threshold:.3f}"))
    result["explanation"] = verdict.explanation
    row = integrate_image_row(
        observation_id=result["id"], original_verdict=verdict.primary_verdict, bank_status=verdict.bank_status,
        top1_predicted=verdict.top1_predicted, score_name=score_name, score_value=verdict.score_value,
        threshold_used=threshold, quality_info=quality,
        # Phase 3 and Phase 6 use different names for a detector miss; translate as they do.
        technical_status="no_animal_detection" if verdict.technical_status == "detector_no_detection"
        else verdict.technical_status)
    if row["possible_match"]:
        result["explanation"] = (f"The closest reference class is '{row['possible_match']}'. Image matches failed our "
                                 "held-out tests too often, so this stays a possible match until a person confirms it.")
    result["elapsed_sec"] = round(time.perf_counter() - started, 2)
    return _finalise(result, row)


def analyse(path: Path, data: bytes, filename: str) -> dict[str, Any]:
    suffix = Path(filename).suffix.lower()
    if suffix in AUDIO_SUFFIXES:
        return analyse_audio(path, data, filename)
    if suffix in IMAGE_SUFFIXES:
        return analyse_image(path, data, filename)
    raise ValueError(f"Unsupported file type '{suffix}'. Use WAV, FLAC, OGG, MP3, JPG or PNG.")
