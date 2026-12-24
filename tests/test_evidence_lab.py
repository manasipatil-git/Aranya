"""Evidence Lab decision paths. Model outputs are STUBBED here to test the logic only."""

import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer

import numpy as np
import pytest
import soundfile as sf
from PIL import Image

from scripts import run_evidence_lab as lab
from src.live import engine


def _wav(tmp_path, samples, name="clip.wav"):
    path = tmp_path / name
    sf.write(path, samples, 48000)
    return engine.analyse(path, path.read_bytes(), name)


def _tone():
    t = np.arange(48000 * 6) / 48000
    return 0.3 * np.sin(2 * np.pi * 3000 * t) * (np.sin(2 * np.pi * 1.5 * t) > 0)


def _photo(tmp_path, monkeypatch, boxes, vector=None):
    monkeypatch.setattr(engine, "run_detector", lambda image: [dict(b) for b in boxes])
    if vector is not None:
        monkeypatch.setattr(engine, "run_image_encoder", lambda crop: vector)
    path = tmp_path / "frame.jpg"
    noise = np.random.default_rng(0).integers(0, 255, (600, 800, 3), dtype=np.uint8)
    Image.fromarray(noise).save(path)
    return engine.analyse(path, path.read_bytes(), "frame.jpg")


def _box(category):
    return {"category": category, "confidence": 0.9, "xyxy": [100.0, 100.0, 500.0, 450.0]}


def test_silence_never_reaches_the_model(tmp_path, monkeypatch):
    monkeypatch.setattr(engine, "run_audio_model", lambda path: pytest.fail("model must not run"))
    result = _wav(tmp_path, np.zeros(48000 * 5))
    assert result["verdict"] == "noise_or_artefact" and result["detections"] == []


@pytest.mark.parametrize("inside, verdict", [(True, "known_species"), (False, "ambiguous_insufficient_evidence")])
def test_audio_bank_decision(tmp_path, monkeypatch, inside, verdict):
    bank = engine._bank("audio")
    vector = bank.prototypes[0] if inside else np.random.default_rng(3).normal(size=bank.prototypes.shape[1])
    vector = (vector / np.linalg.norm(vector)).astype(np.float32)
    monkeypatch.setattr(engine, "run_audio_model", lambda path: ([], vector, 2))
    result = _wav(tmp_path, _tone())
    assert result["reference_match"]["inside_bank"] is inside
    assert result["verdict"] == verdict  # one upload is never a candidate pattern


def test_image_match_is_only_ever_possible(tmp_path, monkeypatch):
    vector = engine._bank("image").bank_embeddings[0]
    result = _photo(tmp_path, monkeypatch, [_box("animal")], vector)
    assert result["reference_match"]["inside_bank"]
    assert result["verdict"] == "ambiguous_insufficient_evidence"
    assert result["possible_match"] and result["downgrade_reason"] == "reference_match_unconfirmed"


def test_image_without_animal_is_not_evidence_of_absence(tmp_path, monkeypatch):
    result = _photo(tmp_path, monkeypatch, [])
    assert result["verdict"] == "ambiguous_insufficient_evidence" and "detector miss" in result["next_action"]


def test_person_only_frame_is_not_wildlife(tmp_path, monkeypatch):
    assert _photo(tmp_path, monkeypatch, [_box("person")])["verdict"] == "noise_or_artefact"


def test_missing_detector_is_reported_not_invented(tmp_path, monkeypatch):
    monkeypatch.setattr(engine, "MD_WEIGHTS", tmp_path / "absent.pt")
    engine._megadetector.cache_clear()
    path = tmp_path / "a.jpg"
    Image.new("RGB", (64, 64)).save(path)
    with pytest.raises(engine.ModelUnavailable):
        engine.analyse(path, path.read_bytes(), "a.jpg")


def test_server_refuses_foreign_and_unsupported_requests():
    server = ThreadingHTTPServer(("127.0.0.1", 0), lab.Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{server.server_port}/api/analyze?filename="

    def code(name, headers):
        try:
            urllib.request.urlopen(urllib.request.Request(url + name, data=b"x", headers=headers, method="POST"))
        except urllib.error.HTTPError as err:
            return err.code

    try:
        assert code("a.wav", {}) == 403
        assert code("a.exe", {"X-Aranya": "lab"}) == 415
        assert code("a.wav", {"X-Aranya": "lab"}) == 422
    finally:
        server.shutdown()


@pytest.mark.parametrize("split, warned", [("bank", True), ("val", True), ("test", False), ("held_out_test", False)])
def test_independence_warning_follows_the_split(split, warned):
    rows = engine.pd.read_csv(engine.REPO / "data/v2/audio_manifest.csv")
    name = rows[rows["split"] == split]["filename"].iloc[0]
    assert bool(engine._base(b"x", name, "audio")["notes"]) is warned
