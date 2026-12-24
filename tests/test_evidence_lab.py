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
from src.live import batch, engine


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


def _held_out(codes, per_code=6):
    """Real BirdNET fingerprints (saved by the team) of species the bank never learned."""
    from scripts.verify_live_models import saved
    from src.falsification_engine.open_set_v2 import score_queries_label_free

    manifest = engine.pd.read_csv(engine.REPO / "data/v2/audio_manifest.csv")
    stored, bank, (name, threshold) = saved("audio"), engine._bank("audio"), engine._threshold("audio")
    items = []
    for code in codes:
        part = manifest[(manifest["split"] == "held_out_test") & (manifest["primary_label"] == code)].head(per_code)
        for row in part.itertuples():
            vector = stored[row.observation_id]
            score = score_queries_label_free(vector[None, :], bank)[0]
            items.append(({"id": row.observation_id, "filename": row.filename, "modality": "audio", "_vector": vector,
                           "reference_match": {"inside_bank": bool(score[name] >= threshold)},
                           "quality": {"technical_status": "ok"}}, row.session_group_id))
    return items


def test_unfamiliar_recordings_group_by_sound():
    report = batch.cluster_batch(_held_out(["grejun2", "indpit1"]))
    species = [{name.split("/")[0] for name in g["files"]} for g in report["groups"]]
    assert sorted(map(tuple, species)) == [("grejun2",), ("indpit1",)]
    assert {g["verdict"] for g in report["groups"]} == {"candidate_biological_pattern"}


def test_one_recording_session_is_never_a_candidate():
    report = batch.cluster_batch([(result, "same-morning") for result, _ in _held_out(["grejun2", "indpit1"])])
    assert report["groups"] and {g["verdict"] for g in report["groups"]} == {"ambiguous_insufficient_evidence"}


def test_resubmitted_and_tiny_batches_do_not_count():
    items = _held_out(["grejun2"], per_code=2)
    report = batch.cluster_batch(items + items)
    assert not report["groups"] and len(report["excluded"]) == 2


def test_batch_diagnostics_explain_zero_clusters_for_four_plus_four():
    report = batch.cluster_batch(_held_out(["grejun2", "indpit1"], per_code=4))
    assert not report["groups"]
    diag = report["diagnostics"]
    assert diag["min_batch"] == 4 and diag["recommended_per_pattern"] == 5 and diag["recommended_total"] == 10
    audio_diag = diag["by_modality"]["audio"]
    assert audio_diag["eligible"] == 8 and audio_diag["n_clusters"] == 0 and audio_diag["n_noise"] == 8
    assert audio_diag["similarity"]["pairs"] == 28
    assert audio_diag["why_no_clusters"] and "NOT relaxed" in audio_diag["why_no_clusters"]


def test_reference_match_exposes_similarity_breakdown_not_probability(tmp_path, monkeypatch):
    bank = engine._bank("audio")
    vector = (bank.prototypes[0] / np.linalg.norm(bank.prototypes[0])).astype(np.float32)
    monkeypatch.setattr(engine, "run_audio_model", lambda path: ([], vector, 2))
    result = _wav(tmp_path, _tone())
    rm = result["reference_match"]
    assert rm["is_probability"] is False
    for key in ("top1_proto_sim", "proto_margin", "nn_sim", "margin_vs_threshold"):
        assert key in rm and isinstance(rm[key], float)
    assert any("1 of 50 out-of-bank" in n for n in result["notes"])
    assert "xc215848" not in " ".join(result["notes"]).lower()


def test_cluster_report_never_claims_new_species_or_unfamiliar_biology_confirmed():
    report = batch.cluster_batch(_held_out(["grejun2", "indpit1"]))
    joined = " ".join(report["notes"]).lower()
    assert "never establishes unfamiliar biology or species discovery" in joined
    assert "confirmed new species" not in joined


def test_demo_sample_allowlist_blocks_traversal_and_reports_honest_roles():
    samples = engine.list_demo_samples()
    audio_ho = [s for s in samples if s["batch_group"] == "heldout_pair_10"]
    if audio_ho:
        assert len(audio_ho) == 10
        assert all(not s["is_bank_or_val_overlap"] for s in audio_ho)
    status = engine.model_status()
    assert "NOT species ID" in status["detector"]["role"]
    if not status["encoder"]["ready"]:
        assert "RAM" in status["encoder"]["note"]

    server = ThreadingHTTPServer(("127.0.0.1", 0), lab.Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{server.server_port}/api/analyze-sample"
    try:
        req = urllib.request.Request(
            url, data=b'{"sample_id":"../../data/v2/audio_manifest.csv"}',
            headers={"X-Aranya": "lab", "Content-Type": "application/json"}, method="POST")
        with pytest.raises(urllib.error.HTTPError) as err:
            urllib.request.urlopen(req)
        assert err.value.code == 404
        with urllib.request.urlopen(f"http://127.0.0.1:{server.server_port}/api/samples") as resp:
            assert resp.status == 200
    finally:
        server.shutdown()


def test_image_without_bioclip_never_claims_species_id(tmp_path, monkeypatch):
    def no_bioclip(crop):
        raise engine.ModelUnavailable("BioCLIP 2 weights missing")
    monkeypatch.setattr(engine, "run_image_encoder", no_bioclip)
    result = _photo(tmp_path, monkeypatch, [_box("animal")])
    assert "reference_match" not in result
    assert result["verdict"] == "ambiguous_insufficient_evidence"
    assert any("NOT a species identity" in c["detail"] for c in result["checks"])

