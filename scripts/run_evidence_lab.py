"""Serve the ARANYA web app and its live-analysis API on this computer only.

    Windows (recommended):  start_aranya.bat
    Command line:           .venv\\Scripts\\python.exe scripts\\run_evidence_lab.py
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import mimetypes
import os
import subprocess
import sys
import tempfile
import threading
from datetime import datetime, timezone
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))


def _maybe_reexec_venv() -> None:
    """If launched with system Python lacking birdnet/ultralytics, hand off to .venv."""
    if os.environ.get("ARANYA_NO_REEXEC") == "1":
        return
    missing = [p for p in ("birdnet", "ultralytics") if importlib.util.find_spec(p) is None]
    if not missing:
        return
    candidates = [REPO / ".venv" / "Scripts" / "python.exe", REPO / ".venv" / "bin" / "python"]
    venv_py = next((c for c in candidates if c.is_file()), None)
    if venv_py is None:
        return
    try:
        if Path(sys.executable).resolve() == venv_py.resolve():
            return
    except OSError:
        return
    print("ARANYA noticed you started with system Python (missing:", ", ".join(missing) + ").")
    print("Automatically switching to the verified project environment (.venv)...")
    env = os.environ.copy()
    env["ARANYA_NO_REEXEC"] = "1"
    raise SystemExit(subprocess.call([str(venv_py), str(Path(__file__).resolve()), *sys.argv[1:]], env=env))


if __name__ == "__main__":
    _maybe_reexec_venv()

from src.live import batch, engine  # noqa: E402

DIST = REPO / "frontend" / "dist"
MAX_BYTES = 60 * 1024 * 1024
LOCK = threading.Lock()  # one inference at a time on a laptop CPU
SESSION: list[dict] = []  # in memory only: live results never enter the frozen evidence ledger
RESULTS: dict[str, dict] = {}  # id -> full result incl. fingerprint, for batch clustering


class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(DIST), **kwargs)

    def log_message(self, fmt, *args):
        sys.stderr.write("%s\n" % (fmt % args))

    def _json(self, code: int, payload) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _local_host(self) -> bool:
        return self.headers.get("Host", "").split(":")[0] in ("127.0.0.1", "localhost")

    def _friendly_error(self, exc: Exception) -> str:
        text = str(exc)
        low = text.lower()
        if "no module named" in low or "could not be loaded" in low:
            return (
                "The required wildlife model is not available in the current Python environment. "
                "Please close this server and launch ARANYA with start_aranya.bat (or .venv\\Scripts\\python.exe)."
            )
        if "bioclip" in low or "ram" in low or "memory" in low:
            return (
                "Photo species matching requires more free memory than this computer currently has available. "
                "Wildlife detection (finding animals, people, or vehicles) still works live."
            )
        if "limit is" in low or "megapixels" in low:
            return text
        return "ARANYA could not read this file. Please choose a valid WAV, FLAC, OGG, MP3 recording or JPG/PNG photograph."

    def do_GET(self):  # noqa: N802
        if not self._local_host():
            return self._json(403, {"error": "local access only"})
        url = urlparse(self.path)
        route = url.path
        if route == "/api/status":
            return self._json(200, engine.model_status())
        if route == "/api/samples":
            return self._json(200, {"samples": engine.list_demo_samples(), "mode": "live"})
        if route == "/api/demo-results":
            return self._serve_demo_results(parse_qs(url.query).get("modality", [""])[0])
        if route == "/api/sample-media":
            return self._serve_sample_media(parse_qs(url.query).get("id", [""])[0])
        if route == "/api/session":
            return self._json(200, SESSION)
        return super().do_GET()

    def _serve_demo_results(self, modality: str) -> None:
        """Serve genuine saved Phase 6 records clearly tagged as precomputed (never live)."""
        p6 = REPO / "outputs" / "v3" / "p6" / "stage2" / "records.json"
        if not p6.is_file():
            return self._json(404, {"error": "Precomputed Phase 6 archive not found."})
        data = json.loads(p6.read_text(encoding="utf-8"))
        records = [
            r for r in data.get("records", [])
            if r.get("entity_type") == "observation" and (not modality or r.get("modality") == modality)
        ]
        # Return up to 3 honest saved examples (different verdicts where available)
        picked = []
        seen_verdicts = set()
        for r in records:
            v = r.get("final_verdict")
            if v not in seen_verdicts:
                picked.append({
                    "id": r.get("entity_id"),
                    "modality": r.get("modality"),
                    "verdict": v,
                    "possible_match": r.get("possible_match") or "",
                    "technical_status": r.get("technical_status") or "",
                    "quality_tier": r.get("quality_tier") or "not_available",
                    "score_name": r.get("score_name") or "",
                    "score_value": r.get("score_value"),
                    "threshold_used": r.get("threshold_used"),
                    "saved_demo": True,
                    "source": "outputs/v3/p6/stage2/records.json (Phase 6 precomputed — NOT live AI)",
                })
                seen_verdicts.add(v)
            if len(picked) >= 3:
                break
        return self._json(200, {"saved_demo": True, "records": picked})

    def _serve_sample_media(self, sample_id: str) -> None:
        if not sample_id:
            return self._json(400, {"error": "Missing sample id."})
        try:
            path, _ = engine.resolve_demo_sample(sample_id)
        except KeyError:
            return self._json(404, {"error": "Sample not found."})
        mime_map = {
            ".ogg": "audio/ogg",
            ".wav": "audio/wav",
            ".flac": "audio/flac",
            ".mp3": "audio/mpeg",
            ".jpg": "image/jpeg",
            ".jpeg": "image/jpeg",
            ".png": "image/png",
        }
        ctype = mime_map.get(path.suffix.lower(), "application/octet-stream")
        body = path.read_bytes()
        total = len(body)
        range_hdr = self.headers.get("Range")
        if range_hdr and range_hdr.startswith("bytes="):
            spec = range_hdr[6:].split(",")[0].strip()
            start_s, _, end_s = spec.partition("-")
            try:
                start = int(start_s) if start_s else 0
                end = int(end_s) if end_s else total - 1
            except ValueError:
                self.send_response(416)
                self.send_header("Content-Range", f"bytes */{total}")
                self.end_headers()
                return
            start = max(0, min(start, total - 1))
            end = max(start, min(end, total - 1))
            chunk = body[start:end + 1]
            self.send_response(206)
            self.send_header("Content-Type", ctype)
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Range", f"bytes {start}-{end}/{total}")
            self.send_header("Content-Length", str(len(chunk)))
            self.send_header("Cache-Control", "private, max-age=300")
            self.end_headers()
            self.wfile.write(chunk)
            return
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(total))
        self.send_header("Cache-Control", "private, max-age=300")
        self.end_headers()
        self.wfile.write(body)

    def _record(self, result: dict) -> dict:
        RESULTS[result["id"]] = result
        SESSION[:] = [s for s in SESSION if s["id"] != result["id"]]
        SESSION.append({k: result[k] for k in ("id", "filename", "modality", "verdict", "priority", "next_action")}
                       | {"at": datetime.now(timezone.utc).isoformat(timespec="seconds")})
        return {k: v for k, v in result.items() if not k.startswith("_")}

    def do_POST(self):  # noqa: N802
        url = urlparse(self.path)
        # The custom header stops other websites from posting files to this server.
        allowed = ("/api/analyze", "/api/analyze-sample", "/api/cluster")
        if not self._local_host() or self.headers.get("X-Aranya") != "lab" or url.path not in allowed:
            return self._json(403, {"error": "request refused"})
        if url.path == "/api/cluster":
            return self._cluster()
        if url.path == "/api/analyze-sample":
            return self._analyze_sample()
        name = Path(parse_qs(url.query).get("filename", [""])[0]).name
        suffix = Path(name).suffix.lower()
        length = int(self.headers.get("Content-Length") or 0)
        if suffix not in engine.AUDIO_SUFFIXES | engine.IMAGE_SUFFIXES:
            return self._json(415, {"error": "Use WAV, FLAC, OGG, MP3, JPG or PNG."})
        if not 0 < length <= MAX_BYTES:
            return self._json(413, {"error": f"File must be under {MAX_BYTES // 1024 // 1024} MB."})
        data = self.rfile.read(length)
        try:
            with LOCK, tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / f"upload{suffix}"
                path.write_bytes(data)
                result = engine.analyse(path, data, name)
        except engine.ModelUnavailable as exc:
            self.log_message("model unavailable: %r", exc)
            return self._json(503, {"error": self._friendly_error(exc)})
        except Exception as exc:  # unreadable or corrupt upload
            self.log_message("analysis failed: %r", exc)
            return self._json(422, {"error": self._friendly_error(exc)})
        return self._json(200, self._record(result))

    def _analyze_sample(self):
        try:
            length = int(self.headers.get("Content-Length") or 0)
            if not 0 < length <= 4096:
                raise ValueError("invalid request size")
            sample_id = str(json.loads(self.rfile.read(length))["sample_id"])
            path, rel_name = engine.resolve_demo_sample(sample_id)
        except KeyError as exc:
            return self._json(404, {"error": str(exc)})
        except (ValueError, TypeError) as exc:
            return self._json(422, {"error": f"Invalid sample request: {exc}"})
        try:
            data = path.read_bytes()
            with LOCK:
                result = engine.analyse(path, data, Path(rel_name).name)
        except engine.ModelUnavailable as exc:
            self.log_message("sample model unavailable: %r", exc)
            return self._json(503, {"error": self._friendly_error(exc)})
        except Exception as exc:
            self.log_message("sample analysis failed: %r", exc)
            return self._json(422, {"error": self._friendly_error(exc)})
        return self._json(200, self._record(result))

    def _cluster(self):
        try:
            length = int(self.headers.get("Content-Length") or 0)
            if not 0 < length <= 200_000:
                raise ValueError("request too large")
            items = json.loads(self.rfile.read(length))["items"]
            picked = [(RESULTS[i["id"]], str(i.get("session", ""))) for i in items]
            with LOCK:
                report = batch.cluster_batch(picked)
        except (KeyError, ValueError, TypeError) as exc:
            return self._json(422, {"error": f"Could not cluster this batch: {exc}"})
        return self._json(200, report)


class ExclusiveHTTPServer(ThreadingHTTPServer):
    """Prevent Windows SO_REUSEADDR from stacking duplicate servers behind an old process."""
    allow_reuse_address = False


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    mimetypes.add_type("application/javascript", ".js")  # some Windows registries get this wrong
    if not (DIST / "index.html").is_file():
        sys.exit("Web app not built. Run:  cd frontend && npm ci && npm run build")
    try:
        server = ExclusiveHTTPServer(("127.0.0.1", args.port), Handler)
    except OSError as exc:
        sys.exit(
            f"Port {args.port} is already in use ({exc}). Close any older ARANYA server window "
            f"or run with --port {args.port + 1}."
        )
    print(f"ARANYA platform ready: http://127.0.0.1:{args.port}/")
    print(f"  Bird Audio:     http://127.0.0.1:{args.port}/#/audio")
    print(f"  Wildlife Photo: http://127.0.0.1:{args.port}/#/photo")
    print(f"  Full Lab:       http://127.0.0.1:{args.port}/#/lab")
    print(f"  Python env:     {sys.executable}")
    for key, value in engine.model_status().items():
        print(f"  {value['model']:<22} {'ready' if value['ready'] else 'NOT INSTALLED'}")
    server.serve_forever()


if __name__ == "__main__":
    main()
