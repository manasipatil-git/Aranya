"""Serve the ARANYA web app and its live-analysis API on this computer only.

    cd frontend && npm ci && npm run build && cd ..
    python scripts/run_evidence_lab.py        ->  http://127.0.0.1:8000/#/lab
"""

from __future__ import annotations

import argparse
import json
import mimetypes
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

    def do_GET(self):  # noqa: N802
        if not self._local_host():
            return self._json(403, {"error": "local access only"})
        route = urlparse(self.path).path
        if route == "/api/status":
            return self._json(200, engine.model_status())
        if route == "/api/samples":
            return self._json(200, {"samples": engine.list_demo_samples(), "mode": "live"})
        if route == "/api/session":
            return self._json(200, SESSION)
        return super().do_GET()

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
            return self._json(503, {"error": str(exc)})
        except Exception as exc:  # unreadable or corrupt upload
            self.log_message("analysis failed: %r", exc)
            return self._json(422, {"error": f"Could not analyse this file: {exc}"})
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
            return self._json(503, {"error": str(exc)})
        except Exception as exc:
            self.log_message("sample analysis failed: %r", exc)
            return self._json(422, {"error": f"Could not analyse sample: {exc}"})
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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    mimetypes.add_type("application/javascript", ".js")  # some Windows registries get this wrong
    if not (DIST / "index.html").is_file():
        sys.exit("Web app not built. Run:  cd frontend && npm ci && npm run build")
    print(f"ARANYA Evidence Lab: http://127.0.0.1:{args.port}/#/lab")
    for key, value in engine.model_status().items():
        print(f"  {value['model']:<22} {'ready' if value['ready'] else 'NOT INSTALLED'}")
    ThreadingHTTPServer(("127.0.0.1", args.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
