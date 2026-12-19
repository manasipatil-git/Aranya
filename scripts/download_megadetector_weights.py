"""Download official Microsoft MegaDetector V6 (MDV6-yolov9-c.pt) weights from Zenodo."""

from pathlib import Path
import time
import requests

URL = "https://zenodo.org/records/15398270/files/MDV6-yolov9-c.pt?download=1"
DEST = Path("models_cache/megadetector/MDV6-yolov9-c.pt")


def main() -> None:
    DEST.parent.mkdir(parents=True, exist_ok=True)
    if DEST.exists() and DEST.stat().st_size > 10_000_000:
        print(f"Already cached: {DEST} ({DEST.stat().st_size:,} bytes)")
        return

    for attempt in range(1, 6):
        try:
            t0 = time.perf_counter()
            r = requests.get(URL, stream=True, timeout=60)
            cl = r.headers.get("Content-Length")
            print(f"Attempt {attempt}: HTTP {r.status_code}, Content-Length={cl}", flush=True)
            if r.status_code == 200:
                expected = int(cl) if cl else 0
                tmp = DEST.with_suffix(".pt.part")
                got = 0
                last_pct = -1
                with tmp.open("wb") as f:
                    for chunk in r.iter_content(chunk_size=1024 * 512):
                        if chunk:
                            f.write(chunk)
                            got += len(chunk)
                            if expected > 0:
                                pct = int(got * 100 / expected)
                                if pct >= last_pct + 20:
                                    last_pct = pct
                                    print(f"  {pct}% ({got/1e6:.1f}/{expected/1e6:.1f} MB)", flush=True)
                if expected == 0 or got == expected:
                    tmp.replace(DEST)
                    dt = time.perf_counter() - t0
                    print(f"Downloaded {DEST} ({got:,} bytes) in {dt:.1f}s", flush=True)
                    return
                print(f"Incomplete download: {got}/{expected}", flush=True)
        except Exception as exc:
            print(f"Attempt {attempt} failed: {type(exc).__name__}: {exc}", flush=True)
        time.sleep(3)

    raise RuntimeError("Failed to download MDV6-yolov9-c.pt after 5 attempts.")


if __name__ == "__main__":
    main()
