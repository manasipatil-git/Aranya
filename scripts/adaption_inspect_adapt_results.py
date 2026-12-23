"""Read-only zero-credit inspection & download of the completed Adapt experiment."""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import scripts.adaption_run_approved as helpers  # noqa: E402

OUT_DIR = PROJECT_ROOT / "outputs" / "adaption"
DATA_DIR = PROJECT_ROOT / "data" / "adaption"
SEED_FILE = DATA_DIR / "aranya_train_seed.jsonl"
ADAPTED_FILE = DATA_DIR / "aranya_real_train_adapted_34.jsonl"


def main() -> None:
    if not helpers._load_dotenv_key_silently():
        raise RuntimeError("ADAPTION_API_KEY not found in environment or .env")

    from adaption import Adaption

    client = Adaption()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    print("=== ALL DATASETS IN ACCOUNT ===", flush=True)
    ds_list = helpers._to_jsonable(client.datasets.list(limit=50))
    all_ds = ds_list.get("datasets", []) if isinstance(ds_list, dict) else []
    for d in all_ds:
        print(
            f"  id={d.get('dataset_id')} name={d.get('name')} kind={d.get('kind')} "
            f"status={d.get('status')} rows={d.get('row_count')} src={d.get('source_dataset_id')}",
            flush=True,
        )

    target_ids = [
        ("target_4ea5", "4ea5412a-4596-47ef-a7bd-9197c8118b67"),
        ("seed_fb2b", "fb2b2ccc-926f-4239-a1a9-61b1cea75881"),
        ("invent_8054", "805433fb-816e-4aea-b25c-998e735b7da2"),
    ]
    details: dict = {}
    evals: dict = {}
    for label, dsid in target_ids:
        print(f"\n=== {label}: {dsid} ===", flush=True)
        try:
            det = helpers._to_jsonable(client.datasets.get(dsid))
            details[label] = det
            print("DETAIL:", json.dumps(det, indent=2)[:2000], flush=True)
        except Exception as exc:
            details[label] = {"error": f"{type(exc).__name__}: {exc}"}
            print("DETAIL ERR:", details[label]["error"], flush=True)

        try:
            ev = helpers._to_jsonable(client.datasets.get_evaluation(dsid))
            evals[label] = ev
            print("EVAL:", json.dumps(ev, indent=2)[:3500], flush=True)
        except Exception as exc:
            evals[label] = {"error": f"{type(exc).__name__}: {exc}"}
            print("EVAL ERR:", evals[label]["error"], flush=True)

    # Try downloading adapted output from whichever ID is ready (prefer 4ea5, fallback fb2b)
    downloaded_from = None
    downloaded_bytes = 0
    download_err = None
    for label, dsid in [("target_4ea5", "4ea5412a-4596-47ef-a7bd-9197c8118b67"), ("seed_fb2b", "fb2b2ccc-926f-4239-a1a9-61b1cea75881")]:
        det = details.get(label, {})
        st = str(det.get("status") or "").lower()
        if st in {"completed", "succeeded", "ready", "success", "partial"} or label == "seed_fb2b":
            try:
                nb = helpers._download_dataset_jsonl(client, dsid, ADAPTED_FILE)
                downloaded_from = dsid
                downloaded_bytes = nb
                print(f"\nDOWNLOADED adapted JSONL from {dsid} ({nb:,} bytes) -> {ADAPTED_FILE.as_posix()}", flush=True)
                break
            except Exception as exc:
                download_err = f"{dsid}: {type(exc).__name__}: {exc}"
                print(f"Download attempt failed for {dsid}: {download_err}", flush=True)

    # Live 0-credit balance check
    balance = None
    try:
        bp = helpers._to_jsonable(
            client.datasets.invent(
                name="aranya_bp_after_adapt_done",
                training_type="instruction_dataset",
                rows=10,
                dataset_prompt="Balance check only.",
                estimate=True,
            )
        )
        balance = {k: v for k, v in bp.items() if "credit" in k.lower()}
        print("\nLIVE BALANCE:", balance, flush=True)
    except Exception as exc:
        balance = {"error": f"{type(exc).__name__}: {exc}"}

    # Save full evaluation JSON (prefer the one with status populated)
    best_eval = None
    for label in ("target_4ea5", "seed_fb2b"):
        ev = evals.get(label)
        if isinstance(ev, dict) and ev.get("status") is not None:
            best_eval = ev
            break
    if best_eval is None:
        best_eval = evals.get("seed_fb2b") or evals.get("target_4ea5") or {}
    helpers._save_json(OUT_DIR / "adapt_evaluation.json", best_eval)

    # Save complete inspection snapshot
    snapshot = {
        "checked_at_utc": datetime.now(timezone.utc).isoformat(),
        "datasets_list": all_ds,
        "details": details,
        "evaluations": evals,
        "downloaded_from": downloaded_from,
        "downloaded_bytes": downloaded_bytes,
        "download_error": download_err,
        "balance_probe": balance,
        "seed_file_sha256": hashlib.sha256(SEED_FILE.read_bytes()).hexdigest() if SEED_FILE.exists() else None,
        "seed_row_count": len([l for l in SEED_FILE.read_text(encoding="utf-8").splitlines() if l.strip()]) if SEED_FILE.exists() else 0,
    }
    helpers._save_json(OUT_DIR / "adapt_investigation_snapshot.json", snapshot)

    # Also compare downloaded adapted JSONL against original 34-row seed
    if downloaded_from and ADAPTED_FILE.exists():
        raw_lines = [l for l in ADAPTED_FILE.read_text(encoding="utf-8", errors="replace").splitlines() if l.strip()]
        seed_rows = [json.loads(l) for l in SEED_FILE.read_text(encoding="utf-8").splitlines() if l.strip()]
        ad_rows = []
        for l in raw_lines:
            try:
                ad_rows.append(json.loads(l))
            except Exception:
                pass
        print(f"\n=== DIFF: SEED ({len(seed_rows)} rows) vs ADAPTED ({len(ad_rows)} rows) ===", flush=True)
        if ad_rows:
            print("Adapted columns:", sorted({k for r in ad_rows[:5] for k in r.keys()}), flush=True)
            print("Sample adapted row keys/lengths:", {k: len(str(v)) for k, v in ad_rows[0].items()}, flush=True)
            if seed_rows:
                s_p_avg = sum(len(str(r.get("prompt", ""))) for r in seed_rows) / len(seed_rows)
                s_c_avg = sum(len(str(r.get("completion", ""))) for r in seed_rows) / len(seed_rows)
                a_p_avg = sum(len(str(r.get("prompt", ""))) for r in ad_rows) / len(ad_rows)
                a_c_avg = sum(len(str(r.get("completion", ""))) for r in ad_rows) / len(ad_rows)
                print(f"Avg prompt chars:     seed={s_p_avg:.1f} vs adapted={a_p_avg:.1f}", flush=True)
                print(f"Avg completion chars: seed={s_c_avg:.1f} vs adapted={a_c_avg:.1f}", flush=True)


if __name__ == "__main__":
    main()
