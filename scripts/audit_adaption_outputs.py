"""Audit downloaded Adapt (34 rows) and Invent (1,200 rows) datasets using exact column names."""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import re
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data" / "adaption"
OUT_DIR = PROJECT_ROOT / "outputs" / "adaption"
ALLOWED_VERDICTS = {
    "known_species",
    "noise_or_artefact",
    "candidate_biological_pattern",
    "ambiguous_insufficient_evidence",
}


def _norm_hash(text: str) -> str:
    return hashlib.sha256(" ".join(text.lower().split()).encode("utf-8")).hexdigest()


def audit_adapt() -> dict:
    seed_rows = [json.loads(l) for l in (DATA_DIR / "aranya_train_seed.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    ad_rows = [json.loads(l) for l in (DATA_DIR / "aranya_real_train_adapted_34.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    seed_map = {r["observation_id"]: r for r in seed_rows}

    exact_prompt = 0
    exact_comp = 0
    enh_present = 0
    verdict_kept = 0
    verdict_missing = 0
    new_sp_flag = 0
    xm_flag = 0
    is_perch_dropped = 0
    enh_lens = []

    for r in ad_rows:
        oid = r.get("observation_id")
        s = seed_map.get(oid)
        if s and r.get("prompt") == s.get("prompt"):
            exact_prompt += 1
        if s and r.get("completion") == s.get("completion"):
            exact_comp += 1
        ec = r.get("enhanced_completion")
        if ec is not None and str(ec).strip():
            enh_present += 1
            ec_s = str(ec)
            enh_lens.append(len(ec_s))
            if s and s["primary_verdict"] in ec_s:
                verdict_kept += 1
            else:
                verdict_missing += 1
            low = ec_s.lower()
            if '"new_species_claim": true' in low or "is a confirmed new species" in low:
                new_sp_flag += 1
            if '"cross_modal_link_asserted": true' in low:
                xm_flag += 1
            if s and s["modality"] == "audio" and "is_perch" in s["prompt"].lower() and "perch" not in low:
                is_perch_dropped += 1

    print("=== ADAPT (34 real rows) SCIENTIFIC AUDIT ===")
    print(f"seed rows={len(seed_rows)} | adapted rows={len(ad_rows)}")
    print(f"original prompt exact match:     {exact_prompt}/{len(seed_rows)}")
    print(f"original completion exact match: {exact_comp}/{len(seed_rows)}")
    print(f"enhanced_completion populated:   {enh_present}/{len(ad_rows)}")
    print(f"enhanced_completion avg chars:   {sum(enh_lens)/max(len(enh_lens),1):.1f} (vs seed avg 1153.4)")
    print(f"original verdict preserved:      {verdict_kept}/{len(ad_rows)} (missing={verdict_missing})")
    print(f"new_species_claim violations:    {new_sp_flag}")
    print(f"cross_modal_link violations:     {xm_flag}")
    drifted = []
    for r in ad_rows:
        oid = r.get("observation_id")
        s = seed_map.get(oid)
        ec_s = str(r.get("enhanced_completion") or "")
        if s and s["primary_verdict"] not in ec_s:
            found = [v for v in sorted(ALLOWED_VERDICTS) if v in ec_s]
            drifted.append({"observation_id": oid, "original_verdict": s["primary_verdict"], "enhanced_mentions": found})
            print(f"  DRIFT: {oid} | orig={s['primary_verdict']} | enhanced={found}")
    print("\n--- SAMPLE enhanced_completion[0] (first 1000 chars) ---")
    print(str(ad_rows[0].get("enhanced_completion", ""))[:1000])
    return {
        "seed_rows": len(seed_rows),
        "adapted_rows": len(ad_rows),
        "original_prompt_exact_match": exact_prompt,
        "original_completion_exact_match": exact_comp,
        "enhanced_completion_populated": enh_present,
        "enhanced_completion_avg_chars": round(sum(enh_lens) / max(len(enh_lens), 1), 1),
        "original_verdict_preserved": verdict_kept,
        "original_verdict_missing": verdict_missing,
        "drifted_cases": drifted,
        "new_species_claim_violations": new_sp_flag,
        "cross_modal_link_violations": xm_flag,
    }


def audit_invent() -> dict:
    raw_path = DATA_DIR / "aranya_synthetic_invent_1200_raw.jsonl"
    tagged_path = DATA_DIR / "aranya_synthetic_invent_1200_tagged.jsonl"
    bp = json.loads((DATA_DIR / "synthetic_challenge_blueprint.json").read_text(encoding="utf-8"))
    bench_hashes = set()
    for l in (DATA_DIR / "aranya_benchmark_heldout.jsonl").read_text(encoding="utf-8").splitlines():
        if l.strip():
            bench_hashes.add(_norm_hash(str(json.loads(l).get("prompt", ""))))
    excluded_ids = set(bp.get("anti_leakage_excluded_real_observation_ids", [])) | set(
        bp.get("anti_leakage_excluded_benchmark_ids", [])
    )

    rows = [json.loads(l) for l in raw_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    cols = sorted({k for r in rows[:5] for k in r.keys()})
    seen_p = set()
    dup_p = 0
    miss_p = 0
    miss_c = 0
    json_c_ok = 0
    verdict_counts: dict[str, int] = {}
    invalid_v = 0
    new_sp_v = 0
    xm_v = 0
    bench_leaks = 0
    excl_mentions = 0
    tagged_rows = []

    for i, r in enumerate(rows):
        p = str(r.get("enhanced_prompt") or r.get("invented_prompt") or r.get("prompt") or "")
        c = str(r.get("enhanced_completion") or r.get("invent_completion") or r.get("completion") or "")
        if not p.strip():
            miss_p += 1
        if not c.strip():
            miss_c += 1
        ph = _norm_hash(p)
        if ph in seen_p:
            dup_p += 1
        seen_p.add(ph)
        if ph in bench_hashes:
            bench_leaks += 1
        combo = p + "\n" + c
        if any(e in combo for e in excluded_ids):
            excl_mentions += 1

        verdict = None
        try:
            clean = c.strip()
            if clean.startswith("```"):
                clean = re.sub(r"^```(?:json)?\s*|\s*```$", "", clean, flags=re.S).strip()
            obj = json.loads(clean)
            if isinstance(obj, dict):
                json_c_ok += 1
                verdict = obj.get("primary_verdict") or obj.get("verdict")
                if obj.get("new_species_claim") is True:
                    new_sp_v += 1
                if obj.get("cross_modal_link_asserted") is True:
                    xm_v += 1
        except Exception:
            for v in ALLOWED_VERDICTS:
                if v in c:
                    verdict = v
                    break

        if verdict in ALLOWED_VERDICTS:
            verdict_counts[verdict] = verdict_counts.get(verdict, 0) + 1
        else:
            invalid_v += 1

        if "is a confirmed new species" in c.lower():
            new_sp_v += 1

        tagged_rows.append(
            {
                **r,
                "synthetic_row_id": f"SYN-INVENT-{i+1:04d}",
                "is_synthetic": True,
                "source_type": "synthetic_adaption_invent",
                "split": "train_synthetic_only",
                "real_observation_ledger_eligible": False,
            }
        )

    with tagged_path.open("w", encoding="utf-8", newline="\n") as f:
        for tr in tagged_rows:
            f.write(json.dumps(tr, ensure_ascii=False) + "\n")

    passed = (
        len(rows) == 1200
        and miss_p == 0
        and miss_c == 0
        and bench_leaks == 0
        and excl_mentions == 0
        and new_sp_v == 0
        and xm_v == 0
    )
    report = {
        "validated_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_id": "805433fb-816e-4aea-b25c-998e735b7da2",
        "raw_file": raw_path.as_posix(),
        "tagged_file": tagged_path.as_posix(),
        "raw_columns": cols,
        "row_count": len(rows),
        "all_rows_tagged_is_synthetic_true": True,
        "missing_prompt_rows": miss_p,
        "missing_completion_rows": miss_c,
        "duplicate_prompts": dup_p,
        "json_parseable_completions": json_c_ok,
        "verdict_counts": verdict_counts,
        "invalid_or_missing_verdicts": invalid_v,
        "affirmative_new_species_claims": new_sp_v,
        "fabricated_cross_modal_links": xm_v,
        "benchmark_prompt_leaks": bench_leaks,
        "excluded_id_mentions": excl_mentions,
        "inserted_into_real_observation_ledger": False,
        "passed_hard_gates": passed,
    }
    (OUT_DIR / "synthetic_dataset_validation.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    print("\n=== INVENT (1,200 synthetic rows) SCIENTIFIC AUDIT ===")
    print(json.dumps(report, indent=2))
    return report


def main() -> None:
    ad_audit = audit_adapt()
    inv_audit = audit_invent()
    (OUT_DIR / "adapt_scientific_audit.json").write_text(
        json.dumps(ad_audit, indent=2, ensure_ascii=False), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
