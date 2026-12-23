"""Phase 3 Runner: Leak-Free Calibration, Open-Set Metrics with Bootstrap 95% CIs, and Label-Free Verdicts.

Reads ONLY frozen Phase 2 / 2.1 banks & embeddings (`allow_pickle=False`).
Writes ONLY to `outputs/v2/open_set/` and `outputs/v2/eval/open_set_phase3*`.
Never modifies Person 1/2/3 outputs, v1 falsification outputs, Adaption datasets, or manifests.
Zero Adaption calls / credits.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from src.falsification_engine.open_set_v2 import (  # noqa: E402
    SCORE_NAMES,
    LabelFreeObservationInput,
    ReferenceBankModel,
    calibrate_open_set_on_val_and_loso,
    generate_label_free_verdict,
    score_queries_label_free,
)

N_BOOT = 2000
SEED = 42
OUT_OPEN_SET = REPO / "outputs/v2/open_set"
OUT_EVAL = REPO / "outputs/v2/eval"


def stratified_bootstrap_ci(
    known_scores: np.ndarray,
    unk_scores: np.ndarray,
    known_top1_correct: np.ndarray,
    thr: float,
    baseline_known_scores: np.ndarray | None = None,
    baseline_unk_scores: np.ndarray | None = None,
    baseline_thr: float | None = None,
    n_boot: int = N_BOOT,
    seed: int = SEED,
) -> dict[str, Any]:
    """Compute point estimates & stratified bootstrap 95% CIs (known resampled separately from held-out)."""
    rng = np.random.default_rng(seed)
    n_k = len(known_scores)
    n_u = len(unk_scores)

    def _metrics(ks: np.ndarray, us: np.ndarray, kc: np.ndarray, t: float) -> tuple[float, float, float, float, float]:
        y = np.concatenate([np.zeros(len(ks), dtype=int), np.ones(len(us), dtype=int)])
        s = -np.concatenate([ks, us])
        auroc = float(roc_auc_score(y, s))
        tpr = float(np.mean(us < t))
        fpr = float(np.mean(ks < t))
        bal_acc = 0.5 * (tpr + (1.0 - fpr))
        acc_mask = ks >= t
        sel_top1 = float(np.mean(kc[acc_mask])) if np.any(acc_mask) else float("nan")
        return auroc, tpr, fpr, bal_acc, sel_top1

    pt_auroc, pt_tpr, pt_fpr, pt_bal, pt_sel = _metrics(known_scores, unk_scores, known_top1_correct, thr)

    b_auroc, b_tpr, b_fpr, b_bal, b_sel = [], [], [], [], []
    d_auroc, d_bal = [], []
    has_base = (
        baseline_known_scores is not None
        and baseline_unk_scores is not None
        and baseline_thr is not None
    )
    if has_base:
        base_pt_auroc, base_pt_tpr, base_pt_fpr, base_pt_bal, _ = _metrics(
            baseline_known_scores, baseline_unk_scores, known_top1_correct, baseline_thr
        )

    for _ in range(n_boot):
        ik = rng.integers(0, n_k, size=n_k)
        iu = rng.integers(0, n_u, size=n_u)
        a, t, f, b, s = _metrics(known_scores[ik], unk_scores[iu], known_top1_correct[ik], thr)
        b_auroc.append(a)
        b_tpr.append(t)
        b_fpr.append(f)
        b_bal.append(b)
        if np.isfinite(s):
            b_sel.append(s)
        if has_base:
            ba, _, _, bb, _ = _metrics(
                baseline_known_scores[ik], baseline_unk_scores[iu], known_top1_correct[ik], baseline_thr
            )
            d_auroc.append(a - ba)
            d_bal.append(b - bb)

    def _ci(arr: list[float]) -> list[float]:
        lo, hi = np.quantile(arr, [0.025, 0.975])
        return [round(float(lo), 4), round(float(hi), 4)]

    # Also add unknown_acceptance_rate (= 1 - TPR) and false_rejection_rate (= FPR) explicitly
    out: dict[str, Any] = {
        "threshold": round(float(thr), 6),
        "auroc": round(pt_auroc, 4),
        "auroc_ci95": _ci(b_auroc),
        "tpr_unknown": round(pt_tpr, 4),
        "tpr_ci95": _ci(b_tpr),
        "unknown_acceptance_rate": round(1.0 - pt_tpr, 4),
        "fpr_known": round(pt_fpr, 4),
        "false_rejection_rate": round(pt_fpr, 4),
        "fpr_ci95": _ci(b_fpr),
        "balanced_accuracy": round(pt_bal, 4),
        "balanced_accuracy_ci95": _ci(b_bal),
        "selective_known_top1": round(pt_sel, 4) if np.isfinite(pt_sel) else None,
        "selective_known_top1_ci95": _ci(b_sel) if b_sel else None,
    }
    if has_base:
        out["paired_delta_vs_p2_baseline"] = {
            "delta_auroc": round(pt_auroc - base_pt_auroc, 4),
            "delta_auroc_ci95": _ci(d_auroc),
            "delta_balanced_accuracy": round(pt_bal - base_pt_bal, 4),
            "delta_balanced_accuracy_ci95": _ci(d_bal),
            "statistically_clear_auroc_gain": bool(np.quantile(d_auroc, 0.025) > 0.0),
            "statistically_clear_bal_acc_gain": bool(np.quantile(d_bal, 0.025) > 0.0),
        }
    return out


def evaluate_modality(
    modality: str,
    manifest_path: Path,
    emb_npz_path: Path,
    bank_npz_path: Path,
    label_col: str,
    held_out_col: str,
) -> tuple[dict[str, Any], pd.DataFrame, dict[str, Any]]:
    manifest = pd.read_csv(manifest_path)
    emb_npz = np.load(emb_npz_path, allow_pickle=False)
    bank = ReferenceBankModel.from_npz(bank_npz_path, modality=modality)

    emb_mat = emb_npz["embeddings"].astype(np.float32)
    obs_ids = [str(x) for x in emb_npz["observation_ids"].tolist()]
    status_arr = [str(x) for x in emb_npz["status"].tolist()]

    # Align manifest rows strictly by observation_id
    id_to_idx = {oid: i for i, oid in enumerate(obs_ids)}
    m = manifest.copy()
    m["_emb_idx"] = m["observation_id"].map(id_to_idx)
    assert m["_emb_idx"].notna().all(), f"Missing embedding index for {modality} manifest!"
    m["_emb_idx"] = m["_emb_idx"].astype(int)
    m["_status"] = [status_arr[i] for i in m["_emb_idx"]]

    # Leak-free calibration strictly on val (known) + bank (LOSO)
    val_df = m[(m["split"] == "val") & (~m[held_out_col]) & (m["_status"] == "ok")].reset_index(drop=True)
    val_vecs = emb_mat[val_df["_emb_idx"].to_numpy()]
    calib = calibrate_open_set_on_val_and_loso(val_vecs, bank)

    # Untouched test evaluation (known test + held_out_test)
    known_df = m[(m["split"] == "test") & (~m[held_out_col]) & (m["_status"] == "ok")].reset_index(drop=True)
    ho_df = m[(m["split"] == "held_out_test") & (m[held_out_col]) & (m["_status"] == "ok")].reset_index(drop=True)

    k_scored = score_queries_label_free(emb_mat[known_df["_emb_idx"].to_numpy()], bank)
    u_scored = score_queries_label_free(emb_mat[ho_df["_emb_idx"].to_numpy()], bank)

    k_correct = np.asarray(
        [str(r["top1_predicted"]) == str(t) for r, t in zip(k_scored, known_df[label_col].tolist())],
        dtype=np.float64,
    )

    # Phase 2 baseline: top1_proto_sim @ val_q10_threshold
    base_k = np.asarray([r["top1_proto_sim"] for r in k_scored], dtype=np.float64)
    base_u = np.asarray([r["top1_proto_sim"] for r in u_scored], dtype=np.float64)
    base_thr = float(calib["scores"]["top1_proto_sim"]["val_q10_threshold"])

    eval_table: dict[str, Any] = {}
    for sname in SCORE_NAMES:
        ks = np.asarray([r[sname] for r in k_scored], dtype=np.float64)
        us = np.asarray([r[sname] for r in u_scored], dtype=np.float64)
        s_cal = calib["scores"][sname]
        eval_table[sname] = {
            "val_q10": stratified_bootstrap_ci(ks, us, k_correct, float(s_cal["val_q10_threshold"]), base_k, base_u, base_thr),
            "val_q20": stratified_bootstrap_ci(ks, us, k_correct, float(s_cal["val_q20_threshold"]), base_k, base_u, base_thr),
            "youden_loso": stratified_bootstrap_ci(ks, us, k_correct, float(s_cal["youden"]["threshold"]), base_k, base_u, base_thr),
        }

    # Generate strictly label-free verdicts using the pre-selected calibration score & threshold
    sel_score = str(calib["selected_score_name"])
    sel_thr = float(calib["selected_threshold"])

    verdict_rows = []
    for df_part, scored_part, true_is_ho in [(known_df, k_scored, False), (ho_df, u_scored, True)]:
        for i, r in enumerate(df_part.itertuples()):
            obs = LabelFreeObservationInput(
                observation_id=str(r.observation_id),
                modality=modality,
                signal_usable=True,
                is_non_biological_trigger=False,
                has_embedding=True,
                independent_repeat_count=1,
                cluster_stable=None,
            )
            v = generate_label_free_verdict(obs, scored_part[i], sel_score, sel_thr)
            verdict_rows.append({
                "observation_id": v.observation_id,
                "modality": v.modality,
                "primary_verdict": v.primary_verdict,
                "technical_status": v.technical_status,
                "bank_status": v.bank_status,
                "top1_predicted": v.top1_predicted,
                "score_name": v.score_name,
                "score_value": v.score_value,
                "threshold_used": v.threshold_used,
                "top1_proto_sim": v.top1_proto_sim,
                "proto_margin": v.proto_margin,
                "nn_sim": v.nn_sim,
                "top1_zscore": v.top1_zscore,
                "explanation": v.explanation,
                # Evaluation-only reference columns (NEVER read by verdict generator!)
                "eval_only_split": r.split,
                "eval_only_true_label": getattr(r, label_col),
                "eval_only_is_held_out": true_is_ho,
            })
    verdicts_df = pd.DataFrame(verdict_rows)

    # Full-manifest non-ok screening: detector misses are NOT noise_or_artefact!
    non_ok = m[m["_status"] != "ok"]
    non_ok_verdict_counts: dict[str, int] = {}
    non_ok_tech_counts: dict[str, int] = {}
    for r in non_ok.to_dict(orient="records"):
        raw_st = str(r["_status"])
        if raw_st == "no_animal_detection":
            tech_st = "detector_no_detection"
            is_non_bio = False
            reason = "MegaDetector produced no animal detection above conf=0.20 (miss/occlusion/night-IR possible)."
        else:
            tech_st = "corrupt_signal"
            is_non_bio = True
            reason = raw_st
        obs = LabelFreeObservationInput(
            observation_id=str(r["observation_id"]),
            modality=modality,
            signal_usable=False,
            technical_status=tech_st,
            is_non_biological_trigger=is_non_bio,
            non_bio_reason=reason,
            has_embedding=False,
        )
        v = generate_label_free_verdict(obs, None, sel_score, sel_thr)
        non_ok_verdict_counts[v.primary_verdict] = non_ok_verdict_counts.get(v.primary_verdict, 0) + 1
        non_ok_tech_counts[v.technical_status] = non_ok_tech_counts.get(v.technical_status, 0) + 1

    # Also summarize verdict breakdown by known vs held-out (evaluation only)
    verdict_breakdown = (
        verdicts_df.groupby(["eval_only_is_held_out", "primary_verdict"])
        .size()
        .reset_index(name="count")
        .to_dict(orient="records")
    )

    report = {
        "modality": modality,
        "model_name": bank.model_name,
        "is_perch": bank.is_perch,
        "fauna_region": bank.fauna_region,
        "n_bank_classes": len(bank.class_names),
        "n_bank_rows": len(bank.bank_labels),
        "n_val_known": len(val_df),
        "n_test_known": len(known_df),
        "n_test_held_out": len(ho_df),
        "n_non_ok_manifest_rows": len(non_ok),
        "non_ok_status_counts": non_ok["_status"].value_counts().to_dict(),
        "non_ok_technical_status_counts": non_ok_tech_counts,
        "non_ok_verdict_counts": non_ok_verdict_counts,
        "known_closed_set_top1": round(float(np.mean(k_correct)), 4),
        "calibration": calib,
        "selected_operating_point": {
            "score_name": sel_score,
            "method": "youden_loso",
            "threshold": sel_thr,
            "test_metrics": eval_table[sel_score]["youden_loso"],
        },
        "p2_baseline_operating_point": {
            "score_name": "top1_proto_sim",
            "method": "val_q10",
            "threshold": round(base_thr, 6),
            "test_metrics": eval_table["top1_proto_sim"]["val_q10"],
        },
        "all_scores_and_operating_points": eval_table,
        "test_verdict_breakdown_eval_only": verdict_breakdown,
    }
    return report, verdicts_df, calib


def write_markdown_report(summary: dict[str, Any]) -> str:
    lines = [
        "# ARANYA — Phase 3: Label-Free, Open-Set Verdict Evaluation",
        "",
        f"**Generated (UTC):** `{summary['generated_at_utc']}`  ",
        f"**Bootstrap:** `n_boot={N_BOOT}`, stratified (`known` & `held_out` resampled separately), `seed={SEED}`  ",
        "**Note on spec:** No standalone Phase 3 specification document existed in `docs/`; this implementation enforces the standing scientific safeguards (`docs/falsification_engine_input_schema.md`, `docs/encoder_exposure.md`) and strictly label-free, zero-leakage open-set evaluation.",
        "",
        "## Standing Validation Limitations (Identified Before Threshold Selection)",
        "",
        "1. **Zero held-out species in `val`:** Both `audio_manifest.csv` (`val=50`) and `image_manifest.csv` (`val=202`) contain *only* known classes in `val`. Calibration therefore uses **leave-one-species-out (LOSO) pseudo-unknowns inside `bank`** vs known `val` observations — never `test` or `held_out_test`.",
        "2. **Encoder exposure:** All `5/5` held-out audio species are present in BirdNET v2.4's `6,522`-class label list; `cat` and `raccoon` are ubiquitous taxa likely exposed in BioCLIP 2. `unknown_to_bank` measures **reference-bank abstention**, never novel-to-science discovery.",
        "3. **Modest test sample sizes:** Audio (`n=50` known, `n=50` held-out) yields wide 95% CIs (~±0.09–0.12).",
        "4. **Independent modalities:** BirdCLEF 2024 Western Ghats audio and CCT20 US camera-trap images remain strictly unlinked (`0` cross-modal links).",
        "",
    ]
    for mod in ["audio", "image"]:
        r = summary[mod]
        sel = r["selected_operating_point"]
        sm = sel["test_metrics"]
        base = r["p2_baseline_operating_point"]
        bm = base["test_metrics"]
        d = sm["paired_delta_vs_p2_baseline"]
        lines.extend([
            f"## {mod.upper()} — `{r['fauna_region']}`",
            "",
            f"- **Model:** `{r['model_name']}`" + (f" (`is_perch={r['is_perch']}`)" if r["is_perch"] is not None else ""),
            f"- **Counts:** `bank={r['n_bank_rows']}` (`{r['n_bank_classes']}` classes), `val={r['n_val_known']}`, `test_known={r['n_test_known']}`, `test_held_out={r['n_test_held_out']}`",
            f"- **Non-OK manifest rows:** `{r['n_non_ok_manifest_rows']}` (`technical_status={r['non_ok_technical_status_counts']}` → **`verdicts={r['non_ok_verdict_counts']}`**; detector misses are never classified as `noise_or_artefact`)",
            f"- **Calibration-selected score (`val_known` vs `bank_LOSO`):** **`{sel['score_name']}`** @ `{sel['threshold']:.4f}` (never tuned on test)",
            "",
            "| Operating Point | Score | Thr | AUROC (95% CI) | TPR Unknown (95% CI) | FPR Known (95% CI) | Bal. Acc (95% CI) | Sel. Known Top-1 |",
            "| --- | --- | ---: | --- | --- | --- | --- | ---: |",
            f"| Phase 2 baseline (`val_q10`) | `top1_proto_sim` | `{base['threshold']:.4f}` | `{bm['auroc']:.4f}` `{bm['auroc_ci95']}` | `{bm['tpr_unknown']:.4f}` `{bm['tpr_ci95']}` | `{bm['fpr_known']:.4f}` `{bm['fpr_ci95']}` | `{bm['balanced_accuracy']:.4f}` `{bm['balanced_accuracy_ci95']}` | `{bm['selective_known_top1']}` |",
            f"| Phase 3 selected (`youden_loso`) | `{sel['score_name']}` | `{sel['threshold']:.4f}` | `{sm['auroc']:.4f}` `{sm['auroc_ci95']}` | `{sm['tpr_unknown']:.4f}` `{sm['tpr_ci95']}` | `{sm['fpr_known']:.4f}` `{sm['fpr_ci95']}` | `{sm['balanced_accuracy']:.4f}` `{sm['balanced_accuracy_ci95']}` | `{sm['selective_known_top1']}` |",
            "",
            f"- **Paired delta vs Phase 2 baseline:** ΔAUROC = **`{d['delta_auroc']:+.4f}`** `95% CI {d['delta_auroc_ci95']}` (clear gain: `{d['statistically_clear_auroc_gain']}`), ΔBal.Acc = **`{d['delta_balanced_accuracy']:+.4f}`** `95% CI {d['delta_balanced_accuracy_ci95']}` (clear gain: `{d['statistically_clear_bal_acc_gain']}`).",
            "",
            "### All Pre-Specified Scores & Operating Points (No Cherry-Picking)",
            "",
            "| Score | Operating Point | Thr | AUROC (95% CI) | TPR Unknown | Unk. Accept (1−TPR) | FPR / False Rej. | Bal. Acc |",
            "| --- | --- | ---: | --- | ---: | ---: | ---: | ---: |",
        ])
        for sname in SCORE_NAMES:
            for op in ["val_q10", "val_q20", "youden_loso"]:
                m = r["all_scores_and_operating_points"][sname][op]
                lines.append(
                    f"| `{sname}` | `{op}` | `{m['threshold']:.4f}` | `{m['auroc']:.4f}` `{m['auroc_ci95']}` | `{m['tpr_unknown']:.4f}` | `{m['unknown_acceptance_rate']:.4f}` | `{m['fpr_known']:.4f}` | `{m['balanced_accuracy']:.4f}` |"
                )
        lines.extend(["", "### Test-Set Label-Free Verdict Breakdown", ""])
        for row in r["test_verdict_breakdown_eval_only"]:
            tag = "held_out (unknown_to_bank)" if row["eval_only_is_held_out"] else "known"
            lines.append(f"- `{tag}` → **`{row['primary_verdict']}`**: `{row['count']}`")
        lines.append("")

    return "\n".join(lines)


def main() -> int:
    OUT_OPEN_SET.mkdir(parents=True, exist_ok=True)
    OUT_EVAL.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    aud_rep, aud_verdicts, aud_cal = evaluate_modality(
        modality="audio",
        manifest_path=REPO / "data/v2/audio_manifest.csv",
        emb_npz_path=REPO / "outputs/v2/banks/audio_embeddings_v2.npz",
        bank_npz_path=REPO / "outputs/v2/banks/audio_species_bank.npz",
        label_col="primary_label",
        held_out_col="is_held_out_species",
    )
    img_rep, img_verdicts, img_cal = evaluate_modality(
        modality="image",
        manifest_path=REPO / "data/v2/image_manifest.csv",
        emb_npz_path=REPO / "outputs/v2/banks/image_embeddings_v2.npz",
        bank_npz_path=REPO / "outputs/v2/banks/image_species_bank.npz",
        label_col="dataset_species_label",
        held_out_col="is_held_out_class",
    )
    dt = round(time.perf_counter() - t0, 2)

    aud_verdicts.to_csv(OUT_OPEN_SET / "audio_open_set_verdicts.csv", index=False)
    img_verdicts.to_csv(OUT_OPEN_SET / "image_open_set_verdicts.csv", index=False)
    (OUT_OPEN_SET / "calibration_thresholds.json").write_text(
        json.dumps({"audio": aud_cal, "image": img_cal}, indent=2), encoding="utf-8"
    )

    summary = {
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "seed": SEED,
        "bootstrap_resamples": N_BOOT,
        "cross_modal_links": 0,
        "runtime_sec": dt,
        "audio": aud_rep,
        "image": img_rep,
    }
    (OUT_EVAL / "open_set_phase3.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (OUT_EVAL / "open_set_phase3_report.md").write_text(write_markdown_report(summary), encoding="utf-8")

    print(f"=== Phase 3 Evaluation Complete ({dt:.2f}s) ===")
    for mod, rep in [("AUDIO", aud_rep), ("IMAGE", img_rep)]:
        sel = rep["selected_operating_point"]
        sm = sel["test_metrics"]
        bm = rep["p2_baseline_operating_point"]["test_metrics"]
        d = sm["paired_delta_vs_p2_baseline"]
        print(
            f"\n[{mod}] Selected: {sel['score_name']} @ {sel['threshold']:.4f}\n"
            f"  P2 baseline (val_q10): AUROC={bm['auroc']:.4f} {bm['auroc_ci95']}, TPR={bm['tpr_unknown']:.4f}, FPR={bm['fpr_known']:.4f}, BalAcc={bm['balanced_accuracy']:.4f}\n"
            f"  P3 selected (youden):  AUROC={sm['auroc']:.4f} {sm['auroc_ci95']}, TPR={sm['tpr_unknown']:.4f}, FPR={sm['fpr_known']:.4f}, BalAcc={sm['balanced_accuracy']:.4f}\n"
            f"  Paired delta: dAUROC={d['delta_auroc']:+.4f} {d['delta_auroc_ci95']} (clear={d['statistically_clear_auroc_gain']}), "
            f"dBalAcc={d['delta_balanced_accuracy']:+.4f} {d['delta_balanced_accuracy_ci95']} (clear={d['statistically_clear_bal_acc_gain']})"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
