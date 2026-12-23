"""Phase 3 Label-Free, Open-Set Recognition & Verdict Engine for ARANYA.

Strictly enforces:
- Zero label leakage: inference/scoring/verdicts NEVER accept or inspect dataset
  species labels, held-out flags, or split tags.
- Canonical 4-value verdict enum:
    known_species | noise_or_artefact | candidate_biological_pattern | ambiguous_insufficient_evidence
- Uses ONLY "unknown to our reference bank" (never "unknown to science" or
  "confirmed new species").
- Audio and image banks are evaluated strictly independently (zero cross-modal links).
- All thresholds are calibrated strictly on `bank` (leave-one-species-out
  pseudo-unknowns) and `val` (known validation rows only). Test and held-out
  test partitions are NEVER inspected during calibration or score selection.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np
from sklearn.metrics import roc_auc_score

from .models import (
    ALLOWED_VERDICTS,
    VERDICT_AMBIGUOUS,
    VERDICT_CANDIDATE_PATTERN,
    VERDICT_KNOWN_SPECIES,
    VERDICT_NOISE_OR_ARTEFACT,
)

SCORE_NAMES: tuple[str, ...] = (
    "top1_proto_sim",
    "nn_sim",
    "proto_margin",
    "top1_zscore",
)


def l2_norm_rows(mat: np.ndarray) -> np.ndarray:
    arr = np.asarray(mat, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr[None, :]
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    safe = np.where(norms > 0, norms, 1.0)
    return (arr / safe).astype(np.float32)


ALLOWED_TECHNICAL_STATUSES: tuple[str, ...] = (
    "ok",
    "detector_no_detection",
    "empty_unconfirmed",
    "obstructed_animal",
    "low_quality_image",
    "missing_embedding",
    "corrupt_signal",
    "confirmed_non_wildlife_trigger",
    "confirmed_artefact",
)

CONFIRMED_NON_BIO_OR_ARTEFACT_STATUSES: frozenset[str] = frozenset({
    "corrupt_signal",
    "confirmed_non_wildlife_trigger",
    "confirmed_artefact",
})

INSUFFICIENT_TECHNICAL_STATUSES: frozenset[str] = frozenset({
    "detector_no_detection",
    "empty_unconfirmed",
    "obstructed_animal",
    "low_quality_image",
    "missing_embedding",
})


@dataclass(frozen=True)
class ReferenceBankModel:
    """In-memory view of a validated reference bank (loaded with allow_pickle=False)."""

    modality: str  # "audio" | "image"
    class_names: tuple[str, ...]
    prototypes: np.ndarray  # (K, D) float32 unit-normalized
    bank_embeddings: np.ndarray  # (N_bank, D) float32 unit-normalized
    bank_labels: tuple[str, ...]  # training-bank class names ONLY
    intra_mean: np.ndarray  # (K,) mean cosine sim of bank members to own prototype (LOO)
    intra_std: np.ndarray  # (K,) std cosine sim of bank members to own prototype (LOO)
    model_name: str
    bank_obs_ids: tuple[str, ...] = field(default_factory=tuple)
    model_revision: str | None = None
    is_perch: bool | None = None
    fauna_region: str | None = None

    @classmethod
    def from_npz(cls, npz_path: Any, modality: str) -> "ReferenceBankModel":
        data = np.load(npz_path, allow_pickle=False)
        if modality == "audio":
            names = tuple(str(x) for x in data["species_codes"].tolist())
            is_perch = bool(data["is_perch"])
            region = "Western_Ghats_BirdCLEF2024"
            revision = None
        elif modality == "image":
            names = tuple(str(x) for x in data["class_names"].tolist())
            is_perch = None
            region = str(data["fauna_region"]) if "fauna_region" in data.files else "CCT20_US_Fauna"
            revision = str(data["model_revision"]) if "model_revision" in data.files else None
        else:
            raise ValueError(f"Unsupported modality: {modality!r}")

        protos = l2_norm_rows(data["prototypes"])
        bank_emb = l2_norm_rows(data["bank_embeddings"])
        bank_lbls = tuple(str(x) for x in data["bank_labels"].tolist())
        bank_ids = tuple(str(x) for x in data["bank_obs_ids"].tolist()) if "bank_obs_ids" in data.files else tuple()
        if not np.all(np.isfinite(protos)) or not np.all(np.isfinite(bank_emb)):
            raise ValueError(f"Non-finite values found in {modality} reference bank.")

        # Compute leave-one-out intra-class prototype similarity stats STRICTLY inside bank
        means = np.zeros(len(names), dtype=np.float32)
        stds = np.ones(len(names), dtype=np.float32)
        lbl_arr = np.asarray(bank_lbls)
        for k, cname in enumerate(names):
            idx = np.where(lbl_arr == cname)[0]
            if len(idx) >= 2:
                sims = []
                vecs = bank_emb[idx]
                total = vecs.sum(axis=0)
                for j in range(len(idx)):
                    loo_proto = l2_norm_rows((total - vecs[j])[None, :])[0]
                    sims.append(float(np.clip(vecs[j] @ loo_proto, -1.0, 1.0)))
                means[k] = float(np.mean(sims))
                stds[k] = float(max(np.std(sims), 1e-3))
            elif len(idx) == 1:
                means[k] = 1.0
                stds[k] = 0.05

        return cls(
            modality=modality,
            class_names=names,
            prototypes=protos,
            bank_embeddings=bank_emb,
            bank_labels=bank_lbls,
            intra_mean=means,
            intra_std=stds,
            model_name=str(data["model_name"]),
            bank_obs_ids=bank_ids,
            model_revision=revision,
            is_perch=is_perch,
            fauna_region=region,
        )


def score_queries_label_free(
    query_embeddings: np.ndarray,
    bank: ReferenceBankModel,
) -> list[dict[str, Any]]:
    """Compute open-set similarity signals strictly from embeddings + bank (NO labels!)."""
    q_unit = l2_norm_rows(query_embeddings)
    proto_sim = np.clip(q_unit @ bank.prototypes.T, -1.0, 1.0)
    nn_sim_mat = np.clip(q_unit @ bank.bank_embeddings.T, -1.0, 1.0)

    out: list[dict[str, Any]] = []
    n_k = len(bank.class_names)
    for i in range(q_unit.shape[0]):
        if not np.all(np.isfinite(q_unit[i])) or np.linalg.norm(query_embeddings[i]) <= 0.0:
            out.append({
                "valid_embedding": False,
                "top1_predicted": "",
                "top5_predicted": [],
                "top1_proto_sim": 0.0,
                "top2_proto_sim": 0.0,
                "proto_margin": 0.0,
                "nn_predicted": "",
                "nn_sim": 0.0,
                "top1_zscore": -10.0,
            })
            continue

        scores = proto_sim[i]
        order = sorted(range(n_k), key=lambda k: (-float(scores[k]), bank.class_names[k]))
        t1_idx = order[0]
        t1_sim = float(scores[t1_idx])
        t2_sim = float(scores[order[1]]) if n_k > 1 else 0.0
        margin = t1_sim - t2_sim
        z = (t1_sim - float(bank.intra_mean[t1_idx])) / float(bank.intra_std[t1_idx])

        nn_j = int(np.argmax(nn_sim_mat[i]))
        out.append({
            "valid_embedding": True,
            "top1_predicted": bank.class_names[t1_idx],
            "top5_predicted": [bank.class_names[k] for k in order[:5]],
            "top1_proto_sim": t1_sim,
            "top2_proto_sim": t2_sim,
            "proto_margin": margin,
            "nn_predicted": bank.bank_labels[nn_j],
            "nn_sim": float(nn_sim_mat[i, nn_j]),
            "top1_zscore": float(z),
        })
    return out


def score_single_leave_self_out(
    query_embedding: np.ndarray,
    bank: ReferenceBankModel,
    exclude_obs_ids: set[str],
) -> tuple[dict[str, Any], int]:
    """Score one embedding while strictly excluding any matching observation ID from the bank.

    Returns (score_dict, n_excluded_bank_rows). Guarantees a reference observation
    can never match itself (neither via NN nor via its class prototype).
    """
    if not exclude_obs_ids or not bank.bank_obs_ids:
        return score_queries_label_free(query_embedding[None, :], bank)[0], 0

    keep_mask = np.array([oid not in exclude_obs_ids for oid in bank.bank_obs_ids], dtype=bool)
    n_excluded = int(len(keep_mask) - int(np.sum(keep_mask)))
    if n_excluded == 0:
        return score_queries_label_free(query_embedding[None, :], bank)[0], 0

    keep_emb = bank.bank_embeddings[keep_mask]
    keep_lbl = np.asarray(bank.bank_labels)[keep_mask]
    keep_ids = tuple(oid for oid, ok in zip(bank.bank_obs_ids, keep_mask) if ok)

    protos = []
    names = []
    means = []
    stds = []
    for cname in bank.class_names:
        idx = np.where(keep_lbl == cname)[0]
        if len(idx) == 0:
            continue
        vecs = keep_emb[idx]
        names.append(cname)
        protos.append(l2_norm_rows(np.mean(vecs, axis=0, keepdims=True))[0])
        if len(idx) >= 2:
            total = vecs.sum(axis=0)
            sims = [
                float(np.clip(vecs[j] @ l2_norm_rows((total - vecs[j])[None, :])[0], -1.0, 1.0))
                for j in range(len(idx))
            ]
            means.append(float(np.mean(sims)))
            stds.append(float(max(np.std(sims), 1e-3)))
        else:
            means.append(1.0)
            stds.append(0.05)

    sub_bank = ReferenceBankModel(
        modality=bank.modality,
        class_names=tuple(names),
        prototypes=np.vstack(protos).astype(np.float32),
        bank_embeddings=keep_emb,
        bank_labels=tuple(str(x) for x in keep_lbl.tolist()),
        intra_mean=np.asarray(means, dtype=np.float32),
        intra_std=np.asarray(stds, dtype=np.float32),
        model_name=bank.model_name,
        bank_obs_ids=keep_ids,
        model_revision=bank.model_revision,
        is_perch=bank.is_perch,
        fauna_region=bank.fauna_region,
    )
    return score_queries_label_free(query_embedding[None, :], sub_bank)[0], n_excluded


def compute_loso_bank_pseudo_unknown_scores(bank: ReferenceBankModel) -> dict[str, np.ndarray]:
    """Leave-One-Species-Out (LOSO) scoring strictly inside the reference bank.

    Holds out each known bank class s in turn, rebuilds the remaining K-1 prototypes
    and embeddings, and scores class s's bank vectors as pseudo-unknown-to-bank.
    Zero access to val, test, or held_out_test!
    """
    lbl_arr = np.asarray(bank.bank_labels)
    collected: dict[str, list[float]] = {k: [] for k in SCORE_NAMES}

    for s_name in bank.class_names:
        hold_mask = lbl_arr == s_name
        keep_mask = ~hold_mask
        if not np.any(hold_mask) or not np.any(keep_mask):
            continue

        keep_names = tuple(c for c in bank.class_names if c != s_name)
        keep_emb = bank.bank_embeddings[keep_mask]
        keep_lbl = lbl_arr[keep_mask]

        protos = []
        means = []
        stds = []
        for cname in keep_names:
            idx = np.where(keep_lbl == cname)[0]
            vecs = keep_emb[idx]
            protos.append(l2_norm_rows(np.mean(vecs, axis=0, keepdims=True))[0])
            if len(idx) >= 2:
                total = vecs.sum(axis=0)
                sims = [
                    float(np.clip(vecs[j] @ l2_norm_rows((total - vecs[j])[None, :])[0], -1.0, 1.0))
                    for j in range(len(idx))
                ]
                means.append(float(np.mean(sims)))
                stds.append(float(max(np.std(sims), 1e-3)))
            else:
                means.append(1.0)
                stds.append(0.05)

        sub_bank = ReferenceBankModel(
            modality=bank.modality,
            class_names=keep_names,
            prototypes=np.vstack(protos).astype(np.float32),
            bank_embeddings=keep_emb,
            bank_labels=tuple(str(x) for x in keep_lbl.tolist()),
            intra_mean=np.asarray(means, dtype=np.float32),
            intra_std=np.asarray(stds, dtype=np.float32),
            model_name=bank.model_name,
            is_perch=bank.is_perch,
            fauna_region=bank.fauna_region,
        )
        scored = score_queries_label_free(bank.bank_embeddings[hold_mask], sub_bank)
        for row in scored:
            for sname in SCORE_NAMES:
                collected[sname].append(float(row[sname]))

    return {k: np.asarray(v, dtype=np.float64) for k, v in collected.items()}


def select_youden_threshold(known_scores: np.ndarray, pseudo_unknown_scores: np.ndarray) -> dict[str, float]:
    """Select threshold maximizing Youden's J (TPR_unknown - FPR_known) strictly on calibration sets.

    Convention: score < threshold => predicted unknown_to_bank.
    """
    candidates = np.unique(np.concatenate([known_scores, pseudo_unknown_scores]))
    best_j = -2.0
    best_thr = float(np.median(known_scores))
    best_tpr = 0.0
    best_fpr = 0.0
    for thr in candidates:
        tpr = float(np.mean(pseudo_unknown_scores < thr))
        fpr = float(np.mean(known_scores < thr))
        j = tpr - fpr
        if j > best_j or (np.isclose(j, best_j) and thr < best_thr):
            best_j = j
            best_thr = float(thr)
            best_tpr = tpr
            best_fpr = fpr
    y = np.concatenate([np.zeros(len(known_scores), dtype=int), np.ones(len(pseudo_unknown_scores), dtype=int)])
    s = -np.concatenate([known_scores, pseudo_unknown_scores])
    auroc = float(roc_auc_score(y, s)) if len(set(y.tolist())) == 2 else 0.5
    return {
        "threshold": round(best_thr, 6),
        "calib_auroc": round(auroc, 4),
        "calib_tpr": round(best_tpr, 4),
        "calib_fpr": round(best_fpr, 4),
        "calib_youden_j": round(best_j, 4),
    }


def calibrate_open_set_on_val_and_loso(
    val_known_embeddings: np.ndarray,
    bank: ReferenceBankModel,
) -> dict[str, Any]:
    """Calibrate thresholds strictly from `bank` (LOSO) + `val` (known only).

    NEVER receives test or held_out_test embeddings or labels.
    """
    val_scored = score_queries_label_free(val_known_embeddings, bank)
    val_arrays = {
        sname: np.asarray([r[sname] for r in val_scored if r["valid_embedding"]], dtype=np.float64)
        for sname in SCORE_NAMES
    }
    loso_arrays = compute_loso_bank_pseudo_unknown_scores(bank)

    score_reports: dict[str, Any] = {}
    for sname in SCORE_NAMES:
        ks = val_arrays[sname]
        us = loso_arrays[sname]
        youden = select_youden_threshold(ks, us)
        q10_thr = float(np.quantile(ks, 0.10))
        q20_thr = float(np.quantile(ks, 0.20))
        score_reports[sname] = {
            "val_known_n": int(len(ks)),
            "loso_pseudo_unknown_n": int(len(us)),
            "val_known_mean": round(float(np.mean(ks)), 4),
            "val_known_median": round(float(np.median(ks)), 4),
            "loso_unknown_mean": round(float(np.mean(us)), 4),
            "loso_unknown_median": round(float(np.median(us)), 4),
            "val_q10_threshold": round(q10_thr, 6),
            "val_q20_threshold": round(q20_thr, 6),
            "youden": youden,
        }

    # Select best single open-set score purely by calibration AUROC (val_known vs bank_LOSO)
    best_score_name = max(
        SCORE_NAMES,
        key=lambda s: (score_reports[s]["youden"]["calib_auroc"], score_reports[s]["youden"]["calib_youden_j"], s),
    )
    return {
        "calibration_source": "val_known_vs_bank_LOSO_pseudo_unknown",
        "uses_test_or_held_out": False,
        "selected_score_name": best_score_name,
        "selected_threshold": score_reports[best_score_name]["youden"]["threshold"],
        "scores": score_reports,
    }


@dataclass(frozen=True)
class LabelFreeObservationInput:
    """Strictly label-free observation fields allowed into Phase 3 verdict generation."""

    observation_id: str
    modality: str  # "audio" | "image"
    signal_usable: bool  # True if technically usable / valid animal crop
    technical_status: str = "ok"  # explicit technical status (separate from 4 biological verdicts!)
    is_non_biological_trigger: bool = False  # confirmed person/vehicle or corrupt signal ONLY
    is_confirmed_artefact: bool = False  # confirmed environmental/equipment artefact ONLY
    non_bio_reason: str | None = None
    quality_caution: bool = False
    quality_note: str | None = None
    has_embedding: bool = True
    independent_repeat_count: int = 1  # distinct sessions/locations (NEVER burst frames or clip segments)
    cluster_stable: bool | None = None
    validation_issues: tuple[str, ...] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        if self.technical_status not in ALLOWED_TECHNICAL_STATUSES:
            raise ValueError(
                f"Invalid technical_status {self.technical_status!r}; "
                f"expected one of {ALLOWED_TECHNICAL_STATUSES}"
            )


@dataclass
class OpenSetVerdict:
    """Transparent label-free open-set verdict record."""

    observation_id: str
    modality: str
    primary_verdict: str
    technical_status: str
    bank_status: str  # "matched_known_bank" | "unknown_to_bank" | "not_applicable" | "unavailable"
    top1_predicted: str
    top5_predicted: list[str]
    score_name: str
    score_value: float | None
    threshold_used: float | None
    top1_proto_sim: float | None
    proto_margin: float | None
    nn_sim: float | None
    top1_zscore: float | None
    supporting_evidence: list[str]
    contradicting_evidence: list[str]
    explanation: str
    recommended_next_action: str

    def __post_init__(self) -> None:
        if self.primary_verdict not in ALLOWED_VERDICTS:
            raise ValueError(f"Invalid verdict: {self.primary_verdict!r}")
        if self.technical_status not in ALLOWED_TECHNICAL_STATUSES:
            raise ValueError(f"Invalid technical_status: {self.technical_status!r}")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def generate_label_free_verdict(
    obs: LabelFreeObservationInput,
    open_set_scores: dict[str, Any] | None,
    score_name: str,
    threshold: float,
) -> OpenSetVerdict:
    """Generate one of the 4 canonical verdicts WITHOUT inspecting any dataset label.

    Critical scientific rule (Phase 3.1):
    - Missing detector output (`detector_no_detection`), unconfirmed empty frames
      (`empty_unconfirmed`), obstructed animals (`obstructed_animal`), and low-quality
      images (`low_quality_image`) do NOT prove noise or artefact — they carry an explicit
      `technical_status` and return `ambiguous_insufficient_evidence`.
    - ONLY confirmed non-wildlife triggers (`person`/`vehicle`), corrupt signals, or
      confirmed environmental/equipment artefacts return `noise_or_artefact`.
    """
    supporting: list[str] = []
    contradicting: list[str] = []

    # Gate 1: ONLY confirmed non-wildlife triggers, corrupt signals, or confirmed artefacts
    if (
        obs.is_non_biological_trigger
        or obs.is_confirmed_artefact
        or obs.technical_status in CONFIRMED_NON_BIO_OR_ARTEFACT_STATUSES
    ):
        tech = obs.technical_status
        if tech == "ok":
            tech = "confirmed_artefact" if obs.is_confirmed_artefact else "confirmed_non_wildlife_trigger"
        reason = obs.non_bio_reason or f"Confirmed non-biological/artefact status ({tech})."
        contradicting.append(reason)
        return OpenSetVerdict(
            observation_id=obs.observation_id,
            modality=obs.modality,
            primary_verdict=VERDICT_NOISE_OR_ARTEFACT,
            technical_status=tech,
            bank_status="not_applicable",
            top1_predicted="",
            top5_predicted=[],
            score_name=score_name,
            score_value=None,
            threshold_used=round(float(threshold), 6),
            top1_proto_sim=None,
            proto_margin=None,
            nn_sim=None,
            top1_zscore=None,
            supporting_evidence=supporting,
            contradicting_evidence=contradicting,
            explanation=f"Classified as noise_or_artefact without dataset labels ({tech}): {reason}",
            recommended_next_action="Archive as confirmed non-target trigger or artefact unless spot-checking.",
        )

    # Gate 1b: Detector miss / unconfirmed empty / obstructed / low quality -> AMBIGUOUS (NOT noise_or_artefact!)
    if obs.technical_status in INSUFFICIENT_TECHNICAL_STATUSES or not obs.signal_usable:
        tech = obs.technical_status if obs.technical_status != "ok" else "detector_no_detection"
        reason = obs.non_bio_reason or f"Insufficient visual/acoustic evidence ({tech})."
        contradicting.append(reason)
        return OpenSetVerdict(
            observation_id=obs.observation_id,
            modality=obs.modality,
            primary_verdict=VERDICT_AMBIGUOUS,
            technical_status=tech,
            bank_status="unavailable",
            top1_predicted="",
            top5_predicted=[],
            score_name=score_name,
            score_value=None,
            threshold_used=round(float(threshold), 6),
            top1_proto_sim=None,
            proto_margin=None,
            nn_sim=None,
            top1_zscore=None,
            supporting_evidence=supporting,
            contradicting_evidence=contradicting,
            explanation=(
                f"Insufficient biological evidence (technical_status={tech}): {reason}. "
                "A missing detector output or low-quality/occluded frame does NOT confirm noise or artefact."
            ),
            recommended_next_action="Inspect original media visually or retry detection at lower threshold before ruling out an animal.",
        )

    # Gate 2: Missing / invalid embedding
    if not obs.has_embedding or open_set_scores is None or not open_set_scores.get("valid_embedding"):
        contradicting.append("Valid embedding unavailable for reference-bank comparison.")
        return OpenSetVerdict(
            observation_id=obs.observation_id,
            modality=obs.modality,
            primary_verdict=VERDICT_AMBIGUOUS,
            technical_status="missing_embedding",
            bank_status="unavailable",
            top1_predicted="",
            top5_predicted=[],
            score_name=score_name,
            score_value=None,
            threshold_used=round(float(threshold), 6),
            top1_proto_sim=None,
            proto_margin=None,
            nn_sim=None,
            top1_zscore=None,
            supporting_evidence=supporting,
            contradicting_evidence=contradicting,
            explanation="Insufficient evidence: biological signal detected but valid embedding is unavailable.",
            recommended_next_action="Generate verified embedding before comparing against reference bank.",
        )

    if obs.validation_issues:
        contradicting.append(f"Validation issues present: {', '.join(obs.validation_issues)}")

    sval = float(open_set_scores[score_name])
    t1_pred = str(open_set_scores["top1_predicted"])
    t5_pred = list(open_set_scores["top5_predicted"])
    p_sim = float(open_set_scores["top1_proto_sim"])
    margin = float(open_set_scores["proto_margin"])
    nn_sim = float(open_set_scores["nn_sim"])
    zval = float(open_set_scores["top1_zscore"])
    is_unknown = sval < threshold

    supporting.append(f"Usable {obs.modality} observation passed non-biological screening.")
    if obs.quality_caution and obs.quality_note:
        contradicting.append(f"Quality caution: {obs.quality_note}")

    if not is_unknown and not obs.validation_issues and not obs.quality_caution:
        supporting.append(
            f"Label-free open-set score {score_name}={sval:.4f} >= threshold {threshold:.4f} "
            f"(closest bank class '{t1_pred}', proto_sim={p_sim:.4f})."
        )
        return OpenSetVerdict(
            observation_id=obs.observation_id,
            modality=obs.modality,
            primary_verdict=VERDICT_KNOWN_SPECIES,
            technical_status=obs.technical_status,
            bank_status="matched_known_bank",
            top1_predicted=t1_pred,
            top5_predicted=t5_pred,
            score_name=score_name,
            score_value=round(sval, 6),
            threshold_used=round(float(threshold), 6),
            top1_proto_sim=round(p_sim, 6),
            proto_margin=round(margin, 6),
            nn_sim=round(nn_sim, 6),
            top1_zscore=round(zval, 6),
            supporting_evidence=supporting,
            contradicting_evidence=contradicting,
            explanation=(
                f"Label-free match to reference-bank class '{t1_pred}' "
                f"({score_name}={sval:.4f} >= {threshold:.4f})."
            ),
            recommended_next_action="Retain as bank-matched known observation (no ground-truth label assumed).",
        )

    if is_unknown:
        contradicting.append(
            f"Unknown to our reference bank: {score_name}={sval:.4f} < threshold {threshold:.4f} "
            f"(nearest bank class '{t1_pred}', proto_sim={p_sim:.4f})."
        )
        if (
            not obs.validation_issues
            and not obs.quality_caution
            and obs.independent_repeat_count >= 2
            and obs.cluster_stable is True
        ):
            supporting.append(
                f"Independent repeatability verified (n={obs.independent_repeat_count}) with stable cluster membership."
            )
            return OpenSetVerdict(
                observation_id=obs.observation_id,
                modality=obs.modality,
                primary_verdict=VERDICT_CANDIDATE_PATTERN,
                technical_status=obs.technical_status,
                bank_status="unknown_to_bank",
                top1_predicted=t1_pred,
                top5_predicted=t5_pred,
                score_name=score_name,
                score_value=round(sval, 6),
                threshold_used=round(float(threshold), 6),
                top1_proto_sim=round(p_sim, 6),
                proto_margin=round(margin, 6),
                nn_sim=round(nn_sim, 6),
                top1_zscore=round(zval, 6),
                supporting_evidence=supporting,
                contradicting_evidence=contradicting,
                explanation=(
                    f"Observation is unknown to our reference bank ({score_name}={sval:.4f} < {threshold:.4f}), "
                    "repeatable across independent observations, and cluster-stable. "
                    "Candidate biological pattern for expert review — NOT a confirmed new species."
                ),
                recommended_next_action="Escalate original media and embeddings for specialist review.",
            )

        if obs.independent_repeat_count < 2:
            contradicting.append("Independent repeatability not yet established (requires >= 2 independent observations).")
        if obs.cluster_stable is not True:
            contradicting.append("Cluster stability not yet verified for this observation.")

        return OpenSetVerdict(
            observation_id=obs.observation_id,
            modality=obs.modality,
            primary_verdict=VERDICT_AMBIGUOUS,
            technical_status=obs.technical_status,
            bank_status="unknown_to_bank",
            top1_predicted=t1_pred,
            top5_predicted=t5_pred,
            score_name=score_name,
            score_value=round(sval, 6),
            threshold_used=round(float(threshold), 6),
            top1_proto_sim=round(p_sim, 6),
            proto_margin=round(margin, 6),
            nn_sim=round(nn_sim, 6),
            top1_zscore=round(zval, 6),
            supporting_evidence=supporting,
            contradicting_evidence=contradicting,
            explanation=(
                f"Observation appears unknown to our reference bank ({score_name}={sval:.4f} < {threshold:.4f}), "
                "but lacks verified repeatability/cluster stability or has quality cautions — NOT a confirmed new species."
            ),
            recommended_next_action="Gather additional independent observations and inspect original media manually.",
        )

    # Known-side score, but quality caution or validation issue prevents definitive known_species verdict
    return OpenSetVerdict(
        observation_id=obs.observation_id,
        modality=obs.modality,
        primary_verdict=VERDICT_AMBIGUOUS,
        technical_status=obs.technical_status,
        bank_status="matched_known_bank",
        top1_predicted=t1_pred,
        top5_predicted=t5_pred,
        score_name=score_name,
        score_value=round(sval, 6),
        threshold_used=round(float(threshold), 6),
        top1_proto_sim=round(p_sim, 6),
        proto_margin=round(margin, 6),
        nn_sim=round(nn_sim, 6),
        top1_zscore=round(zval, 6),
        supporting_evidence=supporting,
        contradicting_evidence=contradicting,
        explanation=(
            f"Score matches bank class '{t1_pred}' ({score_name}={sval:.4f} >= {threshold:.4f}), "
            "held as ambiguous due to quality cautions or validation issues."
        ),
        recommended_next_action="Resolve quality cautions or validation issues before finalizing verdict.",
    )
