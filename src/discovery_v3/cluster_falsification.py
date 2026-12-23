"""Workstreams 3, 4 & 5: Cluster-level falsification & 7-gate candidate biological pattern verdicts.

Strictly enforces:
- Zero dataset species labels read or accepted.
- Rejects synthetic records (`is_synthetic=True`) from entering the real evidence ledger.
- All 7 candidate gates must pass before assigning `candidate_biological_pattern`.
- Single observations, outliers (-1), single-source clusters, unstable clusters, and
  artefact-dominated clusters can NEVER become candidates.
- Never declares a confirmed new species ("unknown to our reference bank" only).
"""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass, field
from typing import Any

from src.falsification_engine.models import (
    ALLOWED_VERDICTS,
    VERDICT_AMBIGUOUS,
    VERDICT_CANDIDATE_PATTERN,
    VERDICT_KNOWN_SPECIES,
    VERDICT_NOISE_OR_ARTEFACT,
)

# Conservative, pre-specified cluster-level gates (never tuned on test labels)
MIN_CLUSTER_SIZE = 3
MIN_INDEPENDENT_SOURCES = 3
MAX_SINGLE_SOURCE_SHARE = 0.60
MIN_USABLE_BIO_FRACTION = 0.80
MIN_UNKNOWN_TO_BANK_FRACTION = 0.70
MIN_KNOWN_BANK_FRACTION = 0.70
ARTEFACT_DOMINANCE_FRACTION = 0.50
MAX_TIME_WINDOW_CONCENTRATION = 0.80  # >=80% within one 2-hour block triggers glare/schedule caution


@dataclass(frozen=True)
class ClusterObservation:
    """Strictly label-free per-observation record fed to cluster falsification."""

    observation_id: str
    modality: str  # "audio" | "image"
    source_id: str  # audio: "author|loc_key" ; image: "location_id"
    event_id: str  # audio: "session_group_id" ; image: "seq_id"
    bank_status: str  # "matched_known_bank" | "unknown_to_bank" | "unavailable" | "not_applicable"
    technical_status: str  # from Phase 3.1 taxonomy
    is_usable_biological: bool
    is_artefact_or_non_bio: bool
    capture_hour: int | None = None  # 0..23 when genuinely recorded; None if missing (NEVER fabricated!)
    quality_caution: bool = False
    validation_issues: tuple[str, ...] = field(default_factory=tuple)
    is_synthetic: bool = False


@dataclass
class ClusterEvidenceRecord:
    """Explainable evidence record for every cluster (candidate or rejected) and outlier."""

    cluster_id: int
    modality: str
    record_kind: str  # "cluster" | "isolated_outlier"
    primary_verdict: str
    observation_ids: list[str]
    cluster_size: int
    n_independent_sources: int
    n_independent_events: int
    max_single_source_share: float
    usable_bio_fraction: float
    unknown_to_bank_fraction: float
    known_bank_fraction: float
    artefact_fraction: float
    quality_caution_fraction: float
    time_of_day_check: dict[str, Any]
    stability_metrics: dict[str, Any]
    validation_issue_count: int
    gates: dict[str, bool]
    failed_gates: list[str]
    artefact_flags: list[str]
    remaining_uncertainties: list[str]
    rationale: str

    def __post_init__(self) -> None:
        if self.primary_verdict not in ALLOWED_VERDICTS:
            raise ValueError(f"Invalid verdict: {self.primary_verdict!r}")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def filter_real_observations(observations: list[ClusterObservation]) -> tuple[list[ClusterObservation], int]:
    """Exclude synthetic records from entering the real discovery evidence ledger."""
    real = [o for o in observations if not o.is_synthetic]
    n_excluded = len(observations) - len(real)
    return real, n_excluded


def _time_of_day_check(hours: list[int | None]) -> dict[str, Any]:
    valid = [h for h in hours if h is not None and 0 <= h <= 23]
    if len(valid) < 3:
        return {
            "status": "not_available",
            "n_with_timestamp": len(valid),
            "peak_2h_window": None,
            "peak_2h_share": None,
            "flagged_narrow_window": False,
        }
    best_share = 0.0
    best_win = ""
    for start in range(24):
        end = (start + 1) % 24
        cnt = sum(1 for h in valid if h == start or h == end)
        share = cnt / len(valid)
        if share > best_share:
            best_share = share
            best_win = f"{start:02d}:00-{(start + 2) % 24:02d}:00"
    return {
        "status": "evaluated",
        "n_with_timestamp": len(valid),
        "peak_2h_window": best_win,
        "peak_2h_share": round(best_share, 4),
        "flagged_narrow_window": bool(best_share >= MAX_TIME_WINDOW_CONCENTRATION),
    }


def evaluate_one_cluster(
    cluster_id: int,
    members: list[ClusterObservation],
    stability: dict[str, Any] | None,
) -> ClusterEvidenceRecord:
    """Apply cluster-level falsification and the 7-gate candidate biological pattern rule."""
    # Safety guard: NEVER allow synthetic observations into real ledger
    if any(m.is_synthetic for m in members):
        raise ValueError("Refusing to evaluate synthetic observation(s) in real evidence ledger!")

    modality = members[0].modality
    n = len(members)
    obs_ids = [m.observation_id for m in members]
    src_counts = Counter(m.source_id for m in members if m.source_id)
    evt_counts = Counter(m.event_id for m in members if m.event_id)
    n_sources = len(src_counts)
    n_events = len(evt_counts)
    max_src_share = (max(src_counts.values()) / n) if src_counts else 1.0

    usable_frac = sum(1 for m in members if m.is_usable_biological) / n
    unk_frac = sum(1 for m in members if m.bank_status == "unknown_to_bank") / n
    known_frac = sum(1 for m in members if m.bank_status == "matched_known_bank") / n
    art_frac = sum(1 for m in members if m.is_artefact_or_non_bio) / n
    qc_frac = sum(1 for m in members if m.quality_caution) / n
    val_issues = sum(len(m.validation_issues) for m in members)

    tod = _time_of_day_check([m.capture_hour for m in members])
    stab = stability or {
        "persistence_jaccard_mean": 0.0,
        "membership_consistency_mean": 0.0,
        "n_resamples_evaluated": 0,
        "is_stable": False,
    }

    artefact_flags: list[str] = []
    if n_sources == 1:
        artefact_flags.append("single_source_cluster")
    elif n_sources < MIN_INDEPENDENT_SOURCES:
        artefact_flags.append(f"low_source_independence:{n_sources}_lt_{MIN_INDEPENDENT_SOURCES}")
    if max_src_share > MAX_SINGLE_SOURCE_SHARE:
        artefact_flags.append(f"source_concentration:{max_src_share:.2f}")
    if art_frac >= ARTEFACT_DOMINANCE_FRACTION:
        artefact_flags.append(f"artefact_dominated:{art_frac:.2f}")
    if tod["flagged_narrow_window"]:
        artefact_flags.append(f"narrow_time_window:{tod['peak_2h_window']} ({tod['peak_2h_share']:.2f})")
    if qc_frac >= 0.50:
        artefact_flags.append(f"high_quality_caution_share:{qc_frac:.2f}")

    # Missing timestamps must NOT count as negative evidence (only flagged if present & concentrated!)
    no_artefact_explanation = (
        art_frac < ARTEFACT_DOMINANCE_FRACTION
        and not tod["flagged_narrow_window"]
        and qc_frac < 0.50
    )

    is_outlier = cluster_id == -1
    gates = {
        "usable_biological_signal": bool(usable_frac >= MIN_USABLE_BIO_FRACTION),
        "bank_rejected": bool(unk_frac >= MIN_UNKNOWN_TO_BANK_FRACTION),
        "no_artefact_explanation": bool(no_artefact_explanation),
        "min_independent_sources": bool(
            (not is_outlier) and n_sources >= MIN_INDEPENDENT_SOURCES and max_src_share <= MAX_SINGLE_SOURCE_SHARE
        ),
        "stable_cluster": bool((not is_outlier) and bool(stab.get("is_stable", False))),
        "sufficient_evidence": bool((not is_outlier) and n >= MIN_CLUSTER_SIZE),
        "no_unresolved_contradiction": bool(val_issues == 0),
    }
    failed_gates = [g for g, ok in gates.items() if not ok]

    uncertainties: list[str] = [
        "Unknown to our reference bank does NOT mean unknown to science or a confirmed new species."
    ]
    if tod["status"] == "not_available":
        uncertainties.append("Timestamps unavailable for time-of-day artefact screening (not counted as failure).")
    if not gates["stable_cluster"]:
        uncertainties.append("Cluster stability threshold not met across resampling runs.")
    if not gates["min_independent_sources"]:
        uncertainties.append("Insufficient independent recording/camera sources.")

    # Verdict selection (strictly falsification-first)
    if art_frac >= ARTEFACT_DOMINANCE_FRACTION:
        verdict = VERDICT_NOISE_OR_ARTEFACT
        rationale = f"Rejected: cluster is artefact/non-wildlife dominated (artefact_fraction={art_frac:.2f})."
    elif is_outlier:
        verdict = VERDICT_AMBIGUOUS
        rationale = (
            "Isolated HDBSCAN noise/outlier observation(s); outliers NEVER automatically become candidates."
        )
    elif all(gates.values()):
        verdict = VERDICT_CANDIDATE_PATTERN
        rationale = (
            f"All 7 gates passed: usable biological cluster (n={n}) across {n_sources} independent sources, "
            f"stable across resampling (persistence={stab.get('persistence_jaccard_mean')}, "
            f"consistency={stab.get('membership_consistency_mean')}), {unk_frac:.0%} rejected as unknown to our "
            "reference bank, with no convincing artefact explanation. Candidate biological pattern for specialist "
            "review — NOT a confirmed new species."
        )
    elif known_frac >= MIN_KNOWN_BANK_FRACTION and usable_frac >= MIN_USABLE_BIO_FRACTION and val_issues == 0:
        verdict = VERDICT_KNOWN_SPECIES
        rationale = (
            f"Cluster is well explained by existing reference-bank classes ({known_frac:.0%} matched_known_bank)."
        )
    else:
        verdict = VERDICT_AMBIGUOUS
        rationale = (
            f"Retained as ambiguous_insufficient_evidence; failed candidate gate(s): {', '.join(failed_gates)}."
        )

    return ClusterEvidenceRecord(
        cluster_id=int(cluster_id),
        modality=modality,
        record_kind="isolated_outlier" if is_outlier else "cluster",
        primary_verdict=verdict,
        observation_ids=obs_ids,
        cluster_size=n,
        n_independent_sources=n_sources,
        n_independent_events=n_events,
        max_single_source_share=round(max_src_share, 4),
        usable_bio_fraction=round(usable_frac, 4),
        unknown_to_bank_fraction=round(unk_frac, 4),
        known_bank_fraction=round(known_frac, 4),
        artefact_fraction=round(art_frac, 4),
        quality_caution_fraction=round(qc_frac, 4),
        time_of_day_check=tod,
        stability_metrics=stab,
        validation_issue_count=val_issues,
        gates=gates,
        failed_gates=failed_gates,
        artefact_flags=artefact_flags,
        remaining_uncertainties=uncertainties,
        rationale=rationale,
    )


def evaluate_clusters_and_outliers(
    observations: list[ClusterObservation],
    labels: list[int],
    stability_per_cluster: dict[str, Any],
) -> tuple[list[ClusterEvidenceRecord], int]:
    """Evaluate all clusters and report noise outliers without allowing synthetic records."""
    if len(observations) != len(labels):
        raise ValueError("observations and labels must have identical length.")

    # Reject synthetic records BEFORE grouping!
    kept_obs: list[ClusterObservation] = []
    kept_lbl: list[int] = []
    n_synth_excluded = 0
    for o, lbl in zip(observations, labels):
        if o.is_synthetic:
            n_synth_excluded += 1
        else:
            kept_obs.append(o)
            kept_lbl.append(int(lbl))

    by_cid: dict[int, list[ClusterObservation]] = {}
    for o, lbl in zip(kept_obs, kept_lbl):
        by_cid.setdefault(lbl, []).append(o)

    records: list[ClusterEvidenceRecord] = []
    for cid in sorted(by_cid.keys()):
        if cid == -1:
            # Record each outlier group honestly without ever promoting to candidate
            records.append(evaluate_one_cluster(-1, by_cid[-1], None))
        else:
            stab = stability_per_cluster.get(str(cid))
            records.append(evaluate_one_cluster(cid, by_cid[cid], stab))
    return records, n_synth_excluded
