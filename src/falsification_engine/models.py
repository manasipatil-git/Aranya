"""Typed data structures and canonical constants for the ARANYA Falsification Engine."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

# Canonical 4-value verdict enum (strictly enforced)
VERDICT_KNOWN_SPECIES = "known_species"
VERDICT_NOISE_OR_ARTEFACT = "noise_or_artefact"
VERDICT_CANDIDATE_PATTERN = "candidate_biological_pattern"
VERDICT_AMBIGUOUS = "ambiguous_insufficient_evidence"

ALLOWED_VERDICTS: tuple[str, ...] = (
    VERDICT_KNOWN_SPECIES,
    VERDICT_NOISE_OR_ARTEFACT,
    VERDICT_CANDIDATE_PATTERN,
    VERDICT_AMBIGUOUS,
)

# Canonical 4-value test status enum (strictly enforced)
STATUS_PASSED = "passed"
STATUS_FAILED = "failed"
STATUS_INCONCLUSIVE = "inconclusive"
STATUS_NOT_AVAILABLE = "not_available"

ALLOWED_TEST_STATUSES: tuple[str, ...] = (
    STATUS_PASSED,
    STATUS_FAILED,
    STATUS_INCONCLUSIVE,
    STATUS_NOT_AVAILABLE,
)

# Exact valid observation ID prefixes established in docs/aranya_integration_schema.md
VALID_OBS_PREFIXES: tuple[str, ...] = ("AUD:", "AUDSEG:", "IMG:", "DET:", "CROP:")


def is_valid_observation_id(obs_id: str | None) -> bool:
    """Validate deterministic ARANYA observation ID format."""
    if not isinstance(obs_id, str):
        return False
    obs_id = obs_id.strip()
    if not obs_id or not obs_id.startswith(VALID_OBS_PREFIXES):
        return False
    parts = obs_id.split(":")
    return len(parts) >= 3 and all(bool(p.strip()) for p in parts)


@dataclass
class EvidenceRecord:
    """Modality-neutral evidence bundle traced strictly to source files."""

    observation_id: str
    modality: str  # "audio" | "image"
    source_dataset: str
    source_filename: str
    source_url_or_ref: str | None = None
    parent_observation_id: str | None = None
    linked_observation_ids: list[str] = field(default_factory=list)
    link_status: str = "unlinked_independent_dataset"

    dataset_context: dict[str, Any] = field(default_factory=dict)
    quality_evidence: dict[str, Any] = field(default_factory=dict)
    model_predictions: dict[str, Any] = field(default_factory=dict)
    embedding_evidence: dict[str, Any] = field(default_factory=dict)
    clustering_and_stability: dict[str, Any] = field(default_factory=dict)
    repeatability_evidence: dict[str, Any] = field(default_factory=dict)
    noise_and_artefact_evidence: dict[str, Any] = field(default_factory=dict)
    source_trace: dict[str, Any] = field(default_factory=dict)
    missing_or_insufficient_evidence: list[str] = field(default_factory=list)
    validation_issues: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class FalsificationTestResult:
    """Structured result for one falsification test."""

    test_name: str
    status: str  # passed | failed | inconclusive | not_available
    evidence_examined: dict[str, Any]
    explanation: str
    data_limitations: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.status not in ALLOWED_TEST_STATUSES:
            raise ValueError(
                f"Invalid test status {self.status!r}; expected one of {ALLOWED_TEST_STATUSES}"
            )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class VerdictRecord:
    """Transparent verdict with supporting/contradicting ledger and zero fabricated scores."""

    observation_id: str
    modality: str
    source_filename: str
    primary_verdict: str
    supporting_evidence: list[str]
    contradicting_evidence: list[str]
    tests_completed: list[str]
    tests_unavailable: list[str]
    test_results: list[FalsificationTestResult]
    explanation: str
    recommended_next_investigation: str
    missing_evidence: list[str] = field(default_factory=list)
    dataset_label: str | None = None
    preliminary_priority_hint: str | None = None
    linked_observation_ids: list[str] = field(default_factory=list)
    link_status: str = "unlinked_independent_dataset"
    source_trace: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.primary_verdict not in ALLOWED_VERDICTS:
            raise ValueError(
                f"Invalid verdict {self.primary_verdict!r}; expected one of {ALLOWED_VERDICTS}"
            )

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["test_results"] = [t.to_dict() for t in self.test_results]
        return data


@dataclass
class InvestigationItem:
    """Prioritized row for the ARANYA Investigation Queue."""

    priority_rank: int
    investigation_priority: str  # critical | high | medium | low
    observation_id: str
    modality: str
    source_filename: str
    dataset_label: str | None
    preliminary_verdict: str
    main_reason: str
    missing_evidence: list[str]
    recommended_next_action: str
    supporting_count: int
    contradicting_count: int
    tests_completed_count: int
    tests_unavailable_count: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
