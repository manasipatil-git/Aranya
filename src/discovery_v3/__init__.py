"""ARANYA Phase 4 Discovery & Candidate Biological Patterns package."""

from .cluster_falsification import (
    ClusterEvidenceRecord,
    ClusterObservation,
    evaluate_clusters_and_outliers,
)
from .clustering import (
    ClusteringResult,
    compute_resampling_stability,
    run_agglomerative_cosine,
    run_hdbscan_cosine,
    run_parameter_sensitivity,
)

__all__ = [
    "ClusterEvidenceRecord",
    "ClusterObservation",
    "ClusteringResult",
    "compute_resampling_stability",
    "evaluate_clusters_and_outliers",
    "run_agglomerative_cosine",
    "run_hdbscan_cosine",
    "run_parameter_sensitivity",
]
