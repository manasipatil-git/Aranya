"""Workstreams 1 & 2: Strictly label-free unsupervised clustering & resampling stability.

Guarantees:
- Zero dataset species labels accepted anywhere in this module.
- Cosine distance over L2-normalized float32 embeddings.
- Deterministic resampling stability (>= 20 runs without label stratification).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
from sklearn.cluster import HDBSCAN, AgglomerativeClustering
from sklearn.metrics import adjusted_rand_score


def l2_norm_rows(mat: np.ndarray) -> np.ndarray:
    arr = np.asarray(mat, dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D embedding matrix, got shape {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError("Non-finite values in embedding matrix.")
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    safe = np.where(norms > 0, norms, 1.0)
    return (arr / safe).astype(np.float32)


def cosine_distance_matrix(embeddings: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return (cosine_sim, cosine_dist) matrices with exact zero diagonal on distance."""
    unit = l2_norm_rows(embeddings)
    sim = np.clip(unit @ unit.T, -1.0, 1.0)
    dist = np.clip(1.0 - sim, 0.0, 2.0).astype(np.float64)
    np.fill_diagonal(dist, 0.0)
    return sim, dist


@dataclass
class ClusteringResult:
    """Unsupervised clustering output (contains zero species labels)."""

    algorithm: str
    params: dict[str, Any]
    labels: np.ndarray  # (N,) int; -1 = noise/outlier
    n_clusters: int
    n_noise: int
    noise_share: float
    cluster_sizes: dict[int, int]
    cluster_mean_cosine_sim: dict[int, float]
    mean_sim_to_nearest_other: list[float]

    def summary_dict(self) -> dict[str, Any]:
        return {
            "algorithm": self.algorithm,
            "params": self.params,
            "n_observations": int(len(self.labels)),
            "n_clusters": int(self.n_clusters),
            "n_noise": int(self.n_noise),
            "noise_share": round(float(self.noise_share), 4),
            "cluster_sizes": {str(k): int(v) for k, v in sorted(self.cluster_sizes.items())},
            "cluster_mean_cosine_sim": {str(k): round(float(v), 4) for k, v in sorted(self.cluster_mean_cosine_sim.items())},
        }


def _summarize_labels(algorithm: str, params: dict[str, Any], labels: np.ndarray, sim: np.ndarray) -> ClusteringResult:
    n = len(labels)
    cids = sorted(int(c) for c in set(labels.tolist()) if c != -1)
    sizes = {c: int(np.sum(labels == c)) for c in cids}
    n_noise = int(np.sum(labels == -1))

    mean_sims: dict[int, float] = {}
    for c in cids:
        idx = np.where(labels == c)[0]
        if len(idx) >= 2:
            sub = sim[np.ix_(idx, idx)]
            off = sub[~np.eye(len(idx), dtype=bool)]
            mean_sims[c] = float(np.mean(off))
        else:
            mean_sims[c] = 1.0

    sim_no_diag = sim.copy()
    np.fill_diagonal(sim_no_diag, -np.inf)
    nn_sims = [round(float(np.max(sim_no_diag[i])), 4) if n > 1 else 0.0 for i in range(n)]

    return ClusteringResult(
        algorithm=algorithm,
        params=params,
        labels=labels.astype(np.int32),
        n_clusters=len(cids),
        n_noise=n_noise,
        noise_share=n_noise / max(n, 1),
        cluster_sizes=sizes,
        cluster_mean_cosine_sim=mean_sims,
        mean_sim_to_nearest_other=nn_sims,
    )


def run_hdbscan_cosine(
    embeddings: np.ndarray,
    min_cluster_size: int = 3,
    min_samples: int = 2,
) -> ClusteringResult:
    """Run deterministic HDBSCAN on cosine distance matrix (strictly label-free)."""
    sim, dist = cosine_distance_matrix(embeddings)
    clusterer = HDBSCAN(
        min_cluster_size=min_cluster_size,
        min_samples=min_samples,
        metric="precomputed",
        copy=True,
    )
    labels = clusterer.fit_predict(dist)
    return _summarize_labels(
        algorithm="HDBSCAN",
        params={"min_cluster_size": min_cluster_size, "min_samples": min_samples, "metric": "cosine_precomputed"},
        labels=labels,
        sim=sim,
    )


def run_agglomerative_cosine(
    embeddings: np.ndarray,
    distance_threshold: float = 0.25,
) -> ClusteringResult:
    """Secondary unsupervised baseline: average-linkage Agglomerative cosine clustering."""
    sim, dist = cosine_distance_matrix(embeddings)
    model = AgglomerativeClustering(
        n_clusters=None,
        metric="precomputed",
        linkage="average",
        distance_threshold=distance_threshold,
    )
    raw_labels = model.fit_predict(dist)
    # Mark singletons as noise (-1) for apples-to-apples comparison with HDBSCAN
    labels = np.full(len(raw_labels), -1, dtype=np.int32)
    next_id = 0
    for c in sorted(set(raw_labels.tolist())):
        idx = np.where(raw_labels == c)[0]
        if len(idx) >= 2:
            labels[idx] = next_id
            next_id += 1
    return _summarize_labels(
        algorithm="Agglomerative_Average",
        params={"distance_threshold": distance_threshold, "linkage": "average", "metric": "cosine_precomputed"},
        labels=labels,
        sim=sim,
    )


def run_parameter_sensitivity(
    embeddings: np.ndarray,
    param_grid: list[tuple[int, int]],
    primary_pair: tuple[int, int],
) -> dict[str, Any]:
    """Evaluate HDBSCAN sensitivity across (min_cluster_size, min_samples) without labels."""
    results_by_pair: dict[tuple[int, int], ClusteringResult] = {}
    rows = []
    for mcs, ms in param_grid:
        res = run_hdbscan_cosine(embeddings, min_cluster_size=mcs, min_samples=ms)
        results_by_pair[(mcs, ms)] = res
        rows.append({
            "min_cluster_size": mcs,
            "min_samples": ms,
            "n_clusters": res.n_clusters,
            "n_noise": res.n_noise,
            "noise_share": round(res.noise_share, 4),
            "cluster_sizes": {str(k): v for k, v in sorted(res.cluster_sizes.items())},
        })

    primary_labels = results_by_pair[primary_pair].labels
    aris = []
    for row, (mcs, ms) in zip(rows, param_grid):
        ari = float(adjusted_rand_score(primary_labels, results_by_pair[(mcs, ms)].labels))
        row["ari_vs_primary"] = round(ari, 4)
        if (mcs, ms) != primary_pair:
            aris.append(ari)

    return {
        "primary_params": {"min_cluster_size": primary_pair[0], "min_samples": primary_pair[1]},
        "mean_ari_vs_alternate_params": round(float(np.mean(aris)), 4) if aris else 1.0,
        "min_ari_vs_alternate_params": round(float(np.min(aris)), 4) if aris else 1.0,
        "runs": rows,
    }


def compute_resampling_stability(
    embeddings: np.ndarray,
    primary_result: ClusteringResult,
    n_resamples: int = 25,
    subsample_fraction: float = 0.80,
    seed: int = 42,
) -> dict[str, Any]:
    """Measure clustering stability across >= 20 deterministic subsampling runs (no labels!)."""
    if n_resamples < 20:
        raise ValueError(f"Phase 4 requires n_resamples >= 20, got {n_resamples}")
    sim, dist = cosine_distance_matrix(embeddings)
    n = len(embeddings)
    k_sub = max(4, int(round(n * subsample_fraction)))
    rng = np.random.default_rng(seed)

    mcs = int(primary_result.params["min_cluster_size"])
    ms = int(primary_result.params["min_samples"])
    base_labels = primary_result.labels
    cids = sorted(primary_result.cluster_sizes.keys())

    # Trackers per cluster
    jaccards: dict[int, list[float]] = {c: [] for c in cids}
    matched_sizes: dict[int, list[int]] = {c: [] for c in cids}
    pair_co: dict[int, list[float]] = {c: [] for c in cids}
    # Noise assignment consistency per original noise point
    noise_idx = np.where(base_labels == -1)[0]
    noise_seen = np.zeros(len(noise_idx), dtype=np.int32)
    noise_stayed = np.zeros(len(noise_idx), dtype=np.int32)
    resample_n_clusters: list[int] = []
    resample_noise_share: list[float] = []

    for _ in range(n_resamples):
        sub_idx = np.sort(rng.choice(n, size=k_sub, replace=False))
        sub_dist = dist[np.ix_(sub_idx, sub_idx)]
        sub_labels = HDBSCAN(
            min_cluster_size=mcs,
            min_samples=ms,
            metric="precomputed",
            copy=True,
        ).fit_predict(sub_dist)

        sub_cids = sorted(int(c) for c in set(sub_labels.tolist()) if c != -1)
        resample_n_clusters.append(len(sub_cids))
        resample_noise_share.append(float(np.mean(sub_labels == -1)))

        pos_map = {int(orig): pos for pos, orig in enumerate(sub_idx.tolist())}
        # Map each sub-cluster to original indices
        sub_sets = {sc: set(sub_idx[sub_labels == sc].tolist()) for sc in sub_cids}

        # Noise consistency
        for ni_pos, orig_i in enumerate(noise_idx.tolist()):
            if orig_i in pos_map:
                noise_seen[ni_pos] += 1
                if sub_labels[pos_map[orig_i]] == -1:
                    noise_stayed[ni_pos] += 1

        # Cluster persistence, size variation & pairwise membership consistency
        for c in cids:
            orig_members = set(np.where(base_labels == c)[0].tolist())
            in_sub = sorted(orig_members & set(pos_map.keys()))
            if len(in_sub) < 2:
                continue
            in_sub_set = set(in_sub)
            best_jacc = 0.0
            best_size = 0
            for sc, sc_set in sub_sets.items():
                inter = len(in_sub_set & sc_set)
                if inter == 0:
                    continue
                union = len(in_sub_set | sc_set)
                j = inter / union
                if j > best_jacc:
                    best_jacc = j
                    best_size = len(sc_set)
            jaccards[c].append(best_jacc)
            matched_sizes[c].append(best_size)

            # Pairwise co-clustering probability inside this resample
            total_pairs = 0
            same_pairs = 0
            for a_i in range(len(in_sub)):
                la = sub_labels[pos_map[in_sub[a_i]]]
                for b_i in range(a_i + 1, len(in_sub)):
                    lb = sub_labels[pos_map[in_sub[b_i]]]
                    total_pairs += 1
                    if la != -1 and la == lb:
                        same_pairs += 1
            if total_pairs > 0:
                pair_co[c].append(same_pairs / total_pairs)

    per_cluster: dict[str, Any] = {}
    for c in cids:
        jac_arr = jaccards[c]
        co_arr = pair_co[c]
        sz_arr = matched_sizes[c]
        persistence = float(np.mean(jac_arr)) if jac_arr else 0.0
        consistency = float(np.mean(co_arr)) if co_arr else 0.0
        per_cluster[str(c)] = {
            "full_size": int(primary_result.cluster_sizes[c]),
            "n_resamples_evaluated": len(jac_arr),
            "persistence_jaccard_mean": round(persistence, 4),
            "persistence_jaccard_min": round(float(np.min(jac_arr)), 4) if jac_arr else 0.0,
            "membership_consistency_mean": round(consistency, 4),
            "matched_size_mean": round(float(np.mean(sz_arr)), 2) if sz_arr else 0.0,
            "matched_size_std": round(float(np.std(sz_arr)), 2) if sz_arr else 0.0,
            "matched_size_min": int(np.min(sz_arr)) if sz_arr else 0,
            "matched_size_max": int(np.max(sz_arr)) if sz_arr else 0,
            "is_stable": bool(persistence >= 0.60 and consistency >= 0.60 and len(jac_arr) >= 20),
        }

    noise_rates = [
        float(noise_stayed[i] / noise_seen[i])
        for i in range(len(noise_idx))
        if noise_seen[i] > 0
    ]

    return {
        "n_resamples": n_resamples,
        "subsample_fraction": subsample_fraction,
        "subsample_size": k_sub,
        "seed": seed,
        "resample_n_clusters_mean": round(float(np.mean(resample_n_clusters)), 2),
        "resample_n_clusters_std": round(float(np.std(resample_n_clusters)), 2),
        "resample_noise_share_mean": round(float(np.mean(resample_noise_share)), 4),
        "resample_noise_share_std": round(float(np.std(resample_noise_share)), 4),
        "noise_assignment_consistency_mean": round(float(np.mean(noise_rates)), 4) if noise_rates else None,
        "stability_thresholds": {"min_persistence": 0.60, "min_membership_consistency": 0.60, "min_resamples_evaluated": 20},
        "per_cluster": per_cluster,
    }
