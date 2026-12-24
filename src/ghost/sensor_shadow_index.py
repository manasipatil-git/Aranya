"""Mission 12 Stage 6 — Sensor Shadow Index (SSI) via Exact Expected Posterior Entropy.

Mathematical definition (neutral 50:50 prior P(z=1) = P(z=0) = 0.5, prior entropy = 1 bit):
  For a (site, species, wave) with K valid survey visits having per-visit true-detection
  probabilities p11_j and false-positive probabilities p10_j:

      SSI = E_y [ H_2( P(z=1 | y) ) ] in [0, 1]

  where H_2(q) = -q log2(q) - (1-q) log2(1-q).
  - SSI = 0: monitoring is perfectly informative (zero posterior uncertainty).
  - SSI = 1: monitoring is completely uninformative (K=0 or p11 == p10).
  - Monitoring Information Gain (bits): MIG = 1 - SSI.

Exact enumeration is used for all K <= 12 (2^12 = 4,096 vectors, zero Monte Carlo noise);
deterministic Monte Carlo (M=2,000, seed=42) is the documented fallback if K > 12.
"""

from __future__ import annotations

import numpy as np

# Cache bitmask matrices for exact enumeration K = 1..12
_BITMASK_CACHE: dict[int, np.ndarray] = {}


def _get_bitmasks(k: int) -> np.ndarray:
    if k not in _BITMASK_CACHE:
        n = 1 << k
        idx = np.arange(n, dtype=np.uint32)[:, None]
        shifts = np.arange(k, dtype=np.uint32)[None, :]
        _BITMASK_CACHE[k] = ((idx >> shifts) & 1).astype(np.float64)
    return _BITMASK_CACHE[k]


def _binary_entropy_bits(q: np.ndarray) -> np.ndarray:
    qc = np.clip(q, 1e-15, 1.0 - 1e-15)
    return -(qc * np.log2(qc) + (1.0 - qc) * np.log2(1.0 - qc))


def compute_ssi_exact(
    p11: np.ndarray,
    p10: np.ndarray,
    *,
    prior_p: float = 0.5,
    max_exact_k: int = 12,
    mc_samples: int = 2000,
    seed: int = 42,
) -> dict[str, float | int | str]:
    """Compute SSI, monitoring info gain, miss risk, and false-report risk for one cell."""
    a = np.clip(np.asarray(p11, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    b = np.clip(np.asarray(p10, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    k = len(a)
    if k == 0:
        h_prior = float(_binary_entropy_bits(np.array([prior_p]))[0])
        return {
            "n_usable_visits": 0,
            "ssi": round(h_prior, 6),
            "monitoring_info_gain_bits": 0.0,
            "miss_risk": 1.0,
            "false_report_risk": 0.0,
            "method": "exact_zero_visits",
        }

    miss_risk = float(np.prod(1.0 - a))
    false_report_risk = float(1.0 - np.prod(1.0 - b))
    if prior_p <= 0.0 or prior_p >= 1.0:
        return {
            "n_usable_visits": int(k),
            "ssi": 0.0,
            "monitoring_info_gain_bits": 0.0,
            "miss_risk": round(float(np.clip(miss_risk, 0.0, 1.0)), 6),
            "false_report_risk": round(float(np.clip(false_report_risk, 0.0, 1.0)), 6),
            "method": "degenerate_prior",
        }

    h_prior = float(_binary_entropy_bits(np.array([prior_p]))[0])

    if k <= max_exact_k:
        y = _get_bitmasks(k)  # (2^K, K)
        # Compute log likelihood under z=1 and z=0 for all 2^K vectors
        log_l1 = y @ np.log(a) + (1.0 - y) @ np.log(1.0 - a)
        log_l0 = y @ np.log(b) + (1.0 - y) @ np.log(1.0 - b)
        l1 = np.exp(log_l1)
        l0 = np.exp(log_l0)
        p_y = prior_p * l1 + (1.0 - prior_p) * l0
        post_1 = np.where(p_y > 0, (prior_p * l1) / np.maximum(p_y, 1e-300), prior_p)
        exp_h = float(np.sum(p_y * _binary_entropy_bits(post_1)))
        method = "exact_enumeration"
    else:
        if mc_samples < 2:
            raise ValueError("mc_samples must be >= 2 for stratified Monte Carlo fallback.")
        rng = np.random.default_rng(seed)
        # Prior-weighted stratified sampling: unbiased for ANY prior_p in (0, 1)
        n1 = mc_samples // 2
        n0 = mc_samples - n1
        y1 = (rng.random((n1, k)) < a[None, :]).astype(np.float64)
        y0 = (rng.random((n0, k)) < b[None, :]).astype(np.float64)
        y_all = np.vstack([y1, y0])
        log_l1 = y_all @ np.log(a) + (1.0 - y_all) @ np.log(1.0 - a)
        log_l0 = y_all @ np.log(b) + (1.0 - y_all) @ np.log(1.0 - b)
        log_num = np.log(prior_p) + log_l1
        log_den = np.logaddexp(log_num, np.log(1.0 - prior_p) + log_l0)
        post_1 = np.exp(log_num - log_den)
        h_all = _binary_entropy_bits(post_1)
        exp_h = float(prior_p * np.mean(h_all[:n1]) + (1.0 - prior_p) * np.mean(h_all[n1:]))
        method = f"mc_{mc_samples}"

    ssi = float(np.clip(exp_h / max(h_prior, 1e-12), 0.0, 1.0))
    mig = float(np.clip(h_prior - exp_h, 0.0, h_prior))
    return {
        "n_usable_visits": int(k),
        "ssi": round(ssi, 6),
        "monitoring_info_gain_bits": round(mig, 6),
        "miss_risk": round(float(np.clip(miss_risk, 0.0, 1.0)), 6),
        "false_report_risk": round(float(np.clip(false_report_risk, 0.0, 1.0)), 6),
        "method": method,
    }
