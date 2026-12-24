"""Mission 12 Stage 7 — Explicit Field-Verification Observation Model.

The dataset provides site `audit_cost` (sites.csv) and species `conservation_weight`
(species.csv), but does NOT measure field-team verification accuracy. Therefore every
field-verification parameter below is explicitly labelled an ASSUMPTION (`is_assumption=True`),
NOT a measured ecological fact, and evaluated across multiple sensitivity scenarios.

Mathematical formulation (exact binomial summation, zero Monte Carlo noise):
  Given current (W3) posterior occupancy prior pi = p_present_W3, V independent field
  visits, true-detection probability p_det, and false-positive probability p_fp:

      P(M = m | z_curr = 1) = C(V, m) * p_det^m * (1 - p_det)^(V - m)
      P(M = m | z_curr = 0) = C(V, m) * p_fp^m  * (1 - p_fp)^(V - m)
      P(M = m)              = pi * P(M = m | 1) + (1 - pi) * P(M = m | 0)
      EIG_curr (bits)       = H_2(pi) - sum_{m=0}^{V} P(M = m) * H_2(P(z_curr = 1 | M = m))

IMPORTANT HISTORICAL DISTINCTION:
  A field visit today directly informs ONLY current presence (z_W3). It CANNOT directly
  verify whether a species occupied a site in W0, W1, or W2, nor prove historical persistence
  or confirmed local extinction. Accordingly, this module keeps three quantities separate:
    1. `eig_current_presence_bits`      — direct Bayesian EIG for z_W3.
    2. `indirect_local_loss_ev_bits`    — indirect relevance proxy for suspected decline
                                          (`max(0, p_W0 - p_W3) * eig_current_presence_bits`),
                                          strictly bounded and NEVER called direct proof.
    3. `historical_occ_entropy_w0_w2`   — mean H_2(p_present) across W0–W2, reported as
                                          unresolved historical uncertainty that a current
                                          field visit CANNOT directly resolve.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import comb

import numpy as np


@dataclass(frozen=True)
class FieldVerificationScenario:
    name: str
    p_det: float
    p_fp: float
    n_visits: int
    species_difficulty_scaled: bool = False
    is_assumption: bool = True
    description: str = ""


VERIFICATION_SCENARIOS: dict[str, FieldVerificationScenario] = {
    "conservative": FieldVerificationScenario(
        name="conservative",
        p_det=0.70,
        p_fp=0.05,
        n_visits=2,
        description="Assumed rapid/difficult field verification (2 visits, p_det=0.70, p_fp=0.05).",
    ),
    "moderate": FieldVerificationScenario(
        name="moderate",
        p_det=0.85,
        p_fp=0.02,
        n_visits=3,
        description="Default assumed structured field verification (3 visits, p_det=0.85, p_fp=0.02).",
    ),
    "high_confidence": FieldVerificationScenario(
        name="high_confidence",
        p_det=0.95,
        p_fp=0.005,
        n_visits=3,
        description="Assumed intensive expert verification (3 visits, p_det=0.95, p_fp=0.005).",
    ),
    "species_difficulty_scaled": FieldVerificationScenario(
        name="species_difficulty_scaled",
        p_det=0.85,
        p_fp=0.02,
        n_visits=3,
        species_difficulty_scaled=True,
        description=(
            "Assumed species-scaled p_det in [0.55, 0.95] derived from "
            "max(audio_suitability, camera_suitability) — assumption, not measured field accuracy."
        ),
    ),
}


def binary_entropy_bits(p: float) -> float:
    pc = float(np.clip(p, 1e-15, 1.0 - 1e-15))
    return float(-(pc * np.log2(pc) + (1.0 - pc) * np.log2(1.0 - pc)))


def scaled_p_det_from_suitability(base_p_det: float, audio_suit: float, camera_suit: float) -> float:
    """Optional assumption mapping supplied sensor suitability to relative field detectability."""
    best_suit = float(np.clip(max(audio_suit, camera_suit), 0.0, 1.0))
    # Map suitability [0, 1] -> multiplier [0.65, 1.12] around base_p_det, clipped to [0.55, 0.95]
    return float(np.clip(base_p_det * (0.65 + 0.47 * best_suit), 0.55, 0.95))


def compute_field_verification_eig(
    prior_p: float,
    p_det: float,
    p_fp: float,
    n_visits: int,
) -> dict[str, float]:
    """Exact Bayesian Expected Information Gain (bits) for V independent binary field visits."""
    if n_visits < 0:
        raise ValueError("n_visits must be >= 0.")
    pi = float(np.clip(prior_p, 0.0, 1.0))
    pd_ = float(np.clip(p_det, 1e-6, 1.0 - 1e-6))
    pf_ = float(np.clip(p_fp, 1e-6, 1.0 - 1e-6))
    h_prior = binary_entropy_bits(pi)

    if n_visits == 0 or pi <= 0.0 or pi >= 1.0:
        return {
            "prior_entropy_bits": round(h_prior, 6),
            "expected_post_entropy_bits": round(h_prior, 6),
            "eig_current_presence_bits": 0.0,
            "field_miss_risk": round(float((1.0 - pd_) ** n_visits), 6),
            "field_false_confirm_risk": round(float(1.0 - (1.0 - pf_) ** n_visits), 6),
        }

    exp_post_h = 0.0
    total_pm = 0.0
    for m in range(n_visits + 1):
        c = comb(n_visits, m)
        l1 = c * (pd_ ** m) * ((1.0 - pd_) ** (n_visits - m))
        l0 = c * (pf_ ** m) * ((1.0 - pf_) ** (n_visits - m))
        pm = pi * l1 + (1.0 - pi) * l0
        total_pm += pm
        if pm > 0.0:
            post1 = (pi * l1) / pm
            exp_post_h += pm * binary_entropy_bits(post1)

    exp_post_h = float(np.clip(exp_post_h / max(total_pm, 1e-12), 0.0, h_prior))
    eig = float(np.clip(h_prior - exp_post_h, 0.0, h_prior))
    return {
        "prior_entropy_bits": round(h_prior, 6),
        "expected_post_entropy_bits": round(exp_post_h, 6),
        "eig_current_presence_bits": round(eig, 6),
        "field_miss_risk": round(float((1.0 - pd_) ** n_visits), 6),
        "field_false_confirm_risk": round(float(1.0 - (1.0 - pf_) ** n_visits), 6),
    }


def evaluate_species_site_pair(
    p_w3: float,
    p_w0: float,
    historical_p_w0_w2: list[float],
    scenario: FieldVerificationScenario,
    audio_suit: float = 0.5,
    camera_suit: float = 0.5,
) -> dict[str, float | bool]:
    """Evaluate direct current EIG separately from indirect loss evidence & historical entropy."""
    eff_p_det = (
        scaled_p_det_from_suitability(scenario.p_det, audio_suit, camera_suit)
        if scenario.species_difficulty_scaled
        else scenario.p_det
    )
    res = compute_field_verification_eig(p_w3, eff_p_det, scenario.p_fp, scenario.n_visits)
    decline_proxy = float(max(0.0, p_w0 - p_w3))
    indirect_loss_ev = float(res["eig_current_presence_bits"] * decline_proxy)
    hist_entropy = float(np.mean([binary_entropy_bits(p) for p in historical_p_w0_w2])) if historical_p_w0_w2 else 0.0
    return {
        "eff_p_det": round(eff_p_det, 4),
        "eff_p_fp": round(scenario.p_fp, 4),
        "n_field_visits": int(scenario.n_visits),
        "prior_entropy_w3_bits": res["prior_entropy_bits"],
        "expected_post_entropy_w3_bits": res["expected_post_entropy_bits"],
        "eig_current_presence_bits": res["eig_current_presence_bits"],
        "field_miss_risk": res["field_miss_risk"],
        "field_false_confirm_risk": res["field_false_confirm_risk"],
        "estimated_decline_w0_to_w3": round(decline_proxy, 6),
        "indirect_local_loss_ev_bits": round(indirect_loss_ev, 6),
        "historical_occ_entropy_w0_w2_bits": round(hist_entropy, 6),
        "verification_params_are_assumed": scenario.is_assumption,
    }
