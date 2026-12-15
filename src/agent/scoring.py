"""Weighted scoring and the 2x2 impact/feasibility matrix.

Scores come from the LLM; the arithmetic and ranking are done here so they are
deterministic and the weights live in config.yaml, not in a prompt.
"""
from __future__ import annotations

import pandas as pd

DIMENSIONS = ["business_impact", "feasibility", "scalability", "user_value"]


def check_weights(weights: dict) -> dict:
    missing = set(DIMENSIONS) - set(weights)
    if missing:
        raise ValueError(f"config.yaml scoring.weights is missing {missing}")
    total = sum(weights[d] for d in DIMENSIONS)
    if abs(total - 1) > 1e-6:
        raise ValueError(f"scoring weights must sum to 1, got {total}")
    return {d: float(weights[d]) for d in DIMENSIONS}


def quadrant(impact: float, feasibility: float, cut: float = 3.0) -> str:
    hi_i, hi_f = impact > cut, feasibility > cut
    if hi_i and hi_f:
        return "Quick win"
    if hi_i:
        return "Strategic bet"
    if hi_f:
        return "Fill-in"
    return "Deprioritise"


def rank(use_cases: list[dict], scores: list[dict], weights: dict) -> pd.DataFrame:
    """Join proposals with scores, compute weighted score (1-5 scale), rank."""
    w = check_weights(weights)
    s = pd.DataFrame(scores).set_index("id")
    u = pd.DataFrame(use_cases).set_index("id")
    df = u.join(s[DIMENSIONS + ["rationale"]], how="inner")
    df["weighted_score"] = sum(df[d] * w[d] for d in DIMENSIONS).round(2)
    df["quadrant"] = [quadrant(i, f) for i, f in zip(df["business_impact"], df["feasibility"])]
    df = df.sort_values(["weighted_score", "business_impact"], ascending=False)
    df.insert(0, "rank", range(1, len(df) + 1))
    return df.reset_index()


def sensitivity(df: pd.DataFrame, weights: dict, delta: float = 0.10) -> pd.DataFrame:
    """Does the #1 change if one weight moves by +/-delta (others rescaled)?"""
    w0 = check_weights(weights)
    rows = []
    for d in DIMENSIONS:
        for sign in (+1, -1):
            w = dict(w0)
            w[d] = max(0.0, w[d] + sign * delta)
            rest = sum(v for k, v in w.items() if k != d)
            scale = (1 - w[d]) / rest if rest else 0
            w = {k: (v if k == d else v * scale) for k, v in w.items()}
            score = sum(df[k] * w[k] for k in DIMENSIONS)
            rows.append({"dimension": d, "change": f"{sign * delta:+.2f}",
                         "top_use_case": df.loc[score.idxmax(), "title"]})
    return pd.DataFrame(rows)
