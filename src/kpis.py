"""Baseline KPIs: throughput time, rework rate, manual touchpoints per case.

Run:  python -m src.kpis      -> outputs/kpis.json
"""
from __future__ import annotations

import json

import pandas as pd

from src.common import ACT, CASE, RES, TS, is_manual, load_config, load_log, out_dir
from src.mining import rework_events


def compute(df: pd.DataFrame, cfg: dict) -> dict:
    manual = is_manual(df, cfg)
    approval = df[ACT].astype(str).isin(cfg["touchpoints"]["approval_activities"])
    rework = rework_events(df, cfg["mining"])

    per_case = pd.DataFrame({
        "manual": manual.groupby(df[CASE], observed=True).sum(),
        "approval_manual": (manual & approval).groupby(df[CASE], observed=True).sum(),
        "rework": rework.groupby(df[CASE], observed=True).sum(),
    })
    g = df.groupby(CASE, observed=True)[TS]
    dur = (g.max() - g.min()).dt.total_seconds() / 86400

    by_activity = (df[manual].groupby(ACT, observed=True).size()
                   .sort_values(ascending=False).head(15))
    return {
        "cases": int(len(per_case)),
        "events": int(len(df)),
        "throughput_days_median": round(float(dur.median()), 2),
        "throughput_days_mean": round(float(dur.mean()), 2),
        "throughput_days_p90": round(float(dur.quantile(0.9)), 2),
        "rework_rate_cases": round(float((per_case["rework"] > 0).mean()), 4),
        "manual_event_share": round(float(manual.mean()), 4),
        "manual_touchpoints_total": int(per_case["manual"].sum()),
        "manual_touchpoints_per_case": round(float(per_case["manual"].mean()), 3),
        "approval_touchpoints_total": int(per_case["approval_manual"].sum()),
        "approval_touchpoints_per_case": round(float(per_case["approval_manual"].mean()), 4),
        "cases_with_approval_touchpoint": int((per_case["approval_manual"] > 0).sum()),
        "top_manual_activities": {str(k): int(v) for k, v in by_activity.items()},
    }


def run() -> dict:
    cfg = load_config()
    df, stats = load_log([CASE, ACT, RES, TS])
    k = compute(df, cfg)
    k["load"] = stats
    (out_dir() / "kpis.json").write_text(json.dumps(k, indent=2), encoding="utf-8")
    print(json.dumps({x: y for x, y in k.items() if x not in ("load", "top_manual_activities")},
                     indent=2))
    return k


if __name__ == "__main__":
    run()
