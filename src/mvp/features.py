"""Build approval requests: one per manual approval event, with the features a
router would have at decision time (only events BEFORE the approval are used).

Vendor risk is learned on a training window (cases that start before
SPLIT_DATE) and the replay sample is drawn from cases that start after it, so
the router never sees the future of the cases it decides on.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.common import ACT, CASE, RES, TS, is_manual, load_config, load_log
from src.mining import rework_events

SPLIT_DATE = pd.Timestamp("2018-09-01", tz="UTC")
AMT = "Cumulative net worth (EUR)"
COLS = [CASE, ACT, RES, TS, AMT, "case:Vendor", "case:Item Category", "case:Spend area text"]


def _count_before(df: pd.DataFrame, activity: str) -> pd.Series:
    hit = (df[ACT] == activity).astype(np.int32)
    return hit.groupby(df[CASE], observed=True).cumsum() - hit


def build(sample_cases: int | None = None, seed: int = 42) -> tuple[pd.DataFrame, dict]:
    cfg = load_config()
    df, stats = load_log(COLS)
    df[ACT] = df[ACT].astype(str)

    manual = is_manual(df, cfg)
    approval = df[ACT].isin(cfg["touchpoints"]["approval_activities"]) & manual
    rework = rework_events(df, cfg["mining"])
    case_start = df.groupby(CASE, observed=True)[TS].transform("min")

    # ---- vendor risk on the training window
    train = case_start < SPLIT_DATE
    case_rw = rework.groupby(df[CASE], observed=True).any()
    case_vendor = df.groupby(CASE, observed=True)["case:Vendor"].first()
    case_train = train.groupby(df[CASE], observed=True).first()
    vend = (pd.DataFrame({"vendor": case_vendor, "rw": case_rw})[case_train]
            .groupby("vendor", observed=True)["rw"].agg(["mean", "size"]))
    vendor_rate = vend["mean"].to_dict()
    vendor_n = vend["size"].to_dict()

    # ---- decision-time features for every event
    for name, act in [("price_changes_before", "Change Price"),
                      ("quantity_changes_before", "Change Quantity"),
                      ("goods_receipts_before", "Record Goods Receipt"),
                      ("invoice_cancellations_before", "Cancel Invoice Receipt"),
                      ("invoice_receipts_before", "Record Invoice Receipt")]:
        df[name] = _count_before(df, act)
    later_cancel_total = (df[ACT] == "Cancel Invoice Receipt").groupby(
        df[CASE], observed=True).transform("sum")
    prev_ts = df.groupby(CASE, observed=True)[TS].shift(1)
    df["wait_since_previous_h"] = (df[TS] - prev_ts).dt.total_seconds() / 3600

    # ---- replay sample: test-window cases with >=1 manual approval
    test_cases = df.loc[approval & (case_start >= SPLIT_DATE), CASE].unique()
    rng = np.random.default_rng(seed)
    n = min(sample_cases or len(test_cases), len(test_cases))
    picked = set(rng.choice(np.asarray(test_cases), size=n, replace=False))

    sel = approval & df[CASE].isin(picked)
    ev = df[sel]
    req = pd.DataFrame({
        # Stable id: same sample + same log => same ids, so offline LLM decisions join back.
        "request_id": ev[CASE].astype(str) + "|"
                      + ev.groupby(CASE, observed=True).cumcount().astype(str),
        "case_id": ev[CASE].astype(str),
        "activity": ev[ACT],
        "timestamp": ev[TS].astype(str),
        "amount_eur": ev[AMT].round(2),
        "item_category": ev["case:Item Category"].astype(str),
        "spend_area": ev["case:Spend area text"].astype(str),
        "vendor": ev["case:Vendor"].astype(str),
        "vendor_rework_rate": ev["case:Vendor"].map(vendor_rate).round(4),
        "vendor_history_cases": ev["case:Vendor"].map(vendor_n).fillna(0).astype(int),
        "has_goods_receipt": ev["goods_receipts_before"] > 0,
        "price_changes_before": ev["price_changes_before"],
        "quantity_changes_before": ev["quantity_changes_before"],
        "invoice_cancellations_before": ev["invoice_cancellations_before"],
        "invoice_receipts_before": ev["invoice_receipts_before"],
        "wait_since_previous_h": ev["wait_since_previous_h"].round(2),
        # Outcome, NOT sent to the router: used only to evaluate risk afterwards.
        "_later_invoice_cancellation": later_cancel_total[sel] > ev["invoice_cancellations_before"],
    }).reset_index(drop=True)

    meta = {
        "split_date": str(SPLIT_DATE.date()),
        "vendors_with_history": len(vendor_rate),
        "test_cases_with_approval": int(len(test_cases)),
        "sample_cases": int(n),
        "approval_requests": int(len(req)),
        "sample_manual_touchpoints": int((manual & df[CASE].isin(picked)).sum()),
        "load": stats,
    }
    return req, meta
