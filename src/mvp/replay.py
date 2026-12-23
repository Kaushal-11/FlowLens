"""Replay historical approval requests through the router and measure the effect.

  python -m src.mvp.replay                 # Python router, rules only (no LLM, no n8n)
  python -m src.mvp.replay --llm           # + live LLM (config.yaml backend) for the middle band
  python -m src.mvp.replay --llm-dir outputs/llm_decisions --ensemble unanimous
                                           # + offline decisions from the Kaggle notebook
  python -m src.mvp.replay --n8n           # send every request to the n8n webhook

Baseline = every manual approval event in the sampled cases (all approval
types in config.yaml, not just payment blocks). A touchpoint is "removed" when
the final decision is AUTO_APPROVE. LLM_REVIEW without --llm/--n8n counts as
still manual, so the rules-only number is a floor.

Writes outputs/replay_results.csv and outputs/replay_summary.json.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import pandas as pd
import requests

from src.common import load_config, out_dir
from src.mvp import features, router


def _clean(r: dict) -> dict:
    """JSON-safe request without the evaluation-only outcome columns."""
    out = {}
    for k, v in r.items():
        if k.startswith("_"):
            continue
        if isinstance(v, float) and math.isnan(v):
            v = None
        elif hasattr(v, "item"):
            v = v.item()
        out[k] = v
    return out


def load_llm_decisions(llm_dir: Path, ensemble: str) -> dict[str, dict]:
    """Offline LLM decisions (one CSV per model, from the Kaggle notebook), combined.

    ensemble: a model slug (file stem), "unanimous" (approve only if every model
    approves) or "majority". Missing or invalid answers count as ESCALATE.
    """
    files = sorted(Path(llm_dir).glob("*.csv"))
    if not files:
        raise FileNotFoundError(f"no decision CSVs in {llm_dir}")
    per_model = {f.stem: pd.read_csv(f).set_index("request_id") for f in files}
    if ensemble not in ("unanimous", "majority"):
        if ensemble not in per_model:
            raise ValueError(f"--ensemble must be unanimous, majority or one of {list(per_model)}")
        per_model = {ensemble: per_model[ensemble]}
    ids = set().union(*(d.index for d in per_model.values()))
    out = {}
    for rid in ids:
        votes = [d.loc[rid, "decision"] == "APPROVE" and bool(d.loc[rid, "valid"])
                 if rid in d.index else False for d in per_model.values()]
        approve = all(votes) if ensemble == "unanimous" else (
            sum(votes) > len(votes) / 2 if ensemble == "majority" else votes[0])
        out[rid] = {"decision": "APPROVE" if approve else "ESCALATE",
                    "reason": f"{ensemble}: {sum(votes)}/{len(votes)} models approve"}
    return out


def decide_python(req: pd.DataFrame, use_llm: bool = False,
                  offline: dict[str, dict] | None = None) -> pd.DataFrame:
    t = router.thresholds()
    recs = [_clean(r) for r in req.to_dict("records")]
    routes = [router.route(r, t) for r in recs]
    llm_out: dict[int, dict] = {}
    middle = [i for i, d in enumerate(routes) if d["route"] == "LLM_REVIEW"]
    if use_llm and middle:
        print(f"LLM reviewing {len(middle)} middle-band requests...")
        for i, v in zip(middle, router.llm_decide_batch([recs[i] for i in middle])):
            llm_out[i] = v
    elif offline is not None:
        for i in middle:
            llm_out[i] = offline.get(recs[i]["request_id"],
                                     {"decision": "ESCALATE", "reason": "no offline decision"})
    rows = []
    for i, d in enumerate(routes):
        v = llm_out.get(i)
        approve = d["route"] == "AUTO_APPROVE" or (v is not None and v["decision"] == "APPROVE")
        rows.append({**d, "final": "AUTO_APPROVE" if approve else "HUMAN_REVIEW",
                     "llm_reason": v["reason"] if v else None})
    return pd.DataFrame(rows)


def decide_n8n(req: pd.DataFrame, url: str) -> pd.DataFrame:
    rows, s = [], requests.Session()
    for i, r in enumerate(req.to_dict("records")):
        try:
            resp = s.post(url, json=_clean(r), timeout=120)
            resp.raise_for_status()
            d = resp.json()
            d = d[0] if isinstance(d, list) else d
            rows.append({"route": d.get("route"), "reason": d.get("reason"),
                         "final": d.get("final", "HUMAN_REVIEW"),
                         "llm_reason": d.get("llm_reason")})
        except (requests.RequestException, ValueError) as e:
            rows.append({"route": "ERROR", "reason": str(e)[:200],
                         "final": "HUMAN_REVIEW", "llm_reason": None})
        if (i + 1) % 100 == 0:
            print(f"  {i + 1}/{len(req)}")
    return pd.DataFrame(rows)


def summarize(res: pd.DataFrame, meta: dict, mode: str) -> dict:
    base = len(res)
    auto = res["final"] == "AUTO_APPROVE"
    rpb = res["activity"] == router.SCOPE_ACTIVITY
    human_rpb = rpb & ~auto
    cancel = res["_later_invoice_cancellation"]
    rules_only = (res["route"] == "AUTO_APPROVE").sum()
    n_cases = meta["sample_cases"]

    def rate(mask):
        return round(float(cancel[mask].mean()), 4) if mask.any() else None

    return {
        "mode": mode,
        "sample_cases": n_cases,
        "baseline_manual_approval_touchpoints": int(base),
        "payment_block_touchpoints": int(rpb.sum()),
        "routes": res["route"].value_counts().to_dict(),
        "removed_touchpoints": int(auto.sum()),
        "reduction_share": round(float(auto.sum() / base), 4) if base else 0.0,
        "reduction_share_rules_only": round(float(rules_only / base), 4) if base else 0.0,
        "llm_reviewed": int((res["route"] == "LLM_REVIEW").sum()),
        "llm_approved": int(((res["route"] == "LLM_REVIEW") & auto).sum()),
        "risk_later_invoice_cancellation": {
            "auto_released": rate(auto),
            "routed_to_human_payment_blocks": rate(human_rpb),
            "all_payment_blocks_in_sample": rate(rpb),
        },
        "wait_before_release_h": {
            "median_auto_released": round(float(res.loc[auto, "wait_since_previous_h"].median()), 1)
            if auto.any() else None,
            "estimated_days_saved_if_instant": round(
                float(res.loc[auto, "wait_since_previous_h"].sum() / 24), 1),
        },
        "kpis_before_after": {
            "approval_touchpoints_per_case": [round(base / n_cases, 3),
                                              round((base - auto.sum()) / n_cases, 3)],
            "manual_touchpoints_per_case": [
                round(meta["sample_manual_touchpoints"] / n_cases, 3),
                round((meta["sample_manual_touchpoints"] - auto.sum()) / n_cases, 3)],
        },
        "features_meta": meta,
    }


def run(use_llm: bool = False, use_n8n: bool = False, llm_dir: str | None = None,
        ensemble: str = "unanimous") -> dict:
    cfg = load_config()["mvp"]
    t0 = time.time()
    req, meta = features.build(cfg["replay_sample_cases"])
    print(f"{meta['approval_requests']} approval requests from {meta['sample_cases']} cases "
          f"({time.time() - t0:.0f}s)")

    if use_n8n:
        mode, dec = "n8n", decide_n8n(req, cfg["n8n_webhook_url"])
    elif llm_dir:
        mode = f"python+offline LLM ({ensemble})"
        dec = decide_python(req, offline=load_llm_decisions(Path(llm_dir), ensemble))
    else:
        mode = "python+llm" if use_llm else "python rules-only"
        dec = decide_python(req, use_llm)
    res = pd.concat([req, dec], axis=1)

    out = out_dir()
    res.to_csv(out / "replay_results.csv", index=False)
    summary = summarize(res, meta, mode)
    (out / "replay_summary.json").write_text(json.dumps(summary, indent=2, default=str),
                                             encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "features_meta"}, indent=2,
                     default=str))
    return summary


def export_llm_requests(path: Path | None = None) -> Path:
    """Write the middle-band requests (no outcome columns) for offline LLM review."""
    cfg = load_config()["mvp"]
    req, _ = features.build(cfg["replay_sample_cases"])
    t = router.thresholds()
    recs = [_clean(r) for r in req.to_dict("records")]
    middle = [r for r in recs if router.route(r, t)["route"] == "LLM_REVIEW"]
    path = path or out_dir() / "llm_requests.jsonl"
    path.write_text("\n".join(json.dumps(r, default=str) for r in middle) + "\n",
                    encoding="utf-8")
    print(f"Wrote {len(middle)} middle-band requests to {path}")
    return path


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--llm", action="store_true", help="live LLM (config.yaml backend) "
                    "reviews the middle band")
    ap.add_argument("--llm-dir", help="folder of offline decision CSVs (Kaggle notebook output)")
    ap.add_argument("--ensemble", default="unanimous",
                    help="with --llm-dir: unanimous | majority | <model-slug>")
    ap.add_argument("--n8n", action="store_true", help="route through the n8n webhook")
    ap.add_argument("--export-llm-requests", action="store_true",
                    help="write outputs/llm_requests.jsonl for the Kaggle notebook and exit")
    a = ap.parse_args()
    if a.export_llm_requests:
        export_llm_requests()
    else:
        run(a.llm, a.n8n, a.llm_dir, a.ensemble)
