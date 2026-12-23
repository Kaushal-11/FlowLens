"""Compare the LLMs that ran the agent and the invoice check.

  python -m src.compare        -> outputs/model_comparison.json

Agent:
  - what each model proposed and ranked first, cost in time and JSON retries
  - theme agreement: overlap of the activities targeted by each model's top 3
  - judge agreement: every model scored the pooled proposals of all models;
    Spearman rank correlation between judges, a consensus ranking, and
    self-preference (does a judge rate its own model's ideas higher than others do?)
Invoice check (middle band of the MVP router):
  - approval rate and valid-answer rate per model, Cohen's kappa between models
  - later invoice cancellations among approvals (risk proxy)
  - what each ensemble would do to the touchpoint reduction
"""
from __future__ import annotations

import itertools
import json
from pathlib import Path

import pandas as pd

from src.agent.scoring import DIMENSIONS, check_weights
from src.common import load_config, out_dir


def _read(p: Path):
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def jaccard(a: set, b: set) -> float:
    return round(len(a & b) / len(a | b), 3) if a | b else 0.0


def kappa(a: pd.Series, b: pd.Series) -> float | None:
    po = (a == b).mean()
    pa, pb = a.mean(), b.mean()
    pe = pa * pb + (1 - pa) * (1 - pb)
    return None if pe == 1 else round(float((po - pe) / (1 - pe)), 3)


def compare_agent(base: Path) -> dict:
    runs = {}
    for d in sorted(p for p in (base / "agent_runs").glob("*") if p.is_dir()
                    and not p.name.startswith("_")):
        meta, uc = _read(d / "run_meta.json"), _read(d / "use_cases.json")
        if not meta:
            continue
        row = {"model": meta["model"], "status": meta["status"],
               "seconds": meta.get("seconds_total"), **meta.get("llm_stats", {})}
        if uc:
            r = pd.DataFrame(uc["ranked"])
            top = r.iloc[0]
            row.update({
                "n_proposed": uc["n_proposed"],
                "top_use_case": top["title"],
                "top_weighted_score": top["weighted_score"],
                "top_targets": top["target_activities"],
                "solution_types": r["solution_type"].value_counts().to_dict(),
                "top3_targets": sorted({a for t in r.head(3)["target_activities"] for a in t}),
            })
        runs[d.name] = row

    ok = {k: v for k, v in runs.items() if "top3_targets" in v}
    theme = [{"a": a, "b": b, "jaccard_top3_targets":
              jaccard(set(ok[a]["top3_targets"]), set(ok[b]["top3_targets"]))}
             for a, b in itertools.combinations(ok, 2)]
    return {"runs": runs, "theme_agreement": theme, "judges": compare_judges(base)}


def compare_judges(base: Path) -> dict | None:
    cross = base / "agent_runs" / "_cross"
    pooled = _read(cross / "pooled.json")
    if not pooled:
        return None
    w = check_weights(load_config()["scoring"]["weights"])
    src = {u["id"]: u["source"] for u in pooled}
    title = {u["id"]: u["title"] for u in pooled}
    cols = {}
    for f in sorted(cross.glob("judge_*.json")):
        s = pd.DataFrame(_read(f)["scores"]).set_index("id")
        cols[f.stem.removeprefix("judge_")] = sum(s[d] * w[d] for d in DIMENSIONS)
    if len(cols) < 1:
        return None
    m = pd.DataFrame(cols)  # rows: pooled use case, cols: judge
    corr = [{"a": a, "b": b, "spearman": round(float(m[a].corr(m[b], method="spearman")), 3)}
            for a, b in itertools.combinations(m.columns, 2)]
    consensus = m.mean(axis=1).sort_values(ascending=False)
    self_pref = {}
    for j in m.columns:
        own = [i for i in m.index if src.get(i) == j]
        others = [c for c in m.columns if c != j]
        if own and others:
            self_pref[j] = round(float(m.loc[own, j].mean() - m.loc[own, others].mean().mean()), 3)
    return {
        "pooled_use_cases": len(m),
        "judge_rank_correlation": corr,
        "consensus_top5": [{"id": i, "title": title[i], "proposed_by": src[i],
                            "mean_weighted_score": round(float(v), 2)}
                           for i, v in consensus.head(5).items()],
        "self_preference": self_pref,
        "scores": m.round(2).reset_index().to_dict("records"),
    }


def compare_router(base: Path) -> dict | None:
    files = sorted((base / "llm_decisions").glob("*.csv"))
    res_path = base / "replay_results.csv"
    if not files or not res_path.exists():
        return None
    res = pd.read_csv(res_path)
    outcome = res.set_index("request_id")["_later_invoice_cancellation"]
    n_base = len(res)
    n_rules = int((res["route"] == "AUTO_APPROVE").sum())

    approve = {}
    models = {}
    for f in files:
        d = pd.read_csv(f).set_index("request_id")
        ok = d["decision"].eq("APPROVE") & d["valid"].astype(bool)
        approve[f.stem] = ok
        appr_ids = ok[ok].index
        models[f.stem] = {
            "requests": len(d),
            "valid_share": round(float(d["valid"].mean()), 3),
            "approve_share": round(float(ok.mean()), 3),
            "approved": int(ok.sum()),
            "later_cancellation_rate_approved": round(float(outcome.reindex(appr_ids).mean()), 4)
            if len(appr_ids) else None,
            "reduction_share_if_used": round((n_rules + int(ok.sum())) / n_base, 4),
        }
    a = pd.DataFrame(approve).fillna(False).astype(bool)
    pairs = [{"a": x, "b": y, "agreement": round(float((a[x] == a[y]).mean()), 3),
              "cohen_kappa": kappa(a[x], a[y])} for x, y in itertools.combinations(a.columns, 2)]
    ens = {}
    for name, mask in [("unanimous", a.all(axis=1)), ("majority", a.sum(axis=1) > a.shape[1] / 2)]:
        ids = mask[mask].index
        ens[name] = {"approved": int(mask.sum()),
                     "reduction_share_if_used": round((n_rules + int(mask.sum())) / n_base, 4),
                     "later_cancellation_rate_approved":
                         round(float(outcome.reindex(ids).mean()), 4) if len(ids) else None}
    mid = res["route"] == "LLM_REVIEW"
    return {
        "middle_band_requests": int(mid.sum()),
        "middle_band_later_cancellation_rate": round(float(res.loc[mid, "_later_invoice_cancellation"].mean()), 4),
        "rules_only_reduction_share": round(n_rules / n_base, 4),
        "models": models, "pairwise": pairs, "ensembles": ens,
    }


def run() -> dict:
    base = out_dir()
    out = {"agent": compare_agent(base), "router": compare_router(base)}
    (base / "model_comparison.json").write_text(json.dumps(out, indent=2, default=str),
                                                encoding="utf-8")
    for slug, r in out["agent"]["runs"].items():
        print(f"{slug:28s} {r['status']:6s} {r.get('n_proposed', '-')!s:>3} use cases  "
              f"top: {r.get('top_use_case', '-')}")
    if out["agent"]["judges"]:
        for c in out["agent"]["judges"]["judge_rank_correlation"]:
            print(f"judges {c['a']} vs {c['b']}: spearman {c['spearman']}")
    if out["router"]:
        for slug, m in out["router"]["models"].items():
            print(f"router {slug:22s} approves {m['approve_share']:.0%} of middle band, "
                  f"reduction if used {m['reduction_share_if_used']:.1%}")
        for k, e in out["router"]["ensembles"].items():
            print(f"ensemble {k:10s} reduction {e['reduction_share_if_used']:.1%}")
    print(f"Wrote {base / 'model_comparison.json'}")
    return out


if __name__ == "__main__":
    run()
