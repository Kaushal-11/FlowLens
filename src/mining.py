"""Process discovery, bottleneck and rework detection.

Run:  python -m src.mining
Writes outputs/mining_report.json (read by the agent and dashboard),
outputs/cases.parquet, outputs/transitions.csv, outputs/process_map.dot.
"""
from __future__ import annotations

import json
import shutil

import numpy as np
import pandas as pd

from src.common import ACT, CASE, RES, TS, compile_any, is_manual, load_config, load_log, out_dir

CAT = "case:Item Category"


# ---------------------------------------------------------------- cases

def case_table(df: pd.DataFrame) -> pd.DataFrame:
    g = df.groupby(CASE, observed=True)
    cases = pd.DataFrame({
        "start": g[TS].min(),
        "end": g[TS].max(),
        "n_events": g.size(),
    })
    cases["duration_days"] = (cases["end"] - cases["start"]).dt.total_seconds() / 86400
    if CAT in df.columns:
        cases["item_category"] = g[CAT].first()
    return cases


def activity_frequencies(df: pd.DataFrame) -> pd.DataFrame:
    freq = df.groupby(ACT, observed=True).agg(
        events=(CASE, "size"), cases=(CASE, "nunique"))
    freq["case_share"] = freq["cases"] / df[CASE].nunique()
    return freq.sort_values("events", ascending=False)


# ---------------------------------------------------------- bottlenecks

def transitions(df: pd.DataFrame, manual: pd.Series) -> pd.DataFrame:
    """Directly-follows pairs with waiting time between them."""
    same_case = df[CASE].eq(df[CASE].shift(-1))
    t = pd.DataFrame({
        "from": df[ACT].astype(str),
        "to": df[ACT].shift(-1).astype(str),
        "wait_h": (df[TS].shift(-1) - df[TS]).dt.total_seconds() / 3600,
        "handover": df[RES].ne(df[RES].shift(-1)) & manual & manual.shift(-1, fill_value=False),
    })[same_case]
    agg = t.groupby(["from", "to"]).agg(
        count=("wait_h", "size"),
        median_wait_h=("wait_h", "median"),
        mean_wait_h=("wait_h", "mean"),
        p90_wait_h=("wait_h", lambda s: s.quantile(0.9)),
        total_wait_days=("wait_h", lambda s: s.sum() / 24),
        human_handover_share=("handover", "mean"),
    ).reset_index()
    agg["share_of_total_wait"] = agg["total_wait_days"] / agg["total_wait_days"].sum()
    return agg.sort_values("total_wait_days", ascending=False)


# --------------------------------------------------------------- rework

def rework_events(df: pd.DataFrame, cfg: dict) -> pd.Series:
    """Boolean per event: is this event rework?"""
    acts = df[ACT].astype(str)
    correction = acts.str.contains(compile_any(cfg["rework_activity_patterns"]))
    repeat = df.groupby([CASE, ACT], observed=True).cumcount() > 0
    normal_repeat = acts.isin(cfg["repeat_is_normal"])
    return correction | (repeat & ~normal_repeat)


def excess_days(cases: pd.DataFrame, flag: pd.Series) -> float:
    """Throughput days of flagged cases above comparable unflagged cases.

    Compared within the same item category, so a loop is not blamed for the
    fact that e.g. consignment items are slow anyway.
    """
    total = 0.0
    strata = cases["item_category"] if "item_category" in cases else pd.Series("all", cases.index)
    for _, idx in cases.groupby(strata, observed=True).groups.items():
        d = cases.loc[idx, "duration_days"]
        f = flag.loc[idx]
        if f.sum() == 0 or (~f).sum() == 0:
            continue
        total += max(0.0, (d[f].mean() - d[~f].mean()) * f.sum())
    return total


def rework_loops(df: pd.DataFrame, cases: pd.DataFrame, is_rework: pd.Series,
                 min_share: float) -> tuple[pd.DataFrame, dict]:
    rw = df.loc[is_rework, [CASE, ACT]].astype({ACT: str})
    total_days = cases["duration_days"].sum()
    rows = []
    for act, grp in rw.groupby(ACT):
        case_ids = grp[CASE].unique()
        share = len(case_ids) / len(cases)
        if share < min_share:
            continue
        flag = cases.index.isin(case_ids)
        flag = pd.Series(flag, index=cases.index)
        ex = excess_days(cases, flag)
        rows.append({
            "loop": act,
            "rework_events": len(grp),
            "cases": len(case_ids),
            "case_share": share,
            "median_days_with": cases.loc[flag, "duration_days"].median(),
            "median_days_without": cases.loc[~flag, "duration_days"].median(),
            "excess_days": ex,
            "excess_share_of_throughput": ex / total_days,
        })
    loops = pd.DataFrame(rows).sort_values("excess_days", ascending=False) if rows else pd.DataFrame()

    any_flag = pd.Series(cases.index.isin(rw[CASE].unique()), index=cases.index)
    ex_all = excess_days(cases, any_flag)
    summary = {
        "loops_reported": len(loops),
        "cases_with_any_rework": int(any_flag.sum()),
        "rework_case_share": float(any_flag.mean()),
        # Share of all throughput days that sit in cases with rework.
        "rework_cases_share_of_throughput": float(
            cases.loc[any_flag, "duration_days"].sum() / total_days),
        # Share of all throughput days that are EXCESS delay in rework cases,
        # vs. comparable cases without rework. This is the defensible number.
        "rework_excess_delay_share": float(ex_all / total_days),
        "note": "Per-loop excess overlaps (a case can have several loops), so it does not sum to the total.",
    }
    return loops, summary


# ------------------------------------------------------------ discovery

def discover_model(df: pd.DataFrame, cfg: dict) -> dict:
    """Inductive Miner on a case sample. Returns model stats; saves BPMN if graphviz exists."""
    import pm4py

    rng = np.random.default_rng(cfg["random_seed"])
    ids = df[CASE].cat.categories
    pick = rng.choice(ids, size=min(cfg["model_sample_cases"], len(ids)), replace=False)
    sample = df[df[CASE].isin(pick)][[CASE, ACT, TS]].copy()
    for c in (CASE, ACT):
        sample[c] = sample[c].astype(str)

    tree = pm4py.discover_process_tree_inductive(
        sample, noise_threshold=cfg["model_noise_threshold"],
        activity_key=ACT, case_id_key=CASE, timestamp_key=TS)
    net, im, fm = pm4py.convert_to_petri_net(tree)
    fitness = pm4py.fitness_token_based_replay(
        sample, net, im, fm, activity_key=ACT, case_id_key=CASE, timestamp_key=TS)
    info = {
        "sample_cases": int(len(pick)),
        "noise_threshold": cfg["model_noise_threshold"],
        "process_tree": str(tree),
        "transitions": len(net.transitions),
        "places": len(net.places),
        "fitness_token_replay": fitness,
    }
    if shutil.which("dot"):
        bpmn = pm4py.convert_to_bpmn(tree)
        pm4py.save_vis_bpmn(bpmn, str(out_dir() / "inductive_bpmn.png"))
        info["bpmn_png"] = "outputs/inductive_bpmn.png"
    return info


def process_map_dot(trans: pd.DataFrame, freq: pd.DataFrame, top_edges: int = 40) -> str:
    """Graphviz DOT of the most frequent directly-follows edges, coloured by median wait."""
    edges = trans.nlargest(top_edges, "count")
    nodes = set(edges["from"]) | set(edges["to"])
    max_wait = max(edges["median_wait_h"].max(), 1)
    lines = ['digraph G {', 'rankdir=LR; node [shape=box style="rounded,filled" '
             'fillcolor="#eef2f7" fontname="Helvetica" fontsize=10];',
             'edge [fontname="Helvetica" fontsize=8];']
    for n in nodes:
        ev = int(freq.loc[n, "events"]) if n in freq.index else 0
        lines.append(f'"{n}" [label="{n}\\n{ev:,}"];')
    for _, e in edges.iterrows():
        heat = e["median_wait_h"] / max_wait
        color = "#c0392b" if heat > 0.5 else "#e67e22" if heat > 0.15 else "#7f8c8d"
        width = 0.5 + 4 * e["count"] / edges["count"].max()
        lines.append(f'"{e["from"]}" -> "{e["to"]}" [label="{int(e["count"]):,} | '
                     f'{e["median_wait_h"] / 24:.1f}d" penwidth={width:.1f} color="{color}"];')
    lines.append("}")
    return "\n".join(lines)


# ----------------------------------------------------------------- main

def run(skip_model: bool = False) -> dict:
    cfg = load_config()
    mcfg = cfg["mining"]
    df, load_stats = load_log()
    print(f"Loaded {load_stats['events']:,} events / {load_stats['cases']:,} cases "
          f"(dropped {load_stats['dropped_cases_bad_timestamp']:,} cases with bad timestamps)")

    manual = is_manual(df, cfg)
    cases = case_table(df)
    freq = activity_frequencies(df)
    trans = transitions(df, manual)
    is_rw = rework_events(df, mcfg)
    loops, rw_summary = rework_loops(df, cases, is_rw, mcfg["min_case_share"])

    out = out_dir()
    cases.assign(has_rework=cases.index.isin(df.loc[is_rw, CASE].unique())).to_parquet(
        out / "cases.parquet")
    trans.to_csv(out / "transitions.csv", index=False)
    (out / "process_map.dot").write_text(process_map_dot(trans, freq), encoding="utf-8")

    report = {
        "dataset": "BPI Challenge 2019 (purchase-to-pay, coatings multinational)",
        "load": load_stats,
        "throughput_days": cases["duration_days"].describe(
            percentiles=[0.5, 0.9]).round(2).to_dict(),
        "throughput_by_item_category": cases.groupby("item_category", observed=True)[
            "duration_days"].agg(["count", "median", "mean"]).round(2).reset_index()
            .to_dict("records") if "item_category" in cases else [],
        "activities": freq.reset_index().round(4).to_dict("records"),
        "variants": int(df.groupby(CASE, observed=True)[ACT]
                        .agg(lambda s: "|".join(s.astype(str))).nunique()),
        "bottlenecks_top15": trans.head(15).round(3).to_dict("records"),
        "slowest_frequent_transitions": trans[trans["count"] >= 1000]
            .nlargest(10, "median_wait_h").round(3).to_dict("records"),
        "rework_summary": rw_summary,
        "rework_loops": loops.round(4).to_dict("records"),
    }
    if not skip_model:
        print("Discovering model with Inductive Miner...")
        report["model"] = discover_model(df, mcfg)

    (out / "mining_report.json").write_text(json.dumps(report, indent=2, default=str),
                                            encoding="utf-8")
    print(f"Rework loops reported: {rw_summary['loops_reported']}; "
          f"excess delay share: {rw_summary['rework_excess_delay_share']:.1%}")
    print(f"Wrote {out / 'mining_report.json'}")
    return report


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-model", action="store_true")
    run(ap.parse_args().skip_model)
