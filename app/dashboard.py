"""FlowLens demo dashboard.

  streamlit run app/dashboard.py

Reads only files in outputs/ (produced by src.kpis, src.mining, src.agent.graph,
src.mvp.replay), so it starts instantly and never touches the 1.6M-event log.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
OUT = ROOT / "outputs"

BLUE, ORANGE, GRAY = "#257de0", "#f47230", "#9aa0a6"

st.set_page_config(page_title="FlowLens", layout="wide")


@st.cache_data
def load(name: str):
    p = OUT / name
    if not p.exists():
        return None
    if p.suffix == ".json":
        return json.loads(p.read_text(encoding="utf-8"))
    if p.suffix == ".csv":
        return pd.read_csv(p)
    return p.read_text(encoding="utf-8")


def need(obj, cmd: str) -> bool:
    if obj is None:
        st.info(f"Not generated yet. Run `{cmd}`.")
        return False
    return True


def hbar(df: pd.DataFrame, x: str, y: str, fmt: str, hover: str, title: str) -> go.Figure:
    df = df.iloc[::-1]
    fig = go.Figure(go.Bar(
        x=df[x], y=df[y], orientation="h", marker=dict(color=BLUE, cornerradius=4),
        text=[fmt.format(v) for v in df[x]], textposition="outside",
        hovertemplate=hover + "<extra></extra>", customdata=df.values))
    fig.update_layout(title=title, height=40 * len(df) + 120, margin=dict(l=10, r=40, t=50, b=10),
                      xaxis=dict(showgrid=True, gridcolor="rgba(128,128,128,0.15)", zeroline=False),
                      yaxis=dict(automargin=True), bargap=0.35)
    return fig


kpis = load("kpis.json")
report = load("mining_report.json")
comparison = load("model_comparison.json")
RUNS = {d.name: d for d in sorted((OUT / "agent_runs").glob("*"))
        if d.is_dir() and not d.name.startswith("_") and (d / "use_cases.json").exists()}
replay = load("replay_summary.json")

st.title("FlowLens: AI use-case discovery on a real purchase-to-pay process")
st.caption("BPI Challenge 2019 event log · process mining → bottlenecks → Claude-generated "
           "use cases → weighted portfolio → n8n MVP")

tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs(
    ["Overview", "Process map & bottlenecks", "Rework", "Use-case portfolio",
     "Model comparison", "MVP: approval router"])

# ------------------------------------------------------------------ overview
with tab1:
    if need(kpis, "python -m src.kpis"):
        L = kpis["load"]
        c = st.columns(5)
        c[0].metric("Events", f"{L['events']:,}")
        c[1].metric("Cases (PO items)", f"{L['cases']:,}")
        c[2].metric("Median throughput", f"{kpis['throughput_days_median']:.0f} days",
                    help=f"p90 {kpis['throughput_days_p90']:.0f} days")
        c[3].metric("Cases with rework", f"{kpis['rework_rate_cases']:.1%}")
        c[4].metric("Manual touchpoints / case", f"{kpis['manual_touchpoints_per_case']:.2f}")
        st.caption(f"{L['raw_events']:,} events in the raw log; {L['dropped_cases_bad_timestamp']} "
                   f"cases dropped for impossible timestamps (before 2018 or after Jan 2019). "
                   f"Period {L['start'][:10]} to {L['end'][:10]}, {L['activities']} activities.")

        st.subheader("Where manual effort goes")
        top = pd.Series(kpis["top_manual_activities"]).head(10).reset_index()
        top.columns = ["activity", "events"]
        st.plotly_chart(hbar(top, "events", "activity", "{:,.0f}",
                             "%{y}: %{x:,} manual events", "Manual events by activity"),
                        width="stretch")
        if report:
            st.subheader("Throughput by item category")
            st.dataframe(pd.DataFrame(report["throughput_by_item_category"]),
                         hide_index=True, width="stretch")

# ------------------------------------------------------------- process map
with tab2:
    dot = load("process_map.dot")
    if need(dot, "python -m src.mining"):
        st.caption("40 most frequent directly-follows edges. Label: cases | median wait. "
                   "Red = long median wait, orange = medium.")
        st.graphviz_chart(dot, width="stretch")
        t = pd.DataFrame(report["bottlenecks_top15"])
        t["transition"] = t["from"] + " → " + t["to"]
        st.plotly_chart(hbar(t.head(10), "share_of_total_wait", "transition", "{:.1%}",
                             "%{y}<br>%{x:.1%} of all waiting time",
                             "Share of total waiting time, top 10 transitions"),
                        width="stretch")
        st.caption("The largest wait (invoice receipt → clear invoice) largely reflects agreed "
                   "payment terms, not inefficiency. The payment-block wait is the actionable one.")
        show = t[["transition", "count", "median_wait_h", "p90_wait_h", "share_of_total_wait",
                  "human_handover_share"]].copy()
        show["median_wait_days"] = (show.pop("median_wait_h") / 24).round(1)
        show["p90_wait_days"] = (show.pop("p90_wait_h") / 24).round(1)
        st.dataframe(show, hide_index=True, width="stretch")
        if "model" in report:
            m = report["model"]
            st.caption(f"Inductive Miner on {m['sample_cases']:,} sampled cases "
                       f"(noise {m['noise_threshold']}): log fitness "
                       f"{m['fitness_token_replay']['log_fitness']:.3f}, "
                       f"{m['fitness_token_replay']['perc_fit_traces']:.0f}% of traces fit perfectly.")

# ------------------------------------------------------------------ rework
with tab3:
    if need(report, "python -m src.mining"):
        s = report["rework_summary"]
        c = st.columns(4)
        c[0].metric("Rework loops (≥1% of cases)", s["loops_reported"])
        c[1].metric("Cases with rework", f"{s['rework_case_share']:.1%}")
        c[2].metric("Their share of throughput time", f"{s['rework_cases_share_of_throughput']:.1%}")
        c[3].metric("Excess delay from rework", f"{s['rework_excess_delay_share']:.1%}",
                    help="Throughput days above comparable cases without rework (same item "
                         "category), as a share of all throughput days.")
        loops = pd.DataFrame(report["rework_loops"])
        st.plotly_chart(hbar(loops, "excess_share_of_throughput", "loop", "{:.1%}",
                             "%{y}<br>%{x:.2%} of total throughput time",
                             "Excess delay by rework loop (share of total throughput time)"),
                        width="stretch")
        st.dataframe(loops.round(3), hide_index=True, width="stretch")
        st.caption(s["note"])

# --------------------------------------------------------------- use cases
with tab4:
    uc = None
    if RUNS:
        run = st.selectbox("Model", list(RUNS), help="Each model ran the same agent on the same "
                           "mining report. Compare them in the next tab.")
        uc = load(f"agent_runs/{run}/use_cases.json")
    if need(uc, "the Kaggle notebook (notebooks/02_llm_kaggle.ipynb), then "
                "python kaggle/import_results.py flowlens_results.zip"):
        r = pd.DataFrame(uc["ranked"])
        st.caption(f"{uc['n_proposed']} use cases proposed and scored by {uc['model']}. "
                   f"Weights: " + ", ".join(f"{k} {v:.0%}" for k, v in uc["weights"].items()))
        rng = np.random.default_rng(0)
        jx = r["feasibility"] + rng.uniform(-0.18, 0.18, len(r))
        jy = r["business_impact"] + rng.uniform(-0.18, 0.18, len(r))
        top = r["rank"] == 1
        fig = go.Figure()
        for mask, color, name in [(~top, BLUE, "Use case"), (top, ORANGE, "Recommended")]:
            fig.add_trace(go.Scatter(
                x=jx[mask], y=jy[mask], mode="markers+text", name=name,
                text=r.loc[mask, "id"], textposition="top center",
                marker=dict(size=10 + 3 * r.loc[mask, "weighted_score"], color=color,
                            line=dict(color="white", width=2)),
                customdata=r.loc[mask, ["title", "weighted_score", "business_impact",
                                        "feasibility", "quadrant"]].values,
                hovertemplate="<b>%{customdata[0]}</b><br>weighted %{customdata[1]}<br>"
                              "impact %{customdata[2]} · feasibility %{customdata[3]}<br>"
                              "%{customdata[4]}<extra></extra>"))
        for v in (3,):
            fig.add_hline(y=v + 0.5, line=dict(color=GRAY, dash="dot", width=1))
            fig.add_vline(x=v + 0.5, line=dict(color=GRAY, dash="dot", width=1))
        for x, y, lab in [(5.3, 5.4, "Quick wins"), (1.7, 5.4, "Strategic bets"),
                          (5.3, 0.65, "Fill-ins"), (1.7, 0.65, "Deprioritise")]:
            fig.add_annotation(x=x, y=y, text=lab, showarrow=False, font=dict(color=GRAY))
        fig.update_layout(title="Impact vs. feasibility (points jittered; size = weighted score)",
                          xaxis=dict(title="Feasibility", range=[0.5, 5.6], dtick=1),
                          yaxis=dict(title="Business impact", range=[0.5, 5.6], dtick=1),
                          height=560, margin=dict(t=50, l=10, r=10, b=10),
                          legend=dict(orientation="h", y=1.06, x=1, xanchor="right"))
        st.plotly_chart(fig, width="stretch")

        cols = ["rank", "id", "title", "solution_type", "business_impact", "feasibility",
                "scalability", "user_value", "weighted_score", "quadrant"]
        st.dataframe(r[cols], hide_index=True, width="stretch")
        with st.expander("Evidence and rationale per use case"):
            for _, row in r.iterrows():
                st.markdown(f"**{row['rank']}. {row['title']}** ({row['solution_type']})  \n"
                            f"*Evidence:* {row['evidence']}  \n*Solution:* {row['solution']}")
                st.json(row["rationale"], expanded=False)
        with st.expander("Weight sensitivity: does the #1 change if a weight moves ±0.10?"):
            st.dataframe(pd.DataFrame(uc["weight_sensitivity"]), hide_index=True)
        rec = load(f"agent_runs/{run}/recommendation.md")
        if rec:
            st.subheader("Agent recommendation")
            st.markdown(rec)

# -------------------------------------------------------- model comparison
with tab5:
    if need(comparison, "python -m src.compare   (after importing the Kaggle results)"):
        ag = comparison["agent"]
        st.subheader("What each model proposed")
        runs_df = pd.DataFrame(ag["runs"]).T
        cols = [c for c in ["model", "status", "n_proposed", "top_use_case", "top_weighted_score",
                            "seconds", "json_retries", "json_failures"] if c in runs_df]
        st.dataframe(runs_df[cols], width="stretch")
        st.caption("json_retries: answers that failed schema validation and were re-asked. "
                   "seconds: total generation time on a Kaggle T4.")
        if ag["theme_agreement"]:
            st.markdown("**Theme agreement**: overlap (Jaccard) of the activities targeted by "
                        "each model's top-3 use cases.")
            st.dataframe(pd.DataFrame(ag["theme_agreement"]), hide_index=True)

        j = ag.get("judges")
        if j:
            st.subheader("Models as judges")
            st.caption(f"Every model scored all {j['pooled_use_cases']} pooled proposals. "
                       "Spearman correlation of their weighted scores: 1 = same ranking, "
                       "0 = unrelated.")
            st.dataframe(pd.DataFrame(j["judge_rank_correlation"]), hide_index=True)
            st.markdown("**Consensus top 5** (mean weighted score across judges)")
            st.dataframe(pd.DataFrame(j["consensus_top5"]), hide_index=True, width="stretch")
            if j["self_preference"]:
                sp = pd.Series(j["self_preference"]).rename("own minus others").reset_index()
                sp.columns = ["judge", "self-preference"]
                st.markdown("**Self-preference**: how much higher a judge scores its own model's "
                            "proposals than the other judges do (0 = no bias).")
                st.dataframe(sp, hide_index=True)

        rt = comparison.get("router")
        if rt:
            st.subheader("Invoice check: middle band")
            st.caption(f"{rt['middle_band_requests']} borderline payment blocks. Historical rate "
                       f"of a later invoice cancellation in this band: "
                       f"{rt['middle_band_later_cancellation_rate']:.1%}. Rules alone remove "
                       f"{rt['rules_only_reduction_share']:.1%} of approval touchpoints.")
            m = pd.DataFrame(rt["models"]).T
            m.index.name = "model"
            st.dataframe(m, width="stretch")
            st.dataframe(pd.DataFrame(rt["pairwise"]), hide_index=True)
            st.markdown("**Ensembles**")
            st.dataframe(pd.DataFrame(rt["ensembles"]).T, width="stretch")
            st.caption("Cohen's kappa: agreement beyond chance (0 = chance, 1 = perfect). "
                       "'unanimous' releases a block only if every model approves.")

# --------------------------------------------------------------------- MVP
with tab6:
    if need(replay, "python -m src.mvp.replay"):
        st.markdown("Payment blocks are released automatically when the risk is low, checked by "
                    "Claude in the middle band, and sent to an AP clerk otherwise. Replayed on "
                    f"**{replay['sample_cases']:,} historical cases** from after the training "
                    f"window (mode: `{replay['mode']}`).")
        b = replay["kpis_before_after"]
        c = st.columns(4)
        c[0].metric("Manual approval touchpoints removed",
                    f"{replay['removed_touchpoints']} / {replay['baseline_manual_approval_touchpoints']}")
        c[1].metric("Reduction", f"{replay['reduction_share']:.1%}",
                    help=f"Rules only: {replay['reduction_share_rules_only']:.1%}")
        c[2].metric("Approval touchpoints / case", f"{b['approval_touchpoints_per_case'][1]:.2f}",
                    delta=f"{b['approval_touchpoints_per_case'][1] - b['approval_touchpoints_per_case'][0]:.2f}",
                    delta_color="inverse")
        c[3].metric("Manual touchpoints / case", f"{b['manual_touchpoints_per_case'][1]:.2f}",
                    delta=f"{b['manual_touchpoints_per_case'][1] - b['manual_touchpoints_per_case'][0]:.2f}",
                    delta_color="inverse")

        routes = pd.Series(replay["routes"]).reindex(
            ["AUTO_APPROVE", "LLM_REVIEW", "HUMAN_REVIEW"]).fillna(0).reset_index()
        routes.columns = ["route", "requests"]
        st.plotly_chart(hbar(routes, "requests", "route", "{:,.0f}", "%{y}: %{x} requests",
                             "Router decisions"), width="stretch")
        if replay["mode"] == "python rules-only" or replay["llm_approved"] == 0:
            st.caption("LLM_REVIEW requests count as still manual here (no Claude call made or "
                       "approved), so the reduction is a floor.")

        risk = replay["risk_later_invoice_cancellation"]
        st.subheader("Risk check")
        st.dataframe(pd.DataFrame({
            "group": ["Auto-released", "Payment blocks sent to a human", "All payment blocks in sample"],
            "later invoice cancellation rate": [risk["auto_released"],
                                                risk["routed_to_human_payment_blocks"],
                                                risk["all_payment_blocks_in_sample"]],
        }), hide_index=True)
        st.caption("A later invoice cancellation is a proxy for a release that should have been "
                   "looked at. Base rates are around 1-2% and the sample is small; see README.")
        w = replay["wait_before_release_h"]
        st.caption(f"Auto-released blocks had waited a median {w['median_auto_released'] / 24:.1f} "
                   f"days for release; instant release would save an estimated "
                   f"{w['estimated_days_saved_if_instant']:,.0f} invoice-days in this sample.")
