"""LangGraph agent: summarize -> propose -> score -> rank.

  python -m src.agent.graph                       # backend from config.yaml
  python -m src.agent.graph --provider openai_compat --model qwen2.5:7b

Needs outputs/mining_report.json and outputs/kpis.json (run src.mining and
src.kpis first). Each run writes to outputs/agent_runs/<model-slug>/:
agent_brief.md, use_cases.json, recommendation.md, run_meta.json.

cross_score() lets one model score a pooled list of every model's proposals,
which is how notebooks/02_llm_kaggle.ipynb measures agreement between models.
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Annotated, Literal, TypedDict

import pandas as pd
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, ConfigDict, Field, field_validator

from src.agent import prompts
from src.agent.scoring import rank, sensitivity
from src.common import load_config, out_dir
from src.llm import BaseLLM, LLMError, get_llm

# ------------------------------------------------------------ schemas

SOLUTION_TYPES = ("rules/workflow automation", "ML prediction", "LLM/document AI",
                  "process redesign", "hybrid")
Score1to5 = Annotated[int, Field(ge=1, le=5)]


class UseCase(BaseModel):
    model_config = ConfigDict(extra="ignore")
    id: str = Field(description="Short slug, e.g. UC01")
    title: str
    problem: str = Field(description="The bottleneck/rework/manual step it addresses")
    evidence: str = Field(description="Numbers from the report that justify it")
    target_activities: list[str] = Field(description="Exact activity names from the log")
    solution_type: Literal[SOLUTION_TYPES]
    solution: str = Field(description="What gets built, 2-3 sentences")
    kpi: str = Field(description="KPI it moves and the expected direction")
    data_needed: str
    risks: str

    @field_validator("solution_type", mode="before")
    @classmethod
    def _norm_type(cls, v):
        v = str(v).strip()
        return next((t for t in SOLUTION_TYPES if t.lower() == v.lower()), v)


class UseCaseList(BaseModel):
    model_config = ConfigDict(extra="ignore")
    use_cases: list[UseCase] = Field(min_length=1)


class Rationale(BaseModel):
    model_config = ConfigDict(extra="ignore")
    business_impact: str
    feasibility: str
    scalability: str
    user_value: str


class Score(BaseModel):
    model_config = ConfigDict(extra="ignore")
    id: str
    business_impact: Score1to5
    feasibility: Score1to5
    scalability: Score1to5
    user_value: Score1to5
    rationale: Rationale


class ScoreList(BaseModel):
    model_config = ConfigDict(extra="ignore")
    scores: list[Score]


class ScoreOnly(BaseModel):
    """Cross-scoring: numbers only, so a judge can rate ~40 use cases quickly."""
    model_config = ConfigDict(extra="ignore")
    id: str
    business_impact: Score1to5
    feasibility: Score1to5
    scalability: Score1to5
    user_value: Score1to5


class ScoreOnlyList(BaseModel):
    model_config = ConfigDict(extra="ignore")
    scores: list[ScoreOnly]


# ------------------------------------------------------------ state + nodes


class State(TypedDict, total=False):
    report: dict
    kpis: dict
    brief: str
    use_cases: list[dict]
    scores: list[dict]
    ranked: list[dict]
    recommendation: str


def report_for_llm(report: dict) -> str:
    """Trim the mining report to what the LLM needs (keeps open models inside 16k context)."""
    r = dict(report)
    r["activities"] = [{k: a[k] for k in ("concept:name", "events", "cases", "case_share")}
                       for a in r.get("activities", [])[:25]]
    keep = ["from", "to", "count", "median_wait_h", "share_of_total_wait", "human_handover_share"]
    r["bottlenecks_top15"] = [{k: b[k] for k in keep} for b in r.get("bottlenecks_top15", [])[:10]]
    r["slowest_frequent_transitions"] = [
        {k: b[k] for k in keep} for b in r.get("slowest_frequent_transitions", [])[:5]]
    r.pop("model", None)
    return json.dumps(r, separators=(",", ":"), default=str)


def _score(llm: BaseLLM, use_cases: list[dict], brief: str) -> list[dict]:
    out = llm.complete(prompts.SCORE.format(use_cases=json.dumps(use_cases, indent=1),
                                            brief=brief), ScoreList)
    scores = [s.model_dump() for s in out.scores]
    missing = {u["id"] for u in use_cases} - {s["id"] for s in scores}
    if missing:
        raise RuntimeError(f"{llm.model} skipped use cases when scoring: {sorted(missing)}")
    return scores


def build_graph(llm: BaseLLM, timings: dict):
    def timed(name, fn):
        def node(state: State) -> State:
            t0 = time.time()
            out = fn(state)
            timings[name] = round(time.time() - t0, 1)
            print(f"[agent:{llm.slug}] {name} done in {timings[name]}s", flush=True)
            return out
        return node

    def summarize(state):
        return {"brief": llm.complete(prompts.SUMMARIZE.format(
            report=report_for_llm(state["report"]), kpis=json.dumps(state["kpis"], indent=1)))}

    def propose(state):
        out = llm.complete(prompts.PROPOSE.format(
            brief=state["brief"], report=report_for_llm(state["report"])), UseCaseList)
        ucs = [u.model_dump() for u in out.use_cases]
        for i, u in enumerate(ucs, 1):  # models sometimes repeat ids
            u["id"] = f"UC{i:02d}"
        return {"use_cases": ucs}

    def score(state):
        return {"scores": _score(llm, state["use_cases"], state["brief"])}

    def rank_and_recommend(state):
        weights = load_config()["scoring"]["weights"]
        df = rank(state["use_cases"], state["scores"], weights)
        cols = ["rank", "id", "title", "solution_type", "business_impact", "feasibility",
                "scalability", "user_value", "weighted_score", "quadrant", "evidence"]
        rec = llm.complete(prompts.RECOMMEND.format(
            weights=json.dumps(weights), ranked=df[cols].to_json(orient="records", indent=1),
            brief=state["brief"]))
        return {"ranked": df.to_dict("records"), "recommendation": rec}

    g = StateGraph(State)
    for name, fn in [("summarize", summarize), ("propose", propose), ("score", score),
                     ("rank", rank_and_recommend)]:
        g.add_node(name, timed(name, fn))
    g.add_edge(START, "summarize")
    g.add_edge("summarize", "propose")
    g.add_edge("propose", "score")
    g.add_edge("score", "rank")
    g.add_edge("rank", END)
    return g.compile()


def run(llm: BaseLLM | None = None, out: Path | None = None) -> State:
    llm = llm or get_llm()
    base = out_dir()
    run_dir = Path(out) if out else base / "agent_runs" / llm.slug
    run_dir.mkdir(parents=True, exist_ok=True)
    report = json.loads((base / "mining_report.json").read_text(encoding="utf-8"))
    kpis = json.loads((base / "kpis.json").read_text(encoding="utf-8"))

    timings: dict = {}
    meta = {"model": llm.model, "provider": llm.provider, "status": "failed"}
    state: State = {"report": report, "kpis": kpis}
    t0 = time.time()
    try:
        for step in build_graph(llm, timings).stream(state, stream_mode="updates"):
            state.update(next(iter(step.values())))
        meta["status"] = "ok"
    finally:
        meta.update({"seconds_total": round(time.time() - t0, 1), "seconds_by_node": timings,
                     "llm_stats": {k: round(v, 1) for k, v in llm.stats.items()}})
        if "brief" in state:
            (run_dir / "agent_brief.md").write_text(state["brief"], encoding="utf-8")
        (run_dir / "run_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    weights = load_config()["scoring"]["weights"]
    sens = sensitivity(pd.DataFrame(state["ranked"]), weights)
    (run_dir / "recommendation.md").write_text(state["recommendation"], encoding="utf-8")
    (run_dir / "use_cases.json").write_text(json.dumps({
        "model": llm.model, "provider": llm.provider, "weights": weights,
        "n_proposed": len(state["use_cases"]), "ranked": state["ranked"],
        "weight_sensitivity": sens.to_dict("records"),
    }, indent=2, default=str), encoding="utf-8")
    top = state["ranked"][0]
    print(f"[agent:{llm.slug}] {len(state['use_cases'])} use cases; top: {top['title']} "
          f"({top['weighted_score']}) -> {run_dir}")
    return state


def cross_score(llm: BaseLLM, pooled: list[dict], brief: str, out: Path,
                chunk_size: int = 8) -> list[dict]:
    """Have `llm` score a pooled list of use cases from several models (judge agreement).

    The pool is scored `chunk_size` use cases per prompt: one prompt with all of them is long
    enough to run out of GPU memory on a 16 GB card (attention grows with the square of length).
    Scores are absolute (the 1-5 rubric), so chunks are comparable."""
    slim = [{k: u[k] for k in ("id", "title", "problem", "evidence", "solution_type", "solution")}
            for u in pooled]
    chunks = [slim[i:i + chunk_size] for i in range(0, len(slim), chunk_size)]
    prompts_ = [prompts.SCORE.format(use_cases=json.dumps(c, indent=1), brief=brief)
                + "\n\nReturn only the four integer scores per use case, no rationale."
                for c in chunks]
    results = llm.complete_batch(prompts_, ScoreOnlyList,
                                 max_new_tokens=max(1500, 80 * chunk_size))
    scores = [s.model_dump() for r in results if r is not None for s in r.scores]
    if not scores:
        raise LLMError(f"{llm.slug}: no valid scores in any chunk")
    ids = {u["id"] for u in pooled}
    scores = [s for s in scores if s["id"] in ids]
    missing = ids - {s["id"] for s in scores}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"judge": llm.model, "chunk_size": chunk_size,
                               "missing": sorted(missing), "scores": scores},
                              indent=2), encoding="utf-8")
    return scores


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--provider")
    ap.add_argument("--model")
    a = ap.parse_args()
    run(get_llm(a.provider, a.model))
