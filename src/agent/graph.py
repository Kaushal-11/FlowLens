"""LangGraph agent: summarize -> propose -> score -> rank.

Run:  python -m src.agent.graph
Needs outputs/mining_report.json and outputs/kpis.json (run src.mining, src.kpis first)
and Claude credentials (`ant auth login`, or set ANTHROPIC_API_KEY).

Writes outputs/agent_brief.md, outputs/use_cases.json, outputs/recommendation.md.
"""
from __future__ import annotations

import json
from typing import Literal, TypedDict

import anthropic
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, ConfigDict, Field

from src.agent import prompts
from src.agent.scoring import rank, sensitivity
from src.common import load_config, out_dir

# ------------------------------------------------------------ schemas


class UseCase(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: str = Field(description="Short slug, e.g. UC01")
    title: str
    problem: str = Field(description="The bottleneck/rework/manual step it addresses")
    evidence: str = Field(description="Numbers from the report that justify it")
    target_activities: list[str] = Field(description="Exact activity names from the log")
    solution_type: Literal["rules/workflow automation", "ML prediction",
                           "LLM/document AI", "process redesign", "hybrid"]
    solution: str = Field(description="What gets built, 2-3 sentences")
    kpi: str = Field(description="KPI it moves and the expected direction")
    data_needed: str
    risks: str


class UseCaseList(BaseModel):
    model_config = ConfigDict(extra="forbid")
    use_cases: list[UseCase]


class Rationale(BaseModel):
    model_config = ConfigDict(extra="forbid")
    business_impact: str
    feasibility: str
    scalability: str
    user_value: str


class Score(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: str
    business_impact: Literal[1, 2, 3, 4, 5]
    feasibility: Literal[1, 2, 3, 4, 5]
    scalability: Literal[1, 2, 3, 4, 5]
    user_value: Literal[1, 2, 3, 4, 5]
    rationale: Rationale


class ScoreList(BaseModel):
    model_config = ConfigDict(extra="forbid")
    scores: list[Score]


# ------------------------------------------------------------ LLM call

_client: anthropic.Anthropic | None = None


def _llm(prompt: str, schema: type[BaseModel] | None = None):
    """One Claude call. Returns parsed pydantic object if schema given, else text."""
    global _client
    _client = _client or anthropic.Anthropic()
    cfg = load_config()["llm"]
    kwargs = dict(
        model=cfg["model"],
        max_tokens=cfg["max_tokens"],
        system=prompts.SYSTEM,
        output_config={"effort": cfg["effort"]},
        messages=[{"role": "user", "content": prompt}],
        # Server-side refusal fallback: if the model declines, the API reruns
        # the request on a fallback model inside the same call.
        extra_headers={"anthropic-beta": "server-side-fallback-2026-07-01"},
        extra_body={"fallbacks": "default"},
    )
    if schema is None:
        resp = _client.messages.create(**kwargs)
    else:
        resp = _client.messages.parse(output_format=schema, **kwargs)

    if resp.stop_reason == "refusal":
        raise RuntimeError(f"Claude declined the request: {resp.stop_details}")
    if resp.stop_reason == "max_tokens":
        raise RuntimeError("Response hit max_tokens; raise llm.max_tokens in config.yaml")
    if schema is not None:
        return resp.parsed_output
    return "".join(b.text for b in resp.content if b.type == "text")


# ------------------------------------------------------------ state + nodes


class State(TypedDict, total=False):
    report: dict
    kpis: dict
    brief: str
    use_cases: list[dict]
    scores: list[dict]
    ranked: list[dict]
    recommendation: str


def _report_for_llm(report: dict) -> str:
    """Trim the mining report to what the LLM needs (drop the long tail)."""
    r = dict(report)
    r["activities"] = r.get("activities", [])[:30]
    r.pop("model", None)
    return json.dumps(r, indent=1, default=str)


def summarize(state: State) -> State:
    brief = _llm(prompts.SUMMARIZE.format(
        report=_report_for_llm(state["report"]),
        kpis=json.dumps(state["kpis"], indent=1)))
    return {"brief": brief}


def propose(state: State) -> State:
    out = _llm(prompts.PROPOSE.format(brief=state["brief"],
                                      report=_report_for_llm(state["report"])), UseCaseList)
    return {"use_cases": [u.model_dump() for u in out.use_cases]}


def score(state: State) -> State:
    out = _llm(prompts.SCORE.format(use_cases=json.dumps(state["use_cases"], indent=1),
                                    brief=state["brief"]), ScoreList)
    scores = [s.model_dump() for s in out.scores]
    missing = {u["id"] for u in state["use_cases"]} - {s["id"] for s in scores}
    if missing:
        raise RuntimeError(f"Scorer skipped use cases: {missing}")
    return {"scores": scores}


def rank_and_recommend(state: State) -> State:
    weights = load_config()["scoring"]["weights"]
    df = rank(state["use_cases"], state["scores"], weights)
    cols = ["rank", "id", "title", "solution_type", "business_impact", "feasibility",
            "scalability", "user_value", "weighted_score", "quadrant", "evidence"]
    rec = _llm(prompts.RECOMMEND.format(
        weights=json.dumps(weights), ranked=df[cols].to_json(orient="records", indent=1),
        brief=state["brief"]))
    return {"ranked": df.to_dict("records"), "recommendation": rec}


def build_graph():
    g = StateGraph(State)
    g.add_node("summarize", summarize)
    g.add_node("propose", propose)
    g.add_node("score", score)
    g.add_node("rank", rank_and_recommend)
    g.add_edge(START, "summarize")
    g.add_edge("summarize", "propose")
    g.add_edge("propose", "score")
    g.add_edge("score", "rank")
    g.add_edge("rank", END)
    return g.compile()


def run() -> State:
    out = out_dir()
    report = json.loads((out / "mining_report.json").read_text(encoding="utf-8"))
    kpis = json.loads((out / "kpis.json").read_text(encoding="utf-8"))
    app = build_graph()
    state: State = {"report": report, "kpis": kpis}
    for step in app.stream(state, stream_mode="updates"):
        node = next(iter(step))
        print(f"[agent] {node} done")
        state.update(step[node])

    weights = load_config()["scoring"]["weights"]
    import pandas as pd
    ranked = pd.DataFrame(state["ranked"])
    sens = sensitivity(ranked, weights)

    (out / "agent_brief.md").write_text(state["brief"], encoding="utf-8")
    (out / "recommendation.md").write_text(state["recommendation"], encoding="utf-8")
    (out / "use_cases.json").write_text(json.dumps({
        "model": load_config()["llm"]["model"],
        "weights": weights,
        "n_proposed": len(state["use_cases"]),
        "ranked": state["ranked"],
        "weight_sensitivity": sens.to_dict("records"),
    }, indent=2, default=str), encoding="utf-8")
    print(f"[agent] {len(state['use_cases'])} use cases proposed; "
          f"top: {state['ranked'][0]['title']} ({state['ranked'][0]['weighted_score']})")
    return state


if __name__ == "__main__":
    run()
