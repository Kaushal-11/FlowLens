"""End-to-end agent + comparison test with a fake LLM (no GPU, no API, no cost).

The fake returns canned answers by prompt type. Its first proposal is invalid on
purpose, so the JSON retry path is exercised too.
"""
import json
import re

import pandas as pd
import pytest

from src.common import out_dir
from src.llm import MockLLM

needs_report = pytest.mark.skipif(not (out_dir() / "mining_report.json").exists(),
                                  reason="run python -m src.mining and src.kpis first")


class FakeLLM(MockLLM):
    def __init__(self, name, bias=0):
        super().__init__(name, bias=bias)


@needs_report
def test_agent_runs_retries_and_compares(tmp_path):
    from src import compare
    from src.agent import graph

    runs = tmp_path / "agent_runs"
    for name, bias in [("fake/model-a", 0), ("fake/model-b", 1)]:
        llm = FakeLLM(name, bias)
        state = graph.run(llm, out=runs / llm.slug)
        assert len(state["use_cases"]) == 3
        assert state["use_cases"][0]["solution_type"] == "rules/workflow automation"
        assert llm.stats["json_retries"] == 1 and llm.stats["json_failures"] == 0
        meta = json.loads((runs / llm.slug / "run_meta.json").read_text())
        assert meta["status"] == "ok" and set(meta["seconds_by_node"]) == {
            "summarize", "propose", "score", "rank"}

    pooled = [{**u, "id": f"{s}:{u['id']}", "source": s}
              for s in ("model-a", "model-b")
              for u in json.loads((runs / s / "use_cases.json").read_text())["ranked"]]
    (runs / "_cross").mkdir()
    (runs / "_cross" / "pooled.json").write_text(json.dumps(pooled))
    for name, bias in [("fake/model-a", 0), ("fake/model-b", 1)]:
        llm = FakeLLM(name, bias)
        graph.cross_score(llm, pooled, "brief", runs / "_cross" / f"judge_{llm.slug}.json")

    res = compare.compare_agent(tmp_path)
    assert set(res["runs"]) == {"model-a", "model-b"}
    assert res["theme_agreement"][0]["jaccard_top3_targets"] == 1.0
    assert res["judges"]["pooled_use_cases"] == 6
    assert len(res["judges"]["consensus_top5"]) == 5


def test_router_batch_with_fake_llm():
    from src.mvp.router import llm_decide_batch

    out = llm_decide_batch([{"request_id": "a|0", "amount_eur": 5000}] * 3, FakeLLM("fake/x"))
    assert [o["decision"] for o in out] == ["APPROVE"] * 3 and all(o["valid"] for o in out)


def test_offline_ensemble(tmp_path):
    from src.mvp.replay import load_llm_decisions

    pd.DataFrame({"request_id": ["r1", "r2"], "decision": ["APPROVE", "APPROVE"],
                  "reason": "", "valid": [True, True]}).to_csv(tmp_path / "a.csv", index=False)
    pd.DataFrame({"request_id": ["r1", "r2"], "decision": ["APPROVE", "ESCALATE"],
                  "reason": "", "valid": [True, True]}).to_csv(tmp_path / "b.csv", index=False)
    una = load_llm_decisions(tmp_path, "unanimous")
    assert una["r1"]["decision"] == "APPROVE" and una["r2"]["decision"] == "ESCALATE"
    assert load_llm_decisions(tmp_path, "a")["r2"]["decision"] == "APPROVE"


def test_reasoning_output_is_stripped():
    from src.llm import extract_json, is_reasoning_model, strip_think

    # DeepSeek-R1 templates open <think> in the prompt, so only the closing tag appears.
    assert extract_json('Let me check the amount... </think>\n{"a": 1}') == {"a": 1}
    assert strip_think("<think>x</think> answer") == "answer"
    assert is_reasoning_model("deepseek-ai/DeepSeek-R1-Distill-Qwen-14B")
    assert not is_reasoning_model("mistralai/Mistral-Nemo-Instruct-2407")


def test_oom_split_retries_outside_except():
    """An out-of-memory batch is halved and retried until single prompts fit."""
    torch = pytest.importorskip("torch")
    from src.llm import HFLocalLLM

    class Enc(dict):
        def to(self, _):
            return self

    class Tok:
        pad_token_id = 0

        def __call__(self, chunk, **_):
            return Enc(input_ids=torch.zeros((len(chunk), 1), dtype=torch.long), n=len(chunk))

        def batch_decode(self, new, **_):
            return ["ok"] * new.shape[0]

    class Model:
        device = "cpu"

        def generate(self, input_ids, n, **_):
            if n > 1:
                raise torch.cuda.OutOfMemoryError("fake OOM")
            return torch.zeros((1, 2), dtype=torch.long)

    llm = object.__new__(HFLocalLLM)
    llm.torch, llm.tok, llm.m, llm.batch_size = torch, Tok(), Model(), 4
    llm.stats, llm.slug = {}, "fake"
    assert llm._generate_chunk(["a", "b", "c", "d"], 5, {}) == ["ok"] * 4
    assert llm.batch_size == 1 and llm.stats["oom_splits"] == 3
