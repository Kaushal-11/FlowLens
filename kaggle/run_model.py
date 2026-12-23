"""Run ONE model's FlowLens steps in its own process (used by notebooks/02_llm_kaggle.ipynb).

  python run_model.py --model Qwen/Qwen3-14B --phase main     # agent + invoice check
  python run_model.py --model Qwen/Qwen3-14B --phase judge    # score the pooled proposals
  python run_model.py --model mock/a --phase main --dry-run   # canned answers, no GPU

Why a separate process per model: when it exits, every byte of GPU memory it held is
released, even after a CUDA out-of-memory error or a broken CUDA context, so one model's
crash cannot starve the next one. The notebook starts these one after another.

Writes into outputs/ (agent_runs/<slug>/, llm_decisions/<slug>.csv, agent_runs/_cross/)
and a status file outputs/logs/<slug>_<phase>.json. Exit code 0 = every step succeeded,
1 = some step failed, 2 = the model could not be loaded.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from src.agent import graph  # noqa: E402
from src.llm import get_llm, slug  # noqa: E402
from src.mvp import router  # noqa: E402

OUT = ROOT / "outputs"


def gpu_gb() -> float | None:
    try:
        import torch
        if torch.cuda.is_available():
            return round(sum(torch.cuda.max_memory_allocated(i)
                             for i in range(torch.cuda.device_count())) / 1e9, 2)
    except Exception:
        pass
    return None


def step_agent(llm):
    graph.run(llm, out=OUT / "agent_runs" / llm.slug)


def step_invoice(llm):
    reqs = [json.loads(x) for x in (OUT / "llm_requests.jsonl").read_text().splitlines() if x]
    dec = router.llm_decide_batch(reqs, llm, raise_errors=True)
    rows = [{"request_id": r["request_id"], **d} for r, d in zip(reqs, dec)]
    path = OUT / "llm_decisions" / f"{llm.slug}.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    import pandas as pd
    df = pd.DataFrame(rows)
    df.to_csv(path, index=False)
    print(f"[{llm.slug}] invoice check: {df.valid.mean():.0%} valid, "
          f"{(df.decision == 'APPROVE').mean():.0%} approved", flush=True)


def step_judge(llm):
    cross = OUT / "agent_runs" / "_cross"
    pooled = json.loads((cross / "pooled.json").read_text())
    brief = (OUT / "agent_runs" / llm.slug / "agent_brief.md").read_text()
    graph.cross_score(llm, pooled, brief, cross / f"judge_{llm.slug}.json")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--phase", choices=["main", "judge"], required=True)
    ap.add_argument("--skip-agent", action="store_true", help="agent run already done")
    ap.add_argument("--skip-invoice", action="store_true")
    ap.add_argument("--weights", help="pre-quantized 4-bit repo of the same model")
    ap.add_argument("--dry-run", action="store_true", help="mock model, no GPU, seconds")
    a = ap.parse_args()

    s = slug(a.model)
    logs = OUT / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    status = {"model": a.model, "phase": a.phase, "dry_run": a.dry_run, "steps": {}}
    status_path = logs / f"{s}_{a.phase}.json"
    t0 = time.time()

    try:
        llm = (get_llm("mock", a.model) if a.dry_run
               else get_llm("hf_local", a.model, weights=a.weights))
        status["load_seconds"] = round(time.time() - t0)
        status["gpu_gb_after_load"] = gpu_gb()
        print(f"[{s}] loaded in {status['load_seconds']}s, GPU {status['gpu_gb_after_load']} GB",
              flush=True)
    except Exception as e:
        traceback.print_exc()
        status["load_error"] = repr(e)[:500]
        status_path.write_text(json.dumps(status, indent=2))
        return 2

    if a.phase == "main":
        steps = (([] if a.skip_agent else [("agent", step_agent)])
                 + ([] if a.skip_invoice else [("invoice", step_invoice)]))
    else:
        steps = [("judge", step_judge)]
    for name, fn in steps:
        t = time.time()
        try:
            fn(llm)
            status["steps"][name] = {"ok": True, "seconds": round(time.time() - t)}
        except Exception as e:
            traceback.print_exc()
            status["steps"][name] = {"ok": False, "seconds": round(time.time() - t),
                                     "error": repr(e)[:500]}
        status_path.write_text(json.dumps(status, indent=2))  # saved after every step

    status.update({"seconds_total": round(time.time() - t0), "gpu_gb_peak": gpu_gb(),
                   "llm_stats": {k: round(v, 1) for k, v in llm.stats.items()}})
    status_path.write_text(json.dumps(status, indent=2))
    return 0 if all(v["ok"] for v in status["steps"].values()) else 1


if __name__ == "__main__":
    sys.exit(main())
