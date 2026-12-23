"""Generate notebooks/02_llm_kaggle.ipynb (edit this file, not the notebook).

  python kaggle/build_notebook.py
"""
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]

INTRO = """# 02 FlowLens LLM run on Kaggle"""

SETTINGS = """# Six model families; each fits one 16 GB T4 in 4-bit. They run in this order, one at a time.
MODELS = [
    "Qwen/Qwen3-14B",                            # Alibaba   - Apache-2.0, open
    "meta-llama/Llama-3.1-8B-Instruct",          # Meta      - gated
    "mistralai/Mistral-Nemo-Instruct-2407",      # Mistral   - gated
    "microsoft/phi-4",                           # Microsoft - MIT, open
    "google/gemma-3-12b-it",                     # Google    - gated
    "deepseek-ai/DeepSeek-R1-Distill-Qwen-14B",  # DeepSeek  - MIT, open, reasoning model (slowest)
]
# The same models, already quantized to 4-bit by Unsloth: ~51 GB to download instead of ~155 GB.
# (Kaggle makes its disk read-only after roughly 100 GB of writes in one session.) Tokenizers and
# chat templates still come from the original repos, so prompts are unchanged.
WEIGHTS = {
    "Qwen/Qwen3-14B": "unsloth/Qwen3-14B-bnb-4bit",
    "meta-llama/Llama-3.1-8B-Instruct": "unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit",
    "mistralai/Mistral-Nemo-Instruct-2407": "unsloth/Mistral-Nemo-Instruct-2407-bnb-4bit",
    "microsoft/phi-4": "unsloth/phi-4-bnb-4bit",
    "google/gemma-3-12b-it": "unsloth/gemma-3-12b-it-bnb-4bit",
    "deepseek-ai/DeepSeek-R1-Distill-Qwen-14B": "unsloth/DeepSeek-R1-Distill-Qwen-14B-bnb-4bit",
}
DRY_RUN = False            # True: canned answers, no GPU, ~1 minute (check the setup first)
SKIP_INVOICE_CHECK = set() # e.g. {"deepseek-ai/DeepSeek-R1-Distill-Qwen-14B"} to save ~1.5 h
RUN_CROSS_SCORING = True   # phase 2: every model scores the pooled proposals of all models
POOL_TOP_N = 8             # each model's top-N use cases go into the judging pool
TIME_BUDGET_H = 11.0       # no new model starts after this (Kaggle stops commits at 12 h)
REUSE_PREVIOUS = True      # skip models whose results are in an attached earlier flowlens_results"""

INSTALL = """!pip install -q -U "transformers>=4.56" accelerate bitsandbytes langgraph"""

SETUP = """import glob, json, os, shutil, subprocess, sys, threading, time, zipfile
from pathlib import Path

found = glob.glob("/kaggle/input/**/flowlens/config.yaml", recursive=True)
assert found, "Add your flowlens bundle dataset to this notebook (Add Input)."
ROOT = Path("/kaggle/working/flowlens")
shutil.copytree(os.path.dirname(found[0]), ROOT, dirs_exist_ok=True)
sys.path.insert(0, str(ROOT))
OUT = ROOT / "outputs"
RESULTS = Path("/kaggle/working/results")
for d in (OUT / "logs", OUT / "agent_runs", OUT / "llm_decisions", RESULTS):
    d.mkdir(parents=True, exist_ok=True)

try:
    from kaggle_secrets import UserSecretsClient
    os.environ["HF_TOKEN"] = UserSecretsClient().get_secret("HF_TOKEN")
    print("HF_TOKEN loaded")
except Exception:
    print("No HF_TOKEN secret: open models work, gated ones will be skipped")

# Model weights: the largest writable scratch disk, never the small /root/.cache.
def writable_free_gb(d):
    try:
        Path(d).mkdir(parents=True, exist_ok=True)
        probe = Path(d) / ".probe"
        probe.write_text("x")
        probe.unlink()
        return shutil.disk_usage(d).free / 1e9
    except Exception:
        return -1


HF_CACHE = max(["/kaggle/tmp/hf", "/tmp/hf", str(Path.home() / "hf_cache")], key=writable_free_gb)
os.environ["HF_HOME"] = HF_CACHE

# Earlier results (attached as a dataset): models already done are skipped in phase 1.
if REUSE_PREVIOUS:
    for prev in sorted(glob.glob("/kaggle/input/**/agent_runs", recursive=True)):
        base = Path(prev).parent
        for sub in ("agent_runs", "llm_decisions", "logs"):
            if (base / sub).is_dir():
                shutil.copytree(base / sub, OUT / sub, dirs_exist_ok=True,
                                ignore=shutil.ignore_patterns("_cross", "_kaggle_log.json"))
        print("loaded earlier results from", base)

# Quiet logs in the model processes (download/loading progress bars flood the output).
os.environ.update({"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True", "TQDM_DISABLE": "1", "HF_HUB_DISABLE_PROGRESS_BARS": "1",
                   "TRANSFORMERS_VERBOSITY": "error", "PYTHONUNBUFFERED": "1"})

from src.llm import slug  # light import: this notebook process never touches the GPU


def gpu_used():
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,memory.total",
                              "--format=csv,noheader,nounits"], capture_output=True, text=True)
        return ", ".join(f"{u.strip()}/{t.strip()} MiB" for u, t in
                         (l.split(",") for l in out.stdout.strip().splitlines()))
    except Exception:
        return "no GPU"


print("GPU:", gpu_used())
print(f"Model cache: {HF_CACHE} ({writable_free_gb(HF_CACHE):.0f} GB free)")
print("DRY_RUN:", DRY_RUN)"""

HELPERS = """LOG = []
T_START = time.time()


def elapsed_h():
    return (time.time() - T_START) / 3600


def free_disk(model):
    \"\"\"Weights stay cached for phase 2 (deleting does not reset Kaggle's write limit).\"\"\"
    print(f"model cache: {writable_free_gb(HF_CACHE):.0f} GB free")


def agent_done(model):
    return (OUT / "agent_runs" / slug(model) / "use_cases.json").exists()


def invoice_done(model):
    return model in SKIP_INVOICE_CHECK or (OUT / "llm_decisions" / f"{slug(model)}.csv").exists()


def already_done(model):
    return agent_done(model) and invoice_done(model)


def zip_model(s):
    \"\"\"results/flowlens_<model>.zip: everything this one model produced.\"\"\"
    path = RESULTS / f"flowlens_{s}.zip"
    files = list((OUT / "agent_runs" / s).rglob("*")) + [
        OUT / "llm_decisions" / f"{s}.csv", OUT / "agent_runs" / "_cross" / f"judge_{s}.json",
        OUT / "agent_runs" / "_cross" / "pooled.json",  # needed to compare judges
        *(OUT / "logs").glob(f"{s}_*")]
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        for f in files:
            if f.is_file():
                z.write(f, f.relative_to(OUT))
    return path


def zip_all():
    \"\"\"flowlens_results.zip: every model so far, plus the judging pool and the run log.\"\"\"
    (OUT / "agent_runs" / "_kaggle_log.json").write_text(json.dumps(LOG, indent=2))
    path = Path("/kaggle/working/flowlens_results.zip")
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        for sub in ("agent_runs", "llm_decisions", "logs"):
            for f in (OUT / sub).rglob("*"):
                if f.is_file():
                    z.write(f, f.relative_to(OUT))
    return path


def run_in_process(model, phase):
    \"\"\"Run one model in its own Python process; when it exits, its GPU memory is freed.\"\"\"
    s = slug(model)
    left = TIME_BUDGET_H * 3600 - (time.time() - T_START)
    entry = {"model": model, "phase": phase}
    if left < 600:
        print(f"time budget reached: skipping {model} ({phase})")
        LOG.append({**entry, "exit_code": None, "error": "skipped: time budget"})
        return None
    cmd = [sys.executable, "-u", str(ROOT / "run_model.py"), "--model", model, "--phase", phase]
    if DRY_RUN:
        cmd.append("--dry-run")
    if not DRY_RUN and model in WEIGHTS:
        cmd += ["--weights", WEIGHTS[model]]
    if phase == "main" and (model in SKIP_INVOICE_CHECK or (REUSE_PREVIOUS and invoice_done(model))):
        cmd.append("--skip-invoice")
    if phase == "main" and REUSE_PREVIOUS and agent_done(model):
        cmd.append("--skip-agent")
        print("agent run found in the earlier results: running only the invoice check")
    t0 = time.time()
    with open(OUT / "logs" / f"{s}_{phase}.log", "w") as log:
        p = subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                             text=True, bufsize=1)
        killer = threading.Timer(left, p.kill)  # hard stop at the time budget
        killer.start()
        try:
            for line in p.stdout:
                log.write(line)
                print(line, end="")
        finally:
            killer.cancel()
        rc = p.wait()
    status_file = OUT / "logs" / f"{s}_{phase}.json"
    status = json.loads(status_file.read_text()) if status_file.exists() else {}
    entry.update({"exit_code": rc, "minutes": round((time.time() - t0) / 60, 1),
                  "steps_ok": {k: v["ok"] for k, v in status.get("steps", {}).items()}})
    if rc is not None and rc < 0:
        entry["error"] = "killed (time budget)"
    elif "load_error" in status:
        entry["error"] = status["load_error"][:200]
    LOG.append(entry)
    verdict = {0: "OK", 1: "some steps failed", 2: "could not load"}.get(rc, f"exit {rc}")
    print(f"--> {model} [{phase}] {verdict} in {entry['minutes']} min. "
          f"GPU after the process exited: {gpu_used()}")
    return rc"""

PHASE1 = """for i, model in enumerate(MODELS, 1):
    print(f"\\n{'=' * 78}\\n[{i}/{len(MODELS)}] {model}  phase 1: agent + invoice check  "
          f"({elapsed_h():.1f} h elapsed)\\n{'=' * 78}")
    if REUSE_PREVIOUS and already_done(model):
        print("already done in the earlier results: skipping")
        LOG.append({"model": model, "phase": "main", "exit_code": 0, "reused": True})
        zip_model(slug(model))
        continue
    run_in_process(model, "main")
    print("saved", zip_model(slug(model)), "and", zip_all())
    free_disk(model)"""

PHASE2 = """runs = {}
for d in sorted((OUT / "agent_runs").glob("*")):
    uc = d / "use_cases.json"
    if d.is_dir() and not d.name.startswith("_") and uc.exists():
        runs[d.name] = json.loads(uc.read_text())

pooled = [{**{k: u[k] for k in ("title", "problem", "evidence", "solution_type", "solution")},
           "id": f"{s}:{u['id']}", "source": s}
          for s, r in runs.items() for u in r["ranked"][:POOL_TOP_N]]
cross = OUT / "agent_runs" / "_cross"
cross.mkdir(parents=True, exist_ok=True)
(cross / "pooled.json").write_text(json.dumps(pooled, indent=1))
print(f"{len(pooled)} pooled use cases from {list(runs)}")

if RUN_CROSS_SCORING and len(runs) >= 2:
    judges = [m for m in MODELS if slug(m) in runs]
    for i, model in enumerate(judges, 1):
        print(f"\\n{'=' * 78}\\n[{i}/{len(judges)}] {model}  phase 2: judge  "
              f"({elapsed_h():.1f} h elapsed)\\n{'=' * 78}")
        run_in_process(model, "judge")
        print("saved", zip_model(slug(model)), "and", zip_all())
        free_disk(model)
else:
    print("Cross-scoring skipped (needs RUN_CROSS_SCORING and at least two successful agent runs).")"""

SUMMARY = """import pandas as pd
from src import compare

zip_all()
display(pd.DataFrame(LOG))
summary = compare.compare_agent(OUT)
if summary["runs"]:
    display(pd.DataFrame(summary["runs"]).T.reindex(columns=[
        "status", "n_proposed", "top_use_case", "seconds", "json_retries", "json_failures"]))
if summary["judges"]:
    display(pd.DataFrame(summary["judges"]["judge_rank_correlation"]))
    display(pd.DataFrame(summary["judges"]["consensus_top5"]))
print(f"Total {elapsed_h():.1f} h. Download from the Output tab:")
for f in [Path("/kaggle/working/flowlens_results.zip"), *sorted(RESULTS.glob("*.zip"))]:
    print(f"  {f}  ({f.stat().st_size / 1024:.0f} KB)")"""


def build() -> Path:
    md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
    nb = nbf.v4.new_notebook()
    nb.cells = [
        md(INTRO), md("## Settings"), code(SETTINGS),
        md("## Setup"), code(INSTALL), code(SETUP), code(HELPERS),
        md("## Phase 1: agent + invoice check, one model at a time"), code(PHASE1),
        md("## Phase 2: every model judges the pooled proposals, one at a time"), code(PHASE2),
        md("## Summary and downloads"), code(SUMMARY),
    ]
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    out = ROOT / "notebooks" / "02_llm_kaggle.ipynb"
    nbf.write(nb, out)
    return out


if __name__ == "__main__":
    print("Wrote", build())
