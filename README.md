# FlowLens: AI use-case discovery on a real purchase-to-pay process

FlowLens takes a real enterprise event log and runs four steps on it:
1. Find where the process loses time and effort.
2. Have an LLM agent propose AI and automation use cases, using open models from six families on a free Kaggle GPU.
3. Score the use cases on impact, feasibility, scalability and user value.
4. Ship the top one as a working n8n workflow, measured by replaying historical cases.

**Data:** [BPI Challenge 2019](https://doi.org/10.4121/uuid:d06aff4b-79f0-45e6-8ec8-e19730c248f1). It is the purchase-to-pay log of a large multinational coatings company: **1,595,923 events, 251,734 purchase-order items, 42 activities, Jan 2018 to Jan 2019**. 271 cases with impossible timestamps (1948, 2020) are dropped, which leaves 1,587,802 events and 251,463 cases.

## Results

| Metric | Value | How it is measured |
|---|---|---|
| Event log | 1.6M events, 251k cases | `src/mining.py` after loading |
| Median throughput time | 64 days (p90: 126) | first to last event per case |
| Rework loops | **6** loops touch ≥1% of cases | correction activities (`Change *`, `Cancel *`, `Delete *`, …) or repeats of activities that should not repeat |
| Cases with rework | 18.2%, which hold **20.8%** of all throughput time | |
| Excess delay from rework | **3.1%** of total throughput time | rework cases vs. cases without rework in the same item category |
| Biggest wait | Record Invoice Receipt → Clear Invoice: 34% of all waiting time, median 36 days | mostly agreed payment terms, so not treated as waste |
| Actionable wait | Record Invoice Receipt → Remove Payment Block: median 8 days, 37.6k cases | the MVP's target |
| Manual touchpoints | 4.12 per case; 50,988 manual approval touchpoints | `user_*` resources = people; `batch_*` and `NONE` (vendor) are not |
| Use cases proposed | *run the Kaggle notebook* | per model in `outputs/agent_runs/<model>/`, compared in `outputs/model_comparison.json` |
| **MVP: manual approval touchpoints removed** | **30.3%** (343 of 1,132, 1,000 replayed cases) | n8n workflow replay; same result from the Python router; **30.7%** on all 11,478 test-window cases |

Process-model quality: Inductive Miner on a 20k-case sample (noise threshold 0.2) reaches log fitness 0.983, and 77% of traces fit perfectly.

## Approach

```
event log ─► mining.py ─► kpis.py ─► LangGraph agent ─────────────────────► n8n MVP ─► replay
             DFG, waits,   touch-     summarize → propose → score → rank     payment-   1,000 cases,
             rework,       points,    (any LLM; schema-validated JSON)       block      before/after
             Inductive     rework     weights in config.yaml                 router     KPIs
             Miner         rate
```

**1. Process analysis** ([src/mining.py](src/mining.py), [src/kpis.py](src/kpis.py)). Directly-follows transitions with waiting times, ranked by the total waiting time they hold. Rework comes in two forms: correction activities, and repeats of activities that should happen only once (repeats of goods and invoice receipts are normal and excluded). The delay attributed to rework is **excess** delay: rework cases are compared with cases without rework in the same item category. Otherwise rework gets blamed for consignment items simply being faster.

**2-3. Use-case agent** ([src/agent/](src/agent/)). A LangGraph graph with four nodes, each calling an LLM through [src/llm.py](src/llm.py):
- *summarize* writes a bottleneck brief.
- *propose* returns use cases as schema-validated JSON, each with evidence and the exact activity names it targets.
- *score* rates each use case 1-5 on four dimensions, with a one-line rationale per score.
- *rank* computes the weighted score and 2x2 quadrant **in Python** ([scoring.py](src/agent/scoring.py)), then writes a one-page recommendation.

The agent also runs a weight-sensitivity check: does the #1 use case change if any weight moves by ±0.10?

**Model-agnostic and free.** [src/llm.py](src/llm.py) puts one interface over three backends, chosen in `config.yaml`:

| Backend | Use it for | Cost |
|---|---|---|
| `hf_local` | Hugging Face models via transformers, 4-bit on a GPU: the Kaggle notebook | free |
| `openai_compat` | any OpenAI-style API: Ollama on your machine, Groq or Gemini free tiers | free |
| `anthropic` | Claude, with native structured outputs | paid |

Open models have no guaranteed JSON mode. So the schema goes into the prompt, every answer is validated with Pydantic, and an invalid answer is sent back with the validation error for another try. Retries and failures are counted per model.

**Six model families, compared** ([notebooks/02_llm_kaggle.ipynb](notebooks/02_llm_kaggle.ipynb)). The agent and the invoice check run once per model on a free Kaggle T4, each model in 4-bit:

| Model | Family | Size | Licence | Access |
|---|---|---|---|---|
| Qwen3-14B | Alibaba | 14B | Apache-2.0 | open |
| Llama 3.1 8B Instruct | Meta | 8B | Llama 3.1 licence | gated |
| Mistral Nemo Instruct 2407 | Mistral | 12B | Apache-2.0 | gated |
| Phi-4 | Microsoft | 14B | MIT | open |
| Gemma 3 12B Instruct | Google | 12B | Gemma terms | gated |
| DeepSeek-R1-Distill-Qwen-14B | DeepSeek | 14B | MIT | open |

The DeepSeek model is a *reasoning* model: it thinks before answering, so it gets a larger token budget and DeepSeek's recommended sampling (temperature 0.6). Its weights are distilled from DeepSeek-R1 onto a Qwen base, so it is the one entry whose base overlaps another family, but it adds a second axis to the comparison: reasoning vs. non-reasoning. Gated models need their licence accepted on Hugging Face and an `HF_TOKEN` Kaggle secret; a model without access is skipped and the rest still run.

**Robust long run.** The notebook runs the models one after another, **each in its own Python process** ([kaggle/run_model.py](kaggle/run_model.py)). When a process exits, all of its GPU memory is released, even after a CUDA out-of-memory crash, so one model's failure cannot starve the next. Within a model, an out-of-memory batch is halved and retried. After every model, its results are zipped on their own (`results/flowlens_<model>.zip`) and the combined zip is refreshed. A time budget stops new work before Kaggle's 12-hour limit. A dry-run mode with a mock model checks the whole setup in about a minute.

[src/compare.py](src/compare.py) then measures how far the models agree:
- **Theme agreement:** overlap of the activities each model's top-3 use cases target.
- **Judge agreement:** every model scores the pooled proposals of all models. This gives the Spearman rank correlation between judges, a consensus top 5, and *self-preference* (does a model rate its own ideas higher than the other models do?).
- **Invoice check:** approval rate, Cohen's kappa between models, later-cancellation rate among approvals, and two ensembles: *unanimous* (release only if every model approves) and *majority*.

**4. MVP: payment-block release router** ([n8n/approval_router.json](n8n/approval_router.json), [src/mvp/](src/mvp/)).

Invoices get blocked when price or quantity don't match, and someone has to release them. 41.7k releases are manual, and 15.4k (27%) are already done by batch jobs, so the company already trusts rule-based release for part of this work. The router sends each request one of three ways:

| Route | Rule (thresholds in config.yaml) |
|---|---|
| AUTO_APPROVE | ≤ €1,000, goods receipt present, no prior price/quantity change or invoice cancellation, vendor with history |
| LLM_REVIEW | the middle band: an LLM (or an ensemble of models) decides APPROVE or ESCALATE |
| HUMAN_REVIEW | ≥ €25,000, prior invoice cancellation, 3-way match without goods receipt, high-rework vendor, or any approval type other than payment blocks |

The router fails closed: an LLM error, a refusal or an unclear answer all go to a human. Vendor risk is learned on cases that start before 2018-09-01, and the replay uses only cases that start after that date. Features use only events *before* the decision, so the router never sees the future.

**Risk check, stated plainly.** Across all 11,478 test-window cases:
- Auto-released blocks were later followed by an invoice cancellation **1.5%** of the time.
- That matches the company's existing batch auto-release (1.5%).
- It is slightly above blocks the router sends to humans (1.2%).

So the rule removes about 30% of approval touches at the risk level the company already accepts, but the amount threshold on its own is not a strong risk signal. A pilot should track this rate, and a learned risk score is the obvious next step.

**5. Dashboard** ([app/dashboard.py](app/dashboard.py)). Streamlit tabs for the overview, process map and bottlenecks, rework, the use-case portfolio per model with the 2x2 matrix, the model comparison, and the MVP's before/after KPIs.

## Run it

```bash
python -m venv .venv && .venv/Scripts/activate        # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt

python data/download.py          # 728 MB XES -> data/bpi2019.parquet (~2 min, low memory)
python -m src.kpis               # outputs/kpis.json
python -m src.mining             # outputs/mining_report.json, process map (~3 min)

python -m src.mvp.replay         # rules only, no LLM, no n8n

# LLM part, free on Kaggle (steps in the notebook's first cell)
python kaggle/make_bundle.py     # -> kaggle/flowlens_bundle.zip, upload as a private Kaggle dataset
#   run notebooks/02_llm_kaggle.ipynb on Kaggle (GPU T4 x2): DRY_RUN=True first (~1 min), then the real run
#   download flowlens_results.zip, or any results/flowlens_<model>.zip
python kaggle/import_results.py flowlens_results.zip            # or several per-model zips
python -m src.compare            # outputs/model_comparison.json
python -m src.mvp.replay --llm-dir outputs/llm_decisions --ensemble unanimous   # or majority, or one model

# Or run the agent against any other backend set in config.yaml (Ollama, Groq, Claude):
python -m src.agent.graph --provider openai_compat --model qwen2.5:7b

docker compose -f n8n/docker-compose.yml up -d        # n8n on http://localhost:5679
docker exec flowlens-n8n n8n import:workflow --input=/workflows/approval_router.json
docker exec flowlens-n8n n8n publish:workflow --id=FlowLensRouter01
docker restart flowlens-n8n
python -m src.mvp.replay --n8n   # replay through the live webhook

streamlit run app/dashboard.py
python -m pytest tests           # scoring, router parity, full agent pipeline with a fake LLM
```

The n8n workflow's live LLM check calls the Claude API and reads `ANTHROPIC_API_KEY` from the container environment. Without a key, the middle band fails closed to human review, and the replay numbers for the LLM come from the offline Kaggle decisions instead. After changing thresholds in `config.yaml`, run `python n8n/build_workflow.py` and re-import the workflow.

## Why these weights

| Dimension | Weight | Reason |
|---|---|---|
| Business impact | 0.35 | The point of the portfolio is measurable time or effort saved |
| Feasibility | 0.30 | A transformation team earns trust with something shipped in weeks; a great idea that needs data nobody has scores low |
| User value | 0.20 | Adoption decides whether the impact materialises; removing a clerk's tedious step beats adding a review screen |
| Scalability | 0.15 | Matters for rollout, but every use case here sits in the same process, so it separates them least |

## Repo

```
data/download.py          download + streaming XES -> Parquet conversion (the log itself is not committed)
src/common.py             config, log loading, manual/system resource split
src/mining.py             DFG, waiting times, rework, Inductive Miner, process map
src/kpis.py               throughput, rework rate, touchpoints
src/llm.py                one interface over Hugging Face, OpenAI-compatible APIs and Claude
src/agent/                LangGraph graph, prompts, weighted scoring, cross-scoring
src/mvp/                  decision-time features, router, replay (live, offline or ensemble LLM)
src/compare.py            agreement metrics between models
kaggle/                   bundle, per-model runner, notebook generator, import script
n8n/                      workflow JSON, generator, router.js, docker-compose
app/dashboard.py          Streamlit demo
notebooks/                01_exploration.ipynb, 02_llm_kaggle.ipynb
outputs/                  generated reports read by the dashboard
tests/                    scoring, router parity, agent pipeline (fake LLM)
```

PM4Py is AGPL-3.0 licensed, which is fine for a public portfolio project.
