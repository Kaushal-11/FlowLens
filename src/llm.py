"""One interface for every LLM backend FlowLens can use.

  llm = get_llm()                                    # backend from config.yaml
  llm = get_llm("hf_local", model="microsoft/phi-4")  # override
  text = llm.complete("Summarise ...")
  obj  = llm.complete("Propose ...", schema=UseCaseList)       # validated pydantic object
  objs = llm.complete_batch([p1, p2, ...], schema=Decision)    # None where it failed

Backends:
  hf_local       transformers on a local/Kaggle GPU (4-bit via bitsandbytes)
  openai_compat  any OpenAI-style /chat/completions API (Ollama, Groq, Gemini, vLLM)
  anthropic      Claude, with native structured outputs
  mock           canned answers, for dry runs and tests

Open models have no guaranteed JSON mode, so for them the schema goes into the
prompt, the answer is validated with pydantic, and an invalid answer is sent
back with the validation error for another try (llm.json_retries).
"""
from __future__ import annotations

import gc
import json
import os
import re
import time
from typing import TypeVar

from pydantic import BaseModel, ValidationError

from src.common import load_config

T = TypeVar("T", bound=BaseModel)

SYSTEM = """You are a process-improvement analyst in an automotive R&D transformation team. \
You work from process-mining evidence, not intuition. Every claim you make must cite a \
number from the report you are given (activity counts, waiting times, rework shares). \
If the report does not support a claim, say it is an assumption. Be concrete and brief."""


class LLMError(RuntimeError):
    pass


def slug(model: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", model.split("/")[-1].lower()).strip("-")


def json_instruction(schema: type[BaseModel]) -> str:
    return ("\n\nRespond with a single JSON object and nothing else: no prose, no markdown "
            "fences. It must validate against this JSON schema:\n"
            + json.dumps(schema.model_json_schema(), separators=(",", ":")))


def strip_think(text: str) -> str:
    """Drop a reasoning model's thinking. DeepSeek-R1 templates open the <think> tag in the
    prompt, so the answer often has only the closing tag."""
    if "</think>" in text:
        text = text.rsplit("</think>", 1)[1]
    return re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()


def is_reasoning_model(model: str) -> bool:
    return bool(re.search(r"deepseek-r1|-r1-|qwq", model.lower()))


def extract_json(text: str):
    """Pull the JSON object out of a model answer (handles think tags and code fences)."""
    text = strip_think(text)
    fence = re.search(r"```(?:json)?\s*(.*?)```", text, flags=re.S)
    if fence:
        text = fence.group(1).strip()
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end <= start:
        raise ValueError("no JSON object found in the answer")
    return json.loads(text[start:end + 1])


class BaseLLM:
    provider = "base"

    def __init__(self, model: str, max_new_tokens: int, json_retries: int):
        self.model = model
        self.slug = slug(model)
        self.max_new_tokens = max_new_tokens
        self.json_retries = json_retries
        self.stats = {"calls": 0, "json_retries": 0, "json_failures": 0, "seconds": 0.0}

    # Subclasses implement: list of conversations -> list of answer texts.
    def _generate(self, convs: list[list[dict]], max_new_tokens: int) -> list[str]:
        raise NotImplementedError

    def _timed(self, convs, max_new_tokens):
        t0 = time.time()
        out = self._generate(convs, max_new_tokens)
        self.stats["calls"] += len(convs)
        self.stats["seconds"] += time.time() - t0
        return out

    def complete(self, prompt: str, schema: type[T] | None = None,
                 max_new_tokens: int | None = None, system: str = SYSTEM):
        out = self.complete_batch([prompt], schema, max_new_tokens, system)[0]
        if out is None:
            raise LLMError(f"{self.model}: no valid {schema.__name__} after "
                           f"{self.json_retries + 1} attempts")
        return out

    def complete_batch(self, prompts: list[str], schema: type[T] | None = None,
                       max_new_tokens: int | None = None, system: str = SYSTEM) -> list:
        n_tok = max_new_tokens or self.max_new_tokens
        suffix = json_instruction(schema) if schema else ""
        convs = [[{"role": "system", "content": system},
                  {"role": "user", "content": p + suffix}] for p in prompts]
        answers = self._timed(convs, n_tok)
        if schema is None:
            return [strip_think(a) for a in answers]

        results: list = [None] * len(prompts)
        pending = list(range(len(prompts)))
        for attempt in range(self.json_retries + 1):
            errors = {}
            for i in pending:
                try:
                    results[i] = schema.model_validate(extract_json(answers[i]))
                except (ValueError, ValidationError) as e:
                    errors[i] = str(e)[:1500]
            pending = list(errors)
            if not pending or attempt == self.json_retries:
                break
            self.stats["json_retries"] += len(pending)
            retry = [convs[i] + [
                {"role": "assistant", "content": answers[i][:6000]},
                {"role": "user", "content": "That answer was not valid. Error:\n" + errors[i]
                 + "\nReturn only the corrected JSON object."}] for i in pending]
            for i, a in zip(pending, self._timed(retry, n_tok)):
                answers[i] = a
        self.stats["json_failures"] += len(pending)
        return results

    def close(self):
        pass


# ----------------------------------------------------------------- hf_local

class HFLocalLLM(BaseLLM):
    provider = "hf_local"

    def __init__(self, model, max_new_tokens, json_retries, load_in_4bit=True,
                 batch_size=16, hf_token=None, reasoning_token_multiplier=4,
                 reasoning_max_new_tokens=16000, weights=None):
        """`weights`: optional repo with the same model already quantized to 4-bit (smaller
        download). The tokenizer and chat template still come from `model`."""
        super().__init__(model, max_new_tokens, json_retries)
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        self.batch_size = batch_size
        # Reasoning models (DeepSeek-R1 distills) think before answering: give them more tokens
        # and the sampling DeepSeek recommends (greedy decoding makes them loop).
        self.reasoning = is_reasoning_model(model)
        self.reasoning_mult = reasoning_token_multiplier
        self.reasoning_cap = reasoning_max_new_tokens
        cuda = torch.cuda.is_available()
        token = hf_token or os.environ.get("HF_TOKEN")
        is_gemma = "gemma" in model.lower()
        # Gemma overflows in float16 (T4 has no bfloat16), so it computes in float32.
        compute = torch.float32 if is_gemma else (torch.float16 if cuda else torch.bfloat16)

        kwargs = {"token": token, "dtype": compute}
        if cuda:
            # Several GPUs (Kaggle T4 x2): split the layers evenly, so each GPU keeps room for
            # activations. "auto" would fill GPU 0 first and run out of memory there.
            kwargs["device_map"] = "balanced" if torch.cuda.device_count() > 1 else "auto"
        source = weights or model
        prequantized = weights is not None
        if load_in_4bit and cuda and not prequantized:
            from transformers import BitsAndBytesConfig
            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=compute)
        if is_gemma:
            kwargs["attn_implementation"] = "eager"

        self.tok = AutoTokenizer.from_pretrained(model, token=token)
        if self.tok.chat_template is None:  # some multimodal repos keep it on the processor
            from transformers import AutoProcessor
            self.tok.chat_template = AutoProcessor.from_pretrained(model, token=token).chat_template
        self.tok.padding_side = "left"
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        try:
            self.m = AutoModelForCausalLM.from_pretrained(source, **kwargs)
        except ValueError:  # e.g. Gemma 3 12B is registered as an image-text-to-text model
            from transformers import AutoModelForImageTextToText
            self.m = AutoModelForImageTextToText.from_pretrained(source, **kwargs)
        if cuda:  # pre-quantized repos may carry another compute dtype (e.g. bfloat16)
            for mod in self.m.modules():
                if hasattr(mod, "compute_dtype") and type(mod).__name__ == "Linear4bit":
                    mod.compute_dtype = compute
        self.m.eval()

    def _prompt(self, conv: list[dict]) -> str:
        # Fold the system prompt into the first user turn: not every template has a system role.
        conv = [dict(c) for c in conv]
        if conv[0]["role"] == "system":
            sys_msg = conv.pop(0)["content"]
            conv[0]["content"] = sys_msg + "\n\n" + conv[0]["content"]
        return self.tok.apply_chat_template(conv, tokenize=False, add_generation_prompt=True,
                                            enable_thinking=False)  # Qwen3: skip thinking

    def _generate(self, convs, max_new_tokens):
        texts = [self._prompt(c) for c in convs]
        sampling = {"do_sample": False}
        if self.reasoning:
            max_new_tokens = min(max_new_tokens * self.reasoning_mult, self.reasoning_cap)
            sampling = {"do_sample": True, "temperature": 0.6, "top_p": 0.95}
            self.torch.manual_seed(42)
        out = []
        s = 0
        t0 = time.time()
        while s < len(texts):
            chunk = texts[s:s + self.batch_size]
            out += self._generate_chunk(chunk, max_new_tokens, sampling)
            s += len(chunk)
            if len(texts) > self.batch_size:  # progress for long batch jobs (invoice check)
                print(f"[{self.slug}] {s}/{len(texts)} prompts done, "
                      f"{(time.time() - t0) / 60:.1f} min", flush=True)
        return out

    def _generate_chunk(self, chunk, max_new_tokens, sampling):
        """Generate one batch. On CUDA out-of-memory, halve the batch and retry, and keep
        the smaller batch size for the rest of the run. A single prompt that does not fit
        raises, so the caller can mark that step as failed."""
        oom = None
        try:
            enc = self.tok(chunk, return_tensors="pt", padding=True,
                           add_special_tokens=False).to(self.m.device)
            with self.torch.inference_mode():
                gen = self.m.generate(**enc, max_new_tokens=max_new_tokens, **sampling,
                                      pad_token_id=self.tok.pad_token_id)
            new = gen[:, enc["input_ids"].shape[1]:]
            return self.tok.batch_decode(new, skip_special_tokens=True)
        except self.torch.cuda.OutOfMemoryError as e:
            oom = repr(e)[:300]
        # Retry outside the except block: while the exception is alive, its traceback keeps
        # the failed batch's tensors in memory, and every smaller retry would run out too.
        enc = gen = new = None
        gc.collect()
        self.torch.cuda.empty_cache()
        self.stats["oom_splits"] = self.stats.get("oom_splits", 0) + 1
        if len(chunk) == 1:
            raise self.torch.cuda.OutOfMemoryError(oom)
        half = len(chunk) // 2
        self.batch_size = max(1, half)
        print(f"[{self.slug}] CUDA out of memory: batch {len(chunk)} -> {half}", flush=True)
        return (self._generate_chunk(chunk[:half], max_new_tokens, sampling)
                + self._generate_chunk(chunk[half:], max_new_tokens, sampling))

    def close(self):
        del self.m
        gc.collect()
        if self.torch.cuda.is_available():
            self.torch.cuda.empty_cache()


# ------------------------------------------------------------ openai_compat

class OpenAICompatLLM(BaseLLM):
    provider = "openai_compat"

    def __init__(self, model, max_new_tokens, json_retries, base_url, api_key_env=None):
        super().__init__(model, max_new_tokens, json_retries)
        import requests

        self.http = requests.Session()
        self.url = base_url.rstrip("/") + "/chat/completions"
        key = os.environ.get(api_key_env) if api_key_env else None
        if key:
            self.http.headers["Authorization"] = f"Bearer {key}"

    def _generate(self, convs, max_new_tokens):
        out = []
        for conv in convs:
            r = self.http.post(self.url, timeout=600, json={
                "model": self.model, "messages": conv, "max_tokens": max_new_tokens,
                "temperature": 0})
            if r.status_code >= 400:
                raise LLMError(f"{self.url} returned {r.status_code}: {r.text[:300]}")
            out.append(r.json()["choices"][0]["message"]["content"] or "")
        return out


# ---------------------------------------------------------------- anthropic

class AnthropicLLM(BaseLLM):
    """Claude with native structured outputs (no JSON retries needed)."""
    provider = "anthropic"

    def __init__(self, model, max_new_tokens, json_retries, effort="high"):
        super().__init__(model, max_new_tokens, json_retries)
        import anthropic

        self.client = anthropic.Anthropic()
        self.effort = effort

    def complete_batch(self, prompts, schema=None, max_new_tokens=None, system=SYSTEM):
        out = []
        for p in prompts:
            t0 = time.time()
            kwargs = dict(model=self.model, max_tokens=max(max_new_tokens or 0, 16000),
                          system=system, output_config={"effort": self.effort},
                          messages=[{"role": "user", "content": p}],
                          extra_headers={"anthropic-beta": "server-side-fallback-2026-07-01"},
                          extra_body={"fallbacks": "default"})
            resp = (self.client.messages.parse(output_format=schema, **kwargs) if schema
                    else self.client.messages.create(**kwargs))
            self.stats["calls"] += 1
            self.stats["seconds"] += time.time() - t0
            if resp.stop_reason in ("refusal", "max_tokens"):
                self.stats["json_failures"] += 1
                out.append(None)
            elif schema:
                out.append(resp.parsed_output)
            else:
                out.append("".join(b.text for b in resp.content if b.type == "text"))
        return out


# --------------------------------------------------------------------- mock

class MockLLM(BaseLLM):
    """Canned answers, no model: a dry run of the whole pipeline in seconds (tests and the
    notebook's DRY_RUN). Its first proposal is invalid on purpose, to exercise JSON retries."""
    provider = "mock"

    def __init__(self, model="mock/model", max_new_tokens=1000, json_retries=1, bias=0):
        super().__init__(model, max_new_tokens, json_retries)
        self.bias = bias

    @staticmethod
    def _uc(i, act):
        return {"id": f"X{i}", "title": f"Use case {i}", "problem": "p",
                "evidence": "57,136 events", "target_activities": [act],
                "solution_type": "Rules/Workflow Automation", "solution": "s", "kpi": "k",
                "data_needed": "d", "risks": "r"}

    def _generate(self, convs, max_new_tokens):
        out = []
        for conv in convs:
            last = conv[-1]["content"] if conv[-1]["role"] == "user" else ""
            first = conv[1]["content"]
            if "corrected JSON" in last:
                out.append("```json\n" + json.dumps({"use_cases": [
                    self._uc(1, "Remove Payment Block"), self._uc(2, "Change Price"),
                    self._uc(3, "Change Quantity")]}) + "\n```")
            elif "Propose AI or automation" in first:
                out.append('{"use_cases": [{"id": "X1"}]}')
            elif "Score each use case" in first:
                ids = re.findall(r'"id": "([^"]+)"', first.split("<use_cases>")[1])
                rows = []
                for k, i in enumerate(ids):
                    row = {"id": i, "business_impact": 5 - (k + self.bias) % 5,
                           "feasibility": 3 + (k % 2), "scalability": 3, "user_value": "4"}
                    if "no rationale" not in first:
                        row["rationale"] = {d: "because" for d in (
                            "business_impact", "feasibility", "scalability", "user_value")}
                    rows.append(row)
                out.append("Here you go:\n" + json.dumps({"scores": rows}))
            elif "blocked supplier invoice" in first:
                out.append('{"decision": "approve", "reason": "clean"}')
            else:
                out.append("<think>hmm</think>Brief or recommendation text.")
        return out


# ------------------------------------------------------------------ factory

def get_llm(provider: str | None = None, model: str | None = None, **overrides) -> BaseLLM:
    cfg = load_config()["llm"]
    provider = provider or cfg["provider"]
    if provider == "mock":
        return MockLLM(model or "mock/model", **overrides)
    common = {"max_new_tokens": overrides.pop("max_new_tokens", cfg["max_new_tokens"]),
              "json_retries": overrides.pop("json_retries", cfg["json_retries"])}
    p = {**cfg.get(provider, {}), **overrides}
    model = model or p.pop("model")
    p.pop("model", None)
    if provider == "hf_local":
        return HFLocalLLM(model, **common, **p)
    if provider == "openai_compat":
        return OpenAICompatLLM(model, **common, **p)
    if provider == "anthropic":
        return AnthropicLLM(model, **common, **p)
    raise ValueError(f"unknown llm provider {provider!r}")
