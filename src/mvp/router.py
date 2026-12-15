"""Payment-block release router: the MVP's decision logic.

Same rules as the n8n Code node (n8n/router.js); tests/test_router_parity.py
checks the two agree on every request. Routes:

  AUTO_APPROVE  low-risk payment block, released without a person
  LLM_REVIEW    middle band, Claude checks it; approve or escalate
  HUMAN_REVIEW  high risk, or outside the MVP's scope (other approval types)

Fails closed: anything unexpected goes to HUMAN_REVIEW.
"""
from __future__ import annotations

import json
import math

from src.common import load_config

SCOPE_ACTIVITY = "Remove Payment Block"


def thresholds() -> dict:
    m = load_config()["mvp"]
    return {
        "low_risk_max_eur": m["low_risk_max_eur"],
        "high_risk_min_eur": m["high_risk_min_eur"],
        "vendor_rework_rate_high": m["vendor_rework_rate_high"],
    }


def _num(x, default=0.0) -> float:
    try:
        v = float(x)
        return default if math.isnan(v) else v
    except (TypeError, ValueError):
        return default


def route(r: dict, t: dict | None = None) -> dict:
    t = t or thresholds()
    if r.get("activity") != SCOPE_ACTIVITY:
        return {"route": "HUMAN_REVIEW", "reason": "out of MVP scope"}

    amount = _num(r.get("amount_eur"), default=math.inf)
    vrate = r.get("vendor_rework_rate")
    vrate = None if vrate is None or (isinstance(vrate, float) and math.isnan(vrate)) else float(vrate)
    three_way = str(r.get("item_category", "")).startswith("3-way")

    if amount >= t["high_risk_min_eur"]:
        return {"route": "HUMAN_REVIEW", "reason": "amount above high-risk threshold"}
    if _num(r.get("invoice_cancellations_before")) > 0:
        return {"route": "HUMAN_REVIEW", "reason": "invoice was cancelled before"}
    if three_way and not r.get("has_goods_receipt"):
        return {"route": "HUMAN_REVIEW", "reason": "3-way match without goods receipt"}
    if vrate is not None and vrate >= t["vendor_rework_rate_high"]:
        return {"route": "HUMAN_REVIEW", "reason": "high-rework vendor"}

    clean = (_num(r.get("price_changes_before")) == 0
             and _num(r.get("quantity_changes_before")) == 0)
    if amount <= t["low_risk_max_eur"] and clean and vrate is not None:
        return {"route": "AUTO_APPROVE", "reason": "low amount, clean history, known vendor"}
    return {"route": "LLM_REVIEW", "reason": "middle band"}


# ------------------------------------------------------------ LLM check

LLM_PROMPT = """You review a blocked supplier invoice in a purchase-to-pay process and decide \
whether the payment block can be released without a human, or must go to an accounts-payable clerk.

Release only if nothing in the data suggests a price, quantity or receipt problem. \
Escalate when in doubt: a wrong release costs more than a clerk's minute.

<invoice>
{invoice}
</invoice>"""

LLM_SCHEMA = {
    "type": "object",
    "properties": {
        "decision": {"type": "string", "enum": ["APPROVE", "ESCALATE"]},
        "reason": {"type": "string"},
    },
    "required": ["decision", "reason"],
    "additionalProperties": False,
}

_client = None


def llm_review(r: dict) -> dict:
    """Ask Claude to approve or escalate. Any failure escalates (fails closed)."""
    import anthropic

    global _client
    _client = _client or anthropic.Anthropic()
    payload = {k: v for k, v in r.items() if not k.startswith("_")}
    try:
        resp = _client.messages.create(
            model=load_config()["llm"]["model"],
            max_tokens=2048,
            output_config={"effort": "low",
                           "format": {"type": "json_schema", "schema": LLM_SCHEMA}},
            messages=[{"role": "user",
                       "content": LLM_PROMPT.format(invoice=json.dumps(payload, default=str))}],
            extra_headers={"anthropic-beta": "server-side-fallback-2026-07-01"},
            extra_body={"fallbacks": "default"},
        )
        if resp.stop_reason != "end_turn":
            return {"decision": "ESCALATE", "reason": f"stop_reason={resp.stop_reason}"}
        out = json.loads(next(b.text for b in resp.content if b.type == "text"))
        return {"decision": out["decision"], "reason": out["reason"]}
    except anthropic.APIError as e:
        return {"decision": "ESCALATE", "reason": f"LLM error: {type(e).__name__}"}
