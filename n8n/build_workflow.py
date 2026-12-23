"""Generate n8n/approval_router.json from router.js + config.yaml.

Single source of truth: thresholds come from config.yaml, routing rules from
router.js (mirrors src/mvp/router.py), the LLM prompt/schema from router.py.

  python n8n/build_workflow.py
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.common import load_config  # noqa: E402
from src.mvp.router import LLM_PROMPT, LLM_SCHEMA, thresholds  # noqa: E402

HERE = Path(__file__).resolve().parent


def router_js() -> str:
    js = (HERE / "router.js").read_text(encoding="utf-8")
    js = re.sub(r"/\*THRESHOLDS\*/.*?/\*END\*/", json.dumps(thresholds()), js, flags=re.S)
    return js.replace("if (typeof module !== 'undefined') module.exports = { route, THRESHOLDS };", "")


def rules_node_code() -> str:
    pre, post = LLM_PROMPT.split("{invoice}")
    return router_js() + f"""
// ---- n8n entry point (runs once per item)
const r = $json.body ?? $json;
const d = route(r);
const ROUTE_INDEX = {{ AUTO_APPROVE: 0, LLM_REVIEW: 1, HUMAN_REVIEW: 2 }};
const llmBody = {{
  model: {json.dumps(load_config()["llm"]["anthropic"]["model"])},
  max_tokens: 2048,
  fallbacks: 'default',
  output_config: {{ effort: 'low', format: {{ type: 'json_schema', schema: {json.dumps(LLM_SCHEMA)} }} }},
  messages: [{{ role: 'user', content: {json.dumps(pre)} + JSON.stringify(r) + {json.dumps(post)} }}],
}};
return {{ json: {{ ...r, ...d, route_index: ROUTE_INDEX[d.route], llm_request_body: JSON.stringify(llmBody) }} }};
"""


PARSE_CLAUDE = """// Fail closed: anything but a clean APPROVE goes to a human.
const orig = $('Risk rules').item.json;
let final = 'HUMAN_REVIEW', llm_reason = 'LLM unavailable';
try {
  if ($json.stop_reason === 'end_turn') {
    const t = ($json.content || []).find(b => b.type === 'text');
    const o = JSON.parse(t.text);
    final = o.decision === 'APPROVE' ? 'AUTO_APPROVE' : 'HUMAN_REVIEW';
    llm_reason = o.reason;
  } else if ($json.stop_reason) {
    llm_reason = 'stop_reason=' + $json.stop_reason;
  } else if ($json.error) {
    llm_reason = ('LLM error: ' + JSON.stringify($json.error)).slice(0, 200);
  }
} catch (e) { llm_reason = 'parse error'; }
return { json: { case_id: orig.case_id, route: orig.route, reason: orig.reason, final, llm_reason } };
"""


def code_node(name, code, pos):
    return {"parameters": {"mode": "runOnceForEachItem", "jsCode": code},
            "name": name, "type": "n8n-nodes-base.code", "typeVersion": 2, "position": pos,
            "id": name.lower().replace(" ", "-")}


def build() -> dict:
    final = lambda v: (f"return {{ json: {{ case_id: $json.case_id, route: $json.route, "
                       f"reason: $json.reason, final: '{v}' }} }};")
    nodes = [
        {"parameters": {"httpMethod": "POST", "path": "approval-router",
                        "responseMode": "responseNode", "options": {}},
         "name": "Approval request", "type": "n8n-nodes-base.webhook", "typeVersion": 2,
         "position": [0, 300], "id": "webhook", "webhookId": "flowlens-approval-router"},
        code_node("Risk rules", rules_node_code(), [240, 300]),
        {"parameters": {"mode": "expression", "numberOutputs": 3,
                        "output": "={{ $json.route_index }}"},
         "name": "Route", "type": "n8n-nodes-base.switch", "typeVersion": 3,
         "position": [480, 300], "id": "route"},
        code_node("Auto approve", final("AUTO_APPROVE"), [760, 100]),
        {"parameters": {
            "method": "POST", "url": "https://api.anthropic.com/v1/messages",
            "sendHeaders": True,
            "headerParameters": {"parameters": [
                {"name": "x-api-key", "value": "={{ $env.ANTHROPIC_API_KEY }}"},
                {"name": "anthropic-version", "value": "2026-10-21"},
                {"name": "anthropic-beta", "value": "server-side-fallback-2026-07-01"},
                {"name": "content-type", "value": "application/json"}]},
            "sendBody": True, "specifyBody": "json",
            "jsonBody": "={{ $json.llm_request_body }}",
            "options": {"timeout": 120000}},
         "name": "Claude check", "type": "n8n-nodes-base.httpRequest", "typeVersion": 4.2,
         "position": [760, 300], "id": "claude", "onError": "continueRegularOutput"},
        code_node("Parse Claude", PARSE_CLAUDE, [1000, 300]),
        code_node("Human review", final("HUMAN_REVIEW"), [760, 500]),
        {"parameters": {"respondWith": "firstIncomingItem", "options": {}},
         "name": "Respond", "type": "n8n-nodes-base.respondToWebhook", "typeVersion": 1.1,
         "position": [1240, 300], "id": "respond"},
        {"parameters": {"content": (
            "## FlowLens MVP: payment-block release router\n"
            "Low-risk blocks are released automatically, the middle band gets a Claude check, "
            "high-risk blocks and other approval types go to an AP clerk.\n\n"
            "Fails closed: any LLM error or unclear answer routes to a human.\n\n"
            "In production, *Human review* would create a task in the AP work queue."),
            "height": 220, "width": 420},
         "name": "About", "type": "n8n-nodes-base.stickyNote", "typeVersion": 1,
         "position": [0, 0], "id": "about"},
    ]
    link = lambda n: {"node": n, "type": "main", "index": 0}
    connections = {
        "Approval request": {"main": [[link("Risk rules")]]},
        "Risk rules": {"main": [[link("Route")]]},
        "Route": {"main": [[link("Auto approve")], [link("Claude check")], [link("Human review")]]},
        "Claude check": {"main": [[link("Parse Claude")]]},
        "Auto approve": {"main": [[link("Respond")]]},
        "Parse Claude": {"main": [[link("Respond")]]},
        "Human review": {"main": [[link("Respond")]]},
    }
    return {"id": "FlowLensRouter01", "name": "FlowLens - Approval Router", "nodes": nodes,
            "connections": connections, "settings": {"executionOrder": "v1"},
            "active": False, "pinData": {}}


if __name__ == "__main__":
    out = HERE / "approval_router.json"
    out.write_text(json.dumps(build(), indent=2), encoding="utf-8")
    print(f"Wrote {out}")
