"""The n8n router (router.js) and the Python router must agree on every request.

  python -m pytest tests/        (needs node on PATH and outputs/replay_results.csv)
"""
import json
import shutil
import subprocess
from pathlib import Path

import pandas as pd
import pytest

from src.mvp.replay import _clean
from src.mvp.router import route, thresholds

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "outputs" / "replay_results.csv"


@pytest.mark.skipif(not shutil.which("node"), reason="node not installed")
@pytest.mark.skipif(not RESULTS.exists(), reason="run python -m src.mvp.replay first")
def test_python_and_js_routers_agree():
    req = pd.read_csv(RESULTS)
    cols = [c for c in req.columns if c not in ("route", "reason", "final", "llm_reason")]
    records = [_clean(r) for r in req[cols].to_dict("records")]
    t = thresholds()
    py = [route(r, t)["route"] for r in records]
    script = ("const {route}=require(process.argv[1]);let s='';process.stdin.on('data',d=>s+=d);"
              "process.stdin.on('end',()=>{const t=" + json.dumps(t) + ";"
              "console.log(JSON.stringify(JSON.parse(s).map(r=>route(r,t).route)))});")
    js = json.loads(subprocess.run(
        ["node", "-e", script, str(ROOT / "n8n" / "router.js")],
        input=json.dumps(records), capture_output=True, text=True, check=True).stdout)
    mismatches = [(i, a, b) for i, (a, b) in enumerate(zip(py, js)) if a != b]
    assert not mismatches, mismatches[:5]


def test_fails_closed_on_garbage():
    assert route({"activity": "Remove Payment Block"})["route"] == "HUMAN_REVIEW"
    assert route({"activity": "Release Purchase Order", "amount_eur": 1})["route"] == "HUMAN_REVIEW"
