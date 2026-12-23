"""Pack what the Kaggle notebook needs into kaggle/flowlens_bundle.zip.

  python kaggle/make_bundle.py

Contents: the agent and router code, the per-model runner, config.yaml, the mining report and KPIs,
and the 340 middle-band invoice requests (without outcome columns). No raw
event log, nothing personal: ~100 KB. Upload it as a private Kaggle dataset.
"""
from __future__ import annotations

import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

FILES = [
    "config.yaml",
    "src/__init__.py", "src/common.py", "src/llm.py", "src/compare.py",
    "src/agent/__init__.py", "src/agent/graph.py", "src/agent/prompts.py",
    "src/agent/scoring.py",
    "src/mvp/__init__.py", "src/mvp/router.py",
    "outputs/mining_report.json", "outputs/kpis.json", "outputs/llm_requests.jsonl",
]


def main() -> Path:
    if not (ROOT / "outputs/llm_requests.jsonl").exists():
        from src.mvp.replay import export_llm_requests
        export_llm_requests()
    missing = [f for f in FILES if not (ROOT / f).exists()]
    if missing:
        sys.exit(f"Missing {missing}. Run python -m src.kpis and python -m src.mining first.")
    out = ROOT / "kaggle" / "flowlens_bundle.zip"
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for f in FILES:
            z.write(ROOT / f, f"flowlens/{f}")
        z.write(ROOT / "kaggle" / "run_model.py", "flowlens/run_model.py")
    print(f"Wrote {out} ({out.stat().st_size / 1024:.0f} KB)")
    return out


if __name__ == "__main__":
    main()
