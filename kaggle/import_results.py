"""Unpack Kaggle result zips into outputs/.

  python kaggle/import_results.py flowlens_results.zip
  python kaggle/import_results.py flowlens_qwen3-14b.zip flowlens_phi-4.zip ...

Accepts the combined zip, per-model zips, or both (later files overwrite earlier ones).
Only agent_runs/, llm_decisions/ and logs/ entries are extracted, and nothing can be
written outside outputs/. Then run:
  python -m src.compare
  python -m src.mvp.replay --llm-dir outputs/llm_decisions --ensemble unanimous
"""
from __future__ import annotations

import sys
import zipfile
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[1]
ALLOWED = ("agent_runs", "llm_decisions", "logs")


def extract(zip_path: str, out: Path) -> int:
    n = 0
    with zipfile.ZipFile(zip_path) as z:
        for info in z.infolist():
            p = PurePosixPath(info.filename)
            if info.is_dir() or not p.parts or p.parts[0] not in ALLOWED or ".." in p.parts:
                continue
            target = (out / Path(*p.parts)).resolve()
            if out not in target.parents:
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(z.read(info))
            n += 1
    return n


def main(paths: list[str]) -> None:
    out = (ROOT / "outputs").resolve()
    for p in paths:
        print(f"{p}: {extract(p, out)} files")
    for d in ALLOWED[:2]:
        if (out / d).exists():
            print(f"  {d}/: {sorted(x.name for x in (out / d).iterdir())}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    main(sys.argv[1:])
