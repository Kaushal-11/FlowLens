"""Config and log loading shared by every module."""
from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]

CASE = "case:concept:name"
ACT = "concept:name"
TS = "time:timestamp"
RES = "org:resource"


@lru_cache
def load_config(path: str | None = None) -> dict:
    with open(path or ROOT / "config.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f)


def out_dir() -> Path:
    d = ROOT / load_config()["outputs"]["dir"]
    d.mkdir(parents=True, exist_ok=True)
    return d


def compile_any(patterns: list[str]) -> re.Pattern:
    return re.compile("|".join(f"(?:{p})" for p in patterns))


def load_log(columns: list[str] | None = None) -> tuple[pd.DataFrame, dict]:
    """Load the event log, drop cases with out-of-range timestamps.

    Returns the dataframe (sorted by case, timestamp) and a dict of load stats
    so every number downstream can say what it was computed on.
    """
    cfg = load_config()["data"]
    path = ROOT / cfg["parquet"]
    if not path.exists():
        raise FileNotFoundError(f"{path} missing - run: python data/download.py")
    df = pd.read_parquet(path, columns=columns)
    raw_events, raw_cases = len(df), df[CASE].nunique()

    lo = pd.Timestamp(cfg["date_min"], tz="UTC")
    hi = pd.Timestamp(cfg["date_max"], tz="UTC")
    bad = df.loc[(df[TS] < lo) | (df[TS] >= hi), CASE].unique()
    df = df[~df[CASE].isin(bad)]

    for col in (CASE, ACT, RES):
        if col in df.columns:
            df[col] = df[col].astype("category")
    df = df.sort_values([CASE, TS], kind="stable").reset_index(drop=True)

    stats = {
        "raw_events": int(raw_events),
        "raw_cases": int(raw_cases),
        "dropped_cases_bad_timestamp": int(len(bad)),
        "events": int(len(df)),
        "cases": int(df[CASE].nunique()),
        "activities": int(df[ACT].nunique()),
        "resources": int(df[RES].nunique()) if RES in df.columns else None,
        "start": str(df[TS].min()),
        "end": str(df[TS].max()),
    }
    return df, stats


def is_manual(df: pd.DataFrame, cfg: dict | None = None) -> pd.Series:
    """True for events performed by a person (not batch/system)."""
    cfg = cfg or load_config()
    sys_re = compile_any(cfg["touchpoints"]["system_resource_patterns"])
    res = df[RES].astype(str)
    cats = pd.Series(res.unique())
    manual_map = dict(zip(cats, ~cats.str.contains(sys_re)))
    return res.map(manual_map).astype(bool)
