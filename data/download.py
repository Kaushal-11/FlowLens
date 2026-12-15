"""Download the BPI Challenge 2019 log and convert it to Parquet.

The XES file is ~730 MB. Parsing it with pm4py.read_xes needs many GB of RAM,
so we stream it once with iterparse and write a flat event table to Parquet.
Everything downstream reads data/bpi2019.parquet.

Usage:
    python data/download.py            # download (if needed) + convert
    python data/download.py --convert  # convert an existing XES only
"""
from __future__ import annotations

import argparse
import hashlib
import sys
import urllib.request
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

DATA_DIR = Path(__file__).resolve().parent
XES_PATH = DATA_DIR / "BPI_Challenge_2019.xes"
PARQUET_PATH = DATA_DIR / "bpi2019.parquet"
URL = (
    "https://data.4tu.nl/file/35ed7122-966a-484e-a0e1-749b64e3366d/"
    "864493d1-3a58-47f6-ad6f-27f95f995828"
)
MD5 = "4eb909242351193a61e1c15b9c3cc814"

# Columns we keep. Case attributes get the PM4Py "case:" prefix.
CASE_KEYS = [
    "concept:name", "Purchasing Document", "Item", "Item Type", "Item Category",
    "GR-Based Inv. Verif.", "Goods Receipt", "Source", "Purch. Doc. Category name",
    "Company", "Spend classification text", "Spend area text",
    "Sub spend area text", "Vendor", "Name", "Document Type",
]
EVENT_KEYS = ["concept:name", "org:resource", "User", "time:timestamp",
              "Cumulative net worth (EUR)"]
COLUMNS = [f"case:{k}" for k in CASE_KEYS] + EVENT_KEYS
CHUNK = 200_000


def download() -> None:
    if XES_PATH.exists() and XES_PATH.stat().st_size > 700_000_000:
        print(f"XES already present: {XES_PATH}")
        return
    print(f"Downloading {URL}\n  -> {XES_PATH}")
    tmp = XES_PATH.with_suffix(".part")
    with urllib.request.urlopen(URL) as r, open(tmp, "wb") as f:
        total = int(r.headers.get("Content-Length", 0))
        done = 0
        while chunk := r.read(1 << 20):
            f.write(chunk)
            done += len(chunk)
            if total and done % (50 << 20) < (1 << 20):
                print(f"  {done / total:5.1%}", flush=True)
    tmp.replace(XES_PATH)


def verify() -> None:
    h = hashlib.md5()
    with open(XES_PATH, "rb") as f:
        while chunk := f.read(1 << 22):
            h.update(chunk)
    ok = h.hexdigest() == MD5
    print(f"MD5 {'OK' if ok else 'MISMATCH: ' + h.hexdigest()}")
    if not ok:
        sys.exit(1)


def _local(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def convert() -> None:
    schema = pa.schema(
        [(c, pa.string()) for c in COLUMNS if c not in
         ("time:timestamp", "Cumulative net worth (EUR)")]
        + [("time:timestamp", pa.timestamp("us", tz="UTC")),
           ("Cumulative net worth (EUR)", pa.float64())]
    )
    writer = pq.ParquetWriter(PARQUET_PATH, schema, compression="zstd")
    rows: list[dict] = []
    unknown: Counter = Counter()
    case_attrs: dict = {}
    in_trace = in_event = False
    event: dict = {}
    n_events = n_cases = 0

    def flush() -> None:
        nonlocal rows
        if not rows:
            return
        df = pd.DataFrame(rows, columns=COLUMNS)
        df["time:timestamp"] = pd.to_datetime(df["time:timestamp"], utc=True,
                                              format="ISO8601")
        df["Cumulative net worth (EUR)"] = pd.to_numeric(
            df["Cumulative net worth (EUR)"], errors="coerce")
        writer.write_table(pa.Table.from_pandas(df[schema.names], schema=schema,
                                                preserve_index=False))
        rows = []

    for ev, el in ET.iterparse(XES_PATH, events=("start", "end")):
        tag = _local(el.tag)
        if ev == "start":
            if tag == "trace":
                in_trace, case_attrs = True, {}
            elif tag == "event":
                in_event, event = True, {}
            continue
        # end events
        if tag == "event":
            row = {f"case:{k}": v for k, v in case_attrs.items()}
            row.update(event)
            rows.append(row)
            n_events += 1
            in_event = False
            el.clear()
            if len(rows) >= CHUNK:
                flush()
                print(f"  {n_events:,} events, {n_cases:,} cases", flush=True)
        elif tag == "trace":
            n_cases += 1
            in_trace = False
            el.clear()
        elif in_trace and "key" in el.attrib:
            key, val = el.attrib["key"], el.attrib.get("value")
            if in_event:
                if key in EVENT_KEYS:
                    event[key] = val
                else:
                    unknown[f"event:{key}"] += 1
            else:
                if key in CASE_KEYS:
                    case_attrs[key] = val
                else:
                    unknown[f"case:{key}"] += 1
    flush()
    writer.close()
    print(f"Wrote {PARQUET_PATH}: {n_events:,} events, {n_cases:,} cases")
    if unknown:
        print("Attributes seen but not kept:", dict(unknown.most_common(20)))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--convert", action="store_true", help="skip download")
    args = ap.parse_args()
    if not args.convert:
        download()
        verify()
    convert()
