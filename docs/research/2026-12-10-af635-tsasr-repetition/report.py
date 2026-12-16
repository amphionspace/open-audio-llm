#!/usr/bin/env python3
"""AF-635: per-arm failure rates. fail = finish_reason length (what the gateway turns into 503)."""
import collections
import json
import sys
from pathlib import Path

exp = Path(sys.argv[1])
for path in sorted(exp.glob("results-*.jsonl")):
    rows = [json.loads(l) for l in open(path)]
    print(f"== {path.stem}")
    groups = collections.defaultdict(list)
    for r in rows:
        groups[(r["arm"], r["lang"], "spliced" if r["spliced"] else "single")].append(r)
        groups[(r["arm"], "all", "all")].append(r)
    print(f"{'arm':20s} {'lang':4s} {'ref':8s} {'n':>5s} {'length':>7s} {'rep8>=4':>8s} {'empty':>6s} {'p50ms':>6s}")
    for key in sorted(groups):
        g = groups[key]
        n = len(g)
        length = sum(r["finish"] == "length" for r in g)
        rep = sum(r["max8"] >= 4 for r in g)
        empty = sum(not r["text"].partition("<asr_text>")[2].strip() for r in g)
        ms = sorted(r["ms"] for r in g)[n // 2]
        print(f"{key[0]:20s} {key[1]:4s} {key[2]:8s} {n:5d} {length:4d} {100*length/n:5.1f}% {rep:4d} {empty:6d} {ms:6.0f}")
