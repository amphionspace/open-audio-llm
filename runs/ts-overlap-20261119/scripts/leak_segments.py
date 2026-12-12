"""tasks/42 root cause: which other-speaker utterances leak into a TS-ASR output, by where they sit relative to the target.

For each target-present sample of a real-conversation TS run (window_utts with speaker/start/duration/text, target_speaker),
every non-target utterance of >= 4 chars is typed by its timing against the target's utterances (0.2 s margin):
before (solo, before the target's first utterance), between (solo, between two target utterances), after (solo, after
the target's last one), overlap (overlaps a target utterance). It counts as leaked when the share of its characters found
in the prediction (LCS) exceeds the share found in the reference by >= 0.5 (so words shared with the target don't count).
Usage: leak_segments.py LABEL=RUN_DIR [LABEL=RUN_DIR ...]   (same eval set in every run; samples matched by id)
"""
import json
import re
import sys
from collections import Counter

MARGIN = 0.2
norm = lambda t: re.sub(r"[^\w]", "", t.lower())


def lcs(a, b):
    prev = [0] * (len(b) + 1)
    for x in a:
        cur = [0]
        for j, y in enumerate(b, 1):
            cur.append(prev[j - 1] + 1 if x == y else max(prev[j], cur[-1]))
        prev = cur
    return prev[-1]


def segments(meta):
    utts, tgt = meta["window_utts"], meta["target_speaker"]
    spans = [(u["start"], u["start"] + u["duration"]) for u in utts if u["speaker"] == tgt]
    if not spans:
        return []
    first, last = min(s for s, _ in spans), max(e for _, e in spans)
    out = []
    for n, u in enumerate(utts):
        text = norm(u["text"])
        if u["speaker"] == tgt or len(text) < 4:
            continue
        s, e = u["start"], u["start"] + u["duration"]
        if any(s < te + MARGIN and e > ts - MARGIN for ts, te in spans):
            kind = "overlap"
        elif e <= first:
            kind = "before"
        elif s >= last:
            kind = "after"
        else:
            kind = "between"
        out.append((n, kind, text))
    return out


runs = [a.split("=", 1) for a in sys.argv[1:]]
preds = {}
for label, run in runs:
    preds[label] = {}
    for line in open(f"{run}/predictions.jsonl"):
        x = json.loads(line)
        if x.get("reference"):
            preds[label][x["id"]] = (norm(x["reference"]), norm(x["prediction"]))
meta = {}
for line in open(f"{runs[0][1]}/samples.jsonl"):
    x = json.loads(line)
    if x["id"] in preds[runs[0][0]]:
        meta[x["id"]] = x["record"]["metadata"]
ids = sorted(set.intersection(*(set(p) for p in preds.values())) & set(meta))
total, leaked = Counter(), {label: Counter() for label, _ in runs}
for i in ids:
    for n, kind, text in segments(meta[i]):
        total[kind] += 1
        for label, _ in runs:
            ref, hyp = preds[label][i]
            if (lcs(text, hyp) - lcs(text, ref)) / len(text) >= 0.5:
                leaked[label][kind] += 1
kinds = ["before", "between", "after", "overlap"]
print(f"samples {len(ids)}; other-speaker utterances: " + ", ".join(f"{k} {total[k]}" for k in kinds))
print("| model | " + " | ".join(kinds) + " |\n|---|" + "---:|" * len(kinds))
for label, _ in runs:
    print(f"| {label} | " + " | ".join(f"{leaked[label][k]} ({leaked[label][k] / max(total[k], 1):.1%})" for k in kinds) + " |")
