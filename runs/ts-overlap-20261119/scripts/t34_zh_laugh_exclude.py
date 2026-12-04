"""docs/guides/empty-audio.md: a row whose whole transcript is laughter ("哈哈哈", "呵呵", "嘿嘿") is a non-speech event,
which the definition says is not written out; such rows leave training. The Chinese plain-ASR sources of the task 34
recipes are scanned in full, over the rows the recipe can draw (a row with a clean mark must pass it; aishell2 has none).
zh/en/ar/es text has no inline event tags (README "空白的定义"). Each list is written merged with the exclude file the
recipe already applies to that source, so the new file replaces it.

usage: t34_zh_laugh_exclude.py OUT_DIR
"""
import gzip
import json
import os
import re
import sys

D = "/workspace/data/datasets"
SOURCES = [  # (dataset, version, exclude file the recipe already applies or None)
    ("wenetspeech_clean", "train-punc-v1-20261102-final-v6-20261201", "exclude-records-eval-isolation.txt"),
    ("aishell2", "train-punc-v1-20261102-final-v4-20261127", None),
    ("magicdata_ramc", "train-punc-v1-20261102-final-v4-20261127", None),
]
LAUGH = re.compile(r"^(?=.*[哈呵嘿嘻])[哈呵嘿嘻啊]{2,}$")

out = sys.argv[1]
os.makedirs(out, exist_ok=True)
for ds, ver, ex in SOURCES:
    base = f"{D}/{ds}/versions/{ver}"
    old = [line.strip() for line in open(f"{base}/{ex}") if line.strip()] if ex else []
    new = []
    for name in sorted(os.listdir(f"{base}/text")):
        for line in gzip.open(f"{base}/text/{name}", "rt"):
            r = json.loads(line)
            clean = (r.get("custom") or {}).get("clean")
            if clean is not None and not clean.get("pass"):
                continue
            if LAUGH.match(re.sub(r"[^\w]", "", r.get("text") or "")):
                new.append(f"{ds}@{ver}:train:{r['id']}")
    merged = sorted(set(old) | set(new))
    if not merged:
        print(f"{ds}: nothing to exclude")
        continue
    with open(f"{out}/{ds}-exclude.txt", "w") as f:
        f.write("\n".join(merged) + "\n")
    print(f"{ds}: laughter-only {len(new)}, already excluded {len(old)}, written {len(merged)}")
