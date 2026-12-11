"""Dingqiao number + unrelated-hotword sweep score (feedback-20261210-r7-confgate): per k, whole-number-correct count over
6 utterances x 4 seeds; digits (and an ID card's check letter X, also spoken 叉) extracted after mapping 幺/一/.../零 to 0-9,
compared whole-string with the label.
usage: python3 -I t39_numsweep.py NAME=SWEEP.jsonl ...
"""
import collections
import json
import re
import sys

M = str.maketrans({"幺": "1", "一": "1", "二": "2", "两": "2", "三": "3", "四": "4", "五": "5", "六": "6", "七": "7",
                   "八": "8", "九": "9", "零": "0", "〇": "0", "叉": "X", "x": "X"})


def ok(r):
    return re.sub(r"[^0-9X]", "", r["text"].translate(M)) == r["label"]


ks = (0, 5, 10, 20, 30, 50)
print(f"{'model':10s} " + " ".join(f"k={k:<3d}" for k in ks) + "  total")
for arg in sys.argv[1:]:
    name, path = arg.split("=", 1)
    c, n = collections.Counter(), collections.Counter()
    for r in map(json.loads, open(path)):
        c[r["k"]] += ok(r); n[r["k"]] += 1
    print(f"{name:10s} " + " ".join(f"{c[k]:2d}/{n[k]:<2d}" for k in ks) + f"  {sum(c.values())}/{sum(n.values())}")
