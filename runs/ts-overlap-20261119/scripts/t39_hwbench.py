"""tasks/39 (README "完成条件"): hotword recall / false alarms / error rate of an arm against n3k on one hotword-bench
family run, paired by utterance (hotword-scores.jsonl), 95% paired bootstrap (2000 draws), per label x condition plus
zh / en / all rollups per condition.
usage: python3 -I t39_hwbench.py BASE_RUN_DIR ARM_RUN_DIR [--name ARM]
"""
import argparse
import collections
import json
import random
from pathlib import Path

FIELDS = ("hits", "gold_total", "fa", "errors", "units")


def load(run):
    rows = {}
    for line in open(Path(run) / "hotword-scores.jsonl"):
        r = json.loads(line)
        rows[(r["id"], r["condition"])] = (r.get("label", "?"), r.get("chinese"), r["hits"], r["gold_total"],
                                           sum(r.get("false_alarms", {}).values()), r["errors"], r["units"])
    return rows


def boot(pairs, stat, n=2000):
    rng = random.Random(0)
    vals = sorted(stat([pairs[rng.randrange(len(pairs))] for _ in pairs]) for _ in range(n))
    return vals[int(0.025 * n)], vals[int(0.975 * n) - 1]


def rate(num, den):
    return lambda ps, i=0: 100 * (sum(p[i][num] for p in ps) / max(1, sum(p[i][den] for p in ps)))


def summarize(pairs):
    """pairs: list of (base, arm) tuples of dicts. Returns base/arm values and diff CIs."""
    out = {}
    for key, num, den in (("recall", "hits", "gold_total"), ("cer", "errors", "units")):
        b, a = rate(num, den)(pairs, 0), rate(num, den)(pairs, 1)
        lo, hi = boot(pairs, lambda ps: rate(num, den)(ps, 1) - rate(num, den)(ps, 0))
        out[key] = (b, a, a - b, lo, hi)
    b, a = sum(p[0]["fa"] for p in pairs), sum(p[1]["fa"] for p in pairs)
    lo, hi = boot(pairs, lambda ps: sum(p[1]["fa"] - p[0]["fa"] for p in ps))
    out["fa"] = (b, a, a - b, lo, hi)
    return out


def sig(lo, hi):
    return "*" if lo > 0 or hi < 0 else " "


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("base"); ap.add_argument("arm"); ap.add_argument("--name", default="arm")
    a = ap.parse_args()
    B, A = load(a.base), load(a.arm)
    keys = sorted(set(B) & set(A))
    print(f"paired utterance-conditions {len(keys)} (base {len(B)}, {a.name} {len(A)})")
    groups = collections.defaultdict(list)
    for k in keys:
        lab, zh = B[k][0], B[k][1]
        p = tuple(dict(zip(FIELDS, x[2:])) for x in (B[k], A[k]))
        groups[(lab, k[1])].append(p)
        groups[(("ALL-zh" if zh else "ALL-en"), k[1])].append(p)
    print(f"{'label':24s} {'cond':15s} {'n':>6s} | recall n3k→{a.name} diff [CI] | FA n3k→{a.name} diff [CI] | CER diff [CI]")
    for (lab, cond) in sorted(groups, key=lambda x: (x[0].startswith("ALL"), x[0], x[1])):
        ps = groups[(lab, cond)]
        s = summarize(ps)
        r, f, c = s["recall"], s["fa"], s["cer"]
        print(f"{lab:24s} {cond:15s} {len(ps):6d} | {r[0]:6.2f}→{r[1]:6.2f} {r[2]:+.2f} [{r[3]:+.2f},{r[4]:+.2f}]{sig(r[3], r[4])}"
              f" | {f[0]:5d}→{f[1]:5d} {f[2]:+d} [{f[3]:+d},{f[4]:+d}]{sig(f[3], f[4])}"
              f" | {c[2]:+.2f} [{c[3]:+.2f},{c[4]:+.2f}]{sig(c[3], c[4])}")


if __name__ == "__main__":
    main()
