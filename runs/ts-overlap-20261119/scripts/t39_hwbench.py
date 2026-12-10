"""tasks/39 (README "完成条件"): hotword recall / false alarms / error rate of an arm against n3k on one hotword-bench
family run, paired by utterance (hotword-scores.jsonl), 95% paired bootstrap (2000 draws), per label x condition plus
zh / en / all rollups per condition.
usage: python3 -I t39_hwbench.py BASE_RUN_DIR ARM_RUN_DIR [--name ARM]
"""
import argparse
import collections
import json
from pathlib import Path

import numpy as np

FIELDS = ("hits", "gold_total", "fa", "errors", "units")


def load(run):
    rows = {}
    for line in open(Path(run) / "hotword-scores.jsonl"):
        r = json.loads(line)
        rows[(r["id"], r["condition"])] = (r.get("label", "?"), r.get("chinese"), r["hits"], r["gold_total"],
                                           sum(r.get("false_alarms", {}).values()), r["errors"], r["units"])
    return rows


def summarize(pairs, n=2000):
    """pairs: list of (base, arm) dicts. Returns base/arm values and paired-bootstrap 95% CI of arm - base.
    Resampling = multinomial utterance weights, so each draw is one matrix product."""
    X = np.array([[p[i][f] for i in (0, 1) for f in FIELDS] for p in pairs], dtype=float)  # base fields, arm fields
    rng = np.random.default_rng(0)
    m = len(pairs)
    W = np.concatenate([rng.multinomial(m, np.full(m, 1 / m), size=min(50, n - k)) for k in range(0, n, 50)])
    S = W @ X  # draws x 10 column sums
    full = X.sum(0)
    k = len(FIELDS)
    col = {f: j for j, f in enumerate(FIELDS)}

    def stats(T):
        b, a = T[..., :k], T[..., k:]
        r = lambda t, u, v: 100 * t[..., col[u]] / np.maximum(1, t[..., col[v]])
        return {"recall": (r(b, "hits", "gold_total"), r(a, "hits", "gold_total")),
                "cer": (r(b, "errors", "units"), r(a, "errors", "units")),
                "fa": (b[..., col["fa"]], a[..., col["fa"]])}

    point, draws = stats(full), stats(S)
    out = {}
    for key in ("recall", "cer", "fa"):
        b, a = point[key]
        d = np.sort(draws[key][1] - draws[key][0])
        lo, hi = d[int(0.025 * n)], d[int(0.975 * n) - 1]
        if key == "fa":
            b, a, lo, hi = int(b), int(a), int(lo), int(hi)
        out[key] = (b, a, a - b, lo, hi)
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
