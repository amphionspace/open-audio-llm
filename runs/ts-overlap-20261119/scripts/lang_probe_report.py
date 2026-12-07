"""tasks/32 white-box (12-05): read lang_logprob_probe.py outputs and answer two questions.

1. Did "language None" lose probability across the board on the blank stratum (a calibration shift), or did Arabic take
   mass only on some clips? Per model and stratum: greedy output rate, median / mean P(None) at the language position,
   argmax-language counts, mean P(Arabic).
2. Can a decision rule on the language position undo it without hurting speech? Rule: answer None when
   P(None) >= tau. Reported per tau: blank outputs (gate: <= 11.17's greedy count), speech-stratum outputs (768 clips with
   no reference but audible speech) and misses on non-empty GigaSpeech clips (ref_speech). Also the existing confidence
   gate's statistic (mean log-prob of the first 16 text tokens) at the same blank count, for comparison.
P(x) at the language position = exp(top-20 log-prob of " x"); a language outside the top 20 counts as 0.
usage: lang_probe_report.py BASELINE=probe.jsonl NAME=probe.jsonl ...   (first argument = the reference operating point)
"""
import json
import math
import statistics
import sys
from collections import Counter

LANGS = ("None", "English", "Chinese", "Arabic", "Spanish")


def load(path):
    rows = []
    for line in open(path, encoding="utf-8"):
        r = json.loads(line)
        steps = r["steps"]
        if not steps or steps[0]["token"] != "language":
            # text without the "language X<asr_text>" prefix (1 of 7,446 for 11.17): an output, language unknown
            rows.append({"id": r["id"], "stratum": r["stratum"], "lang": "?", "p": dict.fromkeys(LANGS, 0.0),
                         "out": bool(r["text"].strip()), "conf": 0.0})
            continue
        top = steps[1]["top"]
        p = {lang: math.exp(top.get(" " + lang, -1e9)) for lang in LANGS}
        text = r["text"].split("<asr_text>", 1)[-1].strip()
        # text tokens = those after "<asr_text>"
        k = next((i for i, s in enumerate(steps) if s["token"] == "<asr_text>"), len(steps))
        lps = [s["logprob"] for s in steps[k + 1:k + 17]]
        rows.append({"id": r["id"], "stratum": r["stratum"], "lang": steps[1]["token"].strip(), "p": p,
                     "out": bool(text), "conf": sum(lps) / len(lps) if lps else 0.0})
    return rows


def summary(name, rows):
    print(f"== {name}")
    for stratum in ("blank", "speech", "ref_speech"):
        rs = [r for r in rows if r["stratum"] == stratum]
        pn = [r["p"]["None"] for r in rs]
        langs = Counter(r["lang"] for r in rs if r["out"])
        print(f"  {stratum:10s} n={len(rs):5d} output {sum(r['out'] for r in rs):5d}  P(None) median {statistics.median(pn):.3f}"
              f" mean {statistics.mean(pn):.3f}  mean P(Arabic) {statistics.mean(r['p']['Arabic'] for r in rs):.4f}  by lang {dict(langs)}")


def rule(name, rows, target):
    by = {s: [r for r in rows if r["stratum"] == s] for s in ("blank", "speech", "ref_speech")}

    def apply(keep):
        return {s: sum(1 for r in rs if r["out"] and keep(r)) for s, rs in by.items()}

    print(f"-- {name}: answer None when P(None) >= tau (greedy = no rule); target blank <= {target}")
    g = apply(lambda r: True)
    print(f"   greedy     blank {g['blank']:4d}  speech {g['speech']:4d}/{len(by['speech'])}  ref_speech misses {len(by['ref_speech']) - g['ref_speech']}")
    for tau in (0.5, 0.3, 0.2, 0.1, 0.05, 0.02, 0.01):
        c = apply(lambda r: r["p"]["None"] < tau)
        mark = " <= target" if c["blank"] <= target else ""
        print(f"   tau {tau:<5}  blank {c['blank']:4d}  speech {c['speech']:4d}  ref_speech misses {len(by['ref_speech']) - c['ref_speech']}"
              f"  arabic left {sum(1 for r in by['blank'] if r['out'] and r['p']['None'] < tau and r['lang'] == 'Arabic')}{mark}")
    # the confidence gate's statistic, thresholded so the blank count meets the target
    outs = sorted((r["conf"] for r in by["blank"] if r["out"]), reverse=True)
    if len(outs) > target:
        th = outs[target]
        c = apply(lambda r: r["conf"] > th)
        print(f"   first-16 mean logprob > {th:.3f}: blank {c['blank']:4d}  speech {c['speech']:4d}"
              f"  ref_speech misses {len(by['ref_speech']) - c['ref_speech']}")


def main():
    models = [a.split("=", 1) for a in sys.argv[1:]]
    data = {n: load(p) for n, p in models}
    for n, rows in data.items():
        summary(n, rows)
    base = models[0][0]
    target = sum(r["out"] for r in data[base] if r["stratum"] == "blank")
    for n, rows in data.items():
        if n != base:
            rule(n, rows, target)
    # paired view on the blank stratum: where did each model's Arabic outputs sit in the baseline?
    b = {r["id"]: r for r in data[base]}
    for n, rows in data.items():
        if n == base:
            continue
        ar = [r for r in rows if r["stratum"] == "blank" and r["out"] and r["lang"] == "Arabic"]
        if ar:
            pn = [b[r["id"]]["p"]["None"] for r in ar]
            print(f"-- {n}: {len(ar)} Arabic blank outputs; baseline there: output {sum(b[r['id']]['out'] for r in ar)},"
                  f" baseline P(None) median {statistics.median(pn):.3f}; own P(None) median {statistics.median(r['p']['None'] for r in ar):.3f}")


if __name__ == "__main__":
    main()
