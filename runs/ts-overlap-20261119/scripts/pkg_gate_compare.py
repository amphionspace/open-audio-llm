"""tasks/32 (12-05): what the delivery package's optional confidence gate costs and buys, gate on (job_t32_pkg_gate.sh)
against the round-7 gate-off runs of the same suites (and 11.17 for the non-speech counts).
- plain ASR: summary_compare.py rows per (task, language) on asr-benchmark (4 parts merged) and the other native suites;
- rejections: rows with a reference whose output became "no speech" with the gate but had text without it;
- non-speech: t34_nonspeech_gate.py on the GigaSpeech strata, plain and hotword mode (hotword-bench sampled: rows in both);
- hotword suites: pooled CER and recall on the (id, condition) rows present in both runs (hotword-scores.jsonl).
usage: pkg_gate_compare.py GATE_TAG > report.txt
"""
import collections
import json
import os
import subprocess
import sys

E = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
A = "/workspace/data/ae-runs"
C = os.path.join(E, "configs")
STRATA = os.path.join(E, "tasks/34-stage3-llm-portuguese/cause-1204/gigaspeech-test-empty-strata-v1.tsv")
B_PLAIN = "whitebox-merge-v18a-es116inc/runs/run-20261128T184945Z-da779d94"  # 11.17, same stack
B_HOT = "whitebox-merge-v18a-es116inc/runs/run-20261204T083927Z-9ae4e5f7"
NATIVE = ["es-asr", "chime4", "customer-asr", "police", "police-single", "scene-asr", "babble3", "babble4", "babble-es",
          "arasr", "arbab"]
HOTWORD = ["customer-hotwords", "hotword-bench-es", "arhw", "hwb-s1500"]


def run_of(log):
    return json.loads(open(log, encoding="utf-8").read().strip().splitlines()[-1])["output"]


def off_log(s):
    if s.startswith("asrb-p"):
        return f"{C}/eval-noctxr7-s19332-t31gates-asrfull/logs/eval-asrfull.log"
    if s == "hwb-s1500":
        s = "hotword-bench"
    d = "eval-noctxr7-s19332-ar-ar" if s.startswith("ar") else "eval-noctxr7-s19332-d27"
    return f"{C}/{d}/logs/eval-{s}.log"


def preds(run):
    return {(p["id"], p.get("condition")): p for p in map(json.loads, open(f"{run}/predictions.jsonl", encoding="utf-8"))}


def none(p):
    return (p.get("raw_text") or "").startswith("language None") or not (p.get("prediction") or "").strip()


def rejections(on, off, label):
    po, pf = preds(on), preds(off)
    by = collections.Counter()
    for k, p in po.items():
        q = pf.get(k)
        if q and (p.get("reference") or "").strip() and none(p) and not none(q):
            by[p.get("language") or "?"] += 1
    keys = sum(1 for k, p in po.items() if k in pf and (p.get("reference") or "").strip())
    print(f"   rejected rows with a reference ({label}): {sum(by.values())} of {keys}  {dict(by)}")


def compare(names, off, on):
    out = subprocess.run(["python3", "-I", f"{E}/scripts/summary_compare.py", names, off, on], capture_output=True, text=True)
    print(out.stdout.rstrip() or out.stderr[-500:])


def hotword(on, off, label):
    def load(run):
        return {(r["id"], r["condition"]): r for r in map(json.loads, open(f"{run}/hotword-scores.jsonl", encoding="utf-8"))}
    so, sf = load(on), load(off)
    keys = [k for k in so if k in sf]
    for name, rows in (("all", keys),) + tuple((c, [k for k in keys if k[1] == c]) for c in sorted({k[1] for k in keys})):
        t = {w: [sum(s[k].get(f) or 0 for k in rows) for f in ("errors", "units", "hits", "gold_total")] for w, s in (("off", sf), ("on", so))}
        f = lambda v: f"err {100 * v[0] / max(v[1], 1):6.2f}%  recall {100 * v[2] / max(v[3], 1):5.1f}%"
        print(f"   {label:18s} {name:10s} rows {len(rows):6d}  off {f(t['off'])}  |  on {f(t['on'])}")


def main():
    tag = sys.argv[1]
    logs = f"{C}/eval-{tag}/logs"
    on = {s: run_of(f"{logs}/eval-{s}.log") for s in [f"asrb-p{i}" for i in range(1, 5)] + NATIVE + HOTWORD}
    off = {s: run_of(off_log(s)) for s in on}
    print("== plain ASR (asr-benchmark, 4 parts merged) off,on")
    merged = {}
    for i in range(1, 5):
        merged.update(json.load(open(f"{on[f'asrb-p{i}']}/summary.json"))["metrics"])
    path = os.path.join(logs, "asrb-merged-summary.json")
    json.dump({"metrics": merged}, open(path, "w"))
    compare("gate-off,gate-on", os.path.basename(off["asrb-p1"]), path)
    for i in range(1, 5):
        rejections(on[f"asrb-p{i}"], off[f"asrb-p{i}"], f"asr-benchmark part {i}")
    print("== non-speech (GigaSpeech strata): gate on vs gate off, then gate on vs 11.17")
    rel = lambda r: os.path.relpath(r, A)
    for base_p, base_h, name in ((rel(off["asrb-p1"]), rel(off["hwb-s1500"]), "gate off"), (B_PLAIN, B_HOT, "11.17")):
        print(f"-- baseline = {name}")
        out = subprocess.run(["python3", "-I", f"{E}/scripts/t34_nonspeech_gate.py", STRATA, "--plain", rel(on["asrb-p1"]), base_p,
                              "--hotword", rel(on["hwb-s1500"]), base_h], capture_output=True, text=True)
        print(out.stdout.rstrip() or out.stderr[-500:])
    print("== other plain-ASR-server suites off,on")
    for s in NATIVE:
        print(f"-- {s}")
        compare("gate-off,gate-on", os.path.basename(off[s]), os.path.basename(on[s]))
        rejections(on[s], off[s], s)
    print("== hotword suites (rows in both runs)")
    for s in HOTWORD:
        hotword(on[s], off[s], s)


main()
