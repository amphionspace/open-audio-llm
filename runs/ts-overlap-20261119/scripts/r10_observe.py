"""tasks/39 README "完成条件" observation items (not gates), per model cache under /workspace/data/ae-runs:
GigaSpeech test plain-ASR rows with a reference but empty output; hotword_bench@v3 rows with a reference but empty output
(all and GigaSpeech subset); ts_asr_crosslingual@es rows tagged Portuguese (cross / same enrollment).
Each item is read from the first run of the model that has such rows (the gate run; later reruns ignored) (same counting as tasks/37 cause-gs/empty_by_set.py).
usage: python3 -I r10_observe.py NAME=MODEL_CACHE ..."""
import collections, glob, json, sys

A = "/workspace/data/ae-runs"


def item(p):
    s, t = p["source"], p.get("task")
    ref = bool((p.get("reference") or "").strip()); emp = not (p.get("prediction") or "").strip()
    if s.startswith("gigaspeech@icefall-20260908:test") and t == "asr" and ref:
        return "gigaspeech plain empty", emp
    if s.startswith("hotword_bench@v3-20261020") and ref:
        return ("hotword v3 empty (gigaspeech)" if "gigaspeech" in s else "hotword v3 empty (other)"), emp
    if s.startswith("ts_asr_crosslingual@es"):
        return "crosslingual-es Portuguese (" + ("same" if "same" in s.split(":", 1)[1].split("/")[0] else "cross") + ")", \
            p.get("predicted_language") == "Portuguese"
    return None, None


def model(cache):
    best = {}
    for f in sorted(glob.glob(f"{A}/{cache}/runs/run-*/predictions.jsonl")):
        c = collections.defaultdict(lambda: [0, 0])
        for l in open(f, encoding="utf-8"):
            k, hit = item(json.loads(l))
            if k: c[k][0] += hit; c[k][1] += 1
        for k, v in c.items(): best.setdefault(k, v)
    return best


res = {n: model(c) for n, c in (a.split("=", 1) for a in sys.argv[1:])}
for k in sorted({k for r in res.values() for k in r}):
    print(f"{k:36s} " + "  ".join(f"{n} {r[k][0]}/{r[k][1]}" if k in r else f"{n} -" for n, r in res.items()))
