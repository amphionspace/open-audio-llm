"""tasks/34: compare target-absent false alarms of two gate runs on one TS suite: per-subset counts, predicted-language mix,
and sample new false alarms. usage (amphion-eval python -I): t34_fa_diff.py NAME_A TAG_A NAME_B TAG_B LANE NEEDLE
  e.g. ts-overlap-t32-noctxr6-s18947 noctxr6-s18947 ts-overlap-t34-pt-ck4848 pt-ck4848 t31gates-core ts-asr-benchmark@v12"""
import collections, glob, json, sys
from amphion_eval.integrations.open_audio_llm import scoring

def find(name, tag, lane, needle):
    hits = []
    for path in sorted(glob.glob(f"/workspace/data/ae-runs/{name}/runs/*/run.json")):
        c = json.load(open(path))["config"]
        served = c.get("served_model") or c.get("tsasr_served_model") or ""
        if served.rsplit("-", 2)[0] == f"{tag}-{lane}" and needle in f"{c.get('eval_set')} {c.get('data_config')}":
            hits.append(path.rsplit("/", 1)[0])
    return hits[-1]

def fa(run):
    out = {}
    for line in open(run + "/predictions.jsonl", encoding="utf-8"):
        p = json.loads(line)
        if p.get("status") != "success" or p.get("task") != "ts_asr":
            continue
        if scoring.presence_text(p.get("reference") or ""):
            continue
        hyp = p.get("prediction") or p.get("hypothesis") or ""
        out[p["id"] if "id" in p else p.get("utterance_id")] = (p["source"], scoring.presence_text(hyp), p.get("predicted_language"), hyp)
    return out

a = fa(find(*sys.argv[1:3], sys.argv[5], sys.argv[6])); b = fa(find(*sys.argv[3:5], sys.argv[5], sys.argv[6]))
print("negatives", len(a), len(b))
fa_a = {k for k, v in a.items() if v[1]}; fa_b = {k for k, v in b.items() if v[1]}
print("FA", len(fa_a), len(fa_b), "new", len(fa_b - fa_a), "fixed", len(fa_a - fa_b))
src = collections.Counter(b[k][0].split("@")[0] for k in fa_b - fa_a); print("new by source", src.most_common(8))
srca = collections.Counter(a[k][0].split("@")[0] for k in fa_a - fa_b); print("fixed by source", srca.most_common(8))
print("lang of FA A", collections.Counter(a[k][2] for k in fa_a).most_common(5))
print("lang of FA B", collections.Counter(b[k][2] for k in fa_b).most_common(5))
for k in list(fa_b - fa_a)[:12]:
    print(" ", b[k][0][:40], b[k][2], repr(b[k][3][:80]))
