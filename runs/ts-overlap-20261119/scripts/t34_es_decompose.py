"""tasks/34: Spanish plain ASR WER (es-asr-test, 3 sets pooled, summary.json as the gate counts it) and how much of the change
vs a base run sits on rows the candidate tagged non-Spanish. usage: es_decompose.py AESRC BASE_RUN NAME=RUN ..."""
import json, sys
sys.path.insert(0, sys.argv[1])
from amphion_eval.integrations.open_audio_llm import scoring

def rows(d):
    out = {}
    for l in open(d + "/predictions.jsonl", encoding="utf-8"):
        p = json.loads(l)
        if p.get("status") != "success" or p.get("task") != "asr" or not scoring.presence_text(p.get("reference") or ""):
            continue
        c = scoring.row_counts(p, scoring.variety(p["language"]))
        out[p["id"]] = (c["errors"], c["reference_units"], p.get("predicted_language"), p["source"].split("@")[0])
    return out

def gate(d):
    m = json.load(open(d + "/summary.json"))["metrics"]
    return 100 * sum(v["errors"] for k, v in m.items() if "/asr/" in k) / sum(v["reference_units"] for k, v in m.items() if "/asr/" in k)

base = rows(sys.argv[2]); print(f"base gate WER {gate(sys.argv[2]):.3f}")
for arg in sys.argv[3:]:
    name, d = arg.split("="); c = rows(d); ids = [i for i in base if i in c]
    ref = sum(base[i][1] for i in ids)
    other = [i for i in ids if c[i][2] != "Spanish"]
    d_all = sum(c[i][0] - base[i][0] for i in ids); d_other = sum(c[i][0] - base[i][0] for i in other)
    by_src = {}
    for i in ids:
        s = c[i][3]; e = by_src.setdefault(s, [0, 0, 0]); e[0] += base[i][0]; e[1] += c[i][0]; e[2] += base[i][1]
    print(f"{name}: gate WER {gate(d):.3f}; paired diff {100 * d_all / ref:+.3f}, of which rows tagged non-Spanish ({len(other)}) {100 * d_other / ref:+.3f}")
    print("   by source:", {s: (round(100 * a / r, 2), round(100 * b / r, 2)) for s, (a, b, r) in by_src.items()})
