"""tasks/34 (README "中途两点补测"): on CHiME-4 et05 real (1,320 noisy English utterances, all with speech), how many rows
each model answered "language None<asr_text>" (judged no speech), per recording environment, with the suite's WER and
miss rate from summary.json. Runs are the chime4 data-config runs whose served model starts with TAG- (newest wins).
usage: t34_chime4_none.py NAME:TAG ...   (e.g. ts-overlap-t34-pt-ck4848:pt-ck4848-d27s)
"""
import collections
import glob
import json
import sys

ENVS = ("BUS", "STR", "CAF", "PED")  # CHiME-4 utterance ids end in the environment
for name, tag in (a.split(":") for a in sys.argv[1:]):
    run = None
    for path in sorted(glob.glob(f"/workspace/data/ae-runs/{name}/runs/*/run.json")):
        c = json.load(open(path))["config"]
        served = c.get("served_model") or c.get("tsasr_served_model") or ""
        if served.startswith(tag + "-") and "chime4" in (c.get("data_config") or ""):
            run = path.rsplit("/", 1)[0]
    rows = [json.loads(line) for line in open(run + "/predictions.jsonl")]
    none = [p for p in rows if p.get("status") == "success" and (p.get("raw_text") or "").startswith("language None")]
    env = collections.Counter(next((e for e in ENVS if p["id"].upper().endswith(e)), "?") for p in none)
    m = next(iter(json.load(open(run + "/summary.json"))["metrics"].values()))
    print(f"{tag:22s} {run.rsplit('/', 1)[1]}  WER {100 * m['error_rate']:5.2f} miss {100 * (m.get('miss_rate') or 0):5.2f}"
          f"  None {len(none)}/{len(rows)}  " + " ".join(f"{e} {env[e]}" for e in ENVS))
