"""tasks/31 output-cap check (job_t31_capcheck.sh): pair each prediction of a capped run (shared/pack-mtp-cap) with the same
id in the model's uncapped gate run (pack-mtp) and report
- runaways: rows that hit the client limit (512) uncapped, and where the capped run stopped them (completion tokens
  next to the cap 48 + 20 x seconds, seconds = the sample's duration);
- normal outputs the cap would cut: rows that stopped by themselves uncapped with more tokens than the cap (must be 0);
- new runaways: rows that stopped by themselves uncapped but run to a length limit capped (a loop the rerun's BF16
  batch-order noise started; shown with their text, the cap or the client limit stops them);
- identical outputs among the rows that stopped by themselves both times (batch-order noise of BF16 serving, the same
  order as a rerun without the cap);
- per set: errors uncapped vs capped, recomputed with the run's scoring module (shared amphion-eval env, v3).
usage: output_cap_report.py NAME=UNCAPPED_RUN:CAPPED_RUN ...   (amphion-eval python -I)"""
import collections, json, sys
from amphion_eval.integrations.open_audio_llm import scoring
from rapidfuzz.distance import Levenshtein

BASE, PER_SEC, CLIENT = 48, 20, 512
LANG = {"Chinese": "zh", "English": "en"}


def load(run):
    dur = {s["id"]: s["record"]["audio_slots"][0]["ref"]["duration"] for s in map(json.loads, open(f"{run}/samples.jsonl"))}
    return {p["id"]: dict(p, duration=dur.get(p["id"])) for p in map(json.loads, open(f"{run}/predictions.jsonl"))}


def errors(p):
    lang = LANG.get(p.get("language"), "en")
    return Levenshtein.distance(scoring.tokens(p.get("reference") or "", lang), scoring.tokens(p.get("prediction") or "", lang)), \
        len(scoring.tokens(p.get("reference") or "", lang))


for arg in sys.argv[1:]:
    name, runs = arg.split("=", 1); a_run, b_run = runs.split(":")
    a, b = load(a_run), load(b_run)
    ids = [i for i in b if i in a and a[i].get("status") == b[i].get("status") == "success"]
    print(f"== {name}: {len(ids)} paired of {len(b)} capped rows (uncapped {a_run.rsplit('/', 1)[-1]}, capped {b_run.rsplit('/', 1)[-1]})")
    run_away = [i for i in ids if a[i]["finish_reason"] == "length"]
    print(f"runaways uncapped (hit {CLIENT}): {len(run_away)}")
    for i in run_away:
        cap = BASE + PER_SEC * a[i]["duration"]
        print(f"  {a[i]['source'].split('/')[0]:42s} {a[i]['duration']:6.1f}s cap {cap:6.0f}  capped: {b[i]['finish_reason']:6s} "
              f"{b[i]['completion_tokens']:4d} tokens  errors {errors(a[i])[0]} -> {errors(b[i])[0]}")
    longer = [i for i in ids if a[i]["finish_reason"] == "stop" and a[i]["completion_tokens"] > BASE + PER_SEC * a[i]["duration"]]
    print(f"normal outputs longer than the cap (would be cut): {len(longer)}")
    new = [i for i in ids if a[i]["finish_reason"] == "stop" and b[i]["finish_reason"] == "length"]
    print(f"new runaways in the capped run: {len(new)}")
    for i in new[:20]:
        print(f"  {i} {a[i]['duration']:.1f}s uncapped {a[i]['completion_tokens']} tokens -> capped {b[i]['completion_tokens']} "
              f"(cap {BASE + PER_SEC * a[i]['duration']:.0f}): {b[i]['raw_text'][:80]!r}")
    both = [i for i in ids if a[i]["finish_reason"] == b[i]["finish_reason"] == "stop"]
    same = sum(a[i]["raw_text"] == b[i]["raw_text"] for i in both)
    print(f"identical outputs where both stopped by themselves: {same}/{len(both)} ({100 * same / max(1, len(both)):.2f}%)")
    acc = collections.defaultdict(lambda: [0, 0, 0])
    for i in ids:
        ea, n = errors(a[i]); eb, _ = errors(b[i]); r = acc[a[i]["source"].split("/")[0]]; r[0] += ea; r[1] += eb; r[2] += n
    for src, (ea, eb, n) in sorted(acc.items()):
        print(f"  {src:42s} errors {ea:6d} -> {eb:6d}  ({100 * ea / n:5.2f} -> {100 * eb / n:5.2f} %, {n} ref units)")
    print()
