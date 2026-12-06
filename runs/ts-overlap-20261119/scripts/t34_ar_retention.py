"""tasks/34 Arabic retention (README "完成条件", row 阿语保留): one candidate's ar-ar lane runs (launch_t32_gate.sh part ar)
against the start point's (task 32 round-6 no-ctx checkpoint-18947, ae NAME ts-overlap-t32-noctxr6-s18947, TAG
noctxr6-s18947) on the seven Arabic suites.
- Paired bootstrap (2,000 resamples of the rows both runs scored, seed 0) of the corpus error rate, candidate - start,
  as task 32 report-allspk/pboot_np.py does it: per suite, and per hotword prompt condition for the hotword suites.
  Rows whose reference has no speech (target-absent) are left out; their false alarms are not in this gate.
- A row fails when the change is significant and worse by more than 0.5 point (95% interval above 0 and diff > 0.5).
- ar-asr-test: the gate row is CV + FLEURS + MGB-2 (the start's 19.11); the Casablanca dialect suites are printed for
  reference only. Also the share tagged Arabic (gate >= 93%), and how much of the change sits on rows the candidate
  tagged with another language.
usage: t34_ar_retention.py NAME TAG [START_NAME:START_TAG]   (amphion-eval python -I; e.g. ts-overlap-t34-pt-ck4848
pt-ck4848; tasks/35 passes the 12.05 start ts-overlap-t32-noctxr7-s19332:noctxr7-s19332)
"""
import collections
import glob
import json
import sys

import numpy as np
from amphion_eval.integrations.open_audio_llm import scoring

NAME, TAG = sys.argv[1:3]
START = tuple(sys.argv[3].split(":")) if len(sys.argv) > 3 else ("ts-overlap-t32-noctxr6-s18947", "noctxr6-s18947")
SUITES = ["asr/ar-asr-test@", "asr/hotword-bench-ar@", "asr/ts-asr-benchmark-ar@v1", "asr/ts-asr-benchmark-ar@v2",
          "asr/ts-asr-crosslingual-ar@", "asr/ts-asr-hotwords-ar@", "asr/asr-babble-bench-ar@"]
MARGIN = 0.5  # README: significant and > 0.5 point worse fails


def find(name, tag):
    out = {}
    for path in sorted(glob.glob(f"/workspace/data/ae-runs/{name}/runs/*/run.json")):
        config = json.load(open(path))["config"]
        served = config.get("served_model") or config.get("tsasr_served_model") or ""
        if served.rsplit("-", 2)[0] != f"{tag}-ar-ar":
            continue
        for needle in SUITES:
            if needle in (config.get("eval_set") or ""):
                out[needle] = path.rsplit("/", 1)[0]  # last one wins
    return out


def rows(run):
    out, tags = {}, collections.Counter()
    for line in open(run + "/predictions.jsonl", encoding="utf-8"):
        p = json.loads(line)
        if p.get("status") != "success":
            continue
        if p.get("task") == "asr":
            tags[p.get("predicted_language")] += 1
        if not scoring.presence_text(p.get("reference") or ""):
            continue
        c = scoring.row_counts(p, scoring.variety(p["language"]))
        group = p.get("condition") or "all"
        if p["source"].startswith("multilingual_asr_bench@"):
            group = "Casablanca (reference only)"
        elif p["source"].split("@")[0] in ("common_voice_ar", "fleurs_ar", "mgb2"):
            group = "CV+FLEURS+MGB-2"
        out[p["id"]] = (c["errors"], c["reference_units"], group, p.get("predicted_language"))
    return out, tags


def boot(a, b, r, n=2000, chunk=200):
    rng, diffs = np.random.default_rng(0), []
    for _ in range(n // chunk):
        idx = rng.integers(0, len(r), (chunk, len(r)))
        diffs.append(100 * (b[idx].sum(1) - a[idx].sum(1)) / r[idx].sum(1))
    d = np.sort(np.concatenate(diffs))
    return d[int(0.025 * n)], d[int(0.975 * n) - 1]


start, cand = find(*START), find(NAME, TAG)
fails, missing = [], [s for s in SUITES if s not in cand or s not in start]
print(f"== Arabic retention: {TAG} vs start {START[1]} (paired bootstrap, fail = 95% interval > 0 and diff > {MARGIN})")
for needle in SUITES:
    if needle in missing:
        continue
    (sr, _), (cr, tags) = rows(start[needle]), rows(cand[needle])
    for group in sorted({v[2] for v in cr.values()}):
        ids = [i for i in cr if i in sr and cr[i][2] == group]
        a = np.array([sr[i][0] for i in ids], float)
        b = np.array([cr[i][0] for i in ids], float)
        r = np.array([sr[i][1] for i in ids], float)
        diff = 100 * (b.sum() - a.sum()) / r.sum()
        lo, hi = boot(a, b, r)
        bad = lo > 0 and diff > MARGIN and "reference only" not in group
        label = needle.split("/")[1].rstrip("@") + ("" if group == "all" else f" {group}")
        print(f"  {label:42s} n={len(ids):6d} {100 * a.sum() / r.sum():6.2f} -> {100 * b.sum() / r.sum():6.2f} "
              f"diff {diff:+.2f} [{lo:+.2f}, {hi:+.2f}]  {'FAIL' if bad else 'ok'}")
        if bad:
            fails.append(label)
        other = [k for k, i in enumerate(ids) if cr[i][3] not in ("Arabic", None)]
        if other and needle == "asr/ar-asr-test@":
            print(f"    rows tagged non-Arabic: {len(other)}, carrying {100 * (b[other].sum() - a[other].sum()) / r.sum():+.2f} of the diff")
    if needle == "asr/ar-asr-test@":
        n = sum(tags.values())
        share = 100 * tags["Arabic"] / max(n, 1)
        print(f"  ar-asr-test tagged Arabic {tags['Arabic']}/{n} = {share:.2f}% (gate >= 93%); other: "
              + ", ".join(f"{k} {v}" for k, v in tags.most_common(4) if k != "Arabic"))
        if share < 93:
            fails.append("ar tag")
print(f"  missing runs: {', '.join(missing)}" if missing else "  all seven suites present")
print("  verdict:", f"FAIL ({', '.join(fails)})" if fails else "no significant > 0.5 point regression")
