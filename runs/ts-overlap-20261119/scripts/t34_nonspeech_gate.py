"""Non-speech output gate (docs/guides/empty-audio.md; tasks/34 README "空白的定义"): on the GigaSpeech test segments with
an empty reference, the share a model outputs text on, judged only on the frozen "blank" stratum and compared with 11.17;
the "speech" stratum (intelligible words the reference leaves out) is reported, not gated.

Plain ASR comes from an asrfull run, hotword mode from a hotword_bench v3 run (gigaspeech_test, all four hotword
conditions pooled, each condition also printed). Both runs of a pair must share the serving stack and scoring version.
Pass = candidate's blank-stratum output count <= the baseline's, per mode.

usage: t34_nonspeech_gate.py STRATA_TSV --plain CAND_RUN BASE_RUN [--hotword CAND_RUN BASE_RUN]
       (runs as paths under /workspace/data/ae-runs, e.g. ts-overlap-t34-pt-s19393/runs/run-...)
"""
import collections
import json
import sys

R = "/workspace/data/ae-runs"


def judged_none(p):
    return (p.get("raw_text") or "").startswith("language None") or not (p.get("prediction") or "").strip()


def outputs(run, hotword):
    """{(segment, condition): output?} on GigaSpeech test rows with an empty reference."""
    found = {}
    for p in map(json.loads, open(f"{R}/{run}/predictions.jsonl")):
        if (p.get("reference") or "").strip() or p.get("status") != "success":
            continue
        if hotword and "gigaspeech_test" in p.get("source", ""):
            found[(p["sample_id"].rsplit(":", 1)[1], p.get("condition"))] = not judged_none(p)
        elif not hotword and p["id"].startswith("gigaspeech@icefall-20260908:test:"):
            found[(p["id"].rsplit(":", 1)[1], None)] = not judged_none(p)
    return found


def main():
    stratum = {}
    for line in open(sys.argv[1]):
        seg, s = line.rstrip("\n").split("\t")
        stratum[seg.rsplit(":", 1)[1]] = s
    args = sys.argv[2:]
    pairs = {flag: args[args.index(flag) + 1:args.index(flag) + 3] for flag in ("--plain", "--hotword") if flag in args}
    ok = True
    for flag, (cand, base) in pairs.items():
        hotword = flag == "--hotword"
        c, b = outputs(cand, hotword), outputs(base, hotword)
        keys = sorted(set(c) & set(b), key=str)
        missing = len(set(c) ^ set(b))
        print(f"== {'hotword mode' if hotword else 'plain ASR'}: {len(keys)} rows in both runs"
              + (f" ({missing} in only one, left out)" if missing else ""))
        for layer in ("blank", "speech"):
            rows = [k for k in keys if stratum.get(k[0]) == layer]
            nc, nb = sum(c[k] for k in rows), sum(b[k] for k in rows)
            print(f"   {layer:6s} {len(rows):6d} rows  candidate {nc:5d} ({100 * nc / max(len(rows), 1):5.1f}%)  "
                  f"baseline {nb:5d} ({100 * nb / max(len(rows), 1):5.1f}%)" + ("  <- gate" if layer == "blank" else ""))
            if layer == "blank":
                ok &= nc <= nb
                if hotword:
                    by = collections.defaultdict(lambda: [0, 0, 0])
                    for k in rows:
                        by[k[1]][0] += 1
                        by[k[1]][1] += c[k]
                        by[k[1]][2] += b[k]
                    print("          by condition (rows, cand, base): " + "  ".join(f"{k} {v}" for k, v in sorted(by.items())))
    print(f"== gate: {'PASS' if ok else 'FAIL'} (blank-stratum output count not above the baseline in every mode)")
    sys.exit(0 if ok else 1)


main()
