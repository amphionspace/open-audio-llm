"""tasks/31 localization of the scene-asr later-speaker drops (task 29 README): does a long single-speaker opening make
the next speaker get dropped, only in the TS-trained models? A TS request starts with a 5 s enrollment of one voice,
so an encoder that learned "the opening voice is the target" would drop whoever speaks after a long opening monologue
in plain ASR. Per dialogue (>= 30 s, >= 2 speakers, as scene_cut_report.py): opening = time from the first segment's
start until the first segment of a different speaker (S2) starts; S2's turns dropped (< 30% of its characters
matched, scene_asr_drops.py rule), by opening bin. usage: scene_opening_report.py NAME=RUN ...   (python3)"""
import collections, difflib, json, re, sys

chars = lambda s: "".join(re.findall(r"[一-鿿]", s or ""))
BINS = [(0, 3), (3, 6), (6, 10), (10, 1e9)]


def turn_drops(segs, prediction):
    ref, owner = "", []
    for k, x in enumerate(segs): ref += chars(x["text"]); owner += [k] * len(chars(x["text"]))
    got = [0] * len(ref)
    for b in difflib.SequenceMatcher(None, ref, chars(prediction), autojunk=False).get_matching_blocks(): got[b.a:b.a + b.size] = [1] * b.size
    out = []
    for k in range(len(segs)):
        idx = [i for i, o in enumerate(owner) if o == k]
        out.append(sum(got[i] for i in idx) / max(1, len(idx)) < 0.3)
    return out


rows = {}
for arg in sys.argv[1:]:
    name, run = arg.split("=", 1)
    pred = {r["id"]: r.get("prediction") for r in map(json.loads, open(f"{run}/predictions.jsonl"))}
    c = collections.defaultdict(lambda: [0, 0, 0, 0])  # bin -> S2 turns, S2 dropped, S2 first turns, S2 first turn dropped
    for s in map(json.loads, open(f"{run}/samples.jsonl")):
        segs = sorted(s["record"].get("metadata", {}).get("segments") or [], key=lambda x: x["start"])
        if s["record"]["audio_slots"][0]["ref"]["duration"] < 30 or len({x["speaker"] for x in segs}) < 2 or s["id"] not in pred:
            continue
        s1 = segs[0]["speaker"]; k2 = next(k for k, x in enumerate(segs) if x["speaker"] != s1); s2 = segs[k2]["speaker"]
        opening = segs[k2]["start"] - segs[0]["start"]
        b = next(i for i, (lo, hi) in enumerate(BINS) if lo <= opening < hi)
        d = turn_drops(segs, pred[s["id"]])
        r = c[b]
        for k, x in enumerate(segs):
            if x["speaker"] == s2: r[0] += 1; r[1] += d[k]
        r[2] += 1; r[3] += d[k2]
    rows[name] = c
print("S2 = first speaker different from the first one; opening = seconds before S2 starts")
print(f"{'opening':>10s} " + "  ".join(f"{n + ' S2 turns dropped':>26s}  {n + ' S2 first turn':>22s}" for n in rows))
for b, (lo, hi) in enumerate(BINS):
    lab = f"{lo}-{hi:g}s" if hi < 1e9 else f">={lo}s"
    cells = []
    for n, c in rows.items():
        t, dr, f, fd = c[b]; cells.append(f"{dr:4d}/{t:<4d} ({100 * dr / max(1, t):4.1f}%)       {fd:3d}/{f:<3d} ({100 * fd / max(1, f):4.1f}%)")
    print(f"{lab:>10s} " + "  ".join(f"{x:>50s}" for x in cells))
