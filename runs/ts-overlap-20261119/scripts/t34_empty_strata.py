"""tasks/34 README "空白的定义不统一（12-04）": what the 5,446 GigaSpeech test segments with an empty reference hold, and
which of them the models output on, from existing asrfull predictions (no GPU, no listening).

Stratum "speech": at least two of 11.17, the round's start and the official Qwen3-ASR-1.7B write 3+ words there and two
of those texts agree (difflib ratio >= 0.6) -- intelligible words the reference leaves out (songs, quoted clips, read
passages). Stratum "blank": everything else -- silence, noise, music, laughter, crowd sounds, or a lone short word. The
final model is not used to build the strata, so its counts are not circular.
Then: the segments the final outputs on where 11.17 judged "no speech" (the 533), by stratum, language and text; and the
text-side counterpart, rows of zh/en/pt training text that are a lone filler or laughter.

With --write FILE, also writes the strata as "<segment id>\t<speech|blank>" lines (frozen; the non-speech gate reads it).

usage: t34_empty_strata.py [--write FILE]
"""
import collections
import difflib
import gzip
import itertools
import json
import re
import sys

R = "/workspace/data/ae-runs"
RUNS = {
    "11.17": "whitebox-merge-v18a-es116inc/runs/run-20261128T184945Z-da779d94",
    "start": "ts-overlap-t32-noctxr6-s18947/runs/run-20261203T034815Z-8306e808",
    "final": "ts-overlap-t34-pt-s19393/runs/run-20261203T210714Z-dee8ee01",
    "qwen3-1.7b": "qwen3-asr-1.7b/runs/run-20261113T143824Z-d73b632c",
}
MIN_WORDS, AGREE = 3, 0.6
D = "/workspace/data/datasets"
TEXT = [  # (name, records file, rows scanned at most)
    ("magicdata_ramc", f"{D}/magicdata_ramc/versions/train-punc-v1-20261102-final-v4-20261127/text/train_supervisions_punc_0.jsonl.gz", None),
    ("wenetspeech_clean", f"{D}/wenetspeech_clean/versions/train-punc-v1-20261102-final-v6-20261201/text/train_supervisions_punc_0.jsonl.gz", 1_500_000),
    ("aishell2", f"{D}/aishell2/versions/train-punc-v1-20261102-final-v4-20261127/text/train_supervisions_punc_0.jsonl.gz", None),
    ("gigaspeech XL", f"{D}/gigaspeech/versions/train-punc-v1-20261102/gigaspeech_supervisions_XL_punc.jsonl.gz", 600_000),
]
ZH_LAUGH = re.compile(r"^[哈呵嘿嘻]+$")
ZH_FILL = re.compile(r"^(?:[嗯啊哦噢呃唉诶欸哎对是]|是的|好的)+$")
EN_FILL = re.compile(r"^(?:um+|uh+|hmm+|mm+|yeah|yes|okay|ok|oh|ah|right|uh huh|mhm|ha|haha|hahaha)$")


def norm(text):
    return re.sub(r"[^\w ]", "", (text or "").lower()).strip()


def judged_none(p):
    return (p.get("raw_text") or "").startswith("language None") or not (p.get("prediction") or "").strip()


def empties(run):
    return {p["id"]: p for p in map(json.loads, open(f"{R}/{run}/predictions.jsonl"))
            if p["id"].startswith("gigaspeech@icefall-20260908:test:") and not (p.get("reference") or "").strip()}


P = {k: empties(r) for k, r in RUNS.items()}
ids = set.intersection(*(set(d) for d in P.values()))


def out(k, i):
    return "" if judged_none(P[k][i]) else norm(P[k][i]["prediction"])


stratum = {}
for i in ids:
    texts = [t for t in (out("11.17", i), out("start", i), out("qwen3-1.7b", i)) if len(t.split()) >= MIN_WORDS]
    agree = any(difflib.SequenceMatcher(None, a, b).ratio() >= AGREE for x, a in enumerate(texts) for b in texts[x + 1:])
    stratum[i] = "speech" if agree else "blank"
if "--write" in sys.argv:
    with open(sys.argv[sys.argv.index("--write") + 1], "w") as f:
        f.writelines(f"{i}\t{stratum[i]}\n" for i in sorted(ids))
print(f"== {len(ids)} empty-reference segments: {dict(collections.Counter(stratum.values()))}")
for k in RUNS:
    c = collections.Counter(stratum[i] for i in ids if out(k, i))
    print(f"{k:11s} outputs {sum(c.values()):5d}  speech {c['speech']:4d}  blank {c['blank']:5d}")

extra = [i for i in ids if out("final", i) and not out("11.17", i)]
print(f"\n== final outputs where 11.17 said no speech: {len(extra)}, by stratum "
      f"{dict(collections.Counter(stratum[i] for i in extra))}")
by_lang = collections.defaultdict(collections.Counter)
for i in extra:
    by_lang[P["final"][i].get("predicted_language")][out("final", i)[:60]] += 1
for lang, c in sorted(by_lang.items(), key=lambda kv: -sum(kv[1].values())):
    short = sum(v for t, v in c.items() if len(t.split()) <= 2)
    print(f"{lang}: {sum(c.values())} (<=2 words {short})  {c.most_common(12)}")

print("\n== training text: rows that are a lone filler or laughter (clean-passed rows)")
for name, path, cap in TEXT:
    n = laugh = fill = 0
    top = collections.Counter()
    for line in itertools.islice(gzip.open(path, "rt"), cap):
        r = json.loads(line)
        clean = (r.get("custom") or {}).get("clean")
        if clean is not None and not clean.get("pass"):
            continue
        t = norm(r["target"] if "target" in r else r.get("text"))
        if not t:
            continue
        n += 1
        s = t.replace(" ", "")
        if ZH_LAUGH.match(s):
            laugh += 1
            top[s] += 1
        elif ZH_FILL.match(s) or EN_FILL.match(t):
            fill += 1
            top[t] += 1
    print(f"{name}: rows {n}  laugh-only {laugh}  filler-only {fill} ({100 * fill / max(n, 1):.2f}%)  {top.most_common(6)}")
