"""tasks/34 README "原因核查（续，12-04）": two eval-side checks on existing predictions, no GPU.

1. chime4: the utterance sets each model answered "language None" (judged no speech) and their pairwise overlaps, to tell
   a threshold shift on one shared difficulty order (nested sets) from a changed ranking (different sets).
2. GigaSpeech test segments with an empty reference (5,446 in asrfull plain ASR; the same segments x 4 hotword conditions
   in hotword_bench v3): how often each model outputs text there, in which language, and the most common texts.

usage: t34_nonspeech_fa.py   (run paths below are the ones the README cites)
"""
import collections
import json
import re

R = "/workspace/data/ae-runs"
CHIME4 = {
    "11.17": "whitebox-merge-v18a-es116inc/runs/run-20261117T044523Z-0659a8a2",
    "r6-noctx (start)": "ts-overlap-t32-noctxr6-s18947/runs/run-20261203T043433Z-47ca4173",
    "r6-s2": "ts-overlap-t32-s2r6-s18947/runs/run-20261203T050643Z-be9b6888",
    "asrce-s2": "ts-overlap-t32-s2asrce-s14149/runs/run-20261201T124720Z-4543bf1e",
    "ck4848": "ts-overlap-t34-pt-ck4848/runs/run-20261204T014806Z-5930a9a5",
    "ck9696": "ts-overlap-t34-pt-ck9696/runs/run-20261204T014806Z-a00e8382",
    "final": "ts-overlap-t34-pt-s19393/runs/run-20261203T220519Z-64544917",
}
PLAIN = {  # asrfull (t31 gates), English rows with an empty reference
    "11.17": "whitebox-merge-v18a-es116inc/runs/run-20261128T184945Z-da779d94",
    "start": "ts-overlap-t32-noctxr6-s18947/runs/run-20261203T034815Z-8306e808",
    "final": "ts-overlap-t34-pt-s19393/runs/run-20261203T210714Z-dee8ee01",
}
HOTWORD = {  # hotword_bench v3 (d27 hotword-bench), gigaspeech_test rows with an empty reference
    "11.17": "whitebox-merge-v18a-es116inc/runs/run-20261117T043022Z-b7aff370",
    "r6-s2": "ts-overlap-t32-s2r6-s18947/runs/run-20261203T042047Z-f002d6fe",
    "start": "ts-overlap-t32-noctxr6-s18947/runs/run-20261203T034806Z-b49f65a7",
    "final": "ts-overlap-t34-pt-s19393/runs/run-20261203T211937Z-862532d2",
}


def rows(run):
    return [json.loads(line) for line in open(f"{R}/{run}/predictions.jsonl")]


def judged_none(p):
    return (p.get("raw_text") or "").startswith("language None") or not (p.get("prediction") or "").strip()


def norm(text):
    return re.sub(r"[^\w ]", "", text.lower()).strip()


print("== chime4: utterances judged 'no speech' (of 1,320, all with speech); cell = |row ∩ column|")
sets = {k: {p["id"] for p in rows(r) if p.get("status") == "success" and judged_none(p)} for k, r in CHIME4.items()}
names = list(sets)
print(" " * 18 + "".join(f"{n[:12]:>13s}" for n in names))
for a in names:
    print(f"{a[:17]:18s}" + "".join(f"{len(sets[a] & sets[b]):>13d}" for b in names))

print("\n== asrfull plain ASR: output on English empty-reference segments")
for k, r in PLAIN.items():
    empty = [p for p in rows(r) if p["language"] == "English" and not (p.get("reference") or "").strip()]
    out = [p for p in empty if not judged_none(p)]
    lang = collections.Counter(p.get("predicted_language") for p in out)
    pt = collections.Counter(norm(p.get("prediction") or "") for p in out if p.get("predicted_language") == "Portuguese")
    print(f"{k:6s} {len(out)}/{len(empty)}  {dict(lang.most_common(5))}  pt top {pt.most_common(10)}")

print("\n== hotword_bench v3 gigaspeech_test: output on empty-reference segments, by hotword condition")
for k, r in HOTWORD.items():
    empty = [p for p in rows(r) if "gigaspeech_test" in p.get("source", "") and not (p.get("reference") or "").strip()]
    out = [p for p in empty if not judged_none(p)]
    total, hit = collections.Counter(p.get("condition") for p in empty), collections.Counter(p.get("condition") for p in out)
    lang = collections.Counter(p.get("predicted_language") for p in out)
    pt = collections.Counter((p.get("prediction") or "")[:24] for p in out if p.get("predicted_language") == "Portuguese")
    print(f"{k:6s} {len(out)}/{len(empty)} ({100 * len(out) / len(empty):.1f}%)  "
          + " ".join(f"{c} {hit[c]}/{total[c]}" for c in sorted(total)) + f"  {dict(lang.most_common(4))}  pt top {pt.most_common(6)}")
