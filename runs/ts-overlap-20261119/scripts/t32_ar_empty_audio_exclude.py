"""docs/guides/empty-audio.md applied to the Arabic sources of the task 32 recipe (README "第七轮"). A row is speech only
when two engines read it; the Arabic clean pass (consensus-v9) keeps a too-short row (reason too_short) without any
engine reading recorded, so such rows leave training. They are the words round 6 writes over silence: mgb2's 117
too-short rows are 92 x "الله", the round-6 model writes "الله." on 77 blank GigaSpeech segments (README "12-04 哪一轮
开始变差"); emilia2 has 547,579 (ولكن, يعني, فا, ال). common_voice_ar is exempt: CV's own listener votes check its rows,
as for Portuguese (t34_pt_short_two_engine.py). Rows that are only laughter ("ههه") or only an event word ("موسيقى",
"(تصفيق)") are non-speech events the definition leaves empty, so they leave too.
Each list is merged with the exclude file the recipe already applies to that source (the version's train_exclude_records),
so it replaces it. The Arabic TS scene pools drop the records whose target is a dropped row (matched by cut id).

usage: oal-train python -I t32_ar_empty_audio_exclude.py RECIPE_CE_YAML OUT_DIR
"""
import ast
import collections
import gzip
import json
import re
import sys
from pathlib import Path

import yaml

DATA = Path("/workspace/data")
CATALOG = DATA / "registry/catalog"
EXEMPT_SHORT = {"common_voice_ar"}
LAUGH = re.compile(r"^(?:ه{2,}|(?:ها){2,}|(?:هه)+ه?)$")
EVENT_WORDS = {"موسيقى", "تصفيق", "ضحك", "ضحكة", "ضحكات", "صمت", "تصفيق حار", "موسيقى هادئة", "music", "applause",
               "laughter", "laughs", "noise"}
EVENT_TAG = re.compile(r"[\[\(]\s*(?:" + "|".join(sorted(EVENT_WORDS, key=len, reverse=True)) + r")\s*[\]\)]", re.I)


def norm(text):
    return re.sub(r"[^\w\s]", "", text or "").strip().lower()


def clean_mark(record):
    mark = (record.get("custom") or {}).get("clean")
    return ast.literal_eval(mark) if isinstance(mark, str) else mark


def main():
    recipe, out = yaml.safe_load(Path(sys.argv[1]).read_text()), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    entries = {}
    for path in CATALOG.glob("*.yaml"):
        for d in yaml.safe_load(path.read_text()) or []:
            if isinstance(d, dict) and "dataset_id" in d:
                entries[(d["dataset_id"], d["version"])] = d
    rows = [s for s in recipe["train"] if s["dataset_id"] != "ts_scene_pool" and str(s["version"]).startswith("ar-train")]
    sources = {}
    for s in rows:
        key = (s["dataset_id"], s["version"])
        prev = sources.setdefault(key, s.get("exclude_records"))
        assert prev == s.get("exclude_records"), f"{key}: rows of one source apply different exclude files"
    dropped_cuts = set()
    for (ds, ver), old_file in sorted(sources.items()):
        arts = {a["name"]: a for a in entries[(ds, ver)]["artifacts"]}
        registered = arts.get("train_exclude_records")
        if old_file:
            assert registered and Path(old_file) == DATA / registered["relative_path"], f"{ds}: recipe exclude file is not the registered one"
        old = [x.strip() for x in open(old_file) if x.strip()] if old_file else []
        why = collections.Counter()
        new = []
        with gzip.open(DATA / arts["train_supervisions"]["relative_path"], "rt") as fh:
            for line in fh:
                r = json.loads(line)
                mark = clean_mark(r)
                if mark is not None and not mark.get("pass"):
                    continue
                text, n = r.get("text") or "", norm(r.get("text"))
                if mark is not None and mark.get("reason") == "too_short" and ds not in EXEMPT_SHORT:
                    why["too_short"] += 1
                elif LAUGH.match(n.replace(" ", "")):
                    why["laughter"] += 1
                elif n in EVENT_WORDS or EVENT_TAG.search(text):
                    why["event"] += 1
                else:
                    continue
                new.append(f"{ds}@{ver}:train:{r['id']}")
                dropped_cuts |= {f"{ds}:{r['id']}", r["id"]}  # scene cut ids carry the dataset, 1spk source ids do not
        merged = sorted(set(old) | set(new))
        (out / f"{ds}-exclude.txt").write_text("\n".join(merged) + "\n")
        print(f"{ds}@{ver}: dropped {len(new)} {dict(why)}, registered excludes {len(old)}, written {len(merged)}")
    for s in recipe["train"]:
        if s["dataset_id"] != "ts_scene_pool" or not str(s["version"]).startswith("ar-"):
            continue
        name = out / f"ts_scene_pool-{s['version']}-exclude.txt"
        if name.exists():
            continue
        arts = {a["name"]: a for a in entries[("ts_scene_pool", s["version"])]["artifacts"]}
        (records,) = [a for n, a in arts.items() if n.endswith("records") and a["relative_path"].endswith(".jsonl.gz")]
        hit, total = [], 0
        for line in gzip.open(DATA / records["relative_path"], "rt"):
            r = json.loads(line)
            total += 1
            cuts = {slot["ref"].get("cut_id") for slot in r.get("audio_slots", []) if slot.get("purpose") != "enrollment"}
            cuts |= {(r.get("metadata") or {}).get("source_record_id")}
            if r.get("target", "").strip() and len(norm(r["target"]).split()) <= 2 and cuts & dropped_cuts:
                hit.append(r["id"])
        old = [x.strip() for x in open(s["exclude_records"]) if x.strip()] if s.get("exclude_records") else []
        merged = sorted(set(old) | set(hit))
        name.write_text("\n".join(merged) + ("\n" if merged else ""))
        print(f"ts_scene_pool@{s['version']}: {len(hit)} of {total} records target a dropped row, registered {len(old)}")


main()
