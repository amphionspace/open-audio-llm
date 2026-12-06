#!/usr/bin/env python3
"""Empty-target pool of human non-speech events (laughter, applause, cough, crowd ...) from FSD50K dev, for task 35.

docs/guides/empty-audio.md (user 12-04): laughter / applause / cough and babble / crowd shouts are empty; intelligible words
are text. The recipe never had such empty targets: ts_nonspeech_pool@env-20261101 dropped exactly these labels
(recipe-nonspeech.yaml exclude_labels), and the CE empty rows are MUSAN noise / music, road traffic, babble, far-field.
The extra blank-stratum outputs (task 34 cause-1204) were mostly laughter, fillers, crowd, songs.

Selection (pre-registered 12-05):
  - FSD50K dev, ground-truth split "train" only (FSD50K eval is read by asr_babble_bench; dev "val" left out like env pool);
  - at least one EVENT label and no SPEECH label (speech, singing, whispering: singing alone is transcribed per the spec);
  - licence CC0 or CC-BY (the delivered model is commercial: no CC-BY-NC, and Sampling+ left out);
  - whole clip, or its first MAX_SECONDS when longer.
Rule after the two engines (t35_event_judge.py, Qwen3-ASR-1.7B + FireRedASR2-AED raw answers): a clip has intelligible
words, and stays out, when
  A. both engines write text that agrees (difflib ratio >= 0.6 with spaces removed: FireRed writes English without
     spaces at times) and the longer of the two has 2+ tokens (shouted "Hold on.", "No! No!" are words), or
  B. Qwen tags a language other than Chinese / English and writes 2+ tokens (FireRed only reads zh / en, so agreement
     cannot be checked; e.g. Spanish "Madre mía, cómo me duele la garganta."), or
  C. the clip is on amphiondata-8e's 12-06 review list (review-amphiondata-8e-suspect-ids.txt, 59 clips it read).
  Except: agreeing text made only of laughter syllables (哈 / 呵 / 嘿 / 嘻 / ha / he) stays empty under A -- laughter is
  empty by the spec, and "哈哈哈" on blank audio is the 12.05 output this pool is for. Fillers (呃 / 嗯 / 哎 / 啊) stay out.
12-05 the pre-registered rule was A with 3+ tokens and spaces kept; amphiondata-8e's review of the built pool (12-06)
found 59 empty targets with real words that it let through (42 short agreeing words, 2 long FireRed lines without
spaces, 17 non-zh/en speech), so A was loosened and B, C added before registration. Every other clip is an empty target,
including a lone "haha" from one engine: an event is empty whatever one engine writes on it, and those are the clips the
model must learn to leave empty.

    select   WORK/select.jsonl            (fname, labels, license, duration)
    cut      WORK/clips/events/*.wav + list.jsonl   16 kHz PCM_16 copies for the judge
    build    VERSION_DIR/records_all.jsonl.gz + audio_index_all.jsonl.gz + report.json  (after the judge's merge)

usage: python -I t35_event_pool.py select|cut|build [--version-dir DIR]
"""
import argparse
import collections
import csv
import difflib
import gzip
import json
import re
import sys
from pathlib import Path

DATA = Path("/workspace/data")
FSD = DATA / "datasets/noise_open/fsd50k/extracted"
WORK = DATA / "ts-overlap-20261119/task35-round8/event-pool"
DATASET, VERSION = "ts_nonspeech_pool", "events-fsd50k-20261205"
MAX_SECONDS = 26.0  # same upper bound as the env-20261101 spans
MIN_SECONDS = 0.3
MIN_TOKENS, AGREE = 2, 0.6  # rule A (12-06: 2 tokens, spaces removed)
REVIEW = WORK / "review-amphiondata-8e-suspect-ids.txt"  # rule C
LAUGH = re.compile(r"(?:哈|呵|嘿|嘻|ha|he|hah|heh)+")
EVENT = {"Laughter", "Giggle", "Chuckle_and_chortle", "Applause", "Clapping", "Cheering", "Crowd", "Chatter",
         "Human_group_actions", "Cough", "Sneeze", "Breathing", "Sigh", "Gasp", "Burping_and_eructation",
         "Crying_and_sobbing", "Screaming", "Shout", "Yell", "Finger_snapping", "Respiratory_sounds"}
SPEECH = {"Speech", "Male_speech_and_man_speaking", "Female_speech_and_woman_speaking", "Child_speech_and_kid_speaking",
          "Conversation", "Speech_synthesizer", "Singing", "Male_singing", "Female_singing", "Whispering"}
LICENCES = {"http://creativecommons.org/licenses/by/3.0/": "cc-by-3.0",
            "http://creativecommons.org/publicdomain/zero/1.0/": "cc0-1.0"}


def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(f"{path}.tmp", "wt", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    Path(f"{path}.tmp").rename(path)


def read_jsonl(path):
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def select():
    import soundfile as sf
    info = json.loads((FSD / "FSD50K.metadata/dev_clips_info_FSD50K.json").read_text())
    rows, counts = [], collections.Counter()
    for row in csv.DictReader(open(FSD / "FSD50K.ground_truth/dev.csv")):
        labels = set(row["labels"].split(","))
        if row["split"] != "train" or not labels & EVENT:
            continue
        if labels & SPEECH:
            counts["dropped: speech or singing label"] += 1
            continue
        licence = LICENCES.get(info[row["fname"]]["license"])
        if licence is None:
            counts["dropped: licence " + info[row["fname"]]["license"].rstrip("/").split("/")[-2]] += 1
            continue
        path = FSD / "FSD50K.dev_audio" / f"{row['fname']}.wav"
        meta = sf.info(str(path))
        if meta.duration < MIN_SECONDS:
            counts["dropped: shorter than 0.3 s"] += 1
            continue
        rows.append({"fname": row["fname"], "labels": sorted(labels & EVENT), "license": licence,
                     "sample_rate": meta.samplerate, "channels": meta.channels, "num_frames": meta.frames,
                     "duration": meta.duration})
        counts["kept"] += 1
    write_jsonl(WORK / "select.jsonl", rows)
    by_label = collections.Counter(label for row in rows for label in row["labels"])
    print(json.dumps({"counts": counts, "hours": round(sum(min(r["duration"], MAX_SECONDS) for r in rows) / 3600, 2),
                      "labels": by_label.most_common()}, ensure_ascii=False))


def cut():
    import numpy as np
    import soundfile as sf
    from scipy.signal import resample_poly
    out = WORK / "clips/events"
    out.mkdir(parents=True, exist_ok=True)
    listing = []
    for n, row in enumerate(read_jsonl(WORK / "select.jsonl")):
        target = out / f"{n:06d}.wav"
        duration = min(row["duration"], MAX_SECONDS)
        if not target.exists():
            audio, rate = sf.read(str(FSD / "FSD50K.dev_audio" / f"{row['fname']}.wav"), dtype="float32",
                                  frames=int(duration * row["sample_rate"]), always_2d=True)
            mono = audio.mean(axis=1)
            if rate != 16000:
                mono = resample_poly(mono, 16000, rate).astype(np.float32)
            sf.write(str(target), mono, 16000, subtype="PCM_16")
        listing.append({"id": f"{DATASET}:fsd50k-event:{n:06d}", "path": str(target), "duration": duration,
                        "fname": row["fname"]})
    write_jsonl(out / "list.jsonl", listing)
    print("events", len(listing), "clips", round(sum(r["duration"] for r in listing) / 3600, 2), "h")


def norm(text):
    return re.sub(r"[^\w ]", "", (text or "").lower()).strip()


def tokens(text):
    text = norm(text)
    cjk = re.findall(r"[぀-ヿ㐀-鿿가-힯]", text)
    return len(cjk) + len(re.sub(r"[぀-ヿ㐀-鿿가-힯]", " ", text).split())


def intelligible(answer):
    """The rule letter (A / B) when the clip has intelligible words, else None."""
    q, f = norm(answer["qwen3"]), norm(answer["firered"])
    qs, fs = q.replace(" ", ""), f.replace(" ", "")
    if qs and fs and max(tokens(q), tokens(f)) >= MIN_TOKENS and difflib.SequenceMatcher(None, qs, fs).ratio() >= AGREE:
        return None if LAUGH.fullmatch(qs) and LAUGH.fullmatch(fs) else "A"
    if answer.get("qwen3_language") not in (None, "None", "Chinese", "English") and tokens(q) >= MIN_TOKENS:
        return "B"
    return None


def build(version_dir):
    selected = read_jsonl(WORK / "select.jsonl")
    listing = read_jsonl(WORK / "clips/events/list.jsonl")
    answers = {row["id"]: row for row in read_jsonl(WORK / "out/musan-events.jsonl.gz")}
    if len(answers) != len(listing):
        sys.exit(f"judge answered {len(answers)} of {len(listing)} clips; finish the judge first")
    records, index, counts, quarantine = [], [], collections.Counter(), []
    review = {x.strip() for x in open(REVIEW) if x.strip()}
    assert review <= {c["id"] for c in listing}, "review ids not in the clip list"
    for clip, row in zip(listing, selected):
        answer = answers[clip["id"]]
        relative = f"datasets/noise_open/fsd50k/extracted/FSD50K.dev_audio/{row['fname']}.wav"
        cut_id = f"fsd50k:{relative}"
        rule = intelligible(answer) or ("C" if clip["id"] in review else None)
        if rule:
            counts[f"out: rule {rule}"] += 1
            counts["out, on the review list"] += clip["id"] in review
            quarantine.append({**answer, "fname": row["fname"], "labels": row["labels"], "rule": rule})
            continue
        counts["empty: " + ("both engines empty" if not (answer["qwen3"] or answer["firered"]) else "one engine or disagreeing text")] += 1
        records.append({"schema_version": "audio-record/1.0", "id": clip["id"], "task": "asr", "target": "",
                        "language": "en", "labels": {"target_present": False}, "hotwords": [],
                        "audio_slots": [{"name": "primary", "ref": {
                            "dataset_id": DATASET, "version": VERSION, "split": "all", "cut_id": cut_id,
                            "start": 0.0, "duration": round(clip["duration"], 3)}}],
                        "metadata": {"source_dataset": "fsd50k", "source_group": cut_id, "fsd50k_labels": row["labels"],
                                     "license": row["license"]}})
        index.append({"cut_id": cut_id, "root_alias": "aidc_data", "relative_path": relative,
                      "sample_rate": row["sample_rate"], "channels": row["channels"], "num_frames": row["num_frames"],
                      "duration": row["duration"]})
    out = Path(version_dir)
    write_jsonl(out / "records_all.jsonl.gz", records)
    write_jsonl(out / "audio_index_all.jsonl.gz", index)
    write_jsonl(out / "quarantine.jsonl.gz", quarantine)
    report = {"records": len(records), "hours": round(sum(r["audio_slots"][0]["ref"]["duration"] for r in records) / 3600, 2),
              "counts": dict(counts), "labels": collections.Counter(l for r in records for l in r["metadata"]["fsd50k_labels"]).most_common()}
    (out / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=1))
    print(json.dumps(report, ensure_ascii=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=["select", "cut", "build"])
    parser.add_argument("--version-dir", default=str(DATA / f"datasets/{DATASET}/versions/{VERSION}"))
    args = parser.parse_args()
    {"select": select, "cut": cut}.get(args.step, lambda: build(args.version_dir))()


if __name__ == "__main__":
    main()
