#!/usr/bin/env python3
"""Raw answers of two independent ASR engines on audio clips (copied 12-05 from amphiondata musan-judge-20261204/scripts/musan_judge.py
for task 35's FSD50K event clips: only R (the task-35 work dir) and the "events" kind changed; cut stays MUSAN-only, t35_event_pool.py cut writes the clips).

Original purpose: the MUSAN clips of ts_nonspeech_pool@v1-20261016 (empty-target pool).

Asked by open-audio-llm-23 on 12-04 for its "no one is speaking" rule (oal-clean-teacher docs/guides/empty-audio.md): for
each clip, what Qwen3-ASR-1.7B (base, no language hint) and FireRedASR2-AED (official AED decode settings, as
scripts/context_correction/recipe_v2_indep.yaml) write. No classification here; 23 sets the rule after seeing the counts.

    cut KIND                     clips/<KIND>/<n>.wav (16 kHz PCM_16, cut from the MUSAN file at the record's start and
                                 duration) + clips/<KIND>/list.jsonl {id, path, duration}; skips clips already written
    qwen KIND --ports P [P ...]  answers/<KIND>/qwen3.jsonl (appends; skips ids already answered)
    firered KIND --shard I --shards N [--cpu]  answers/<KIND>/firered-<I>.jsonl (appends; skips ids already answered)
    merge KIND                   out/musan-<KIND>.jsonl.gz {id, duration, qwen3, qwen3_language, firered}, out/report.json
KIND is music or noise (record ids ts_nonspeech_pool:musan-<KIND>:<n>). --limit N takes the first N clips and writes under
test/ instead (smoke test).
"""

import argparse
import base64
import gzip
import io
import json
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

DATA = Path("/workspace/data")
POOL = DATA / "datasets/ts_nonspeech_pool/versions/v1-20261016"
R = Path("/workspace/data/ts-overlap-20261119/task35-round8/event-pool")
QWEN = "Qwen3-ASR-1.7B"  # served name (clean.sh / musan_node.sh)
FIRERED_CODE = "/workspace/model/FireRedASR2S"
FIRERED_MODEL = "/workspace/model/FireRedASR2-AED"
FIRERED_DECODE = {"use_half": False, "beam_size": 3, "nbest": 1, "decode_max_len": 0, "softmax_smoothing": 1.25,
                  "aed_length_penalty": 0.6, "eos_penalty": 1.0, "return_timestamp": False}
BATCH = 32


def read_jsonl(path):
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def clips(kind, limit):
    rows = read_jsonl(R / f"clips/{kind}/list.jsonl")
    return rows[:limit] if limit else rows


def answers_dir(kind, limit):
    path = R / ("test" if limit else "") / f"answers/{kind}"
    path.mkdir(parents=True, exist_ok=True)
    return path


def done_ids(path):
    return {row["id"] for row in read_jsonl(path)} if path.exists() else set()


def cut(kind):
    import soundfile as sf

    index = {row["cut_id"]: row for row in read_jsonl(POOL / "audio_index_all.jsonl.gz")}
    prefix = f"ts_nonspeech_pool:musan-{kind}:"
    out = R / f"clips/{kind}"
    out.mkdir(parents=True, exist_ok=True)
    listing = []
    for record in read_jsonl(POOL / "records_all.jsonl.gz"):
        if not record["id"].startswith(prefix):
            continue
        ref = record["audio_slots"][0]["ref"]
        source = index[ref["cut_id"]]
        path = out / f"{record['id'].rsplit(':', 1)[1]}.wav"
        if not path.exists():
            rate = source["sample_rate"]
            start, frames = round(ref["start"] * rate), round(ref["duration"] * rate)
            audio, got = sf.read(DATA / source["relative_path"], start=start, frames=frames, dtype="int16")
            # a clip that ends at the end of its file can come out a few samples short of the rounded duration
            assert got == 16000 and audio.ndim == 1 and 0 <= frames - len(audio) <= 16, (record["id"], got, audio.shape, frames)
            sf.write(f"{path}.tmp.wav", audio, got, subtype="PCM_16")
            Path(f"{path}.tmp.wav").rename(path)
        listing.append({"id": record["id"], "path": str(path), "duration": ref["duration"]})
    with open(out / "list.jsonl.tmp", "w", encoding="utf-8") as stream:
        for row in listing:
            stream.write(json.dumps(row) + "\n")
    (out / "list.jsonl.tmp").rename(out / "list.jsonl")
    print(kind, len(listing), "clips", round(sum(r["duration"] for r in listing) / 3600, 2), "h", flush=True)


def ask(port, path):
    import requests

    body = {"model": QWEN, "temperature": 0, "max_tokens": 512, "messages": [
        {"role": "system", "content": ""},
        {"role": "user", "content": [{"type": "input_audio", "input_audio": {
            "data": base64.b64encode(Path(path).read_bytes()).decode(), "format": "wav"}}]}]}
    response = requests.post(f"http://127.0.0.1:{port}/v1/chat/completions", json=body, timeout=600)
    response.raise_for_status()
    return response.json()["choices"][0]["message"]["content"] or ""


def qwen(kind, ports, workers, limit):
    out = answers_dir(kind, limit) / "qwen3.jsonl"
    done = done_ids(out)
    todo = [row for row in clips(kind, limit) if row["id"] not in done]
    with out.open("a", encoding="utf-8") as stream, ThreadPoolExecutor(workers) as pool:
        port_of = [ports[i % len(ports)] for i in range(len(todo))]
        for row, raw in zip(todo, pool.map(lambda r, p: ask(p, r["path"]), todo, port_of)):
            stream.write(json.dumps({"id": row["id"], "raw": raw}, ensure_ascii=False) + "\n")
            stream.flush()
    print("qwen", kind, "answered", len(todo), flush=True)


def firered(kind, shard, shards, cpu, limit):
    sys.path.insert(0, FIRERED_CODE)
    from fireredasr2s.fireredasr2 import FireRedAsr2, FireRedAsr2Config

    out = answers_dir(kind, limit) / f"firered-{shard}.jsonl"
    # ids answered by any shard file: a run with another shard count (dev box 2, ACP node 4) resumes without redoing them
    done = set().union(*(done_ids(path) for path in answers_dir(kind, limit).glob("firered-*.jsonl")))
    todo = [row for row in clips(kind, limit)[shard::shards] if row["id"] not in done]
    todo.sort(key=lambda row: row["duration"])
    model = FireRedAsr2.from_pretrained("aed", FIRERED_MODEL, FireRedAsr2Config(use_gpu=not cpu, **FIRERED_DECODE))

    def run(batch):
        keys = [row["id"] for row in batch]
        try:
            got = {item["uttid"]: item["text"] for item in model.transcribe(keys, [row["path"] for row in batch])}
        except Exception as exc:  # a failing clip fails the batch; retried one by one below
            got = {}
            if len(batch) == 1:
                return [{"id": keys[0], "status": "error", "error": repr(exc)[:300]}]
        if set(got) == set(keys):
            return [{"id": key, "status": "success", "text": got[key]} for key in keys]
        if len(batch) == 1:  # the runtime drops a clip it fails on instead of raising
            return [{"id": keys[0], "status": "error", "error": "no transcript returned"}]
        return [item for row in batch for item in run([row])]

    with out.open("a", encoding="utf-8") as stream:
        for i in range(0, len(todo), BATCH):
            for item in run(todo[i:i + BATCH]):
                stream.write(json.dumps(item, ensure_ascii=False) + "\n")
            stream.flush()
    print("firered", kind, "shard", shard, "answered", len(todo), flush=True)


def split_qwen(raw):
    """(language tag, text) of a Qwen3-ASR answer "language <X><asr_text><text>"."""
    if "<asr_text>" not in raw:
        return None, raw.strip()
    head, _, text = raw.partition("<asr_text>")
    language = head.strip().removeprefix("language").strip() or None
    return language, text.strip()


def merge(kind, limit):
    base = answers_dir(kind, limit)
    qwen3 = {row["id"]: row["raw"] for row in read_jsonl(base / "qwen3.jsonl")}
    fire = {}
    for path in sorted(base.glob("firered-*.jsonl")):
        for row in read_jsonl(path):
            fire[row["id"]] = row
    rows, counts = [], Counter()
    for clip in clips(kind, limit):
        q, f = qwen3.get(clip["id"]), fire.get(clip["id"])
        if q is None or f is None or f["status"] != "success":
            counts["missing qwen3" if q is None else "missing or failed firered"] += 1
            continue
        language, text = split_qwen(q)
        rows.append({"id": clip["id"], "duration": clip["duration"], "qwen3": text, "qwen3_language": language,
                     "firered": f["text"].strip()})
        counts[("qwen3 text" if text else "qwen3 empty") + " / " + ("firered text" if f["text"].strip() else "firered empty")] += 1
    out_dir = R / ("test" if limit else "") / "out"
    out_dir.mkdir(parents=True, exist_ok=True)
    target = out_dir / f"musan-{kind}.jsonl.gz"
    with gzip.open(f"{target}.tmp", "wt", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    Path(f"{target}.tmp").rename(target)
    report_path = out_dir / "report.json"
    report = json.loads(report_path.read_text()) if report_path.exists() else {}
    report[kind] = {"clips": len(clips(kind, limit)), "rows": len(rows),
                    "hours": round(sum(r["duration"] for r in rows) / 3600, 2), "counts": dict(sorted(counts.items()))}
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=1))
    print(json.dumps({kind: report[kind]}, ensure_ascii=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=["cut", "qwen", "firered", "merge"])
    parser.add_argument("kind", choices=["music", "noise", "events"])
    parser.add_argument("--ports", type=int, nargs="*", default=[18301])
    parser.add_argument("--workers", type=int, default=64)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()
    if args.step == "cut":
        cut(args.kind)
    elif args.step == "qwen":
        qwen(args.kind, args.ports, args.workers, args.limit)
    elif args.step == "firered":
        firered(args.kind, args.shard, args.shards, args.cpu, args.limit)
    else:
        merge(args.kind, args.limit)


if __name__ == "__main__":
    main()
