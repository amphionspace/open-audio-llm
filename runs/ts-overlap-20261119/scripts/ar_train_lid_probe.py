"""tasks/32 localization: how much of the stage-2 Arabic CE data is not Arabic speech. S2 tags a third of GigaSpeech
English as Arabic and outputs an Arabic translation; the Arabic sources were cleaned by Qwen3-ASR + whisper forced to
language=ar, which can turn English speech into an Arabic translation that agrees with a translated subtitle. This samples
N records (2-30 s, fixed seed) of each source version stage 2 trained on, sends the audio whole to a served model with
automatic language (the original Qwen3-ASR-1.7B: 96.6% Arabic on ar-asr-test, task 30) and records its language tag and
text next to the record's Arabic text.
usage: ar_train_lid_probe.py URL MODEL N OUT_JSONL [SOURCES_JSON]   (amphion-eval python; SOURCES_JSON = {dataset:
[version dir, file prefix]} for other sources, e.g. another language's train versions)
"""
import base64
import gzip
import io
import json
import random
import sys
from concurrent.futures import ThreadPoolExecutor

import requests
import soundfile as sf

D = "/workspace/data/datasets"
SOURCES = {  # dataset: (version dir, file prefix) as in configs/t32-ce-data.yaml
    "common_voice_ar": ("ar-train-v1-20261128", "cv-ar"), "fleurs_ar": ("ar-train-v1-20261128", "fleurs-ar"),
    "mgb2": ("ar-train-v1-20261128", "mgb2"), "yodas_ar": ("ar-train-v1.1-20261128", "yodas-ar"),
    "masc": ("ar-train-v1-20261128", "masc"), "opendatalab_multilingual": ("ar-train-v1-20261128", "opendatalab-ar"),
    "emilia2": ("ar-train-v1-20261128", "emilia2-ar"),
}


def records(ds, version, prefix):
    base = f"{D}/{ds}/versions/{version}/{prefix}"
    rec = {}
    for line in gzip.open(f"{base}_recordings_train.jsonl.gz", "rt"):
        r = json.loads(line)
        rec[r["id"]] = r
    out = []
    for line in gzip.open(f"{base}_supervisions_train.jsonl.gz", "rt"):
        s = json.loads(line)
        r = rec.get(s["recording_id"])
        if r and 2.0 <= s["duration"] <= 30.0:
            out.append((s, r))
    return out


def wav(s, r):
    x, sr = sf.read(r["sources"][0]["source"], dtype="float32", start=int(s["start"] * r["sampling_rate"]),
                    frames=int(s["duration"] * r["sampling_rate"]))
    buf = io.BytesIO()
    sf.write(buf, x, sr, format="WAV", subtype="PCM_16")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def main():
    url, model, n, out = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
    sources = json.load(open(sys.argv[5])) if len(sys.argv) > 5 else SOURCES
    jobs = []
    for ds, (version, prefix) in sources.items():
        rows = records(ds, version, prefix)
        random.Random(20261130).shuffle(rows)
        jobs += [(ds, s, r) for s, r in rows[:n]]
        print(ds, len(rows), "eligible", flush=True)
    session = requests.Session()

    def one(job):
        ds, s, r = job
        body = {"model": model, "temperature": 0.0, "max_tokens": 512, "seed": 42,
                "messages": [{"role": "system", "content": ""},
                             {"role": "user", "content": [{"type": "input_audio", "input_audio": {"data": wav(s, r), "format": "wav"}}]}]}
        raw = session.post(url.rstrip("/") + "/v1/chat/completions", json=body, timeout=300).json()["choices"][0]["message"]["content"] or ""
        lang = raw.split("<asr_text>", 1)[0].replace("language", "").strip() if "<asr_text>" in raw else ""
        return {"source": ds, "id": s["id"], "duration": s["duration"], "ref": s.get("text"), "lang": lang,
                "text": raw.split("<asr_text>", 1)[-1].strip()}

    with ThreadPoolExecutor(16) as pool, open(out, "w", encoding="utf-8") as f:
        for row in pool.map(one, jobs):
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
