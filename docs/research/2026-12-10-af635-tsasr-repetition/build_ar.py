#!/usr/bin/env python3
"""AF-635: Arabic registration-style requests (Common Voice ar test), same reference construction as build.py."""
import gzip
import json
import random
import sys
from pathlib import Path

import subprocess
import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).parent))
from build import LIMIT, SR, analyze, best_reference, pad5  # noqa: E402

M = Path("/workspace/data/datasets/common_voice_ar/versions/ar-eval-v1-20261127/manifests")


def main():
    out = Path(sys.argv[1])
    (out / "wav").mkdir(parents=True, exist_ok=True)
    rng = random.Random(635)
    recs = {r["id"]: r for r in map(json.loads, gzip.open(M / "cv24-ar_recordings_test.jsonl.gz", "rt"))}
    by_spk = {}
    for s in map(json.loads, gzip.open(M / "cv24-ar_supervisions_test.jsonl.gz", "rt")):
        if 3.0 <= s["duration"] <= 9.0:
            by_spk.setdefault(s["speaker"], []).append(s)
    spks = sorted(k for k, v in by_spk.items() if len(v) >= 3)
    rng.shuffle(spks)
    info = {}
    for spk in spks[:70]:
        sups = by_spk[spk]
        rng.shuffle(sups)
        for s in sups[:5]:
            raw = subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", "-i", recs[s["recording_id"]]["sources"][0]["source"],
                                  "-ac", "1", "-ar", str(SR), "-f", "s16le", "-"], check=True, capture_output=True).stdout
            pcm = np.frombuffer(raw, dtype=np.int16).copy()
            a = analyze(pcm)
            if not a["regions"] or a["speech_sec"] < 0.1 or a["level"] < -45 or a["clipped"] > 0.01:
                continue
            sel, spliced = best_reference(pcm, a["regions"])
            info[(spk[:12], s["id"])] = dict(pcm=pcm, sel=sel, spliced=spliced, text=s["text"])
    keys = list(info)
    rows = []
    for key, c in info.items():
        peers = [k for k in keys if k[0] == key[0] and k != key]
        o = info[rng.choice(peers)] if peers else None
        arms = {"self_raw": pad5(c["pcm"]), "self_splice": pad5(c["sel"])}
        if o:
            arms.update(cross_raw=pad5(o["pcm"]), cross_splice=pad5(o["sel"]))
        for arm, ref in arms.items():
            name = f"ar__{key[1]}__{arm}.wav"
            sf.write(out / "wav" / name, np.concatenate([ref, c["pcm"]]), SR, subtype="PCM_16")
            rows.append({"lang": "ar", "spk": key[0], "clip": key[1], "arm": arm, "wav": f"wav/{name}",
                         "spliced": c["spliced"], "target_sec": len(c["pcm"]) / SR, "ref_text": c["text"]})
    with open(out / "manifest.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(len(info), "clips", len(rows), "requests")


if __name__ == "__main__":
    main()
