#!/usr/bin/env python3
"""AF-635: build TS-ASR requests whose references follow audiollm-go@cbe4df5f enrollment screening.

Ports internal/asr/enrollmentvad (Analyze/smooth/Reference/BestReference/FromOnset) and the 5 s zero-padded
reference of targetasr/reference_validation.go. Writes one 16 kHz PCM16 wav per (clip, arm) = ref(5 s) + target.
"""
import json
import random
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
from ten_vad import TenVad

SR, HOP, LIMIT = 16000, 160, 80000
PROB, MAX_GAP, MIN_RUN, PAD = 0.45, 30, 10, SR // 10


def analyze(pcm):
    vad = TenVad(hop_size=HOP, threshold=PROB)
    hops = len(pcm) // HOP
    speech = [vad.process(np.ascontiguousarray(pcm[i * HOP:(i + 1) * HOP]))[0] >= PROB for i in range(hops)]
    runs = []
    i = 0
    while i < hops:
        if not speech[i]:
            i += 1
            continue
        s = i
        while i < hops and speech[i]:
            i += 1
        if runs and s - runs[-1][1] <= MAX_GAP:
            runs[-1][1] = i
        else:
            runs.append([s, i])
    runs = [r for r in runs if r[1] - r[0] >= MIN_RUN]
    regions, speech_samples, energy, clipped = [], 0, 0.0, 0
    for a, b in runs:
        s, e = a * HOP, b * HOP
        seg = pcm[s:e].astype(np.float64)
        energy += float((seg * seg).sum())
        clipped += int((np.abs(pcm[s:e]) >= 32700).sum())
        speech_samples += e - s
        reg = [max(0, s - PAD), min(len(pcm), e + PAD)]
        if regions and reg[0] <= regions[-1][1]:
            regions[-1][1] = reg[1]
        else:
            regions.append(reg)
    level = 20 * np.log10(np.sqrt(energy / speech_samples) / 32768) if speech_samples else -np.inf
    return {"regions": regions, "speech_sec": speech_samples / SR, "level": level,
            "clipped": clipped / max(1, speech_samples)}


def reference(pcm, regions, limit=LIMIT):
    out = []
    n = 0
    for s, e in regions:
        e = min(e, s + limit - n)
        out.append(pcm[s:e])
        n += e - s
        if n >= limit:
            break
    return np.concatenate(out) if out else np.zeros(0, np.int16)


def best_reference(pcm, regions):
    best = max(regions, key=lambda r: r[1] - r[0])
    if best[1] - best[0] >= LIMIT:
        return pcm[best[0]:best[0] + LIMIT], False
    return reference(pcm, regions), len(regions) > 1


def pad5(x, fill="zero", rng=None):
    out = np.zeros(LIMIT, np.int16)
    if fill == "dither":
        out = np.clip(np.round(rng.normal(0, 10, LIMIT)), -32768, 32767).astype(np.int16)
    out[:min(len(x), LIMIT)] = x[:LIMIT]
    return out


def load(path):
    x, sr = sf.read(path, dtype="int16")
    assert sr == SR and x.ndim == 1, path
    return x


def clips_zh(root, rng):
    out = []
    for spk in sorted(Path(root).iterdir()):
        files = sorted(spk.glob("*.wav"))
        singles = [f for f in files if 3.0 <= sf.info(str(f)).duration <= 9.0]
        rng.shuffle(singles)
        for f in singles[:12]:
            out.append((spk.name, f.stem, load(str(f))))
        # Two consecutive utterances joined as recorded: a clip with one natural mid-clip pause.
        for k in range(0, 8, 2):
            a, b = load(str(files[k])), load(str(files[k + 1]))
            if (len(a) + len(b)) / SR <= 12:
                out.append((spk.name, f"{files[k].stem}+{files[k + 1].stem}", np.concatenate([a, b])))
    return out


def clips_en(root, rng):
    out = []
    for spk in sorted(Path(root).iterdir()):
        files = sorted(spk.glob("*/*.flac"))
        ok = [f for f in files if 3.0 <= sf.info(str(f)).duration <= 10.0]
        rng.shuffle(ok)
        for f in ok[:6]:
            out.append((spk.name, f.stem, load(str(f))))
    return out


def main():
    out_dir = Path(sys.argv[1])
    (out_dir / "wav").mkdir(parents=True, exist_ok=True)
    rng = random.Random(635)
    nrng = np.random.default_rng(635)
    clips = [("zh",) + c for c in clips_zh("/workspace/data/datasets/aishell/source/data_aishell-a8fe47fe/wav/test", rng)]
    clips += [("en",) + c for c in clips_en("/workspace/data/datasets/librispeech/source/LibriSpeech-ba0339a1/LibriSpeech/test-clean", rng)]
    info = {}
    for lang, spk, cid, pcm in clips:
        a = analyze(pcm)
        if not a["regions"] or a["speech_sec"] < 0.1 or a["level"] < -45 or a["clipped"] > 0.01:
            continue
        sel, spliced = best_reference(pcm, a["regions"])
        onset = pcm[a["regions"][0][0]:a["regions"][0][0] + LIMIT]
        info[(lang, spk, cid)] = dict(pcm=pcm, sel=sel, spliced=spliced, onset=onset, regions=a["regions"])
    by_spk = {}
    for key in info:
        by_spk.setdefault(key[:2], []).append(key)
    rows = []
    for key, c in info.items():
        lang, spk, cid = key
        peers = [k for k in by_spk[key[:2]] if k != key]
        other = info[rng.choice(peers)] if peers else None
        arms = {
            "self_raw": pad5(c["pcm"]),
            "self_splice": pad5(c["sel"]),
            "self_onset": pad5(c["onset"]),
            "self_splice_dither": pad5(c["sel"], "dither", nrng),
        }
        if other is not None:
            arms["cross_raw"] = pad5(other["pcm"])
            arms["cross_splice"] = pad5(other["sel"])
        target = c["pcm"]
        for arm, ref in arms.items():
            name = f"{lang}__{cid}__{arm}.wav"
            sf.write(out_dir / "wav" / name, np.concatenate([ref, target]), SR, subtype="PCM_16")
            rows.append({"lang": lang, "spk": spk, "clip": cid, "arm": arm, "wav": f"wav/{name}",
                         "target_sec": len(target) / SR, "n_regions": len(c["regions"]),
                         "spliced": c["spliced"], "sel_sec": len(c["sel"]) / SR,
                         "zero_tail_sec": max(0, LIMIT - len(c["sel"])) / SR})
    with open(out_dir / "manifest.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(len(info), "clips", len(rows), "requests")


if __name__ == "__main__":
    main()
