#!/usr/bin/env python3
"""AF-635: replay the fixed sample with controlled reference edits, N times each, optional background load."""
import argparse
import io
import json
import random
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).parent))
from run import call  # noqa: E402

SR, LIMIT = 16000, 80000


def wav_bytes(pcm):
    buf = io.BytesIO()
    sf.write(buf, pcm, SR, format="WAV", subtype="PCM_16")
    return buf.getvalue()


def pad(x, tail=None):
    out = np.zeros(LIMIT, np.int16) if tail is None else tail.copy()
    out[:len(x)] = x[:LIMIT]
    return out


def variants(sample):
    src, _ = sf.read(sample / "source-audio.wav", dtype="int16")
    failed, _ = sf.read(sample / "registration-reference.wav", dtype="int16")
    n = len(np.trim_zeros(failed, "b"))
    spliced = failed[:n]
    rng = np.random.default_rng(635)
    dither = np.clip(np.round(rng.normal(0, 10, LIMIT)), -32768, 32767).astype(np.int16)
    natural = np.resize(src[int(3.4 * SR):], LIMIT)  # the recording's own non-speech tail, looped
    body = src[int(0.61 * SR) - 1600:int(3.31 * SR) + 1600]  # second VAD region only (with the 0.1 s pads)
    v = {
        "failed_ref": (failed, src),
        "raw_ref": (src, src),
        "failed_ref_dither_tail": (pad(spliced, dither), src),
        "failed_ref_natural_tail": (pad(spliced, natural), src),
        "body_only_zero_tail": (pad(body), src),
        "raw_ref_zero_after_speech": (pad(src[:int(3.41 * SR)]), src),
    }
    return {k: wav_bytes(np.concatenate([r, t])) for k, (r, t) in v.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("sample", type=Path)
    ap.add_argument("--url", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--repeats", type=int, default=10)
    ap.add_argument("--max-tokens", type=int, default=128)
    ap.add_argument("--load", type=Path, help="exp dir whose manifest wavs are sent concurrently as background load")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    vs = variants(args.sample)
    stop = threading.Event()
    loaders = []
    if args.load:
        wavs = [args.load / json.loads(l)["wav"] for l in open(args.load / "manifest.jsonl")]

        def load():
            rnd = random.Random()
            while not stop.is_set():
                call(args.url, rnd.choice(wavs).read_bytes(), 128)
        pool = ThreadPoolExecutor(12)
        loaders = [pool.submit(load) for _ in range(12)]
    order = [k for _ in range(args.repeats) for k in vs]  # interleaved, like the task's direct test
    with open(args.out, "a") as f:
        for i, k in enumerate(order):
            r = call(args.url, vs[k], args.max_tokens)
            r.update(variant=k, tag=args.tag, i=i, max_tokens=args.max_tokens)
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            f.flush()
    stop.set()
    for x in loaders:
        x.result()
    print("done", args.tag)


if __name__ == "__main__":
    main()
