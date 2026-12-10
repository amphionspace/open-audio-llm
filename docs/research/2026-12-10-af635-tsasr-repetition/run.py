#!/usr/bin/env python3
"""AF-635: send the built requests (deploy-equivalent: 5 s ref + target, temperature 0, max_tokens 128)."""
import argparse
import base64
import collections
import json
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

TS_SYSTEM = "Transcribe only the enrolled speaker. Output nothing if they do not speak."


def call(url, wav, max_tokens):
    body = {"model": "amphionasr-1.7b", "temperature": 0, "max_tokens": max_tokens,
            "messages": [{"role": "system", "content": TS_SYSTEM},
                         {"role": "user", "content": [{"type": "input_audio", "input_audio": {
                             "data": base64.b64encode(wav).decode(), "format": "wav"}}]}]}
    req = urllib.request.Request(url + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t = time.time()
    with urllib.request.urlopen(req, timeout=120) as r:
        res = json.load(r)
    ch = res["choices"][0]
    text = ch["message"]["content"] or ""
    grams = collections.Counter(text[i:i + 8] for i in range(max(0, len(text) - 7)))
    return {"finish": ch["finish_reason"], "tokens": res["usage"]["completion_tokens"], "text": text,
            "max8": max(grams.values(), default=0), "ms": round(1000 * (time.time() - t), 1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("exp", type=Path)
    ap.add_argument("--url", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--concurrency", type=int, default=16)
    ap.add_argument("--max-tokens", type=int, default=128)
    ap.add_argument("--arms", default="")
    args = ap.parse_args()
    rows = [json.loads(l) for l in open(args.exp / "manifest.jsonl")]
    if args.arms:
        keep = set(args.arms.split(","))
        rows = [r for r in rows if r["arm"] in keep]

    def one(r):
        out = call(args.url, (args.exp / r["wav"]).read_bytes(), args.max_tokens)
        return {**r, **out, "tag": args.tag}

    with ThreadPoolExecutor(args.concurrency) as pool, open(args.exp / f"results-{args.tag}.jsonl", "w") as f:
        for res in pool.map(one, rows):
            f.write(json.dumps(res, ensure_ascii=False) + "\n")
    print("done", args.tag, len(rows))


if __name__ == "__main__":
    main()
