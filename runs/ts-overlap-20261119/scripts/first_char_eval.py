"""tasks/33: first-character drop on zh_first_char_quiet@eval-v1-20261201 (400 MagicData test sentences x 0/6/12/18/24 dB on
the first character only, labels unchanged). Sends each WAV whole to one served model, as the eval's plain-ASR requests
(empty system prompt, auto language, greedy, max_tokens 512), then scores with amphion-eval's scoring (protocol v6 rules):
per gain level, CER, the share of outputs whose first token is the first character ("kept"), and the share that skip it and
start at the second character ("dropped"); the rest changed the first character into something else.
eval-v2-20261201 (12-01): 205 police-TTS sentences "short word, text" x the same levels; first_char is the first word (1-2
characters), so kept / dropped compare that whole word. FCQ_VERSION picks the version (default eval-v1-20261201). FCQ_AUDIO_ROOT reads the WAVs from a
probe copy of the version dir instead (same relative paths).
usage: first_char_eval.py URL MODEL NAME OUT_DIR   (amphion-eval python -I; AE_SRC first on sys.path via env AE_SRC)
writes OUT_DIR/NAME.jsonl (one row per request) and OUT_DIR/NAME-summary.json"""
import base64
import collections
import gzip
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

sys.path.insert(0, os.environ["AE_SRC"])
from amphion_eval.integrations.open_audio_llm import scoring  # noqa: E402

V = Path("/workspace/data/datasets/zh_first_char_quiet/versions") / os.environ.get("FCQ_VERSION", "eval-v1-20261201")
WORKERS = 16  # concurrent requests; the server batches them (max-num-seqs 48)


def main():
    url, model, name, out = sys.argv[1], sys.argv[2], sys.argv[3], Path(sys.argv[4])
    out.mkdir(parents=True, exist_ok=True)
    recs = {json.loads(l)["id"]: json.loads(l) for l in gzip.open(V / "test_recordings.jsonl.gz", "rt")}
    sups = [json.loads(l) for l in gzip.open(V / "test_supervisions.jsonl.gz", "rt")]

    def ask(s):
        wav = recs[s["recording_id"]]["sources"][0]["source"]
        if os.environ.get("FCQ_AUDIO_ROOT"):  # a local probe variant of the same files (same relative paths)
            wav = os.environ["FCQ_AUDIO_ROOT"] + wav[len(str(V)):]
        body = {"model": model, "temperature": 0.0, "max_tokens": 512, "seed": 42,
                "messages": [{"role": "system", "content": ""},
                             {"role": "user", "content": [{"type": "input_audio", "input_audio": {
                                 "data": base64.b64encode(Path(wav).read_bytes()).decode("ascii"), "format": "wav"}}]}]}
        r = requests.post(url.rstrip("/") + "/v1/chat/completions", json=body, timeout=300)
        r.raise_for_status()
        raw = r.json()["choices"][0]["message"]["content"] or ""
        return s, raw

    rows = []
    with ThreadPoolExecutor(WORKERS) as pool:
        for s, raw in pool.map(ask, sups):
            text = raw.split("<asr_text>", 1)[-1].strip()
            fc = s["custom"]["first_char_quiet"]
            row = {"id": s["id"], "base_id": s["custom"]["base_id"], "gain_db": fc["gain_db"], "first_char": fc["first_char"],
                   "reference": s["text"], "prediction": text, "raw": raw, "language": "Chinese", "status": "success"}
            c = scoring.row_counts(row, scoring.variety("Chinese"))
            ref, hyp = scoring.tokens(s["text"], "zh"), scoring.tokens(text, "zh")
            k = max(1, len(scoring.tokens(fc["first_char"], "zh")))  # first word length in tokens (v1: 1)
            kept = hyp[:k] == ref[:k]
            row.update(errors=c["errors"], units=c["reference_units"], kept=kept,
                       dropped=not kept and len(ref) > k and hyp[:1] == ref[k:k + 1])
            rows.append(row)
    with open(out / f"{name}.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    agg = collections.defaultdict(collections.Counter)
    for r in rows:
        a = agg[r["gain_db"]]
        a["n"] += 1; a["e"] += r["errors"]; a["u"] += r["units"]; a["kept"] += r["kept"]; a["dropped"] += r["dropped"]
    summary = {"model": name, "levels": {str(g): {"n": a["n"], "cer": round(100 * a["e"] / a["u"], 3),
                                                  "kept_pct": round(100 * a["kept"] / a["n"], 2),
                                                  "dropped_pct": round(100 * a["dropped"] / a["n"], 2)}
                                         for g, a in sorted(agg.items())}}
    (out / f"{name}-summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1))
    for g, v in summary["levels"].items():
        print(f"{name:10s} {g:>3s} dB  n={v['n']}  CER {v['cer']:6.2f}  kept {v['kept_pct']:6.2f}%  dropped {v['dropped_pct']:6.2f}%")


if __name__ == "__main__":
    main()
