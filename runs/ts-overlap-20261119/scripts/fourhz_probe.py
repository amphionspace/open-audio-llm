"""FourHz clean-stream badcase (downstream report on the 11.06 model, 2026-11-25): a synthetic clip starting with "八";
their final transcript dropped it when only the first syllable was 12 / 18 dB quieter, kept it when the whole clip was.
This sends each WAV whole to one served model, one request at a time, greedy, as the eval's plain-ASR requests (empty
system prompt, auto language), and records whether the output starts with 八 / 8. A model that keeps it on every file
puts the drop in the service's processing (denoise, segmentation, final-decode input), not in the model.
usage: fourhz_probe.py URL MODEL NAME OUT_JSONL WAV...   (python3 with requests)
"""
import base64
import json
import re
import sys
from pathlib import Path

import requests


def main():
    url, model, name, out = sys.argv[1], sys.argv[2], sys.argv[3], Path(sys.argv[4])
    with open(out, "a", encoding="utf-8") as f:
        for wav in sys.argv[5:]:
            audio = base64.b64encode(Path(wav).read_bytes()).decode("ascii")
            body = {"model": model, "temperature": 0.0, "max_tokens": 512, "seed": 42,
                    "messages": [{"role": "system", "content": ""},
                                 {"role": "user", "content": [{"type": "input_audio",
                                                               "input_audio": {"data": audio, "format": "wav"}}]}]}
            r = requests.post(url.rstrip("/") + "/v1/chat/completions", json=body, timeout=300)
            r.raise_for_status()
            raw = r.json()["choices"][0]["message"]["content"] or ""
            text = raw.split("<asr_text>", 1)[-1].strip()
            row = {"model": name, "wav": Path(wav).name, "raw": raw, "kept": bool(re.match(r"^[八8]", text))}
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            print(f"{name:12s} {row['wav']:32s} kept={row['kept']!s:5s} {raw[:90]}")


if __name__ == "__main__":
    main()
