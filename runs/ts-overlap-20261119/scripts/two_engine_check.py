"""tasks/43: two-engine check of audit samples nobody on the team can hear (Arabic): Whisper large-v3 (transformers) and
Qwen3-ASR-1.7B (a running vLLM server) transcribe each rendered sample with the language forced, and the training
answer is compared with both (the user's two-engine rule of 2026-12-04, as word error rate after Arabic normalisation):
- plain ASR / hotword samples: both engines within MAX_WER of the answer -> consistent; both far from it while within
  MAX_WER of each other -> the answer is wrong; otherwise unverifiable;
- target-speaker samples (the mixture also holds others): the share of answer words found in order in each engine's
  output; >= MIN_COVER in both -> consistent, else unverifiable.
Writes answers in the amphion-data review format (choices of data_streams.AUDIT_CHOICES) with the evidence in the note.
usage: two_engine_check.py AUDIT_DIR QWEN_URL OUT.json [--language Arabic] [--device cuda:0]
"""
import argparse
import base64
import json
import re
import urllib.request
from pathlib import Path

MAX_WER, MIN_COVER = 0.3, 0.7
DIACRITICS = re.compile(r"[ً-ْٰـ]")


def words(text):
    t = DIACRITICS.sub("", text or "")
    t = re.sub("[أإآ]", "ا", t).replace("ى", "ي").replace("ة", "ه")
    return re.findall(r"[\w']+", t.lower())


def edits(a, b):
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i] + [0] * len(b)
        for j, y in enumerate(b, 1):
            cur[j] = min(prev[j - 1] + (x != y), prev[j] + 1, cur[j - 1] + 1)
        prev = cur
    return prev[-1]


def wer(ref, hyp):
    return edits(ref, hyp) / max(len(ref), 1)


def cover(ref, hyp):
    prev = [0] * (len(hyp) + 1)
    for x in ref:
        cur = [0]
        for j, y in enumerate(hyp, 1):
            cur.append(prev[j - 1] + 1 if x == y else max(prev[j], cur[-1]))
        prev = cur
    return prev[-1] / max(len(ref), 1)


def qwen(url, wav, language):
    body = {"model": "Qwen3-ASR-1.7B", "temperature": 0, "max_tokens": 512,
            "messages": [{"role": "system", "content": ""},
                         {"role": "user", "content": [{"type": "input_audio", "input_audio": {
                             "data": base64.b64encode(Path(wav).read_bytes()).decode(), "format": "wav"}}]}]}
    req = urllib.request.Request(f"{url}/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    text = json.loads(urllib.request.urlopen(req, timeout=300).read())["choices"][0]["message"]["content"]
    return text.split("<asr_text>", 1)[-1]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("audit_dir")
    p.add_argument("qwen_url")
    p.add_argument("out")
    p.add_argument("--language", default="Arabic")
    p.add_argument("--device", default="cuda:0")
    a = p.parse_args()
    from transformers import pipeline

    asr = pipeline("automatic-speech-recognition", model="openai/whisper-large-v3", device=a.device, torch_dtype="auto")
    items = json.load(open(Path(a.audit_dir) / "review-spec.json"))["items"]
    answers, rows = {}, []
    for it in items:
        answer = it["context"].split("\n")[0].split("<asr_text>", 1)[-1]
        if f"language {a.language}" not in it["context"].split("\n")[0]:
            continue
        wav = it["players"][-1]["audio"]["path"]
        w = asr(wav, generate_kwargs={"language": a.language.lower(), "task": "transcribe"}, return_timestamps=True)["text"]
        q = qwen(a.qwen_url, wav, a.language)
        ref, hw, hq = words(answer), words(w), words(q)
        if "-ts_asr" in it["id"]:
            cw, cq = cover(ref, hw), cover(ref, hq)
            ok = cw >= MIN_COVER and cq >= MIN_COVER
            choice = "答案与音频一致" if ok else "听不清 / 不该进训练"
            note = f"TS：答案词在 Whisper / Qwen3-ASR 输出里按序找到 {cw:.0%} / {cq:.0%}"
        else:
            ew, eq, ewq = wer(ref, hw), wer(ref, hq), wer(hw, hq)
            if ew <= MAX_WER and eq <= MAX_WER:
                choice = "答案与音频一致"
            elif ewq <= MAX_WER:
                choice = "文字有错"
            else:
                choice = "听不清 / 不该进训练"
            note = f"WER 答案对 Whisper {ew:.2f}、对 Qwen3-ASR {eq:.2f}，两引擎之间 {ewq:.2f}"
        answers[it["id"]] = {"choice": choice, "note": note}
        rows.append({"id": it["id"], "answer": answer, "whisper": w, "qwen3_asr": q, **answers[it["id"]]})
        print(it["id"], choice, note, flush=True)
    Path(a.out).write_text(json.dumps({"answers": answers}, ensure_ascii=False, indent=1))
    Path(a.out).with_suffix(".detail.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))


if __name__ == "__main__":
    main()
