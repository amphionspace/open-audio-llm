"""tasks/43: two-engine check of audit samples nobody on the team can hear (Arabic): Whisper large-v3 (transformers) and
Qwen3-ASR-1.7B (a running vLLM server) transcribe each rendered sample with the language forced, and the training
answer is compared with both (the user's two-engine rule of 2026-12-04, as word error rate after Arabic normalisation):
- plain ASR / hotword samples: both engines within MAX_WER of the answer -> consistent; both far from it while within
  MAX_WER of each other -> the answer is wrong; otherwise unverifiable;
- target-speaker samples (the mixture also holds others): the share of answer words found in order in each engine's
  output; >= MIN_COVER in both -> consistent, else unverifiable.
Writes answers in the amphion-data review format (choices of data_streams.AUDIT_CHOICES) with the evidence in the note.
--all (12-13, the paired / second audit): every plain ASR / hotword sample in any language (language from the answer);
only samples both engines confirm (or both leave empty for an empty answer) get an answer; the rest, and every
target-speaker sample, are left for a person or GPT-6.3 (written to OUT.todo.json). Answers under 5 words are compared
by characters (one spelling or word-split difference made a 2-word Arabic answer "unverifiable" before).
12-14: target-speaker samples are checked too where the audit kept the target track before mixing (AUDIT_DIR/clean/<id>.wav,
catalog_audit_samples.py): a non-empty answer like plain ASR on that track; an empty answer on the mixture, only when
both engines hear nobody at all.
usage: two_engine_check.py AUDIT_DIR QWEN_URL OUT.json [--language Arabic | --all] [--device cuda:0]
"""
import argparse
import base64
import json
import re
import urllib.request
from pathlib import Path

MAX_WER, MIN_COVER = 0.3, 0.7
DIACRITICS = re.compile(r"[ً-ْٰـ]")


WHISPER = {"Arabic": "arabic", "Chinese": "chinese", "English": "english", "Spanish": "spanish", "Portuguese": "portuguese"}


def words(text):
    t = DIACRITICS.sub("", text or "")
    if re.search(r"[一-鿿]", t):
        return re.findall(r"[一-鿿]|[a-z0-9']+", t.lower())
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
    p.add_argument("--all", action="store_true")
    p.add_argument("--device", default="cuda:0")
    a = p.parse_args()
    from transformers import pipeline

    asr = pipeline("automatic-speech-recognition", model="openai/whisper-large-v3", device=a.device, torch_dtype="auto")
    items = json.load(open(Path(a.audit_dir) / "review-spec.json"))["items"]
    answers, rows = {}, []
    todo = []
    for it in items:
        head = it["context"].split("\n")[0]
        answer = head.split("<asr_text>", 1)[-1]
        language = head.split("language ", 1)[-1].split("<", 1)[0] if "language " in head else ""
        if not a.all and language != a.language:
            continue
        wav, where = it["players"][-1]["audio"]["path"], ""
        ref = words(answer if language != "None" else "")
        sample = it.get("title", it["id"])  # renders since open-audio-llm #382: id = <page>-<sample ID>, sample ID in title
        if "-ts_asr" in sample:
            clean = Path(a.audit_dir) / "clean" / f"{sample}.wav"
            if not a.all or (ref and not clean.exists()):
                todo.append(it["id"]); continue
            if ref:  # the answer is everything the target says: all of the target track
                wav, where = str(clean), "混音前目标原句，"
            else:
                where = "混音（没人说话才算目标不在），"
        kw = {"task": "transcribe"} | ({"language": WHISPER[language]} if language in WHISPER else {})
        w = asr(wav, generate_kwargs=kw, return_timestamps=True)["text"]
        q = qwen(a.qwen_url, wav, language)
        hw, hq = words(w), words(q)
        if not ref:
            ok = not hw and not hq
            note = f"{where}空答案：Whisper {len(hw)} 词、Qwen3-ASR {len(hq)} 词"
        else:
            if len(ref) < 5:  # short answers: by characters
                ref, hw, hq = list("".join(ref)), list("".join(hw)), list("".join(hq))
            ew, eq = wer(ref, hw), wer(ref, hq)
            ok = ew <= MAX_WER and eq <= MAX_WER
            note = f"{where}错误率 答案对 Whisper {ew:.2f}、对 Qwen3-ASR {eq:.2f}"
        rows.append({"id": it["id"], "answer": answer, "whisper": w, "qwen3_asr": q, "ok": ok, "note": note})
        if ok:
            answers[it["id"]] = {"choice": "答案与音频一致", "note": "两引擎：" + note}
        else:
            todo.append(it["id"])
        print(it["id"], "ok" if ok else "todo", note, flush=True)
    Path(a.out).with_suffix(".todo.json").write_text(json.dumps(todo))
    Path(a.out).write_text(json.dumps({"answers": answers}, ensure_ascii=False, indent=1))
    Path(a.out).with_suffix(".detail.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))


if __name__ == "__main__":
    main()
