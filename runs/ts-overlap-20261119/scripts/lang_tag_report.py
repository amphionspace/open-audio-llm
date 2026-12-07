"""tasks/31 language-tag gate: per model, the share of plain-ASR outputs tagged with their own language
(predicted_language) for Chinese (all Chinese varieties of the asrfull suite except TALCS, which is code-switched),
English and Spanish (eval-v18a-es116inc esasr); tasks/34 adds Portuguese (pt-asr-test) and Arabic (ar-asr-test). Rows count when the reference has speech (scoring.presence_text) and the
output carries a tag; an empty output is a miss, already in the error rate, not a tag. Also lists the wrong tags.
usage: lang_tag_report.py NAME=RUN_DIR[,RUN_DIR...] ...   (amphion-eval python -I)"""
import collections, json, sys
from amphion_eval.integrations.open_audio_llm import scoring

GROUP = {"English": "English", "en": "English", "english": "English", "es": "Spanish", "spanish": "Spanish",
         "pt": "Portuguese", "portuguese": "Portuguese", "ar": "Arabic", "arabic": "Arabic"}
EXCLUDE = ("talcs@",)

for arg in sys.argv[1:]:
    name, dirs = arg.split("=", 1)
    tags = collections.defaultdict(collections.Counter)
    for d in dirs.split(","):
        for line in open(d + "/predictions.jsonl", encoding="utf-8"):
            p = json.loads(line)
            if p.get("status") != "success" or p.get("task") != "asr" or p["source"].startswith(EXCLUDE):
                continue
            if not scoring.presence_text(p.get("reference") or "") or not p.get("predicted_language"):
                continue
            tags[GROUP.get(p["language"], "Chinese")][p["predicted_language"]] += 1
    print(f"== {name}")
    for lang in ("Chinese", "English", "Spanish", "Portuguese", "Arabic"):
        c = tags[lang]; n = sum(c.values())
        if n:
            wrong = ", ".join(f"{k} {v}" for k, v in c.most_common() if k != lang)
            print(f"  {lang:8s} {100 * c[lang] / n:6.2f}% own tag of {n}  (other: {wrong or 'none'})")
