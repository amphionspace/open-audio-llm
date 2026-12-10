"""Dingqiao number cases under the online hotword condition (feedback-20261210-r7-confgate): every numtts/numfill
audio of cases.jsonl plus the 6 sweep audios, decoded with no hotwords and with k random builtin hotwords
(k in 10/30/50, seeds 0-1, lists drawn as random.Random(f"{audio}:{k}:{seed}").sample(words, k)), auto language.
usage: python -I t39_numcases.py PKG SRC OUT.jsonl
"""
import json, os, random, sys
from pathlib import Path
pkg, src, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
sys.path.insert(0, str(pkg)); sys.path.insert(0, str(pkg / "runtime"))
os.environ["AMPHION_TSASR_INSERT_SEP"] = "0"; os.environ["COT_AUDIO_CHUNKED_ATTN"] = "0"
import torch
from common import SAMPLE_RATE, prepare_input
from qwen_asr import Qwen3ASRModel
from global_audio_attn import apply_to_hf_model
from sep_token import attach_sep_token

items = {}
for r in map(json.loads, open(src / "cases.jsonl")):
    if r["suite"] in ("numtts", "numfill"):
        items.setdefault(r["audio"], r["label"])
for k, v in {"phone-021": "13906163454", "phone-034": "18627962404", "phone-071": "13535844504",
             "phone-093": "18992908203", "id-181": "370203197505012513", "phone-043": "18627962404"}.items():
    items.setdefault(f"hotword-sweep/audio/{k}.wav", v)
words = [w.strip() for w in open(src / "hotword-sweep/builtin-hotwords.txt") if w.strip()]
conds = [(0, 0)] + [(k, s) for k in (10, 30, 50) for s in (0, 1)]
model = Qwen3ASRModel.from_pretrained(str(pkg / "model"), dtype=torch.bfloat16, device_map="cuda:0",
                                      attn_implementation="sdpa", local_files_only=True,
                                      max_inference_batch_size=1, max_new_tokens=256)
attach_sep_token(model.model, model_dir=str(pkg / "model")); apply_to_hf_model(model.model); model.model.eval()
with open(out, "w") as f, torch.inference_mode():
    for audio, label in items.items():
        for k, s in conds:
            hot = random.Random(f"{audio}:{k}:{s}").sample(words, k) if k else []
            wav, ctx = prepare_input(src / audio, None, ",".join(hot))
            r = model.transcribe(audio=(wav, SAMPLE_RATE), context=ctx, language=None)[0]
            f.write(json.dumps({"audio": audio, "label": label, "k": k, "seed": s, "text": r.text},
                               ensure_ascii=False) + "\n"); f.flush()
print("done", len(items))
