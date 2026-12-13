"""tasks/42 (12-13): do the dialogue stream's per-sentence labels match their audio?

Samples N utterances of the simulator's train_final4 "mixed" pool (the dialogue CE stream's source) and, under a
reference model in plain-ASR mode (empty system prompt, the utterance alone), compares the mean token log p of the
utterance's own label with that of another random utterance's label (a mismatch control). A label that does not match
its audio scores near the control. One JSON line per utterance; a summary on stdout.
usage: label_check.py --checkpoint DIR --out OUT.jsonl [--n 200] [--pool train_final4]
"""
import argparse
import io
import json
import random
import sys

import numpy as np
import soundfile as sf
import torch

PREFIX = "language Chinese<asr_text>"


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--n", type=int, default=200)
    parser.add_argument("--pool", default="train_final4")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    sys.path.insert(0, "/workspace/data/ts-overlap-20261119/task31-stage1/runtime/tse")
    import tse_data
    spk = tse_data.setup(args.pool)[1]["mixed"]["speakers"]
    utts = [u for v in spk.values() for u in v]
    rng = random.Random(args.seed)
    picked = rng.sample(utts, args.n)

    from swift.model import get_model_processor
    from swift.template import get_template

    import open_audio_llm.integrations.ms_swift.register_qwen3_asr  # noqa: F401
    model, processor = get_model_processor(args.checkpoint, model_type="amphion_asr_1.7b", torch_dtype=torch.bfloat16,
                                           attn_impl="eager", device_map=args.device)
    model.eval()
    model.thinker.audio_tower.config._attn_implementation = "sdpa"
    tok = processor.tokenizer if hasattr(processor, "tokenizer") else processor
    template = get_template(processor, max_length=None, template_type="amphion_asr_1.7b")
    template.set_mode("train")
    asr_text_id = tok.convert_tokens_to_ids("<asr_text>")

    def score(wav, text):
        buf = io.BytesIO()
        sf.write(buf, wav, 16000, format="WAV", subtype="FLOAT")
        batch = template.data_collator([template.encode({
            "messages": [{"role": "system", "content": ""}, {"role": "user", "content": "<audio>"},
                         {"role": "assistant", "content": PREFIX + text}], "audios": [buf.getvalue()]})])
        batch.pop("labels")
        batch = {k: v.to(args.device) if torch.is_tensor(v) else v for k, v in batch.items()}
        batch["input_features"] = batch["input_features"].to(torch.bfloat16)
        with torch.inference_mode():
            logp = torch.log_softmax(model(**batch, use_cache=False).logits[0].float(), -1).cpu()
        ids = batch["input_ids"][0].cpu()
        start = int((ids == asr_text_id).nonzero().flatten()[-1]) + 1
        pos = torch.arange(start, len(ids) - 1)  # the label tokens, without the closing <|im_end|>
        return float(logp[pos - 1].gather(1, ids[pos][:, None]).mean())

    rows = []
    with open(args.out, "w") as out:
        for u in picked:
            wav = tse_data.build.read_audio(u.path).astype(np.float32)
            other = rng.choice(utts)
            r = {"id": u.id, "corpus": u.corpus, "text": u.text, "own": round(score(wav, u.text), 4),
                 "control": round(score(wav, other.text), 4)}
            rows.append(r)
            out.write(json.dumps(r, ensure_ascii=False) + "\n")
    own = np.array([r["own"] for r in rows]); ctl = np.array([r["control"] for r in rows])
    print(f"n={len(rows)} own mean {own.mean():.3f}  control mean {ctl.mean():.3f}  own>control {np.mean(own > ctl):.1%}"
          f"  own < -1.5: {int(np.sum(own < -1.5))}")
    by = {}
    for r in rows:
        by.setdefault(r["corpus"], []).append(r["own"])
    print({k: (len(v), round(float(np.mean(v)), 3)) for k, v in by.items()})
    for r in sorted(rows, key=lambda r: r["own"])[:8]:
        print(r)


if __name__ == "__main__":
    main()
