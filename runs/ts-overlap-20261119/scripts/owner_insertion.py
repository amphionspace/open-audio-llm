"""tasks/42 white-box (12-12): at the points of the Tdtech owner recording where 12.05 inserts the other speaker's words,
how much more does a model believe the other speaker's continuation than the owner's own next line?

Samples: the 17 owner variants (condition none) of one tdtech badcase v4 run (same inputs for every model). Input as the
served request (followwrong_score.py construction: ms-swift template, TS system prompt of the sample, enrollment cut to
--enroll seconds, then the mixture). The owner's lines are the reference split at "我叫张三"; the other speaker's words
at each point are what 12.05 inserted there (POINTS). Teacher-forced after "language Chinese<asr_text>" + the owner's
lines so far, per point: log p of the first N non-punctuation tokens of the other's words minus that of the owner's
next line (at the end: log p(first token of the other's words) - log p(<|im_end|>)). Positive = prefers to leak.
--own-run: also teacher-force this model's own served output there and report the argmax agreement (code check).
usage: owner_insertion.py --checkpoint DIR --run-dir BADCASE_RUN --out OUT.jsonl [--own-run RUN] [--enroll 3]
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from followwrong_score import CATALOG, PREFIX, PUNCT, ROOTS, SR, load_ref

N = 6
# (owner lines before the point, the other speaker's words 12.05 put there)
POINTS = [(1, "我是角色二，我这边主要负责后端服务的整体架构和数据"),
          (2, "我是角色三，从我们前端的角度来看，这是需求对交付体验的要求"),
          (4, "大家好，我是这次需求的产品经理。刚才听到了各位的方案汇报"),
          (5, "以一段经典的多人会议录音为例，该录音中共有三名参与者")]  # the reference has 5 lines


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--own-run", default="")
    parser.add_argument("--out", required=True)
    parser.add_argument("--enroll", type=float, default=3.0)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--catalog", default=CATALOG, help="data catalog holding the badcase set (delivery-v3-catalog)")
    args = parser.parse_args()

    from swift.model import get_model_processor
    from swift.template import get_template

    import open_audio_llm.integrations.ms_swift.register_qwen3_asr  # noqa: F401
    from open_audio_llm.data.catalog_resolver import LhotseCatalogAudioResolver
    from open_audio_llm.data.qwen3_asr import prepare_ts_clips

    samples = [s for s in map(json.loads, open(Path(args.run_dir) / "samples.jsonl"))
               if s["id"].startswith("owner:") and s["id"].endswith("/none")]
    own = {}
    if args.own_run:
        own = {p["id"]: p.get("raw_text") for p in map(json.loads, open(Path(args.own_run) / "predictions.jsonl"))}
    model, processor = get_model_processor(args.checkpoint, model_type="amphion_asr_1.7b", torch_dtype=torch.bfloat16,
                                           attn_impl="eager", device_map=args.device)
    model.eval()
    model.thinker.audio_tower.config._attn_implementation = "sdpa"
    tok = processor.tokenizer if hasattr(processor, "tokenizer") else processor
    template = get_template(processor, max_length=None, template_type="amphion_asr_1.7b")
    template.set_mode("train")
    asr_text_id = tok.convert_tokens_to_ids("<asr_text>")
    im_end = tok.convert_tokens_to_ids("<|im_end|>")
    resolver = LhotseCatalogAudioResolver(args.catalog, ROOTS)

    def forward(sample, enroll, mix, content):
        row = {"messages": [{"role": "system", "content": sample["context"]}, {"role": "user", "content": "<audio>"},
                            {"role": "assistant", "content": content}], "audios": [enroll], "mix_wav": mix}
        batch = template.data_collator([template.encode(row)])
        labels = batch.pop("labels")[0]
        batch = {k: v.to(args.device) if torch.is_tensor(v) else v for k, v in batch.items()}
        batch["input_features"] = batch["input_features"].to(torch.bfloat16)
        with torch.inference_mode():
            logits = model(**batch, use_cache=False).logits[0].float()
        ids = batch["input_ids"][0].cpu()
        start = int((ids == asr_text_id).nonzero().flatten()[-1]) + 1  # first answer token after <asr_text>
        return ids, labels, torch.log_softmax(logits, -1).cpu(), start

    def branch(sample, enroll, mix, prefix, cont, n):
        """log p of the first n non-punctuation tokens of cont after PREFIX + prefix (teacher-forced)."""
        ids, _, lp, start = forward(sample, enroll, mix, PREFIX + prefix + cont)
        k = len(tok.encode(prefix, add_special_tokens=False)) if prefix else 0
        assert tok.decode(ids[start:start + k]) == prefix, (tok.decode(ids[start:start + k]), prefix)
        total, used = 0.0, 0
        for p in range(start + k, len(ids)):
            if used == n or int(ids[p]) == im_end:
                break
            if PUNCT.sub("", tok.decode([int(ids[p])])):
                total += float(lp[p - 1, ids[p]]); used += 1
        return total, used, lp, start + k

    with open(args.out, "w") as out:
        for s in samples:
            slots = {x["name"]: x["ref"] for x in s["record"]["audio_slots"]}
            enroll, mix = prepare_ts_clips([load_ref(resolver, slots["enrollment"], args.enroll), load_ref(resolver, slots["mixture"])], SR)
            ref = s["reference"]
            cuts = [i for i in range(len(ref)) if ref.startswith("我叫张三", i)] + [len(ref)]
            lines = [ref[a:b] for a, b in zip(cuts, cuts[1:])]
            rec = {"id": s["id"], "points": {}}
            for k, other in POINTS:
                prefix = "".join(lines[:k])
                if k < len(lines):
                    lo, no, _, _ = branch(s, enroll, mix, prefix, other, N)
                    lt, nt, _, _ = branch(s, enroll, mix, prefix, lines[k], N)
                    rec["points"][k] = {"margin": round(lo / no - lt / nt, 4), "other": round(lo, 3), "own": round(lt, 3)}
                else:  # after the last line: the other's first token vs stopping
                    ids, _, lp, start = forward(s, enroll, mix, PREFIX + prefix + other)
                    q = start + len(tok.encode(prefix, add_special_tokens=False))
                    first, stop = float(lp[q - 1, ids[q]]), float(lp[q - 1, im_end])
                    rec["points"][k] = {"margin": round(first - stop, 4), "other": round(first, 3), "own": round(stop, 3)}
            if own.get(s["id"]):
                ids, labels, lp, _ = forward(s, enroll, mix, own[s["id"]])
                pos = (labels != -100).nonzero().flatten()
                pos = pos[pos > 0]
                rec["own_agree"] = [int((lp[pos - 1].argmax(-1) == ids[pos]).sum()), int(pos.numel())]
            out.write(json.dumps(rec, ensure_ascii=False) + "\n"); out.flush()
            print(s["id"], {k: v["margin"] for k, v in rec["points"].items()}, rec.get("own_agree"), flush=True)


if __name__ == "__main__":
    main()
