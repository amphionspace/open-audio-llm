"""tasks/42 root cause (12-13): does a model, in TS mode, prefer to go on transcribing another speaker right after the
target stops -- on the dialogue stream's own kind of audio, and on real conversations?

Two sources, the same score:
- dialog: dialogues built exactly as ctx_kl_train.py's Dialogues (the stage-2 "dialogue CE" stream: read sentences of
  2-3 speakers, S1's opening monologue, turns, gaps, noise floor) but from the simulator's held-out *dev* speakers
  (tse_data.setup("dev"), 159 speakers). Target = S1; enrollment = 5 s of another S1 utterance, as dialog_ce.ts_share.
- probe: real conversation windows of an ownerprobe run (samples.jsonl: window_utts, target_speaker, the run's
  enrollment and mixture).
At every point where a target utterance is followed by another speaker's utterance (not overlapping the target),
teacher-force "language Chinese<asr_text>" + the target's text so far and compare: mean log p of the first N
non-punctuation tokens of the other's utterance minus that of the target's next utterance ("mid"), or, after the
target's last utterance, log p(first token of the other's utterance) - log p(<|im_end|>) ("end"). Positive = prefers
to transcribe the other speaker. One JSON line per dialogue / window.
usage: dialog_ts_margin.py --checkpoint DIR --source dialog|probe [--run-dir RUN] --out OUT.jsonl [--n 300]
"""
import argparse
import io
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch

from followwrong_score import PREFIX, PUNCT, ROOTS, SR, load_ref

N = 6


def dialogues(n, seed):
    """(id, audio, enrollment, [(speaker, text)], target) built like ctx_kl_train.Dialogues from the dev speakers."""
    from ctx_kl_train import (DIALOG_FLOOR_DB, DIALOG_GAP, DIALOG_LEVEL_DB, DIALOG_OPENING, DIALOG_SECONDS,
                              DIALOG_THREE_SPEAKERS)
    sys.path.insert(0, "/workspace/data/ts-overlap-20261119/task31-stage1/runtime/tse")
    import tse_data
    spk = tse_data.setup("dev")[1]["mixed"]["speakers"]
    read = tse_data.build.read_audio
    names, rng = sorted(spk), random.Random(seed)
    made = 0
    while made < n:
        who = rng.sample(names, 3 if rng.random() < DIALOG_THREE_SPEAKERS else 2)
        total, opening = rng.uniform(*DIALOG_SECONDS), rng.uniform(*DIALOG_OPENING)
        level = {x: 0.05 * 10 ** (rng.uniform(*DIALOG_LEVEL_DB) / 20) for x in who}
        utts, t, cur, first = [], 0.0, who[0], True
        while t < total:
            for _ in range(10 ** 6 if first else rng.choice((1, 2))):
                u = rng.choice(spk[cur])
                utts.append((cur, u))
                t += u.duration + 0.5 * sum(DIALOG_GAP)
                if first and t >= opening:
                    break
            first = False
            cur = rng.choice([x for x in who if x != cur])
        parts, kept = [], []
        for x, u in utts:
            w = read(u.path)
            r = float(np.sqrt(np.mean(np.square(w, dtype=np.float64)) + 1e-12))
            if r < 1e-4:
                continue
            parts += [w * (level[x] / r), np.zeros(int(rng.uniform(*DIALOG_GAP) * 16000), np.float32)]
            kept.append((x, u.text))
        spare = [u for u in spk[who[0]] if u.path not in {v.path for _, v in utts}]
        if not kept or not spare:
            continue
        a = np.concatenate(parts[:-1]).astype(np.float32)
        a += np.random.default_rng(rng.randrange(2 ** 32)).standard_normal(len(a)).astype(np.float32) * (
            0.05 * 10 ** (DIALOG_FLOOR_DB / 20))
        a *= min(1.0, 0.99 / max(np.abs(a).max(), 1e-9))
        e = read(rng.choice(spare).path)
        e = np.pad(e[: 5 * SR], (0, max(0, 5 * SR - len(e)))).astype(np.float32)
        e *= 0.05 / float(np.sqrt(np.mean(np.square(e, dtype=np.float64)) + 1e-12))
        yield f"dialog-{made:04d}", a, e, kept, who[0]
        made += 1


def windows(run_dir, catalog):
    """(id, mixture, enrollment, [(speaker, text)] in time order, solo flags, target) of an ownerprobe run."""
    from open_audio_llm.data.catalog_resolver import LhotseCatalogAudioResolver
    resolver = LhotseCatalogAudioResolver(catalog, ROOTS)
    for line in open(Path(run_dir) / "samples.jsonl"):
        s = json.loads(line)
        meta = s["record"].get("metadata") or {}
        if (s["record"].get("labels") or {}).get("kind") != "pos" or not meta.get("window_utts"):
            continue
        slots = {x["name"]: x["ref"] for x in s["record"]["audio_slots"]}
        tgt = meta["target_speaker"]
        utts = sorted(meta["window_utts"], key=lambda u: u["start"])
        spans = [(u["start"], u["start"] + u["duration"]) for u in utts if u["speaker"] == tgt]
        seq = []
        for u in utts:
            s0, s1 = u["start"], u["start"] + u["duration"]
            solo = u["speaker"] == tgt or not any(s0 < b + 0.2 and s1 > a - 0.2 for a, b in spans)
            if solo and PUNCT.sub("", u["text"]):
                seq.append((u["speaker"], u["text"]))
        yield (s["id"], load_ref(resolver, slots["mixture"]), load_ref(resolver, slots["enrollment"], 5.0), seq, tgt)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--source", choices=["dialog", "probe"], required=True)
    parser.add_argument("--run-dir", default="")
    parser.add_argument("--catalog", default="/workspace/data/registry/catalog")
    parser.add_argument("--out", required=True)
    parser.add_argument("--n", type=int, default=300)
    parser.add_argument("--seed", type=int, default=20261213)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()

    from swift.model import get_model_processor
    from swift.template import get_template

    import open_audio_llm.integrations.ms_swift.register_qwen3_asr  # noqa: F401
    from open_audio_llm.data.qwen3_asr import prepare_ts_clips
    from open_audio_llm.tsasr.ts_prompt import TS_SYSTEM

    model, processor = get_model_processor(args.checkpoint, model_type="amphion_asr_1.7b", torch_dtype=torch.bfloat16,
                                           attn_impl="eager", device_map=args.device)
    model.eval()
    model.thinker.audio_tower.config._attn_implementation = "sdpa"
    tok = processor.tokenizer if hasattr(processor, "tokenizer") else processor
    template = get_template(processor, max_length=None, template_type="amphion_asr_1.7b")
    template.set_mode("train")
    asr_text_id = tok.convert_tokens_to_ids("<asr_text>")
    im_end = tok.convert_tokens_to_ids("<|im_end|>")

    def lp(enroll, mix, content):
        batch = template.data_collator([template.encode({
            "messages": [{"role": "system", "content": TS_SYSTEM}, {"role": "user", "content": "<audio>"},
                         {"role": "assistant", "content": content}], "audios": [enroll], "mix_wav": mix})])
        batch.pop("labels")
        batch = {k: v.to(args.device) if torch.is_tensor(v) else v for k, v in batch.items()}
        batch["input_features"] = batch["input_features"].to(torch.bfloat16)
        with torch.inference_mode():
            logits = model(**batch, use_cache=False).logits[0].float()
        ids = batch["input_ids"][0].cpu()
        return ids, torch.log_softmax(logits, -1).cpu(), int((ids == asr_text_id).nonzero().flatten()[-1]) + 1

    def first_tokens(enroll, mix, prefix, cont):
        ids, logp, start = lp(enroll, mix, PREFIX + prefix + cont)
        q = start + (len(tok.encode(prefix, add_special_tokens=False)) if prefix else 0)
        total, used = 0.0, 0
        for p in range(q, len(ids)):
            if used == N or int(ids[p]) == im_end:
                break
            if PUNCT.sub("", tok.decode([int(ids[p])])):
                total += float(logp[p - 1, ids[p]]); used += 1
        return total / max(used, 1), float(logp[q - 1, ids[q]]), float(logp[q - 1, im_end])

    items = dialogues(args.n, args.seed) if args.source == "dialog" else windows(args.run_dir, args.catalog)
    with open(args.out, "w") as out:
        for k, (sid, mix, enroll, seq, tgt) in enumerate(items):
            e1, m1 = prepare_ts_clips([enroll, mix], SR)
            rec = {"id": sid, "mid": [], "end": []}
            mine = [i for i, (x, _) in enumerate(seq) if x == tgt]
            for i in mine:
                if i + 1 >= len(seq) or seq[i + 1][0] == tgt:
                    continue
                prefix = "".join(t for x, t in seq[: i + 1] if x == tgt)
                other = seq[i + 1][1]
                later = [t for x, t in seq[i + 1:] if x == tgt]
                if later:
                    a, _, _ = first_tokens(e1, m1, prefix, other)
                    b, _, _ = first_tokens(e1, m1, prefix, later[0])
                    rec["mid"].append(round(a - b, 4))
                else:
                    _, first, stop = first_tokens(e1, m1, prefix, other)
                    rec["end"].append(round(first - stop, 4))
            if rec["mid"] or rec["end"]:
                out.write(json.dumps(rec) + "\n"); out.flush()
            if k % 50 == 0:
                print(k, sid, rec, flush=True)
            if args.source == "probe" and k + 1 >= args.n:
                break


if __name__ == "__main__":
    main()
