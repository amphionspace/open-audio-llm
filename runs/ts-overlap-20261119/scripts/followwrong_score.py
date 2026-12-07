"""tasks/32 AF-435 item 1 white-box (12-07): why do stage-1 encoders follow the wrong speaker when the enrollment is unlike
the target? Teacher-forced preference between the target's and an interferer's words, true vs swapped enrollment.

Samples: the target-present, non-control first-other windows (real Chinese meetings) of one reference eval run (11.17's),
so every model scores the same inputs. Input construction as runs/whitebox-20261119-overlap/scripts/ref_score.py
(ms-swift template, 5 s enrollment, global audio attention), code given by PYTHONPATH.

Per sample, texts: T = the target's reference; D = the window's dominant other speaker (most speech seconds in
window_utts); S = the other speaker most similar to the enrollment (metadata.speaker_sims), scored only if S != D.
Each text is teacher-forced after "language Chinese<asr_text>" under the true enrollment E and a swapped enrollment E'
(another sample's, different target speaker, same 5 s length; deterministic by --seed, so the same across models).
Kept per pass: sum of log p over non-punctuation tokens and their count; per enrollment: log P(None) / P(Chinese) at the
language token. Preference margin m(E) = mean-token log p(T) - mean-token log p(D): how much more the model believes the
target's words than the other's. Enrollment reliance = m(E) - m(E'). Also, per audio-tower layer, 1 - cosine between
true- and swapped-enrollment states at the mixture tokens where only the target / only others speak (selectivity).
--own N: the first N samples of the shard also teacher-force the model's own served output (--own-run) and report the
share of tokens HF argmax reproduces (checks the code / model pairing).
Usage: followwrong_score.py --checkpoint DIR --run-dir AE_RUN --out OUT.jsonl [--own-run AE_RUN] [--own 30]
       [--shard i --num-shards n] [--limit N]
"""
import argparse
import json
import random
import re
import time
from pathlib import Path

import numpy as np
import torch

CATALOG = "/workspace/data/registry/catalog"
ROOTS = "/workspace/data/registry/roots.json"
SR = 16000
ENROLL_SECONDS = 5.0
_WIDE = [(0x3000, 0x303F), (0xFF01, 0xFF0F), (0xFF1A, 0xFF20), (0xFF3B, 0xFF40), (0xFF5B, 0xFF65)]
PUNCT = re.compile("[" + r"\s!-/:-@\[-`{-~" + "".join(f"{chr(a)}-{chr(b)}" for a, b in _WIDE) + "…—·“”‘’" + "]+")
PREFIX = "language Chinese<asr_text>"


def load_ref(resolver, ref, seconds=None):
    from audio_data_contract import AudioRef

    cut = resolver.get_cut(AudioRef(**{k: ref[k] for k in ("dataset_id", "version", "split", "cut_id")}))
    if cut.sampling_rate != SR:
        cut = cut.resample(SR)
    audio = np.clip(cut.load_audio().mean(0) * 32768, -32768, 32767).astype(np.int16)
    if seconds is not None:
        count = int(seconds * SR)
        audio = np.pad(audio[:count], (0, max(0, count - len(audio))))
    return audio.astype(np.float32) / 32768


def others(sample):
    """(dominant other speaker, most enrollment-similar other speaker) -> their window text."""
    meta = sample["record"]["metadata"]
    tgt = meta["target_speaker"]
    secs, text = {}, {}
    for u in meta.get("window_utts") or []:
        if u["speaker"] != tgt and u.get("text", "").strip():
            secs[u["speaker"]] = secs.get(u["speaker"], 0) + u["duration"]
            text[u["speaker"]] = text.get(u["speaker"], "") + u["text"]
    if not secs:
        return None
    dom = max(secs, key=secs.get)
    sims = {k: v for k, v in (meta.get("speaker_sims") or {}).items() if k in text}
    sim = max(sims, key=sims.get) if sims else dom
    return {"D": (dom, text[dom]), "S": (sim, text[sim])}


class Encoded(torch.utils.data.Dataset):
    def __init__(self, samples, swap, own_texts, template):
        self.samples, self.swap, self.own_texts, self.template = samples, swap, own_texts, template
        self.resolver = None

    def __len__(self):
        return len(self.samples)

    def row(self, sample, enroll, mix, content):
        return {"messages": [{"role": "system", "content": sample["context"]}, {"role": "user", "content": "<audio>"},
                             {"role": "assistant", "content": content}], "audios": [enroll], "mix_wav": mix}

    def __getitem__(self, index):
        from open_audio_llm.data.catalog_resolver import LhotseCatalogAudioResolver
        from open_audio_llm.data.qwen3_asr import prepare_ts_clips

        if self.resolver is None:
            self.resolver = LhotseCatalogAudioResolver(CATALOG, ROOTS)
        sample = self.samples[index]
        slots = {s["name"]: s["ref"] for s in sample["record"]["audio_slots"]}
        swap_slots = {s["name"]: s["ref"] for s in self.swap[index]["record"]["audio_slots"]}
        mix = load_ref(self.resolver, slots["mixture"])
        e1, m1 = prepare_ts_clips([load_ref(self.resolver, slots["enrollment"], ENROLL_SECONDS), mix], SR)
        e2, m2 = prepare_ts_clips([load_ref(self.resolver, swap_slots["enrollment"], ENROLL_SECONDS), mix], SR)
        assert len(e1) == len(e2) and np.array_equal(m1, m2)
        o = others(sample)
        texts = {"T": sample["reference"], "D": o["D"][1]}
        if o["S"][0] != o["D"][0]:
            texts["S"] = o["S"][1]
        enc = {}
        for key, text in texts.items():
            enc[(key, "E")] = self.template.encode(self.row(sample, e1, m1, PREFIX + text))
            enc[(key, "X")] = self.template.encode(self.row(sample, e2, m2, PREFIX + text))
        if self.own_texts[index] is not None:
            enc[("own", "E")] = self.template.encode(self.row(sample, e1, m1, self.own_texts[index]))
        return index, enc


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--run-dir", required=True, help="reference eval run: the sample set")
    parser.add_argument("--own-run", default="", help="this model's own first-other run (for the HF/served check)")
    parser.add_argument("--own", type=int, default=30)
    parser.add_argument("--out", required=True)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()

    from swift.model import get_model_processor
    from swift.template import get_template

    import open_audio_llm.integrations.ms_swift.register_qwen3_asr  # noqa: F401
    from open_audio_llm.tsasr.sep_token import conv_token_count

    rows = [json.loads(line) for line in open(Path(args.run_dir) / "samples.jsonl")]
    rows = [s for s in rows if s.get("task") == "ts_asr" and s.get("language") == "zh" and s["reference"].strip()
            and (s["record"].get("labels") or {}).get("kind") == "pos"
            and not (s["record"].get("labels") or {}).get("scenario", "").startswith("control") and others(s)]
    rows.sort(key=lambda s: s["id"])
    rng = random.Random(args.seed)
    swap = []
    for s in rows:  # another window with a different target speaker and recording (deterministic)
        m = s["record"]["metadata"]
        while True:
            o = rows[rng.randrange(len(rows))]
            om = o["record"]["metadata"]
            if om["target_speaker"] != m["target_speaker"] and om.get("enrollment", {}).get("recording") != m.get("enrollment", {}).get("recording"):
                swap.append(o)
                break
    keep = [i for i in range(len(rows)) if i % args.num_shards == args.shard]
    if args.limit:
        keep = keep[:args.limit]
    samples, swap = [rows[i] for i in keep], [swap[i] for i in keep]
    own = {}
    if args.own_run:
        own = {p["id"]: p.get("raw_text") for p in map(json.loads, open(Path(args.own_run) / "predictions.jsonl"))
               if p.get("status") == "success"}
    own_texts = [own.get(s["id"]) if k < args.own else None for k, s in enumerate(samples)]
    print(f"shard {args.shard}/{args.num_shards}: {len(samples)} samples (of {len(rows)})", flush=True)

    model, processor = get_model_processor(args.checkpoint, model_type="amphion_asr_1.7b", torch_dtype=torch.bfloat16,
                                           attn_impl="eager", device_map=args.device)
    model.eval()
    thinker = model.thinker
    tower = thinker.audio_tower
    tower.config._attn_implementation = "sdpa"
    tokenizer = processor.tokenizer if hasattr(processor, "tokenizer") else processor
    template = get_template(processor, max_length=None, template_type="amphion_asr_1.7b")
    template.set_mode("train")
    asr_text_id = tokenizer.convert_tokens_to_ids("<asr_text>")
    im_end = tokenizer.convert_tokens_to_ids("<|im_end|>")
    none_id, = tokenizer.encode(" None", add_special_tokens=False)
    chinese_id, = tokenizer.encode(" Chinese", add_special_tokens=False)
    punct = torch.zeros(thinker.lm_head.out_features, dtype=torch.bool)
    for i in range(min(len(tokenizer), punct.numel())):
        piece = tokenizer.decode([i])
        if i != im_end and piece and not PUNCT.sub("", piece):
            punct[i] = True
    punct = punct.to(args.device)

    audio_states = [None] * (len(tower.layers) + 1)

    def save(index, pre):
        def hook(module, inputs, output=None):
            audio_states[index] = inputs[0] if pre else (output[0] if isinstance(output, tuple) else output)
        return hook

    tower.layers[0].register_forward_pre_hook(save(0, True))
    for i, layer in enumerate(tower.layers):
        layer.register_forward_hook(save(i + 1, False))

    def forward(encoded):
        batch = template.data_collator([encoded])
        labels = batch.pop("labels")[0].to(args.device)
        batch = {k: v.to(args.device) if torch.is_tensor(v) else v for k, v in batch.items()}
        batch["input_features"] = batch["input_features"].to(torch.bfloat16)
        with torch.inference_mode():
            logits = model(**batch, use_cache=False).logits[0].float()
        return batch["input_ids"][0], labels, logits, [a.clone() for a in audio_states]

    def score(ids, labels, logits):
        assistant = (labels != -100).nonzero().flatten()
        start = int((ids == asr_text_id).nonzero().flatten()[-1]) + 1
        pos = torch.arange(start, int(assistant[-1]), device=ids.device)
        lp = torch.log_softmax(logits[pos - 1].masked_fill(punct, float("-inf")), -1)
        tgt = ids[pos]
        keep_t = ~punct[tgt]
        dec = torch.log_softmax(logits[int(assistant[0])], -1)
        return {"logp": round(float(lp.gather(1, tgt[:, None])[:, 0][keep_t].sum()), 4), "n": int(keep_t.sum()),
                "none": round(float(dec[none_id]), 4), "chinese": round(float(dec[chinese_id]), 4)}

    def sel(a, b, idx):
        return round(1 - torch.nn.functional.cosine_similarity(a[idx].float(), b[idx].float(), dim=-1).mean().item(), 5)

    out = open(args.out, "w")
    loader = torch.utils.data.DataLoader(Encoded(samples, swap, own_texts, template), batch_size=None,
                                         num_workers=args.workers, prefetch_factor=4 if args.workers else None)
    t0 = time.time()
    for done, (index, enc) in enumerate(loader):
        sample = samples[index]
        meta = sample["record"]["metadata"]
        o = others(sample)
        rec = {"id": sample["id"], "labels": sample["record"].get("labels") or {}, "swap_id": swap[index]["id"],
               "D": o["D"][0], "S": o["S"][0], "sim_D": (meta.get("speaker_sims") or {}).get(o["D"][0]),
               "sim_S": (meta.get("speaker_sims") or {}).get(o["S"][0]), "scores": {}}
        if ("own", "E") in enc:
            ids, labels, logits, _ = forward(enc[("own", "E")])
            pos = (labels != -100).nonzero().flatten()
            pos = pos[pos > 0]
            rec["own_agree"] = [int((logits[pos - 1].argmax(-1) == ids[pos]).sum()), int(pos.numel())]
        states = {}
        for key, cond in sorted(k for k in enc if k[0] != "own"):
            ids, labels, logits, audio = forward(enc[(key, cond)])
            rec["scores"][f"{key}{cond}"] = score(ids, labels, logits)
            if key == "T":
                states[cond] = (audio, enc[(key, cond)])
        # encoder selectivity at mixture tokens where only the target / only others speak
        a_true, e_true = states["E"]
        a_swap, _ = states["X"]
        n_enroll = conv_token_count(int(e_true["enroll_n_frames"]))
        n_tower = a_true[-1].shape[0]
        n_mix = n_tower - n_enroll - 1
        dur = float(rec["labels"].get("duration_s") or 0)
        if dur > 0 and n_mix > 0:
            t = (torch.arange(n_mix, dtype=torch.float32) + 0.5) * dur / n_mix
            in_t = torch.zeros(n_mix, dtype=torch.bool)
            in_o = torch.zeros(n_mix, dtype=torch.bool)
            for u in meta.get("window_utts") or []:
                span = (t >= u["start"]) & (t < u["start"] + u["duration"])
                if u["speaker"] == meta["target_speaker"]:
                    in_t |= span
                else:
                    in_o |= span
            rec["selectivity"] = {}
            for name, mask in {"target_only": in_t & ~in_o, "other_only": in_o & ~in_t, "overlap": in_t & in_o}.items():
                if int(mask.sum()) >= 3:
                    idx = (mask.nonzero().flatten() + n_enroll + 1).to(args.device)
                    rec["selectivity"][name] = {"n": int(mask.sum()),
                                                "layers": [sel(a, b, idx) for a, b in zip(a_true, a_swap)]}
        out.write(json.dumps(rec, ensure_ascii=False) + "\n")
        if (done + 1) % 50 == 0:
            out.flush()
            print(f"{done + 1}/{len(samples)} {(done + 1) / (time.time() - t0):.2f} samples/s", flush=True)
    out.close()
    print(f"done {len(samples)} in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
