"""Context-correction SFT from 11.17, held by a replay KL to 11.17 (runs/zh-ctx-kl-anchor-20261126, README "设计").

Copy for oal-clean-teacher runs/ts-overlap-20261119 tasks/32 (stage 2) of oal-ctx-grpo feat/ctx-grpo-context-plan
44c80e0 (sha256 333d41126cda9f43...), with one change: an optional parameters.steps sets the step count directly
instead of views x the CE batches of one epoch per rank (a 10,000-hour Arabic CE stream makes the views rule
meaningless). Without parameters.steps the views rule applies unchanged. The loss is unchanged. Also: the exported
model.safetensors is made world-readable (save_file writes it 0600, unreadable off ACP when the job runs as root); and an
optional parameters.grad_accum (default 1, the old loop exactly): each step takes that many CE + replay micro-batches per
rank, each loss divided by it, so 1 node x 8 GPUs x 2 gives the global batch of 2 nodes x 8 GPUs x 1 (tasks/32 S2-noctx).

The cause it answers (runs/zh-ctx-grpo-k-20261122 README "TS 回退的来源"): SFT continued on a GRPO model with CE on the
recipe's labels pulls the model back toward its SFT state and undoes GRPO's TS calibration (the spelling-think control,
no context-correction data, from 11.06: v12 FA 2.70 -> 3.49*). Here CE is only on the context-correction stream, and
11.17's own task mix is replayed with token KL(11.17 || student) and no CE, as the TS line's tasks 25/28 do for the
audio tower (oal-clean-teacher runs/ts-overlap-20261119/scripts/ft_enc_replay.py). The KL is 0 at the start and only
resists drift.
- start and teacher: 11.17; the teacher is a second, frozen bf16 load of the whole model. Trainable as in the spelling-think
  control: everything except parameters.frozen_prefixes (token embedding, tied to lm_head; the audio tower's conv front
  end). MTP is not loaded; the exported checkpoints link 11.17's mtp/ (greedy outputs do not depend on it).
- each step, every rank: one batch of the CE stream (one sample) and one replay batch; loss = CE + kl_weight * KL;
  gradients averaged over the ranks by hand (as ft_enc_replay.py), clipped, AdamW in fp32 under bf16 autocast.
- parameters.ce_text_only (README "后续：CE 只训正文"): CE labels up to and including the first <asr_text> are dropped,
  so the CE stream trains the transcript only, not the "language <X>" token that carries the presence decision (None or a
  language); every CE sample must have one <asr_text> in its labels. Off when absent (the 11-26 arms).
- parameters.decision_kl_weight (README "后续 2：回放 KL 加在场判断项"): replay loss = token-mean KL + decision_kl_weight x
  the KL at each replay sample's presence decision, its second supervised token (the first must be "language"), which
  the token mean gives only about 5% of the weight. 0 when absent (the 11-26 and "CE 只训正文" arms); the decision KL is
  logged either way.
- parameters.decision_batch (README "后续 3：判断项用大批 TS 样本"): when > 0, decision_kl_weight applies instead to the
  mean decision KL of decision_batch TS samples (ts_positive / ts_negative) per rank per step, drawn from a second
  instance of the replay data with seed decision_seed (an independent stream; other tasks are skipped) and run in
  chunks of decision_micro_batch; the replay sample keeps only its token-mean KL, as the "CE 只训正文" arms, and its
  decision KL is logged as before (first sight, before any update on it). Follow-up 2 put the term on the one replay
  sample per rank, whose decision gradients barely agree between samples (tasks/09-eval-deckl "判定").
- steps = parameters.steps when set, else views x the CE batches of one epoch per rank, so each CE record is seen about
  `views` times; linear warmup, then cosine from lr to min_lr.
- parameters.frozen_audio_graphs (default true) captures repeated encoder lengths on compatible frozen BF16 SDPA
  towers. Short runs can disable graph warmup with false while retaining same-batch audio reuse.
- parameters.prewarm_audio_graphs records all lengths up front by default for runs of at least 512 steps on GPUs
  with at least 75 GiB. parameters.overlap_replay_audio defaults on for those runs and requires prewarming.
  It overlaps frozen replay encoding with CE decoding, then runs the teacher alongside the CE backward pass.
- rank 0 appends ms-swift shaped rows to <output_dir>/logging.jsonl (read by the launcher's W&B recorder) and the
  per-task replay KL to <output_dir>/replay-kl-by-task.jsonl.
- checkpoints at parameters.save_fractions of the steps: full model dirs under parameters.checkpoint_root (11.17's
  files, the trained tensors written over its weights, mtp/ linked to 11.17's), written by rank 0.
- parameters.dialog_ce (tasks/32 fifth round, README "第五轮"): plain-ASR turn-taking dialogues under CE, built as
  ft_enc_replay.py's Dialogues (DIALOG_KL, task 31) from the simulator's train pools: S1 talks alone 3-25 s, then the
  1-2 others and S1 take turns of 1-2 utterances up to 30-60 s; answer = every utterance's final text in time order.
  Task 31 held scene-asr's later-speaker drops with these under KL to 11.17; stage 2 had no such stream and dropped
  more in every run, and a KL to stage 1 could at best return to stage 1's own 166 drops (gate <= 154), so CE on the
  exact concatenated labels. Synthetic only (the real clips carry MOSS pseudo labels). A rank adds one dialogue CE
  micro-batch on the steps where (step + rank) % every == 0, loss weight `weight` (divided by grad_accum as CE).
  Off when absent.
- parameters.kl_teacher_text_rules (tasks/32 sixth round, README "第六轮"): the teacher's distribution in the replay KL
  is corrected to the training-text spec before the KL, in transcripts with Hanzi (text_rule_bits): where a space would
  break rule 7 (no space next to a Hanzi / full-width mark) or rule 5 (spaced single capitals) and the gold token has
  none, the teacher's whitespace-led tokens are removed; where the gold token starts with a digit (rule 9 wrote the
  number in digits), its Chinese-numeral-led tokens; where the gold starts with a Chinese numeral (rule 9 kept it), its
  digit-led tokens; the rest is renormalized. Stage 1 (the teacher) spaces Chinese from English in 20% of its mixed
  Chinese outputs and writes Chinese numerals the spec writes in digits in 6.3% of its Chinese outputs, while the CE
  targets follow the spec (0 / 340 rendered mixed samples spaced); round 5 still had 7.5% / 5.0%. Logged per log step as
  text_rule_<space|numeral|digit>_{positions, teacher_mass (mean probability removed), over_5pct}. Off when absent.
usage: torchrun ... -m ctx_kl_train --config EFFECTIVE.yaml --output_dir DIR   (the experiment launcher passes both)
"""
import argparse
import json
import io
import math
import os
import random
import re
import sys
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
from itertools import chain
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torch.distributed as dist
import torch.nn.functional as F
import yaml
from safetensors import safe_open
from safetensors.torch import save_file
from swift.model import get_model_processor
from swift.template import get_template

import open_audio_llm.integrations.ms_swift.register_qwen3_asr  # noqa: F401
from open_audio_llm.data.catalog_dataset import CatalogSwiftDataset, read_data_config
from open_audio_llm.data.catalog_sampler import CatalogBatchSampler
from open_audio_llm.training_stage import staged_model

# catalog_task codes CatalogSwiftDataset sets under objective.sample_mean (replay only; used for the per-task KL log).
TASKS = ("asr", "ts_positive", "ts_negative", "sot", "asr_hotwords", "asr_no_kl")
# Batch keys of training-only heads of the recipe; the Qwen3-ASR forward does not take them.
DROP = ("catalog_task", "twin_enroll_features", "ts_activity")
GRAD_BUCKET = 200_000_000  # floats per all-reduce, as ft_enc_replay.py
# Rank 0 writes a 4.7 GB checkpoint to quarkfs while the others wait in a barrier; NCCL's default 10 min may not cover it.
PG_TIMEOUT = timedelta(hours=1)
DECISION_TASKS = (1, 2)  # catalog_task codes of ts_positive, ts_negative


# Training-text spec (audio-data-contract docs/reference/training-text.md), in transcripts with Hanzi: rule 7, no space
# next to a CJK character, kana or full-width mark; rule 5, spaced single capitals are joined (K T V -> KTV); rule 9
# (final v4, user 11-27 "都统一阿拉伯数字"), numbers the spec writes in digits are digits, the rest stay Chinese numerals.
CJK_CHAR = re.compile(r"[\u3000-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uff00-\uffef]")
HANZI = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff]")
ZH_NUMERAL = "零〇一二三四五六七八九十百千万亿两幺"
WHITESPACE_LEAD = (b" ", b"\t", b"\n", "\u3000".encode())
# Teacher tokens a rule removes, by bit: whitespace-led (rules 7 / 5), Chinese-numeral-led and ASCII-digit-led (rule 9).
TEXT_RULES = ("space", "numeral", "digit")
NEG = -1e30  # finite, so exp() gives 0 and kl_div's 0 * (target - input) stays 0 (-inf would give NaN)


def token_bytes(tokenizer):
    """Each vocabulary id's UTF-8 bytes under byte-level BPE; b"" for added / special tokens (<asr_text>, <|im_end|>)."""
    from transformers.models.gpt2.tokenization_gpt2 import bytes_to_unicode

    byte_of = {c: b for b, c in bytes_to_unicode().items()}
    added = set(tokenizer.get_added_vocab().values())
    pieces = tokenizer.convert_ids_to_tokens(list(range(len(tokenizer))))
    return [b"" if i in added or not p or any(c not in byte_of for c in p) else bytes(byte_of[c] for c in p)
            for i, p in enumerate(pieces)]


def token_leads(tb):
    """Per vocabulary id, one bool per TEXT_RULES bit: starts with whitespace / a Chinese numeral / an ASCII digit."""
    def first(b):  # the token's first character when its first byte starts one
        return b.decode("utf-8", "ignore")[:1] if b and b[0] & 0xC0 != 0x80 else ""
    return [(b.startswith(WHITESPACE_LEAD), first(b) != "" and first(b) in ZH_NUMERAL, b[:1].isdigit()) for b in tb]


def text_rule_bits(gold, tb, asr_text):
    """One replay row's supervised token ids in order -> per position the TEXT_RULES bits of the teacher tokens to
    remove there. Only in a transcript (after <asr_text>) with Hanzi, and only where the gold token starts a character:
    - 1 (whitespace-led): the gold token has no leading whitespace and a space would break rule 7 (previous or next
      character is CJK / full-width) or rule 5 (a lone capital followed by a capital);
    - 2 (Chinese-numeral-led): the gold token starts with an ASCII digit (rule 9 wrote this number in digits);
    - 4 (ASCII-digit-led): the gold token starts with a Chinese numeral (rule 9 kept this one in Chinese)."""
    out = [0] * len(gold)
    if asr_text not in gold:
        return out
    start = gold.index(asr_text) + 1
    pieces = [tb[g] for g in gold[start:]]
    full = b"".join(pieces)
    if not HANZI.search(full.decode("utf-8", "ignore")):
        return out
    off = 0
    for k, piece in enumerate(pieces):
        here, off = off, off + len(piece)
        if piece and piece[0] & 0xC0 == 0x80:  # mid-character
            continue
        prev = full[:here].decode("utf-8", "ignore")[-2:]
        nxt = full[here:].decode("utf-8", "ignore")[:1]
        p0, p1 = prev[-2:-1], prev[-1:]
        bits = 0
        if not piece.startswith(WHITESPACE_LEAD):
            rule7 = bool(CJK_CHAR.match(p1) or CJK_CHAR.match(nxt))
            rule5 = ("A" <= p1 <= "Z") and not (p0.isascii() and p0.isalpha()) and ("A" <= nxt <= "Z")
            bits |= 1 if rule7 or rule5 else 0
        if piece[:1].isdigit():
            bits |= 2
        elif piece and nxt and nxt in ZH_NUMERAL:
            bits |= 4
        out[start + k] = bits
    return out


def first_item(items):
    """collate_fn of the decision stream: the one uncollated sample of a size-1 batch (kept or skipped by task)."""
    return items[0]


def configure_replay_audio(model, teacher):
    """Disable the SEP encoder's training-only gradient anchor and check reuse once after model.train()."""
    tower = model.thinker.audio_tower
    reference = teacher.thinker.audio_tower
    if any(param.requires_grad for param in tower.parameters()):
        return False
    if any(getattr(tower.config, key) for key in ("dropout", "attention_dropout", "activation_dropout")):
        return False
    tower.eval()
    if reference.training or any(param.requires_grad for param in reference.parameters()):
        return False
    if (type(tower) is not type(reference) or tower.config.to_dict() != reference.config.to_dict()
            or tower.config._attn_implementation != reference.config._attn_implementation
            or getattr(model, "_audio_encoder_batching_enabled", False)
            != getattr(teacher, "_audio_encoder_batching_enabled", False)):
        return False
    student_state = dict(tower.named_parameters()) | dict(tower.named_buffers())
    teacher_state = dict(reference.named_parameters()) | dict(reference.named_buffers())
    return student_state.keys() == teacher_state.keys() and all(
        value.device == teacher_state[name].device and value.dtype == teacher_state[name].dtype
        and torch.equal(value, teacher_state[name]) for name, value in student_state.items()
    )


def frozen_audio_graphs(model, teacher, share_audio):
    """Use one graph cache for the matching frozen towers on this rank."""
    from importlib.metadata import version

    tower = teacher.thinker.audio_tower
    if (not share_audio or getattr(model, "_audio_encoder_batching_enabled", False)
            or not getattr(tower, "_sep_token_patched", False) or not hasattr(tower, "sep_token")
            or tower.n_window != 50 or any(thinker.model.config._attn_implementation != "sdpa"
                                           for thinker in (model.thinker, teacher.thinker))
            or tower.config._attn_implementation != "sdpa" or not next(tower.parameters()).is_cuda
            or next(tower.parameters()).dtype != torch.bfloat16 or version("qwen-asr") != "0.0.6"):
        return None
    from open_audio_llm.integrations.ms_swift import audio_batching

    if not hasattr(audio_batching, "FrozenAudioGraphs"):
        return None
    return audio_batching.FrozenAudioGraphs(tower)


def merge_audio(thinker, inputs, audio):
    embeds = thinker.get_input_embeddings()(inputs["input_ids"])
    mask = thinker.get_placeholder_mask(inputs["input_ids"], inputs_embeds=embeds)
    return dict(inputs, input_features=None, inputs_embeds=embeds.masked_scatter(mask, audio.to(embeds)))


def graph_features(inputs, graphs):
    features = inputs.get("input_features")
    if (graphs is None or features is None or features.requires_grad or inputs.get("inputs_embeds") is not None
            or inputs.get("enrollment_lengths") is not None or inputs.get("feature_attention_mask") is None):
        return None
    lengths = inputs["feature_attention_mask"].sum(-1).tolist()
    return graphs(features, lengths, inputs.get("enroll_n_frames"))


def ce_inputs(model, batch, graphs):
    inputs = {key: value for key, value in batch.items() if key not in DROP}
    audio = graph_features(inputs, graphs)
    return inputs if audio is None else merge_audio(model.thinker, inputs, audio)


def replay_positions(labels, language, device):
    """Prepare supervised logits and decision offsets in collator order before GPU work."""
    mask = labels != -100
    sizes = mask.sum(1)
    assert bool((sizes >= 2).all()), "a replay sample without a presence-decision token"
    starts = sizes.cumsum(0) - sizes
    assert bool((labels[mask][starts] == language).all()), "a replay sample not starting with 'language'"
    coords = mask.nonzero().T.contiguous()
    return tuple(value.to(device, non_blocking=True) for value in (coords, starts + 1, sizes))


def prepare_sdpa_mask(thinker, inputs, host_mask):
    """Keep the no-padding check on the host and retain SDPA's native causal fast path."""
    if (host_mask is None or host_mask.ndim != 2 or inputs.get("position_ids") is not None
            or thinker.model.config._attn_implementation != "sdpa" or inputs.get("cache_position") is not None):
        return inputs
    mask = inputs["attention_mask"]
    positions, _ = thinker.get_rope_index(mask)
    width = mask.shape[-1]
    if bool(host_mask.all()):
        return dict(inputs, position_ids=positions, attention_mask=host_mask, cache_position=torch.arange(width))
    causal = torch.ones((width, width), device=mask.device, dtype=torch.bool).tril_()
    return dict(inputs, position_ids=positions, attention_mask=mask.bool()[:, None, None, :] & causal)


class ReplayOverlap:
    """A single worker per rank dispatches the frozen teacher on the audio stream."""

    def __init__(self, teacher, language, device):
        self.teacher = teacher
        self.language = language
        self.stream = torch.cuda.Stream(device=device)
        self.executor = ThreadPoolExecutor(max_workers=1)

    @torch.no_grad()
    def decode(self, batch, audio, coords):
        with (torch.cuda.device(self.stream.device), torch.cuda.stream(self.stream),
              torch.autocast("cuda", dtype=torch.bfloat16)):
            inputs = {key: value for key, value in batch.items() if key not in DROP and key != "labels"}
            teacher_inputs = merge_audio(self.teacher.thinker, inputs, audio)
            return self.teacher(**teacher_inputs, use_cache=False).logits[coords[0], coords[1]].float()


def backward_ce(model, batch, graphs, accum, replay=None, overlap=None):
    """Order the two uses of the shared graph pool, allowing the CE decoder to run alongside replay audio."""
    audio = None
    with torch.autocast("cuda", dtype=torch.bfloat16):
        inputs = ce_inputs(model, batch, graphs)
        if overlap is not None:
            positions = replay_positions(replay["labels"][:, 1:], overlap.language, overlap.stream.device)
            current = torch.cuda.current_stream(overlap.stream.device)
            overlap.stream.wait_stream(current)
            with torch.cuda.stream(overlap.stream):
                audio = graph_features(replay, graphs)
        loss = model(**inputs, use_cache=False).loss
    if audio is None:
        (loss / accum).backward()
        return loss, None
    pending = overlap.executor.submit(overlap.decode, replay, audio, positions[0])
    (loss / accum).backward()
    logits = pending.result()
    current.wait_stream(overlap.stream)
    audio.record_stream(current)
    logits.record_stream(current)
    return loss, (audio, logits, positions)


def replay_inputs(model, teacher, inputs, share_audio, graphs=None):
    """Encode this batch once, keeping each decoder's own text embeddings and gradient path."""
    features = inputs.get("input_features")
    if not share_audio or features is None or features.requires_grad:
        return inputs, inputs
    if inputs.get("inputs_embeds") is not None or inputs.get("enrollment_lengths") is not None:
        return inputs, inputs

    with torch.no_grad():
        audio = graph_features(inputs, graphs)
        if audio is None:
            audio = teacher.thinker.get_audio_features(
                features, feature_attention_mask=inputs.get("feature_attention_mask"),
                audio_feature_lengths=inputs.get("audio_feature_lengths"), enroll_n_frames=inputs.get("enroll_n_frames"),
            )
        teacher_inputs = merge_audio(teacher.thinker, inputs, audio)
    return teacher_inputs, merge_audio(model.thinker, inputs, audio)


def replay_targets(model, teacher, batch, language, share_audio, graphs, prefetched=None):
    inputs = {key: value for key, value in batch.items() if key not in DROP and key != "labels"}
    if prefetched is not None:
        audio, logits, positions = prefetched
        return merge_audio(model.thinker, inputs, audio), logits, positions
    positions = replay_positions(batch["labels"][:, 1:], language, batch["input_features"].device)
    teacher_inputs, student_inputs = replay_inputs(model, teacher, inputs, share_audio, graphs)
    rows, cols = positions[0]
    with torch.no_grad():
        logits = teacher(**teacher_inputs, use_cache=False).logits[rows, cols].float()
    return student_inputs, logits, positions


def decision_kl(model, teacher, batch, language, share_audio=False, graphs=None):
    """Per-row KL(teacher || student) at the presence decision, each row's second supervised token (the first must be
    "language"). Rows are right padded by the collator; the model is causal, so each row's logits ignore the padding."""
    labels = batch["labels"][:, 1:]
    mask = labels != -100
    order = mask.cumsum(1)
    first, second = mask & (order == 1), mask & (order == 2)
    assert bool((first.sum(1) == 1).all()) and bool((labels[first] == language).all()), "a row not starting with 'language'"
    assert bool((second.sum(1) == 1).all()), "a row without a presence-decision token"
    inputs = {k: v for k, v in batch.items() if k not in DROP and k != "labels"}
    teacher_inputs, student_inputs = replay_inputs(model, teacher, inputs, share_audio, graphs)
    with torch.no_grad():
        t_logits = teacher(**teacher_inputs, use_cache=False).logits[:, :-1][second].float()
    s_logits = model(**student_inputs, use_cache=False).logits[:, :-1][second].float()
    return F.kl_div(s_logits.log_softmax(-1), t_logits.log_softmax(-1), log_target=True, reduction="none").sum(-1)


# tasks/31 dialogue stream (ft_enc_replay.py DIALOG_*): total length (scene-asr's long dialogues are >= 30 s), S1's opening
# monologue, gaps between utterances, 3-speaker share, per-speaker level spread, noise floor.
DIALOG_SECONDS, DIALOG_OPENING, DIALOG_GAP = (30.0, 60.0), (3.0, 25.0), (0.15, 0.8)
DIALOG_THREE_SPEAKERS, DIALOG_LEVEL_DB, DIALOG_FLOOR_DB = 0.3, (-6.0, 0.0), -45.0


class Dialogues(torch.utils.data.IterableDataset):
    """ft_enc_replay.py's Dialogues without the real clips: built dialogues from `speakers` (the simulator's "mixed" train
    pool), encoded as plain ASR "language Chinese<asr_text>" + every utterance's text in time order."""

    def __init__(self, speakers, read_audio, encode, seed, rank):
        self.speakers, self.read_audio, self.encode, self.seed, self.rank = speakers, read_audio, encode, seed, rank

    def __iter__(self):
        info = torch.utils.data.get_worker_info()
        rng = random.Random(f"dialog-{self.seed}-r{self.rank}-w{info.id if info else 0}")
        spk = self.speakers
        names = sorted(spk)
        while True:
            who = rng.sample(names, 3 if rng.random() < DIALOG_THREE_SPEAKERS else 2)
            total, opening = rng.uniform(*DIALOG_SECONDS), rng.uniform(*DIALOG_OPENING)
            level = {x: 0.05 * 10 ** (rng.uniform(*DIALOG_LEVEL_DB) / 20) for x in who}
            utts, t, cur, first = [], 0.0, who[0], True
            while t < total:
                for _ in range(10 ** 6 if first else rng.choice((1, 2))):  # the opening: until it lasts `opening`
                    u = rng.choice(spk[cur])
                    utts.append((cur, u))
                    t += u.duration + 0.5 * sum(DIALOG_GAP)
                    if first and t >= opening:
                        break
                first = False
                cur = rng.choice([x for x in who if x != cur])
            parts, texts = [], []
            for x, u in utts:
                w = self.read_audio(u.path)
                r = float(np.sqrt(np.mean(np.square(w, dtype=np.float64)) + 1e-12))
                if r < 1e-4:  # a silent file: drop its text too
                    continue
                parts += [w * (level[x] / r), np.zeros(int(rng.uniform(*DIALOG_GAP) * 16000), np.float32)]
                texts.append(u.text)
            if not texts:
                continue
            a = np.concatenate(parts[:-1]).astype(np.float32)
            a += np.random.default_rng(rng.randrange(2 ** 32)).standard_normal(len(a)).astype(np.float32) * (
                0.05 * 10 ** (DIALOG_FLOOR_DB / 20))
            peak = np.abs(a).max()
            if peak > 0.99:
                a *= 0.99 / peak
            buf = io.BytesIO()
            sf.write(buf, a, 16000, format="WAV", subtype="FLOAT")
            yield self.encode({"messages": [{"role": "system", "content": ""}, {"role": "user", "content": "<audio>"},
                                            {"role": "assistant", "content": "language Chinese<asr_text>" + "".join(texts)}],
                               "audios": [buf.getvalue()]})


def training_stream(path, rank, world):
    dataset = CatalogSwiftDataset(read_data_config(path), message_format="qwen3_asr")
    sampler = CatalogBatchSampler(dataset, batch_size=1, rank=rank, world_size=world, shuffle=True)
    return dataset, sampler


def main():
    started = time.perf_counter()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--prepared-streams", type=Path)
    parser.add_argument("--stream-digests", type=json.loads)
    args = parser.parse_args()
    if (args.prepared_streams is None) != (args.stream_digests is None):
        parser.error("--prepared-streams and --stream-digests are required together")
    P = yaml.safe_load(Path(args.config).read_text())["parameters"]
    out = Path(args.output_dir)
    dist.init_process_group("nccl", timeout=PG_TIMEOUT)
    rank, world = dist.get_rank(), dist.get_world_size()
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dev = f"cuda:{torch.cuda.current_device()}"
    if rank == 0:
        out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(P["seed"])
    init_model = staged_model(P["init_model"])

    def load():
        loaded, proc = get_model_processor(init_model, model_type="amphion_asr_1.7b", torch_dtype=torch.bfloat16,
                                           attn_impl="sdpa", device_map=dev)
        loaded.thinker.audio_tower.config._attn_implementation = "sdpa"
        return loaded, proc

    def stage(name):
        print(f"startup rank={rank} {name} elapsed={time.perf_counter() - started:.3f}s", flush=True)

    parallel = P.get("parallel_startup", False)

    def prepare(name):
        path = P[name + "_data"]
        if args.prepared_streams is not None:
            from open_audio_llm.data.prepared_streams import load as load_prepared

            return load_prepared(path, rank, world, args.prepared_streams / name, args.stream_digests[name])
        dataset, sampler = training_stream(path, rank, world)
        if parallel:
            len(sampler)
        return dataset, sampler

    stage("distributed")
    with ThreadPoolExecutor(max_workers=2) as pool:
        if parallel:
            ce_future = pool.submit(prepare, "ce")
            replay_future = pool.submit(prepare, "replay")
        model, processor = load()
        stage("student")
        # A second load, not copy.deepcopy(model): attach_sep_token keeps the loaded thinker's own forward and
        # get_audio_features in closures, which deepcopy shares, so a copied teacher ran the student's thinker without its
        # enroll_n_frames (attempt 001: masked_scatter assertion on the first TS replay sample; the KL would have been 0).
        teacher = load()[0].eval().requires_grad_(False)
        stage("teacher")
    text_rules = bool(P.get("kl_teacher_text_rules", False))
    # per TEXT_RULES rule: positions corrected, teacher probability taken off them (sum), positions where it was > 0.05
    rule_acc = torch.zeros(len(TEXT_RULES), 3, device=dev)
    if text_rules:
        tb = token_bytes(processor.tokenizer)
        leads = torch.zeros(teacher.thinker.lm_head.weight.shape[0], len(TEXT_RULES), dtype=torch.bool, device=dev)
        leads[: len(tb)] = torch.tensor(token_leads(tb), device=dev)
        lead_indices = [lead.nonzero().flatten() for lead in leads.T]
    template = get_template(processor, max_length=None, template_type="amphion_asr_1.7b")
    template.set_mode("train")
    asr_text = processor.tokenizer.convert_tokens_to_ids("<asr_text>")
    text_only = bool(P.get("ce_text_only", False))
    (language,) = processor.tokenizer.encode("language", add_special_tokens=False)
    decision_weight = float(P.get("decision_kl_weight", 0.0))
    decision_n = int(P.get("decision_batch", 0))
    replay_decision_weight = 0.0 if decision_n else decision_weight  # the replay sample's own term (follow-up 2)

    def drop_prefix(labels):
        """Labels with every position up to and including each row's first <asr_text> set to -100."""
        hit = labels == asr_text
        assert bool(hit.any(1).all()), "a CE sample without <asr_text> in its labels"
        first = hit.int().argmax(1, keepdim=True)
        pos = torch.arange(labels.shape[1], device=labels.device)[None]
        return labels.masked_fill(pos <= first, -100)

    frozen = tuple(P["frozen_prefixes"])
    names, params = [], []
    for name, p in model.named_parameters():
        if name.startswith(frozen):
            p.requires_grad_(False)
            continue
        p.data = p.data.float()
        p.requires_grad_(True)
        names.append(name)
        params.append(p)
    found = {prefix for prefix in frozen if any(n.startswith(prefix) for n, _ in model.named_parameters())}
    assert found == set(frozen), set(frozen) - found  # a misspelt prefix would silently train that part
    opt = torch.optim.AdamW(params, lr=P["lr"], betas=(0.9, 0.999), eps=1e-8, weight_decay=P["weight_decay"])

    if parallel:
        ce_set, ce_sampler = ce_future.result()
        rp_set, rp_sampler = replay_future.result()
    else:
        ce_set, ce_sampler = prepare("ce")
        rp_set, rp_sampler = prepare("replay")
    ce_set.encode = rp_set.encode = template.encode
    stage("streams")
    ce_sampler.set_epoch(0)
    if decision_n:
        dc_config = read_data_config(P["replay_data"])
        assert int(P["decision_seed"]) != int(dc_config["seed"]), "the decision stream would repeat the replay stream"
        dc_config["seed"] = int(P["decision_seed"])
        dc_set = CatalogSwiftDataset(dc_config, encode=template.encode, message_format="qwen3_asr")
        dc_sampler = CatalogBatchSampler(dc_set, batch_size=1, rank=rank, world_size=world, shuffle=True)
    dialog = P.get("dialog_ce")
    if dialog:
        sys.path.insert(0, str(Path(dialog["tse_runtime"]) / "tse"))
        import tse_data  # the task 31 runtime copy (gen/, stems_lib.py beside it; SHA256SUMS there)
        pools = tse_data.setup(dialog["pools"])[1]
        dialog_set = Dialogues(pools["mixed"]["speakers"], tse_data.build.read_audio, template.encode, int(dialog["seed"]), rank)
        dialog_every, dialog_weight = int(dialog["every"]), float(dialog["weight"])
        assert dialog_every >= 1
    per_epoch = torch.tensor([len(ce_sampler)], device=dev)
    dist.all_reduce(per_epoch, op=dist.ReduceOp.MIN)
    accum = int(P.get("grad_accum", 1))
    assert accum >= 1 and not (accum > 1 and decision_n), "grad_accum > 1 is not wired into the decision stream"
    steps = int(P["steps"]) if P.get("steps") is not None else math.ceil(P["views"] * int(per_epoch) / accum)
    warmup = max(1, round(P["warmup_ratio"] * steps))
    saves = sorted({max(1, round(f * steps)) for f in P["save_fractions"]})

    def lr_at(step):
        if step <= warmup:
            return P["lr"] * step / warmup
        progress = (step - warmup) / max(1, steps - warmup)
        return P["min_lr"] + (P["lr"] - P["min_lr"]) * 0.5 * (1 + math.cos(math.pi * progress))

    def batches(dataset, sampler, workers, collate=template.data_collator, generator=None):
        epoch = 0
        while True:
            sampler.set_epoch(epoch)
            yield iter(torch.utils.data.DataLoader(dataset, batch_sampler=sampler, num_workers=workers,
                                                  collate_fn=collate, prefetch_factor=2, generator=generator))
            epoch += 1

    def to_dev(batch, replay=False):
        host = {"feature_attention_mask", "enroll_n_frames"} if graphs is not None else set()
        if replay:
            host.add("labels")
        host_mask = batch.get("attention_mask")
        batch = {key: value.to(dev, non_blocking=True) if torch.is_tensor(value) and key not in host else value
                 for key, value in batch.items()}
        batch["input_features"] = batch["input_features"].to(torch.bfloat16)
        if graphs is not None:
            batch = prepare_sdpa_mask(model.thinker, batch, host_mask)
        return batch

    def replay_kl(batch, prefetched=None):
        """Mean over supervised tokens of KL(teacher || student); the KL at each sample's presence decision (the token
        after "language": None or a language); per-sample values of both for the task log."""
        labels = batch["labels"][:, 1:]
        student_inputs, t_logits, targets = replay_targets(model, teacher, batch, language, share_audio, graphs, prefetched)
        (rows, cols), decisions, sizes = targets
        with torch.no_grad():
            if text_rules:
                bits = torch.tensor([bit for row in labels.tolist()
                                     for bit in text_rule_bits([token for token in row if token != -100], tb, asr_text)])
                for index, columns in enumerate(lead_indices):
                    positions = (bits & (1 << index)).nonzero().flatten()
                    if positions.numel():
                        selected = positions.to(dev, non_blocking=True)
                        hit = t_logits.index_select(0, selected)
                        removed = hit.softmax(-1).index_select(1, columns).sum(-1)
                        rule_acc[index, 0] += len(positions)
                        rule_acc[index, 1:] += torch.stack([removed.sum(), (removed > 0.05).sum().float()])
                        t_logits.index_copy_(0, selected, hit.masked_fill(leads[:, index], NEG))
        s_logits = model(**student_inputs, use_cache=False).logits[rows, cols].float()
        tok = F.kl_div(s_logits.log_softmax(-1), t_logits.log_softmax(-1), log_target=True, reduction="none").sum(-1)
        per = torch.zeros(len(sizes), device=dev).index_add_(0, rows, tok.detach()) / sizes
        decision = tok.index_select(0, decisions)
        return tok.mean(), decision.mean(), per, decision.detach()

    def allreduce():
        group, size = [], 0

        def flush():
            flat = torch.cat([p.grad.reshape(-1) for p in group])
            dist.all_reduce(flat, op=dist.ReduceOp.AVG)
            i = 0
            for p in group:
                n = p.grad.numel()
                p.grad.copy_(flat[i:i + n].view_as(p.grad))
                i += n

        for p in params:
            if p.grad is None:
                p.grad = torch.zeros_like(p)  # every rank must join every bucket
            group.append(p)
            size += p.grad.numel()
            if size >= GRAD_BUCKET:
                flush()
                group, size = [], 0
        if group:
            flush()

    def export(step):
        base = Path(P["export_base"])
        dst = Path(P["checkpoint_root"]) / f"checkpoint-{step}"
        tmp = dst.with_name(dst.name + ".partial")
        shutil.rmtree(tmp, ignore_errors=True)
        tmp.mkdir(parents=True)
        trained = {n: p.detach().to(torch.bfloat16).cpu() for n, p in zip(names, params)}
        handle = safe_open(str(base / "model.safetensors"), "pt")
        keys = list(handle.keys())
        assert set(trained) <= set(keys), sorted(set(trained) - set(keys))[:5]
        assert "thinker.lm_head.weight" not in trained and "thinker.model.embed_tokens.weight" not in trained
        weights = {}
        for k in keys:
            ref = handle.get_tensor(k)
            weights[k] = (trained[k].to(ref.dtype) if k in trained else ref).contiguous()
        save_file(weights, str(tmp / "model.safetensors"), metadata=handle.metadata())
        # save_file creates the file 0600; ACP jobs run as root, so the dev-machine user could not read the export
        # (tasks/32 rehearsal checkpoint-200).
        os.chmod(tmp / "model.safetensors", 0o644)
        for f in base.iterdir():
            if f.is_file() and f.name != "model.safetensors":
                shutil.copy2(f, tmp / f.name)
        (tmp / "mtp").symlink_to(base / "mtp")
        (tmp / "SOURCE.json").write_text(json.dumps(
            {"step": step, "steps": steps, "trained_tensors": len(trained), "base": str(base),
             "init_model": P["init_model"], "config": args.config,
             "mtp": "symlink to 11.17's mtp/ (not trained; greedy verification)"}, indent=1) + "\n")
        shutil.rmtree(dst, ignore_errors=True)
        tmp.rename(dst)
        print(f"saved {dst} ({len(trained)} trained tensors of {len(keys)})", flush=True)

    if rank == 0:
        print(f"{sum(p.numel() for p in params) / 1e6:.1f}M trainable in {len(params)} tensors; CE records {len(ce_set)}, "
              f"replay records {len(rp_set)}; {int(per_epoch)} CE batches per rank per epoch, {steps} steps x grad_accum {accum} "
              f"({'parameters.steps' if P.get('steps') is not None else str(P['views']) + ' views'}), "
              f"warmup {warmup}, saves at {saves}", flush=True)
    model.train()
    share_audio = configure_replay_audio(model, teacher)
    graphs = frozen_audio_graphs(model, teacher, share_audio) if P.get("frozen_audio_graphs", True) else None
    ce_epochs = batches(ce_set, ce_sampler, P["ce_workers"])
    rp_epochs = batches(rp_set, rp_sampler, P["replay_workers"])
    if parallel and not dialog:
        ce_it = chain(next(ce_epochs), chain.from_iterable(ce_epochs))
        rp_it = chain(next(rp_epochs), chain.from_iterable(rp_epochs))
    else:
        ce_it = chain.from_iterable(ce_epochs)
        rp_it = chain.from_iterable(rp_epochs)
    stage("loaders")
    overlap = None
    if graphs is not None:
        prewarm = steps >= graphs.max_graphs and torch.cuda.get_device_properties(dev).total_memory >= 75 * 2**30
        if P.get("prewarm_audio_graphs", prewarm):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                graphs.prewarm()
            if P.get("overlap_replay_audio", prewarm):
                overlap = ReplayOverlap(teacher, language, dev)
    if rank == 0:
        print(f"audio_tower.training={model.thinker.audio_tower.training} share_replay_audio={share_audio} "
              f"frozen_audio_graphs={graphs is not None} prewarmed={len(graphs.graphs) if graphs else 0} "
              f"overlap_replay_audio={overlap is not None}", flush=True)
    stage("graphs")
    if decision_n:
        # Its own generator: the loaders' worker seeds come from the default generator otherwise, and drawing them for
        # this stream would shift the CE and replay streams away from the "CE 只训正文" arms' (paired windows).
        dc_it = chain.from_iterable(batches(dc_set, dc_sampler, P["decision_workers"], collate=first_item,
                                           generator=torch.Generator().manual_seed(int(P["decision_seed"]))))
    if dialog:
        dl_it = iter(torch.utils.data.DataLoader(dialog_set, batch_size=1, num_workers=int(dialog["workers"]),
                                                 collate_fn=template.data_collator, prefetch_factor=2,
                                                 persistent_workers=True, generator=torch.Generator().manual_seed(int(dialog["seed"]))))
    dl_acc = torch.zeros(2, device=dev)  # dialogue CE sum, dialogue batches
    acc = torch.zeros(4, device=dev)  # CE sum, KL sum, steps since the last log, decision KL sum
    task_sum = torch.zeros(len(TASKS), device=dev)
    task_dec = torch.zeros(len(TASKS), device=dev)
    task_n = torch.zeros(len(TASKS), device=dev)
    dcb_sum = torch.zeros(len(TASKS), device=dev)  # decision-batch KL by task
    dcb_n = torch.zeros(len(TASKS), device=dev)
    t_log = time.time()
    for step in range(1, steps + 1):
        lr = lr_at(step)
        for group in opt.param_groups:
            group["lr"] = lr
        for _ in range(accum):  # accum = 1: one pass, the division by 1 is exact (same gradients as before)
            cb = to_dev(next(ce_it))
            if text_only:
                cb["labels"] = drop_prefix(cb["labels"])
            rb = to_dev(next(rp_it), replay=True) if overlap is not None else None
            ce, prefetched = backward_ce(model, cb, graphs, accum, rb, overlap)
            if rb is None:
                rb = to_dev(next(rp_it), replay=True)
            tasks = rb["catalog_task"]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                kl, dec, per, per_dec = replay_kl(rb, prefetched)
                (P["kl_weight"] * (kl + replay_decision_weight * dec) / accum).backward()
            del prefetched
            # per micro-batch / accum, so acc[2] still counts steps and the logged means are over all micro-batches
            acc += torch.stack([ce.detach().float(), kl.detach().float(), torch.ones((), device=dev),
                                dec.detach().float()]) / accum
            task_sum.index_add_(0, tasks, per)
            task_dec.index_add_(0, tasks, per_dec)
            task_n.index_add_(0, tasks, torch.ones_like(per))
        if dialog and (step + rank) % dialog_every == 0:
            db = to_dev(next(dl_it))
            with torch.autocast("cuda", dtype=torch.bfloat16):
                ce_d = model(**ce_inputs(model, db, graphs), use_cache=False).loss
            (dialog_weight * ce_d / accum).backward()
            dl_acc += torch.stack([ce_d.detach().float(), torch.ones((), device=dev)])
        if decision_n:
            kept = []
            while len(kept) < decision_n:
                item = next(dc_it)
                if int(item["catalog_task"]) in DECISION_TASKS:
                    kept.append(item)
            for i in range(0, decision_n, P["decision_micro_batch"]):
                db = to_dev(template.data_collator(kept[i:i + P["decision_micro_batch"]]))
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    d = decision_kl(model, teacher, db, language, share_audio, graphs)
                    (P["kl_weight"] * decision_weight * d.sum() / decision_n).backward()
                dcb_sum.index_add_(0, db["catalog_task"], d.detach())
                dcb_n.index_add_(0, db["catalog_task"], torch.ones_like(d.detach()))
        allreduce()
        grad_norm = torch.nn.utils.clip_grad_norm_(params, P["max_grad_norm"])
        opt.step()
        opt.zero_grad(set_to_none=True)
        if step % P["log_every"] == 0 or step == steps or step <= 3:
            stats = torch.cat([acc, task_sum, task_dec, task_n, dcb_sum, dcb_n])
            dist.all_reduce(stats)
            dist.all_reduce(rule_acc)
            dist.all_reduce(dl_acc)
            dialog_mean = (dl_acc[0] / dl_acc[1]).item() if dl_acc[1] > 0 else None
            n = stats[2].clamp_min(1)
            ce_mean, kl_mean, dec_mean = (stats[0] / n).item(), (stats[1] / n).item(), (stats[3] / n).item()
            k = len(TASKS)
            ts, td, tn = stats[4:4 + k], stats[4 + k:4 + 2 * k], stats[4 + 2 * k:4 + 3 * k]
            bs, bn = stats[4 + 3 * k:4 + 4 * k], stats[4 + 4 * k:]
            batch_mean = (bs.sum() / bn.sum().clamp_min(1)).item()
            if rank == 0:
                speed = (time.time() - t_log) / max(1, int(acc[2].item()))
                anchored = batch_mean if decision_n else dec_mean
                row = {"loss": ce_mean + P["kl_weight"] * (kl_mean + decision_weight * anchored), "ce_asr": ce_mean,
                       "replay_kl": kl_mean, "replay_kl_decision": dec_mean,
                       **({"decision_batch_kl": batch_mean} if decision_n else {}),
                       **({"ce_dialog": dialog_mean, "dialog_batches": int(dl_acc[1].item())} if dialog else {}),
                       **({f"text_rule_{name}_{key}": v for i, name in enumerate(TEXT_RULES) for key, v in
                           (("positions", int(rule_acc[i, 0].item())),
                            ("teacher_mass", (rule_acc[i, 1] / rule_acc[i, 0].clamp_min(1)).item()),
                            ("over_5pct", int(rule_acc[i, 2].item())))} if text_rules else {}),
                       "grad_norm": grad_norm.item(), "learning_rate": lr,
                       "memory(GiB)": torch.cuda.max_memory_allocated() / 2 ** 30, "train_speed(s/it)": speed,
                       "global_step/max_steps": f"{step}/{steps}"}
                with (out / "logging.jsonl").open("a") as f:
                    f.write(json.dumps(row) + "\n")
                by_task = {name: (ts[i] / tn[i]).item() for i, name in enumerate(TASKS) if tn[i] > 0}
                by_task.update({f"{name}_decision": (td[i] / tn[i]).item() for i, name in enumerate(TASKS) if tn[i] > 0})
                by_task.update({f"{name}_decision_batch": (bs[i] / bn[i]).item() for i, name in enumerate(TASKS)
                                if bn[i] > 0})
                with (out / "replay-kl-by-task.jsonl").open("a") as f:
                    f.write(json.dumps({"step": step, **by_task}) + "\n")
                print(f"step {step}/{steps} ce {ce_mean:.4f} kl {kl_mean:.5f} dec {dec_mean:.5f} "
                      f"{f'decbatch {batch_mean:.5f} ' if decision_n else ''}{f'dlg {dialog_mean:.4f} ' if dialog and dialog_mean is not None else ''}gn {grad_norm.item():.2f} "
                      f"lr {lr:.3g} mem {row['memory(GiB)']:.1f}G {speed:.2f}s/it", flush=True)
            acc.zero_()
            task_sum.zero_()
            task_dec.zero_()
            task_n.zero_()
            dcb_sum.zero_()
            dcb_n.zero_()
            dl_acc.zero_()
            rule_acc.zero_()
            t_log = time.time()
        if step in saves:
            if rank == 0:
                export(step)
            dist.barrier()
    dist.barrier()
    if overlap is not None:
        overlap.executor.shutdown()
    dist.destroy_process_group()
    os._exit(0)  # as ft_enc_replay.py: live DataLoader workers of the endless generators can hold the exit


if __name__ == "__main__":
    main()
