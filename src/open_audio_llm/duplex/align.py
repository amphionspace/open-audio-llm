"""S1 alignment samples: one clip, an instruction and an answer as a duplex slot timeline.

S1 trains only the connector, so a sample is laid out the way the duplex stage opens a
reply (see `duplex.sequence`): the instruction as a system turn the model reads, one
closed frame per 80 ms of the clip on which the model stays silent, the last frame
writing `<|im_start|>`, the reply header as `out` slots, then the answer and
`<|im_end|>` as `out` slots. Only the answer and its end token are supervised; the yield
head has no target. Frame f hears audio block f (no lag): every block is heard before the
reply opens.

`source` is any map-style dataset whose items carry `messages` (the user turn's text is
the instruction, the last message is the answer) and `audios` (one 16 kHz clip: an array,
or WAV bytes as Catalog training items carry), such as `CatalogSwiftDataset` built without
`encode`.
"""

from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import Dataset

from open_audio_llm.data.qwen3_asr import _clip_samples
from open_audio_llm.duplex.features import HOP, MEL_PER_FRAME, log_mel, mel_filters
from open_audio_llm.duplex.sequence import FRAME, OUT, PROMPT, build_slot_sequence

FRAME_SAMPLES = HOP * MEL_PER_FRAME  # 80 ms at 16 kHz
REPLY_HEADER = "assistant\n<think></think>"  # what the duplex data writes after <|im_start|>


def frame_budget(seconds, sampling_rate: int, speed_factors=(1.0,)) -> tuple[np.ndarray, np.ndarray]:
    """Frames to budget per item, and which items may come out shorter than one frame.

    `seconds` are Catalog sampling costs: the clip stretched by the slowest speed plus one
    sample, as the record index stores them. The budget takes them as they are; the
    shortness check undoes the slowest stretch and applies the fastest one.
    """
    seconds = np.asarray(seconds, dtype=np.float64)
    slowest, fastest = min(1.0, *speed_factors), max(1.0, *speed_factors)
    budget = np.ceil(seconds * sampling_rate / FRAME_SAMPLES).astype(int)
    shortest = (seconds - 1 / sampling_rate) * slowest * sampling_rate / fastest
    return budget, shortest < FRAME_SAMPLES + 1


def _text_of(content) -> str:
    if isinstance(content, str):
        return content.replace("<audio>", "").strip()
    return "".join(part.get("text", "") for part in content if part.get("type") == "text").strip()


class AlignmentDataset(Dataset):
    def __init__(self, source, tokenizer, *, pad_id: int, turn_start_id: int, turn_end_id: int,
                 frames: np.ndarray):
        """`frames` (len(source),): 80 ms frames per item, for the frame-budget sampler."""
        if len(frames) != len(source):
            raise ValueError("one frame count per source item")
        self.source, self.tokenizer = source, tokenizer
        self.pad_id, self.turn_start_id, self.turn_end_id = pad_id, turn_start_id, turn_end_id
        self.frames = np.asarray(frames)
        self.header = tokenizer.encode(REPLY_HEADER, add_special_tokens=False)
        self._filters = None

    def __len__(self) -> int:
        return len(self.source)

    def set_epoch(self, epoch: int) -> None:
        """Catalog draws its augmentation from (epoch, item); keep it in step with the sampler."""
        if hasattr(self.source, "set_epoch"):
            self.source.set_epoch(epoch)

    def __getitem__(self, item: int) -> dict:
        sample = self.source[item]
        if len(sample["audios"]) != 1:
            raise ValueError("S1 samples carry exactly one clip")
        user = next(m for m in sample["messages"] if m["role"] == "user")
        prompt = self.tokenizer.encode(f"<|im_start|>system\n{_text_of(user['content'])}<|im_end|>",
                                       add_special_tokens=False)
        answer = self.tokenizer.encode(_text_of(sample["messages"][-1]["content"]), add_special_tokens=False)
        samples, _ = _clip_samples(sample["audios"][0], 16000)
        wave = torch.from_numpy(np.asarray(samples, dtype=np.float32))
        frames = wave.shape[0] // FRAME_SAMPLES
        if frames < 1:
            raise ValueError(f"item {item}: shorter than one 80 ms frame")
        tokens = prompt + [self.pad_id] * (frames - 1) + [self.turn_start_id] + self.header + answer + [self.turn_end_id]
        kinds = [PROMPT] * len(prompt) + [FRAME] * frames + [OUT] * (len(self.header) + len(answer) + 1)
        supervised = [False] * (len(prompt) + frames + len(self.header)) + [True] * (len(answer) + 1)
        sequence = build_slot_sequence(kinds, tokens, supervised, [0.0] * len(kinds), pad_id=self.pad_id,
                                       turn_start_id=self.turn_start_id, turn_end_id=self.turn_end_id,
                                       speaking=torch.zeros(frames, dtype=torch.bool))
        if not bool(sequence.closed[sequence.frame_slots].all()):
            raise AssertionError("every S1 frame must carry the clip")
        if self._filters is None:
            self._filters = mel_filters()
        features = log_mel(wave[: frames * FRAME_SAMPLES], self._filters, causal=True)
        return {
            "input_ids": sequence.input_ids,
            "labels": sequence.labels,
            "closed": sequence.closed,
            "after_yield": sequence.after_yield,
            "frame_slots": sequence.frame_slots,
            "yield_targets": sequence.yield_targets,
            "writing": sequence.writing,
            "input_features": features,
        }
