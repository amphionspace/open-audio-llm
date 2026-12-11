"""EmiliaDuplex-Compact sessions as teacher-forced Thinker batches.

Each parquet row is one session: the user's 16 kHz mono track and a slot timeline that
already places every token on the 80 ms clock (see `duplex.sequence`). Token ids are in
the Qwen3.5 vocabulary, so the language model must use that tokenizer.
"""

from __future__ import annotations

import glob
import io
import json
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, Sampler

from open_audio_llm.duplex.features import MEL_PER_FRAME, log_mel, mel_filters
from open_audio_llm.duplex.sequence import IGNORE, build_slot_sequence, speaking_frames

_LIGHT_COLUMNS = ["training_clock_frames", "timing_status", "sampling_weight"]
_ROW_COLUMNS = [
    "session_id", "user_audio", "user_num_samples", "sample_rate_hz", "model_frame_samples",
    "training_clock_frames", "turns", "timeline_slots",
]


def build_index(patterns: list[str], cache: str | None = None) -> dict[str, np.ndarray | list]:
    """Locate every training-aligned row: `(file, row group, row in group, frames)`.

    Only three small columns are read. The result is cached as JSON when `cache` is set,
    keyed by the file list, because scanning thousands of shards takes minutes.
    """
    import pyarrow.parquet as pq

    files = sorted(path for pattern in patterns for path in glob.glob(pattern, recursive=True))
    if not files:
        raise FileNotFoundError(f"no parquet files match {patterns}")
    if cache and os.path.exists(cache):
        saved = json.loads(Path(cache).read_text())
        if saved["files"] == files:
            return {"files": files, **{k: np.asarray(saved[k]) for k in ("file", "group", "row", "frames")}}
    file_ids, groups, rows, frames = [], [], [], []
    for file_id, path in enumerate(files):
        parquet = pq.ParquetFile(path)
        for group in range(parquet.num_row_groups):
            table = parquet.read_row_group(group, columns=_LIGHT_COLUMNS).to_pydict()
            for row, (count, status, weight) in enumerate(zip(*(table[c] for c in _LIGHT_COLUMNS))):
                if status == "training_aligned" and (weight or 0) > 0:
                    file_ids.append(file_id)
                    groups.append(group)
                    rows.append(row)
                    frames.append(int(count))
    index = {"files": files, "file": np.asarray(file_ids), "group": np.asarray(groups),
             "row": np.asarray(rows), "frames": np.asarray(frames)}
    if cache:
        Path(cache).parent.mkdir(parents=True, exist_ok=True)
        Path(cache).write_text(json.dumps({k: (v if k == "files" else v.tolist()) for k, v in index.items()}))
    return index


class EmiliaDuplexCompact(Dataset):
    """Map-style dataset over EmiliaDuplex-Compact parquet shards."""

    def __init__(
        self,
        patterns: list[str],
        *,
        pad_id: int,
        turn_start_id: int,
        turn_end_id: int,
        user_frame_lag: int = 1,
        max_frames: int | None = None,
        index_cache: str | None = None,
        causal_features: bool = True,
    ):
        index = build_index(patterns, index_cache)
        keep = np.ones(len(index["frames"]), dtype=bool)
        if max_frames is not None:
            keep = index["frames"] <= max_frames
        self.files = index["files"]
        self.file, self.group, self.row, self.frames = (
            index[k][keep] for k in ("file", "group", "row", "frames")
        )
        self.pad_id, self.turn_start_id, self.turn_end_id = pad_id, turn_start_id, turn_end_id
        self.user_frame_lag = user_frame_lag
        self.causal_features = causal_features
        self._filters = None

    def __len__(self) -> int:
        return len(self.frames)

    def read_row(self, item: int) -> dict:
        import pyarrow.parquet as pq

        parquet = pq.ParquetFile(self.files[int(self.file[item])])
        table = parquet.read_row_group(int(self.group[item]), columns=_ROW_COLUMNS)
        return table.slice(int(self.row[item]), 1).to_pylist()[0]

    def user_wave(self, row: dict) -> torch.Tensor:
        """The user's track on the model clock: `frames * frame_samples` samples.

        Frame f hears audio block f - lag, so `lag` blocks of silence go in front and the
        same number of trailing blocks are never heard.
        """
        import soundfile as sf

        samples, rate = sf.read(io.BytesIO(row["user_audio"]["bytes"]), dtype="float32")
        if samples.ndim != 1 or rate != row["sample_rate_hz"]:
            raise ValueError(f"{row['session_id']}: expected mono {row['sample_rate_hz']} Hz audio")
        frame_samples = int(row["model_frame_samples"])
        total = int(row["training_clock_frames"]) * frame_samples
        wave = torch.from_numpy(samples)
        wave = F.pad(wave, (self.user_frame_lag * frame_samples, 0))[:total]
        return F.pad(wave, (0, total - wave.shape[0]))

    def __getitem__(self, item: int) -> dict:
        row = self.read_row(item)
        slots = row["timeline_slots"]
        frames = int(row["training_clock_frames"])
        frame_samples = int(row["model_frame_samples"])
        sequence = build_slot_sequence(
            [slot["kind"] for slot in slots],
            [slot["token_id"] for slot in slots],
            [bool(slot["text_supervised"]) for slot in slots],
            [slot["yield_label"] for slot in slots],
            pad_id=self.pad_id,
            turn_start_id=self.turn_start_id,
            turn_end_id=self.turn_end_id,
            speaking=speaking_frames(row["turns"], frames, frame_samples),
        )
        if sequence.frame_slots.shape[0] != frames:
            raise ValueError(f"{row['session_id']}: timeline has {sequence.frame_slots.shape[0]} "
                             f"frame slots, clock has {frames}")
        if self._filters is None:
            self._filters = mel_filters()
        features = log_mel(self.user_wave(row), self._filters, causal=self.causal_features)
        if features.shape[0] != frames * MEL_PER_FRAME:
            raise ValueError(f"{row['session_id']}: {features.shape[0]} mel frames for {frames} frames")
        return {
            "session_id": row["session_id"],
            "input_ids": sequence.input_ids,
            "labels": sequence.labels,
            "closed": sequence.closed,
            "after_yield": sequence.after_yield,
            "frame_slots": sequence.frame_slots,
            "yield_targets": sequence.yield_targets,
            "writing": sequence.writing,
            "input_features": features,
        }


def collate(batch: list[dict], pad_id: int) -> dict:
    """Right-pad slot tensors to the longest sequence and frame tensors to the longest clock."""
    slots = max(item["input_ids"].shape[0] for item in batch)
    frames = max(item["frame_slots"].shape[0] for item in batch)
    mels = max(item["input_features"].shape[0] for item in batch)

    def pad(key, length, value):
        return torch.stack([
            F.pad(item[key], (0, length - item[key].shape[0]), value=value) for item in batch
        ])

    return {
        "input_ids": pad("input_ids", slots, pad_id),
        "attention_mask": torch.stack([
            F.pad(torch.ones(item["input_ids"].shape[0], dtype=torch.long),
                  (0, slots - item["input_ids"].shape[0])) for item in batch
        ]),
        "labels": pad("labels", slots, IGNORE),
        "closed": pad("closed", slots, False),
        "after_yield": pad("after_yield", slots, False),
        "frame_slots": pad("frame_slots", frames, -1),
        "frame_mask": torch.stack([
            F.pad(torch.ones(item["frame_slots"].shape[0], dtype=torch.bool),
                  (0, frames - item["frame_slots"].shape[0])) for item in batch
        ]),
        "yield_targets": pad("yield_targets", frames, -1.0),
        "writing": pad("writing", frames, False),
        "input_features": torch.stack([
            F.pad(item["input_features"], (0, 0, 0, mels - item["input_features"].shape[0]))
            for item in batch
        ]),
        "feature_lens": torch.tensor([item["input_features"].shape[0] for item in batch]),
    }


class FrameBudgetSampler(Sampler[list[int]]):
    """Batches of similar length whose padded size stays under a frame budget.

    Sessions run from a few seconds to three minutes; batching them at random would
    spend most of each step on padding. Each epoch shuffles, sorts within large chunks,
    cuts batches under `max_frames` padded frames, shuffles the batches and deals them
    out to the ranks.
    """

    def __init__(self, frames: np.ndarray, max_frames: int, *, max_batch: int = 64,
                 chunk: int = 2048, seed: int = 0, rank: int = 0, world_size: int = 1):
        self.frames = np.asarray(frames)
        self.max_frames, self.max_batch, self.chunk = max_frames, max_batch, chunk
        self.seed, self.rank, self.world_size = seed, rank, world_size
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def batches(self) -> list[list[int]]:
        rng = np.random.default_rng(self.seed + self.epoch)
        order = rng.permutation(len(self.frames))
        batches: list[list[int]] = []
        for start in range(0, len(order), self.chunk):
            chunk = order[start : start + self.chunk]
            chunk = chunk[np.argsort(self.frames[chunk], kind="stable")]
            current: list[int] = []
            for item in chunk.tolist():
                longest = int(self.frames[item])  # sorted ascending: the newest is the longest
                if current and (len(current) + 1) * longest > self.max_frames or len(current) >= self.max_batch:
                    batches.append(current)
                    current = []
                current.append(item)
            if current:
                batches.append(current)
        rng.shuffle(batches)
        usable = len(batches) // self.world_size * self.world_size
        return batches[self.rank : usable : self.world_size]

    def __iter__(self):
        return iter(self.batches())

    def __len__(self) -> int:
        return len(self.batches())
