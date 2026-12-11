"""Distil the offline AuT encoder into its causal, frame-by-frame version.

Teacher and student start from the same released weights and share the convolutional
front end exactly; they differ in what attention may read (see `audio.streaming_aut`).
The teacher sees Whisper's clip-level feature normalisation, the student the causal one,
so the student also learns to live with the features it gets at serving time.
"""

from __future__ import annotations

import io
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import Dataset

from open_audio_llm.audio.streaming_aut import MEL_PER_FRAME, StreamingAuTTower
from open_audio_llm.duplex.data import build_index
from open_audio_llm.duplex.features import HOP, log_mel, mel_filters


class EncoderDistiller(nn.Module):
    """Frozen offline teacher, trainable causal student, frame-wise feature matching."""

    def __init__(self, teacher: StreamingAuTTower, student: StreamingAuTTower):
        super().__init__()
        if teacher.attention != "block" or student.attention != "causal":
            raise ValueError("the teacher attends in blocks and the student causally")
        self.teacher = teacher.requires_grad_(False).eval()
        self.student = student
        self.last_metrics: dict = {}

    def train(self, mode: bool = True):
        super().train(mode)
        self.teacher.eval()
        return self

    def forward(self, teacher_features, student_features, feature_lens, **kwargs):
        with torch.no_grad():
            target, lengths = self.teacher(teacher_features, feature_lens)
        output, _ = self.student(student_features, feature_lens)
        valid = torch.arange(output.shape[1], device=output.device)[None, :] < lengths[:, None]
        output, target = output[valid].float(), target[valid].float()
        cosine = F.cosine_similarity(output, target, dim=-1)
        # Both terms are scale-free: the encoder ends in a LayerNorm.
        mse = F.mse_loss(output, target) / target.pow(2).mean().clamp_min(1e-8)
        loss = mse + (1.0 - cosine).mean()
        self.last_metrics = {"cosine": float(cosine.mean().detach()), "relative_mse": float(mse.detach())}
        return {"loss": loss}


class WaveDataset(Dataset):
    """Fixed-length 16 kHz crops for distillation.

    `compact` takes EmiliaDuplex-Compact parquet patterns (the user track of each
    session); `manifests` takes JSON-lines files with an `audio` path per line, which is
    how non-speech audio (events, music, noise) joins the mix.
    """

    def __init__(self, *, compact: list[str] | None = None, manifests: list[str] | None = None,
                 seconds: float = 30.0, index_cache: str | None = None, seed: int = 0):
        self.items: list[tuple] = []
        if compact:
            index = build_index(compact, index_cache)
            self.files = index["files"]
            self.items += [("compact", int(f), int(g), int(r))
                           for f, g, r in zip(index["file"], index["group"], index["row"])]
        for manifest in manifests or []:
            for line in Path(manifest).read_text().splitlines():
                if line.strip():
                    self.items.append(("file", json.loads(line)["audio"]))
        if not self.items:
            raise ValueError("the distillation set is empty")
        self.samples = int(seconds * 16000) // (HOP * MEL_PER_FRAME) * (HOP * MEL_PER_FRAME)
        self.seed = seed
        self._filters = None

    def __len__(self) -> int:
        return len(self.items)

    def _wave(self, item: tuple) -> torch.Tensor:
        import soundfile as sf

        if item[0] == "compact":
            import pyarrow.parquet as pq

            table = pq.ParquetFile(self.files[item[1]]).read_row_group(item[2], columns=["user_audio"])
            source = io.BytesIO(table.slice(item[3], 1).to_pylist()[0]["user_audio"]["bytes"])
        else:
            source = item[1]
        samples, rate = sf.read(source, dtype="float32", always_2d=True)
        if rate != 16000:
            raise ValueError(f"{item}: expected 16 kHz audio, got {rate}")
        return torch.from_numpy(samples).mean(dim=1)

    def __getitem__(self, index: int) -> dict:
        wave = self._wave(self.items[index])
        generator = torch.Generator().manual_seed(self.seed * 1_000_003 + index)
        if wave.shape[0] > self.samples:
            start = int(torch.randint(0, wave.shape[0] - self.samples + 1, (1,), generator=generator))
            wave = wave[start : start + self.samples]
        if wave.shape[0] < 16000:
            wave = F.pad(wave, (0, 16000 - wave.shape[0]))
        usable = wave.shape[0] // (HOP * MEL_PER_FRAME) * (HOP * MEL_PER_FRAME)
        wave = wave[:usable]
        if self._filters is None:
            self._filters = mel_filters()
        return {
            "teacher_features": log_mel(wave, self._filters, causal=False),
            "student_features": log_mel(wave, self._filters, causal=True),
        }


def collate_waves(batch: list[dict]) -> dict:
    longest = max(item["teacher_features"].shape[0] for item in batch)

    def pad(key):
        return torch.stack([
            F.pad(item[key], (0, 0, 0, longest - item[key].shape[0])) for item in batch
        ])

    return {
        "teacher_features": pad("teacher_features"),
        "student_features": pad("student_features"),
        "feature_lens": torch.tensor([item["teacher_features"].shape[0] for item in batch]),
    }
