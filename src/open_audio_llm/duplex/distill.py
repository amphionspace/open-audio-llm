"""Distil the offline AuT encoder into its causal, frame-by-frame version.

Teacher and student start from the same released weights and share the convolutional
front end exactly; they differ in what attention may read (see `audio.streaming_aut`).
The teacher sees Whisper's clip-level feature normalisation, the student the causal one,
so the student also learns to live with the features it gets at serving time.

The recipe follows D2's encoder distillation (arXiv 2610.17124): the loss is its
frame-wise `L1 - log sigmoid(cosine)`, attention is fine-tuned in full at a small
learning rate and the feed-forward layers through LoRA. Our front end is unchanged, so
unlike D2 it stays frozen.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import Dataset

from open_audio_llm.audio.streaming_aut import MEL_PER_FRAME, StreamingAuTTower
from open_audio_llm.duplex.features import HOP, log_mel, mel_filters

_ATTENTION = (".q_proj.", ".k_proj.", ".v_proj.", ".out_proj.")


def prepare_student(student: StreamingAuTTower, *, train_from_layer: int = 1, ffn_lora_rank: int = 32):
    """Freeze the student except attention and feed-forward LoRA from `train_from_layer` up.

    Layers are numbered from 1. The front end, the layer norms and the layers below
    `train_from_layer` keep the teacher's weights.
    """
    from peft import LoraConfig, inject_adapter_in_model

    student.requires_grad_(False)
    trained = range(train_from_layer - 1, len(student.layers))
    if ffn_lora_rank > 0 and len(trained):
        pattern = rf"layers\.({'|'.join(str(i) for i in trained)})\.(fc1|fc2)"
        inject_adapter_in_model(
            LoraConfig(r=ffn_lora_rank, lora_alpha=2 * ffn_lora_rank, target_modules=pattern), student
        )
    for name, parameter in student.named_parameters():
        layer = name.split(".")[1] if name.startswith("layers.") else None
        if layer is not None and int(layer) in trained:
            parameter.requires_grad = "lora_" in name or any(part in name for part in _ATTENTION)
    return student


def merged_state(student: StreamingAuTTower) -> dict[str, torch.Tensor]:
    """The student's weights with LoRA folded in, loadable into a plain tower."""
    state = {}
    for name, value in student.state_dict().items():
        if "lora_" not in name:
            state[name.replace(".base_layer.", ".")] = value.detach().clone()
    for name, module in student.named_modules():
        if hasattr(module, "get_delta_weight") and hasattr(module, "base_layer"):
            for adapter in module.active_adapters:
                if adapter in module.lora_A:
                    state[f"{name}.weight"] += module.get_delta_weight(adapter).to(state[f"{name}.weight"])
    return state


def frame_loss(output: torch.Tensor, target: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """D2's distillation loss on (N, D) frames; also returns the mean cosine."""
    cosine = F.cosine_similarity(output, target, dim=-1)
    loss = (output - target).abs().mean() - F.logsigmoid(cosine).mean()
    return loss, cosine.mean()


class EncoderDistiller(nn.Module):
    """Frozen offline teacher, causal student, frame-wise feature matching.

    `layers` adds the same loss on intermediate layer outputs, weighted by `layer_weight`.
    """

    def __init__(self, teacher: StreamingAuTTower, student: StreamingAuTTower,
                 layers: tuple[int, ...] = (), layer_weight: float = 0.5):
        super().__init__()
        if teacher.attention != "block" or student.attention != "causal":
            raise ValueError("the teacher attends in blocks and the student causally")
        self.teacher = teacher.requires_grad_(False).eval()
        self.student = student
        self.layers, self.layer_weight = tuple(layers), layer_weight
        self.last_metrics: dict = {}

    def train(self, mode: bool = True):
        super().train(mode)
        self.teacher.eval()
        return self

    def forward(self, teacher_features, student_features, feature_lens, **kwargs):
        with torch.no_grad():
            target, lengths, target_taps = self.teacher.forward_layers(
                teacher_features, feature_lens, self.layers)
        output, _, taps = self.student.forward_layers(student_features, feature_lens, self.layers)
        valid = torch.arange(output.shape[1], device=output.device)[None, :] < lengths[:, None]
        loss, cosine = frame_loss(output[valid].float(), target[valid].float())
        metrics = {"cosine": float(cosine.detach()),
                   "norm_ratio": float((output[valid].norm(dim=-1).mean()
                                        / target[valid].norm(dim=-1).mean()).detach())}
        for layer in self.layers:
            extra, layer_cosine = frame_loss(taps[layer][valid].float(), target_taps[layer][valid].float())
            loss = loss + self.layer_weight * extra
            metrics[f"cosine_layer{layer}"] = float(layer_cosine.detach())
        self.last_metrics = metrics
        return {"loss": loss}


class WaveDataset(Dataset):
    """16 kHz crops of real audio for distillation, listed in JSON-lines manifests.

    Each line is `{"audio": path}` with optional `start` and `duration` in seconds and
    `channel` (an index; all channels are averaged without it). Speech, sound events,
    music and noise each come as their own manifests so the mix is explicit.

    A recording longer than `seconds` gives a new random crop each time it comes up, so
    epochs keep reaching new audio; `fixed_crops` pins one crop per line, for validation.
    """

    def __init__(self, manifests: list[str], *, seconds: float = 30.0, fixed_crops: bool = False):
        self.items: list[dict] = []
        for manifest in manifests:
            for line in Path(manifest).read_text().splitlines():
                if line.strip():
                    self.items.append(json.loads(line))
        if not self.items:
            raise ValueError("the distillation set is empty")
        frame = HOP * MEL_PER_FRAME
        self.samples = int(seconds * 16000) // frame * frame
        self.fixed_crops = fixed_crops
        self._filters = None

    def __len__(self) -> int:
        return len(self.items)

    def _wave(self, item: dict, generator: torch.Generator | None) -> torch.Tensor:
        import soundfile as sf

        with sf.SoundFile(item["audio"]) as handle:
            rate = handle.samplerate
            # Nearest sample: 16.24 * 16000 is 259839.99999999997, and truncating it would
            # lose the last 80 ms frame.
            first = round(float(item.get("start", 0.0)) * rate)
            total = handle.frames - first
            if item.get("duration") is not None:
                total = min(total, round(float(item["duration"]) * rate))
            wanted = math.ceil(self.samples * rate / 16000)
            if total > wanted:
                first += int(torch.randint(0, total - wanted + 1, (1,), generator=generator))
                total = wanted
            handle.seek(first)
            samples = handle.read(total, dtype="float32", always_2d=True)
        channel = item.get("channel")
        samples = samples[:, channel] if channel is not None else samples.mean(axis=1)
        if rate != 16000:
            from scipy.signal import resample_poly

            divisor = math.gcd(16000, rate)
            samples = resample_poly(samples, 16000 // divisor, rate // divisor).astype(np.float32)
        return torch.from_numpy(np.ascontiguousarray(samples))[: self.samples]

    def __getitem__(self, index: int) -> dict:
        # Without a generator the crop comes from the loader worker's own random stream.
        generator = torch.Generator().manual_seed(index) if self.fixed_crops else None
        wave = self._wave(self.items[index], generator)
        if wave.shape[0] < 16000:
            wave = F.pad(wave, (0, 16000 - wave.shape[0]))
        frame = HOP * MEL_PER_FRAME
        wave = wave[: wave.shape[0] // frame * frame]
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
