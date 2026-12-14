"""Distil the offline AuT encoder into its causal, frame-by-frame version.

Teacher and student start from the same released weights and share the convolutional
front end exactly; they differ in what attention may read (see `audio.streaming_aut`).
The teacher sees Whisper's clip-level feature normalisation, the student the causal one,
so the student also learns to live with the features it gets at serving time.

The recipe follows D2's encoder distillation (arXiv 2610.17124): the loss is its
frame-wise `L1 - log sigmoid(cosine)`, attention is fine-tuned in full at a small
learning rate and the feed-forward layers through LoRA. Our front end is unchanged, so
unlike D2 it stays frozen.

Two teachers. `block` is the re-chunked tower in its bidirectional mode, on the student's
80 ms clock by construction. `released` (`ReleasedAuTTeacher`) runs the encoder exactly as
released and reads its frames on the student's clock by interpolation in time. On the E1
probes (linear CTC on AISHELL-1 / LibriSpeech) the released encoder scored 12.32 % CER and
23.66 % WER, read on the 80 ms grid 12.75 % / 24.15 %, and the block teacher with 13-frame
chunks 14.1 % / 27.3 %.
"""

from __future__ import annotations

import json
import math
import os
import random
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


def released_to_grid(frames: torch.Tensor, count: int) -> torch.Tensor:
    """(released frames, D) -> (count, D) on the 80 ms grid.

    The released encoder cuts 100-mel conv chunks and gives 13 frames each: frame j of
    chunk k is centred on mel frame 100k + 8j (three stride-2 convolutions, kernel 3,
    padding 1), and the 13th reaches into the chunk's padding. Frame n of the 80 ms grid is
    centred on mel frame 8n. Each grid frame interpolates linearly in mel time between the
    two released frames around it, held at the ends: in every 2 s the first 13 frames are
    taken as they are and the next 12 are averages of two neighbours.
    """
    if frames.shape[0] == 1:
        return frames.expand(count, -1)
    index = torch.arange(frames.shape[0], device=frames.device)
    centres = (100 * (index // 13) + 8 * (index % 13)).float()
    target = 8.0 * torch.arange(count, device=frames.device)
    left = (torch.searchsorted(centres, target, right=True) - 1).clamp(0, frames.shape[0] - 2)
    weight = ((target - centres[left]) / (centres[left + 1] - centres[left])).clamp(0, 1)
    return torch.lerp(frames[left].float(), frames[left + 1].float(), weight[:, None])


class ReleasedAuTTeacher(nn.Module):
    """The AuT encoder exactly as released, read on the student's 80 ms clock.

    Runs transformers' Qwen3-Omni audio encoder (100-mel conv chunks, 8 s attention windows)
    on flash-attention, takes the output of `ln_post` (before the encoder's own projection,
    where the student ends too) and interpolates it onto the student's frames
    (`released_to_grid`). Gives the last layer only. It keeps per-call state, so run it on
    one GPU or under DDP (one process per GPU), not `nn.DataParallel`.
    """

    def __init__(self, encoder: nn.Module):
        super().__init__()
        self.encoder = encoder.requires_grad_(False).eval()
        self._out: list[torch.Tensor] = []
        encoder.ln_post.register_forward_hook(lambda module, args, output: self._out.append(output))

    @classmethod
    def from_pretrained(cls, model_dir: str, prefix: str = "thinker.audio_tower.") -> "ReleasedAuTTeacher":
        from safetensors import safe_open
        from transformers import AutoConfig
        from transformers.models.qwen3_omni_moe.modeling_qwen3_omni_moe import Qwen3OmniMoeAudioEncoder

        config = AutoConfig.from_pretrained(model_dir).thinker_config.audio_config
        # transformers 4.57 builds the 8 s attention windows only on the flash-attention
        # path; with sdpa every frame of the concatenated batch would see every other one.
        config._attn_implementation = "flash_attention_2"
        encoder = Qwen3OmniMoeAudioEncoder(config)
        if encoder.config._attn_implementation != "flash_attention_2":
            raise RuntimeError("the released teacher must run on flash-attention")
        root = Path(model_dir)
        weight_map = json.loads((root / "model.safetensors.index.json").read_text())["weight_map"]
        state = {}
        for shard in sorted({shard for key, shard in weight_map.items() if key.startswith(prefix)}):
            with safe_open(str(root / shard), framework="pt") as handle:
                for key in handle.keys():
                    if key.startswith(prefix):
                        state[key[len(prefix):]] = handle.get_tensor(key)
        missing, unexpected = encoder.load_state_dict(state, strict=False)
        if unexpected or [key for key in missing if "positional_embedding" not in key]:
            raise ValueError(f"{model_dir}: AuT weights do not fit, missing {missing[:4]} unexpected {unexpected[:4]}")
        return cls(encoder.to(torch.bfloat16))

    def train(self, mode: bool = True):
        super().train(mode)
        self.encoder.eval()
        return self

    def released_frames(self, features: torch.Tensor, lengths: torch.Tensor) -> list[torch.Tensor]:
        """Mel (B, T_mel, n_mels) -> each clip's released frames, (n_b, D)."""
        from transformers.models.qwen3_omni_moe.modeling_qwen3_omni_moe import (
            _get_feat_extract_output_lengths,
        )

        dtype = self.encoder.conv2d1.weight.dtype

        def run(rows):
            self._out.clear()
            flat = torch.cat([features[i, : int(lengths[i])] for i in rows]).T.to(dtype)
            # As released (and as in E1): the encoder's own dtype throughout, not the
            # trainer's mixed precision, which would keep layer norms in fp32.
            with torch.autocast(device_type=flat.device.type, enabled=False):
                self.encoder(flat, feature_lens=lengths[rows].to(flat.device))
            counts = _get_feat_extract_output_lengths(lengths[rows]).tolist()
            return self._out.pop().split(counts)

        # The encoder pads every chunk to the batch's longest one, which only clips under
        # 100 mel frames (one short chunk) notice; those run alone, as they would by themselves.
        out: list[torch.Tensor | None] = [None] * features.shape[0]
        full = [i for i in range(features.shape[0]) if int(lengths[i]) >= 100]
        if full:
            for i, frames in zip(full, run(full)):
                out[i] = frames
        for i in range(features.shape[0]):
            if out[i] is None:
                out[i] = run([i])[0]
        return out

    @torch.no_grad()
    def forward_frames(self, features: torch.Tensor, lengths: torch.Tensor, frames: torch.Tensor) -> torch.Tensor:
        """(B, max(frames), D) targets: each clip's released output on its first `frames[b]` grid frames."""
        released = self.released_frames(features, lengths)
        target = torch.zeros(features.shape[0], int(frames.max()), released[0].shape[-1], device=features.device)
        for b, clip in enumerate(released):
            target[b, : int(frames[b])] = released_to_grid(clip, int(frames[b]))
        return target


def frame_loss(output: torch.Tensor, target: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """D2's distillation loss on (N, D) frames; also returns the mean cosine."""
    cosine = F.cosine_similarity(output, target, dim=-1)
    loss = (output - target).abs().mean() - F.logsigmoid(cosine).mean()
    return loss, cosine.mean()


class EncoderDistiller(nn.Module):
    """Frozen offline teacher, causal student, frame-wise feature matching.

    `layers` adds the same loss on intermediate layer outputs, weighted by `layer_weight`
    (block teacher only). `chunk_choices` trains one student for several causal chunk
    sizes: each training step draws one of them (independently on each rank, see
    `draw_chunk`); evaluation and everything outside `forward` keep the student's own
    `causal_chunk_frames`.
    """

    def __init__(self, teacher: StreamingAuTTower | ReleasedAuTTeacher, student: StreamingAuTTower,
                 layers: tuple[int, ...] = (), layer_weight: float = 0.5,
                 chunk_choices: tuple[int, ...] = (), seed: int = 0):
        super().__init__()
        if chunk_choices and (min(chunk_choices) < 1 or student.causal_chunk_frames not in chunk_choices):
            raise ValueError(f"chunk choices {chunk_choices} must be positive and include the student's "
                             f"own {student.causal_chunk_frames}")
        self.chunk_choices, self.chunk = tuple(chunk_choices), student.causal_chunk_frames
        self.chunk_seed = f"{seed}:{os.environ.get('RANK', '0')}"
        self.update: int | None = None  # the trainer's global step (`ChunkStep`); else forwards are counted
        self.forwards = 0
        if student.attention != "causal":
            raise ValueError("the student attends causally")
        if isinstance(teacher, ReleasedAuTTeacher):
            if layers:
                raise ValueError("the released teacher gives its last layer only")
        elif teacher.attention != "block":
            raise ValueError("a tower teacher attends in blocks")
        self.teacher = teacher.requires_grad_(False).eval()
        self.student = student
        self.layers, self.layer_weight = tuple(layers), layer_weight
        self.last_metrics: dict = {}

    def draw_chunk(self) -> int:
        """This step's chunk size, a function of seed, rank and step only: a resumed run draws
        what an uninterrupted one would, and the micro-batches of one update share it."""
        step = self.update if self.update is not None else self.forwards
        return self.chunk_choices[random.Random(f"{self.chunk_seed}:{step}").randrange(len(self.chunk_choices))]

    def train(self, mode: bool = True):
        super().train(mode)
        self.teacher.eval()
        return self

    def forward(self, teacher_features, student_features, feature_lens, teacher_lens=None, **kwargs):
        """`feature_lens` counts the student's mel frames (whole 80 ms frames); the teacher's
        features may run a few mel frames longer (`teacher_lens`), up to the end of the audio."""
        teacher_lens = feature_lens if teacher_lens is None else teacher_lens
        chunk = self.draw_chunk() if self.training and self.chunk_choices else self.chunk
        self.forwards += 1
        self.student.causal_chunk_frames = chunk  # read by the attention mask only
        try:
            output, lengths, taps = self.student.forward_layers(student_features, feature_lens, self.layers)
        finally:
            self.student.causal_chunk_frames = self.chunk
        with torch.no_grad():
            if isinstance(self.teacher, ReleasedAuTTeacher):
                target, target_taps = self.teacher.forward_frames(teacher_features, teacher_lens, lengths), {}
            else:
                target, teacher_frames, target_taps = self.teacher.forward_layers(
                    teacher_features, teacher_lens, self.layers)
                if not torch.equal(teacher_frames, lengths):
                    raise ValueError("teacher and student disagree on the number of 80 ms frames")
        target = target[:, : output.shape[1]]
        target_taps = {layer: tap[:, : output.shape[1]] for layer, tap in target_taps.items()}
        valid = torch.arange(output.shape[1], device=output.device)[None, :] < lengths[:, None]
        loss, cosine = frame_loss(output[valid].float(), target[valid].float())
        metrics = {"cosine": float(cosine.detach()), "chunk": chunk,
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
        # The cap applies to the teacher's audio; the student keeps its whole 80 ms frames.
        self.samples = round(seconds * 16000)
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
        frame = HOP * MEL_PER_FRAME
        if wave.shape[0] < frame:
            raise ValueError(f"{self.items[index]['audio']}: shorter than one 80 ms frame")
        if self._filters is None:
            self._filters = mel_filters()
        # The student gets whole 80 ms frames; the teacher reads the clip to its true end
        # (no padding: an offline teacher would let added silence into every frame).
        return {
            "teacher_features": log_mel(wave, self._filters, causal=False),
            "student_features": log_mel(wave[: wave.shape[0] // frame * frame], self._filters, causal=True),
        }


def collate_waves(batch: list[dict]) -> dict:
    def pad(key):
        longest = max(item[key].shape[0] for item in batch)
        return torch.stack([F.pad(item[key], (0, 0, 0, longest - item[key].shape[0])) for item in batch])

    return {
        "teacher_features": pad("teacher_features"),
        "student_features": pad("student_features"),
        "feature_lens": torch.tensor([item["student_features"].shape[0] for item in batch]),
        "teacher_lens": torch.tensor([item["teacher_features"].shape[0] for item in batch]),
    }
