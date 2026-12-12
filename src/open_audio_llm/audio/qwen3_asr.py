"""Qwen3-ASR audio tower adapter."""

from __future__ import annotations

from importlib.util import find_spec
from typing import Union

import torch
import torch.nn.functional as F
from torch.nn.utils.rnn import pad_sequence

from .base import AudioTower
from open_audio_llm.registry import audio_tower_registry


@audio_tower_registry.register("qwen3asr")
class Qwen3ASRAudioTower(AudioTower):
    def __init__(self, config):
        super().__init__()
        self._native = find_spec("transformers.models.qwen3_asr") is not None
        if self._native:
            from transformers.models.qwen3_asr.modeling_qwen3_asr import (
                Qwen3ASREncoder as Encoder,
            )
        else:
            from qwen_asr.core.transformers_backend.modeling_qwen3_asr import (
                Qwen3ASRAudioEncoder as Encoder,
            )

        cfg_dict = config.to_dict() if hasattr(config, "to_dict") else dict(config)
        cfg_dict.pop("type", None)
        cfg_dict.setdefault("n_window", 50)
        cfg = Encoder.config_class(**cfg_dict)
        self.encoder = Encoder(cfg)
        self.output_dim = cfg.d_model
        if not self._native:
            self._strip_projection()

    def _strip_projection(self):
        for attr in ("proj1", "act", "proj2"):
            if hasattr(self.encoder, attr):
                setattr(self.encoder, attr, torch.nn.Identity())

    def forward(self, features: torch.Tensor, lengths: torch.Tensor):
        if self._native:
            width = features.shape[1]
            lengths = lengths.clamp(max=width)
            padding = -width % (2 * self.encoder.n_window)
            valid = torch.arange(width + padding, device=features.device) < lengths[:, None]
            padded = F.pad(features.transpose(1, 2), (0, padding))
            encoded = self.encoder(
                input_features=padded.masked_fill(~valid[:, None, :], 0),
                input_features_mask=valid,
            ).last_hidden_state
            output_lengths = self.get_output_lengths(lengths)
            sequences = encoded.split(output_lengths.tolist())
            return pad_sequence(sequences, batch_first=True), output_lengths

        seqs: list[torch.Tensor] = []
        lens: list[int] = []
        for b in range(features.shape[0]):
            t = min(max(int(lengths[b].item()), 0), features.shape[1])
            feat_ft = features[b, :t].transpose(0, 1).contiguous()
            out = self.encoder(feat_ft, feature_lens=lengths[b : b + 1].clamp(max=t))
            hidden = out.last_hidden_state
            seqs.append(hidden)
            lens.append(hidden.shape[0])
        return (
            pad_sequence(seqs, batch_first=True, padding_value=0.0),
            torch.tensor(lens, device=features.device, dtype=torch.long),
        )

    @staticmethod
    def get_output_lengths(input_lengths: Union[int, torch.Tensor]):
        leave = input_lengths % 100
        feat = (leave - 1) // 2 + 1
        return ((feat - 1) // 2 + 1 - 1) // 2 + 1 + (input_lengths // 100) * 13
