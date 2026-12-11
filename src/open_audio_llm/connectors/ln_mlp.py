"""LayerNorm + two-layer GELU MLP connector, one LLM embedding per encoder frame."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from .base import Connector
from open_audio_llm.registry import connector_registry


@connector_registry.register("ln_mlp")
class LNMLPConnector(Connector):
    """`LayerNorm -> Linear -> GELU -> Linear`, no frame stacking.

    Same shape as the AmphionLive-1.0 audio projector, so a frame clock set by the
    encoder (one frame per 80 ms) is kept as is.
    """

    def __init__(self, config):
        super().__init__()
        input_dim = int(getattr(config, "input_dim"))
        output_dim = int(getattr(config, "output_dim"))
        self.norm = nn.LayerNorm(input_dim)
        self.fc1 = nn.Linear(input_dim, output_dim)
        self.fc2 = nn.Linear(output_dim, output_dim)

    def forward(self, hidden: torch.Tensor, lengths: torch.Tensor):
        hidden = hidden.to(self.fc1.weight.dtype)
        return self.fc2(F.gelu(self.fc1(self.norm(hidden)))), lengths.to(torch.long)
