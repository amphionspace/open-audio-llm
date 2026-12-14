"""LayerNorm + one linear layer connector, one LLM embedding per encoder frame."""

from __future__ import annotations

import torch
from torch import nn

from open_audio_llm.registry import connector_registry

from .base import Connector


@connector_registry.register("ln_linear")
class LNLinearConnector(Connector):
    """`LayerNorm -> Linear`: the single-layer control for `ln_mlp`, same frame clock."""

    def __init__(self, config):
        super().__init__()
        self.norm = nn.LayerNorm(int(config.input_dim))
        self.proj = nn.Linear(int(config.input_dim), int(config.output_dim))

    def forward(self, hidden: torch.Tensor, lengths: torch.Tensor):
        hidden = hidden.to(self.proj.weight.dtype)
        return self.proj(self.norm(hidden)), lengths.to(torch.long)
