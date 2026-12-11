"""Duplex-specific modules: banded causal attention, input fusion and the yield head.

The math follows the AmphionLive-1.0 serving code (`model_serving/amphionlive1/model.py`
and `yield_head.py`, Apache-2.0), so the released `heads.safetensors` tensors map onto
these modules by name. Attention here is computed in blocks, which is equivalent to the
full masked attention but keeps a 3,000-slot training sequence affordable.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


class WindowLayer(nn.Module):
    """Pre-norm GELU block whose attention reaches `lookback` earlier positions.

    Position is carried only by a per-head bias over the distance to the key.
    """

    def __init__(self, dim: int, num_heads: int, ffn_dim: int, lookback: int, block: int = 256):
        super().__init__()
        if dim % num_heads:
            raise ValueError("dim must be divisible by num_heads")
        self.num_heads = num_heads
        self.lookback = lookback
        self.block = block
        self.norm1 = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, 3 * dim)
        self.out_proj = nn.Linear(dim, dim)
        self.norm2 = nn.LayerNorm(dim)
        self.linear1 = nn.Linear(dim, ffn_dim)
        self.linear2 = nn.Linear(ffn_dim, dim)
        self.relative_bias = nn.Parameter(torch.zeros(num_heads, lookback + 1))

    def _attend(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, offset: int):
        # q covers positions [offset, offset + tq) of the key range [0, tk).
        tq, tk = q.shape[2], k.shape[2]
        distance = (
            torch.arange(tq, device=q.device)[:, None] + offset
            - torch.arange(tk, device=q.device)[None, :]
        )
        bias = self.relative_bias[:, distance.clamp(0, self.lookback)]
        bias = bias.masked_fill((distance < 0) | (distance > self.lookback), float("-inf"))
        return F.scaled_dot_product_attention(q, k, v, attn_mask=bias.to(q.dtype).unsqueeze(0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, d = x.shape
        q, k, v = (
            self.qkv(self.norm1(x))
            .view(b, t, 3, self.num_heads, d // self.num_heads)
            .permute(2, 0, 3, 1, 4)
        )
        parts = []
        for start in range(0, t, self.block):
            end = min(start + self.block, t)
            left = max(start - self.lookback, 0)
            parts.append(
                self._attend(q[:, :, start:end], k[:, :, left:end], v[:, :, left:end], start - left)
            )
        attn = torch.cat(parts, dim=2)
        x = x + self.out_proj(attn.transpose(1, 2).reshape(b, t, d))
        return x + self.linear2(F.gelu(self.linear1(self.norm2(x))))


def _lookbacks(window: int, num_layers: int) -> list[int]:
    total = window - 1
    return [total // num_layers + int(i < total % num_layers) for i in range(num_layers)]


class UserChannelFusion(nn.Module):
    """Builds each slot's LLM input from its text carrier and its user-audio frame.

    `x = carrier + open_user_scale * open_user + residual_scale * up(LN(window))`.
    A closed slot (the model is listening) carries the user frame itself; an open slot
    carries a text or yield embedding and hears the user through the two scalar paths.
    Both scalars start at zero, so training begins from the plain text LLM.
    """

    def __init__(
        self,
        hidden_size: int,
        dim: int = 1024,
        window: int = 37,
        num_layers: int = 2,
        num_heads: int = 8,
        ffn_mult: int = 4,
    ):
        super().__init__()
        self.window_frames = window
        self.carrier_proj = nn.Linear(hidden_size, dim, bias=False)
        self.user_proj = nn.Linear(hidden_size, dim, bias=False)
        self.window_pad = nn.Parameter(torch.zeros(dim))
        self.window_transformer = nn.ModuleList(
            WindowLayer(dim, num_heads, ffn_mult * dim, lookback)
            for lookback in _lookbacks(window, num_layers)
        )
        self.norm = nn.LayerNorm(dim)
        self.up_proj = nn.Linear(dim, hidden_size, bias=False)
        self.residual_scale = nn.Parameter(torch.zeros(()))
        self.open_user_scale = nn.Parameter(torch.zeros(()))

    def window(self, z: torch.Tensor, history: torch.Tensor | None = None) -> torch.Tensor:
        if history is None:
            history = self.window_pad.to(z.dtype).expand(z.shape[0], self.window_frames - 1, -1)
        x = torch.cat([history, z], dim=1)
        for layer in self.window_transformer:
            x = layer(x)
        return x[:, history.shape[1]:]

    def forward(
        self,
        text: torch.Tensor,
        user: torch.Tensor,
        closed: torch.Tensor,
        history: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """`text`, `user`: (B, L, H); `closed`: (B, L) bool. Returns `(x, z)`.

        `history` holds the last `window - 1` rows of `z` when decoding step by step;
        it must already start with the learned padding rows.
        """
        closed = closed.unsqueeze(-1)
        carrier = torch.where(closed, user, text)
        proj_dtype = self.carrier_proj.weight.dtype
        z = self.carrier_proj(carrier.to(proj_dtype)) + self.user_proj(user.to(proj_dtype))
        window = self.up_proj(self.norm(self.window(z, history))).to(carrier.dtype)
        open_user = torch.where(closed, torch.zeros_like(user), user)
        x = (
            carrier
            + self.open_user_scale.to(carrier.dtype) * open_user
            + self.residual_scale.to(carrier.dtype) * window
        )
        return x, z

    def initial_history(self, batch: int, dtype: torch.dtype) -> torch.Tensor:
        return self.window_pad.to(dtype).expand(batch, self.window_frames - 1, -1).clone()


class CausalAudioYieldHead(nn.Module):
    """Audio-window Transformer + current Thinker state -> residual yield logit.

    Only physical audio frames enter the window. The last projection starts at zero,
    so the head initially leaves the plain `control_head` logit unchanged.
    """

    def __init__(
        self,
        hidden_size: int,
        audio_dim: int,
        dim: int = 1024,
        window: int = 37,
        num_layers: int = 4,
        num_heads: int = 8,
        ffn_mult: int = 4,
    ):
        super().__init__()
        self.window_frames = window
        self.null_hidden = nn.Parameter(torch.zeros(hidden_size))
        self.audio_proj = nn.Sequential(nn.LayerNorm(audio_dim), nn.Linear(audio_dim, dim))
        self.thinker_proj = nn.Sequential(nn.LayerNorm(hidden_size), nn.Linear(hidden_size, dim))
        self.layers = nn.ModuleList(
            WindowLayer(dim, num_heads, ffn_mult * dim, lookback)
            for lookback in _lookbacks(window, num_layers)
        )
        self.readout = nn.Sequential(
            nn.LayerNorm(2 * dim), nn.Linear(2 * dim, dim), nn.GELU(), nn.Linear(dim, 1)
        )
        nn.init.zeros_(self.readout[-1].weight)
        nn.init.zeros_(self.readout[-1].bias)

    def forward(
        self,
        hidden: torch.Tensor,
        audio: torch.Tensor,
        history: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """`hidden`: (B, F, H) Thinker states on physical frames; `audio`: (B, F, D)."""
        dtype = self.audio_proj[1].weight.dtype
        z = self.audio_proj(audio.to(dtype))
        z_all = z if history is None else torch.cat([history.to(z), z], dim=1)
        x = z_all
        for layer in self.layers:
            x = layer(x)
        audio_context = x[:, -hidden.shape[1]:]
        thinker_context = self.thinker_proj(hidden.to(dtype))
        residual = self.readout(torch.cat([thinker_context, audio_context], dim=-1)).squeeze(-1)
        keep = self.window_frames - 1
        return residual, z_all[:, -keep:] if keep else z_all[:, :0]
