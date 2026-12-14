"""The Qwen3 AuT audio encoder on a strict 80 ms clock, offline or causal.

AuT (Qwen3-Omni, Qwen3-ASR) reads 100-frame mel chunks through three stride-2
convolutions and attends in both directions inside 8 s windows. Two facts make it easy to
run live:

- A convolution output depends on mel frames `8i - 7 .. 8i + 7` of its chunk only, so
  encoder frame `i` is complete once its own 80 ms of audio has arrived.
- Everything that reads the future is the bidirectional self-attention.

This tower keeps the released weights and parameter names and changes two things. It
cuts chunks of `chunk_frames * 8` mel frames (96 by default) instead of 100, which gives
exactly 12 frames per chunk, one per 80 ms, at positions the encoder saw in pre-training
(the released chunking yields 13 frames per second with a short last frame). The
duplex configurations use `chunk_frames=13` (104-mel chunks, the released 13 positions per
chunk) with a 104-frame window: on the E1 probes that read closer to the released encoder
than 12 frames per chunk. And its
attention is either `block` (bidirectional inside consecutive windows, the offline
teacher) or `causal` (each frame sees itself and `window_frames - 1` earlier frames).
The causal encoder is trained from the offline one by distillation (`duplex.distill`).

`causal_chunk_frames` above 1 lets the frames of one chunk see each other, as in D2
(arXiv 2610.17124): the output then arrives one chunk at a time (`push`), and the look-ahead
it buys does not grow with depth the way a per-layer look-ahead would.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

from open_audio_llm.registry import audio_tower_registry

from .base import AudioTower

MEL_PER_FRAME = 8
_ATTENTION_BLOCK = 128


class _Attention(nn.Module):
    def __init__(self, dim: int, heads: int):
        super().__init__()
        self.heads = heads
        self.k_proj = nn.Linear(dim, dim)
        self.v_proj = nn.Linear(dim, dim)
        self.q_proj = nn.Linear(dim, dim)
        self.out_proj = nn.Linear(dim, dim)

    def split(self, x: torch.Tensor):
        b, t, _ = x.shape
        return tuple(
            proj(x).view(b, t, self.heads, -1).transpose(1, 2)
            for proj in (self.q_proj, self.k_proj, self.v_proj)
        )

    def merge(self, attn: torch.Tensor) -> torch.Tensor:
        b, _, t, _ = attn.shape
        return self.out_proj(attn.transpose(1, 2).reshape(b, t, -1))


class _Layer(nn.Module):
    def __init__(self, dim: int, heads: int, ffn_dim: int):
        super().__init__()
        self.self_attn = _Attention(dim, heads)
        self.self_attn_layer_norm = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(dim, ffn_dim)
        self.fc2 = nn.Linear(ffn_dim, dim)
        self.final_layer_norm = nn.LayerNorm(dim)

    def feed_forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.fc2(F.gelu(self.fc1(self.final_layer_norm(x))))


def _sinusoids(length: int, channels: int) -> torch.Tensor:
    increment = math.log(10000) / (channels // 2 - 1)
    inverse = torch.exp(-increment * torch.arange(channels // 2).float())
    scaled = torch.arange(length)[:, None].float() * inverse[None, :]
    return torch.cat([scaled.sin(), scaled.cos()], dim=1)


class StreamState:
    """Per-session state of the causal encoder: the open mel chunk and attention caches."""

    def __init__(self, layers: int):
        self.mel: torch.Tensor | None = None  # (B, t, n_mels) frames of the open chunk
        self.pending: torch.Tensor | None = None  # (B, n, dim) frames of the open causal chunk
        self.keys: list[torch.Tensor | None] = [None] * layers
        self.values: list[torch.Tensor | None] = [None] * layers


@audio_tower_registry.register("streaming_aut")
class StreamingAuTTower(AudioTower):
    def __init__(self, config):
        super().__init__()
        get = lambda name, default: getattr(config, name, default)
        dim = int(get("d_model", 1280))
        hidden = int(get("downsample_hidden_size", 480))
        self.num_mel_bins = int(get("num_mel_bins", 128))
        self.chunk_frames = int(get("chunk_frames", 12))
        self.attention = str(get("attention", "causal"))
        self.window_frames = int(get("window_frames", 96))
        self.causal_chunk_frames = int(get("causal_chunk_frames", 1))
        if self.attention not in ("causal", "block"):
            raise ValueError("attention must be 'causal' or 'block'")
        self.output_dim = dim
        self.conv2d1 = nn.Conv2d(1, hidden, 3, 2, padding=1)
        self.conv2d2 = nn.Conv2d(hidden, hidden, 3, 2, padding=1)
        self.conv2d3 = nn.Conv2d(hidden, hidden, 3, 2, padding=1)
        mel_out = (((self.num_mel_bins + 1) // 2 + 1) // 2 + 1) // 2
        self.conv_out = nn.Linear(hidden * mel_out, dim, bias=False)
        self.layers = nn.ModuleList(
            _Layer(dim, int(get("encoder_attention_heads", 20)), int(get("encoder_ffn_dim", 5120)))
            for _ in range(int(get("encoder_layers", 32)))
        )
        self.ln_post = nn.LayerNorm(dim)
        self.register_buffer("positions", _sinusoids(self.chunk_frames, dim), persistent=False)

    @staticmethod
    def get_output_lengths(input_lengths):
        return input_lengths // MEL_PER_FRAME

    # ------------------------------------------------------------- front end

    def _convolve(self, chunks: torch.Tensor) -> torch.Tensor:
        """(N, t_mel, n_mels) mel chunks -> (N, t_mel // 8, dim), before positions."""
        x = chunks.transpose(1, 2).unsqueeze(1)
        for conv in (self.conv2d1, self.conv2d2, self.conv2d3):
            x = F.gelu(conv(x))
        n, c, f, t = x.shape
        return self.conv_out(x.permute(0, 3, 1, 2).reshape(n, t, c * f))

    def embed(self, features: torch.Tensor) -> torch.Tensor:
        """(B, T_mel, n_mels) -> (B, T_mel // 8, dim) frame embeddings with positions."""
        batch, mels, bins = features.shape
        frames = mels // MEL_PER_FRAME
        chunk_mels = self.chunk_frames * MEL_PER_FRAME
        chunks = -(-frames // self.chunk_frames)
        features = F.pad(features[:, : frames * MEL_PER_FRAME], (0, 0, 0, chunks * chunk_mels - frames * MEL_PER_FRAME))
        x = self._convolve(features.reshape(batch * chunks, chunk_mels, bins))
        x = x + self.positions.to(x.dtype)
        return x.reshape(batch, chunks * self.chunk_frames, -1)[:, :frames]

    # -------------------------------------------------------------- attention

    def _attend(self, attn: _Attention, x: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        q, k, v = attn.split(x)
        frames = x.shape[1]
        parts = []
        if self.attention == "block":
            for start in range(0, frames, self.window_frames):
                end = min(start + self.window_frames, frames)
                mask = valid[:, None, None, start:end]
                parts.append(F.scaled_dot_product_attention(
                    q[:, :, start:end], k[:, :, start:end], v[:, :, start:end], attn_mask=mask))
        else:
            lookback, chunk = self.window_frames - 1, self.causal_chunk_frames
            for start in range(0, frames, _ATTENTION_BLOCK):
                end = min(start + _ATTENTION_BLOCK, frames)
                left = max(start - lookback, 0)
                right = min(-(-end // chunk) * chunk, frames)
                query = torch.arange(start, end, device=x.device)[:, None]
                key = torch.arange(left, right, device=x.device)[None, :]
                mask = (key // chunk <= query // chunk) & (query - key <= lookback)
                if chunk > 1:
                    # The later frames of a chunk may be batch padding; no frame reads those.
                    mask = mask & (valid[:, None, None, left:right] | (key <= query))
                parts.append(F.scaled_dot_product_attention(
                    q[:, :, start:end], k[:, :, left:right], v[:, :, left:right], attn_mask=mask))
        return attn.merge(torch.cat(parts, dim=2))

    def forward(self, features: torch.Tensor, lengths: torch.Tensor):
        """Mel features (B, T_mel, n_mels) -> one `dim` vector per 80 ms frame."""
        hidden, lengths, _ = self.forward_layers(features, lengths)
        return hidden, lengths

    def forward_layers(self, features: torch.Tensor, lengths: torch.Tensor, layers=()):
        """`forward`, also returning the outputs of the 1-based `layers` (before `ln_post`)."""
        lengths = lengths.to(features.device) // MEL_PER_FRAME
        x = self.embed(features)
        frames = x.shape[1]
        valid = torch.arange(frames, device=x.device)[None, :] < lengths[:, None]
        if self.attention == "block":
            # A window that is all padding has no key to attend to; let it see itself.
            starts = range(0, frames, self.window_frames)
            empty = torch.stack(
                [~valid[:, start : start + self.window_frames].any(dim=1) for start in starts], dim=1
            )
            valid = valid | empty.repeat_interleave(self.window_frames, dim=1)[:, :frames]
        taps = {}
        for number, layer in enumerate(self.layers, 1):
            x = x + self._attend(layer.self_attn, layer.self_attn_layer_norm(x), valid)
            x = layer.feed_forward(x)
            if number in layers:
                taps[number] = x
        return self.ln_post(x), lengths, taps

    # -------------------------------------------------------------- streaming

    def new_stream(self) -> StreamState:
        if self.attention != "causal":
            raise ValueError("only the causal encoder runs as a stream")
        return StreamState(len(self.layers))

    @torch.no_grad()
    def step(self, mel: torch.Tensor, state: StreamState) -> torch.Tensor:
        """Encode the next 80 ms of a frame-by-frame encoder. `mel`: (B, 8, n_mels); returns (B, dim)."""
        if self.causal_chunk_frames != 1:
            raise ValueError("step() returns one frame per call; use push() when causal_chunk_frames > 1")
        return self.push(mel, state)[:, 0]

    @torch.no_grad()
    def push(self, mel: torch.Tensor, state: StreamState) -> torch.Tensor:
        """Add the next 80 ms (`mel`: (B, 8, n_mels)); returns the frames it completes, (B, n, dim).

        The frames of a causal chunk read each other, so they come out together when the
        chunk's last frame arrives (n = `causal_chunk_frames`), and n = 0 before that: frame j
        of a k-frame chunk waits (k - j) * 80 ms. All B rows are live streams advancing
        together; a row that has ended needs its own state, since padding would be read.
        """
        if state.mel is not None and state.mel.shape[1] == self.chunk_frames * MEL_PER_FRAME:
            state.mel = None
        # a copy: callers may refill the same buffer for the next 80 ms
        state.mel = mel.clone() if state.mel is None else torch.cat([state.mel, mel], dim=1)
        index = state.mel.shape[1] // MEL_PER_FRAME - 1
        x = self._convolve(state.mel)[:, -1:]
        x = x + self.positions[index].to(x.dtype)
        state.pending = x if state.pending is None else torch.cat([state.pending, x], dim=1)
        if state.pending.shape[1] < self.causal_chunk_frames:
            return x[:, :0]
        return self._release(state)

    @torch.no_grad()
    def flush(self, state: StreamState) -> torch.Tensor | None:
        """End of input: the frames of a last, incomplete chunk, (B, n, dim), as the parallel
        pass gives them. `None` if nothing was pushed."""
        if state.pending is None or state.pending.shape[1] == 0:
            return state.pending
        return self._release(state)

    def _release(self, state: StreamState) -> torch.Tensor:
        x, cached_frames = state.pending, 0
        keep = self.window_frames - 1
        for i, layer in enumerate(self.layers):
            q, k, v = layer.self_attn.split(layer.self_attn_layer_norm(x))
            if state.keys[i] is not None:
                cached_frames = state.keys[i].shape[2]
                k = torch.cat([state.keys[i], k], dim=2)
                v = torch.cat([state.values[i], v], dim=2)
            # Same rule as the parallel pass: a frame reads its chunk and `keep` frames back.
            query = torch.arange(x.shape[1], device=x.device)[:, None] + cached_frames
            key = torch.arange(k.shape[2], device=x.device)[None, :]
            x = x + layer.self_attn.merge(
                F.scaled_dot_product_attention(q, k, v, attn_mask=query - key <= keep)
            )
            x = layer.feed_forward(x)
            state.keys[i], state.values[i] = k[:, :, -keep:], v[:, :, -keep:]
            if keep == 0:
                state.keys[i] = state.values[i] = None
        state.pending = state.pending[:, :0]
        return self.ln_post(x)


def load_aut_weights(tower: StreamingAuTTower, model_dir: str, prefix: str = "thinker.audio_tower.") -> None:
    """Copy the AuT encoder out of a Qwen3-Omni or Qwen3-ASR checkpoint directory.

    The encoder's own output projection (`proj1`, `proj2`) is left behind: the tower ends
    at `ln_post` and the Thinker's connector is trained from there.
    """
    from safetensors import safe_open

    root = Path(model_dir)
    index = root / "model.safetensors.index.json"
    if index.exists():
        weight_map = json.loads(index.read_text())["weight_map"]
        shards = sorted({shard for key, shard in weight_map.items() if key.startswith(prefix)})
    else:
        shards = ["model.safetensors"]
    state = {}
    for shard in shards:
        with safe_open(str(root / shard), framework="pt") as handle:
            for key in list(handle.keys()):
                name = key[len(prefix):] if key.startswith(prefix) else None
                if name and not name.startswith(("proj1.", "proj2.")):
                    state[name] = handle.get_tensor(key)
    if not state:
        raise ValueError(f"{model_dir}: no tensors under {prefix!r}")
    tower.load_state_dict(state, strict=True)
