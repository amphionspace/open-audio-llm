"""Full-duplex Thinker: audio tower + connector + causal LM on an 80 ms frame clock."""

from __future__ import annotations

import importlib
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint
from transformers import AutoConfig, AutoModelForCausalLM, PreTrainedModel
from transformers.utils import ModelOutput

from open_audio_llm.duplex.configuration_duplex import DuplexConfig
from open_audio_llm.duplex.modules import CausalAudioYieldHead, UserChannelFusion
from open_audio_llm.duplex.sequence import IGNORE
from open_audio_llm.registry import audio_tower_registry, connector_registry

importlib.import_module("open_audio_llm.audio.base")
importlib.import_module("open_audio_llm.audio.streaming_aut")
importlib.import_module("open_audio_llm.connectors.ln_linear")
importlib.import_module("open_audio_llm.connectors.ln_mlp")
importlib.import_module("open_audio_llm.connectors.mlp_downsample")

YIELD_SLOT = 0
# sigmoid(-6.65) is about 0.0013: yielding is rare, and the released AmphionLive-1.0
# control heads sit at this bias on the slots that were never trained.
YIELD_BIAS_INIT = -6.65


@dataclass
class DuplexOutput(ModelOutput):
    loss: torch.Tensor | None = None
    text_loss: torch.Tensor | None = None
    yield_loss: torch.Tensor | None = None
    hidden: torch.Tensor | None = None
    yield_logits: torch.Tensor | None = None
    metrics: dict | None = None


def _hidden_size(config) -> int:
    return int(
        getattr(config, "hidden_size", None)
        or getattr(config, "n_embd", None)
        or getattr(config, "d_model", None)
    )


class DuplexThinker(PreTrainedModel):
    """Writes one token per slot: padding while listening, reply text while speaking.

    `forward` is the teacher-forced training pass over whole sessions (see
    `duplex.sequence`). `DuplexStream` runs the same computation slot by slot.
    """

    # `forward` averages its loss over the micro-batch itself; without this, Trainer would
    # pass num_items_in_batch and skip its own gradient-accumulation and data-parallel scaling.
    accepts_loss_kwargs = False

    config_class = DuplexConfig
    base_model_prefix = "duplex"
    supports_gradient_checkpointing = True

    def __init__(self, config: DuplexConfig, language_model: nn.Module | None = None):
        super().__init__(config)
        self.audio_tower = audio_tower_registry.build(
            config.audio_tower_config.type, config.audio_tower_config
        )
        self.connector = connector_registry.build(
            config.connector_config.type, config.connector_config
        )
        if language_model is None:
            text_config = config.text_config
            if isinstance(text_config, dict):
                text_config = AutoConfig.for_model(**text_config)
            language_model = AutoModelForCausalLM.from_config(text_config)
        self.language_model = language_model
        lm_config = getattr(language_model.config, "text_config", language_model.config)
        if getattr(lm_config, "ple_layer_ids", None) and config.ple_audio_token_id is None:
            # Given only inputs_embeds, the LM would look the ids up by exact match against its
            # embedding table, which audio vectors never satisfy.
            raise ValueError("this language model has per-layer embeddings: set ple_audio_token_id")
        hidden = _hidden_size(self.language_model.config)
        audio_dim = int(self.audio_tower.output_dim)
        self.fusion = UserChannelFusion(
            hidden,
            dim=config.fusion_dim,
            window=config.fusion_window,
            num_layers=config.fusion_layers,
            num_heads=config.fusion_heads,
            ffn_mult=config.ffn_mult,
        )
        self.control_embedding = nn.Embedding(config.control_slots, hidden)
        self.control_head = nn.Linear(hidden, config.control_slots)
        nn.init.constant_(self.control_head.bias, YIELD_BIAS_INIT)
        self.yield_head = CausalAudioYieldHead(
            hidden,
            audio_dim,
            dim=config.yield_dim,
            window=config.yield_window,
            num_layers=config.yield_layers,
            num_heads=config.yield_heads,
            ffn_mult=config.ffn_mult,
        )
        self.last_metrics: dict = {}

    def _init_weights(self, module):
        # Every sub-module is initialised where it is built; the zero-initialised
        # gates and readout must survive loading a checkpoint that lacks them.
        return

    # ------------------------------------------------------------------ pieces

    def get_input_embeddings(self):
        return self.language_model.get_input_embeddings()

    def decoder(self):
        """The language model without its vocabulary projection."""
        return self.language_model.base_model

    def encode_user(self, input_features: torch.Tensor, feature_lens: torch.Tensor):
        """Mel features (B, T_mel, n_mels) -> encoder frames (B, T, D) and LLM inputs (B, T, H)."""
        tower_dtype = next(self.audio_tower.parameters(), input_features).dtype
        enc, enc_lens = self.audio_tower(input_features.to(tower_dtype), feature_lens)
        user, _ = self.connector(enc, enc_lens)
        return enc, user

    def ple_inputs(self, input_ids, closed) -> dict:
        """Token ids for a per-layer-embedding LM: the slot's input token, the audio
        placeholder where the slot carries the user's audio."""
        if self.config.ple_audio_token_id is None:
            return {}
        return {"ple_input_ids": torch.where(closed, self.config.ple_audio_token_id, input_ids)}

    def fuse(self, input_ids, user, closed, after_yield, history=None):
        text = self.get_input_embeddings()(input_ids)
        yield_embedding = self.control_embedding.weight[YIELD_SLOT].to(text.dtype)
        text = torch.where(after_yield.unsqueeze(-1), yield_embedding, text)
        return self.fusion(text, user.to(text.dtype), closed, history)

    def yield_logits(self, hidden, audio, null, history=None):
        """Yield logit per physical frame. `null` (B, F) reads the learned null state."""
        head = self.yield_head
        hidden = torch.where(null.unsqueeze(-1), head.null_hidden.to(hidden.dtype), hidden)
        base = self.control_head(hidden.to(self.control_head.weight.dtype))[..., YIELD_SLOT]
        residual, history = head(hidden, audio, history)
        return base.float() + residual.float(), history

    # ------------------------------------------------------------------ losses

    def _text_loss(self, hidden: torch.Tensor, labels: torch.Tensor):
        head = self.language_model.get_output_embeddings()
        pad_id = self.config.frame_pad_token_id
        keep = labels != IGNORE
        states, targets = hidden[keep], labels[keep]
        config = self.config
        weights = torch.ones(targets.shape, device=targets.device)
        weights[targets == pad_id] = config.pad_loss_weight
        for token_id in (config.turn_start_token_id, config.turn_end_token_id):
            if token_id is not None:
                weights[targets == token_id] = config.turn_token_loss_weight

        def chunk(h, y, w):
            logits = head(h.to(head.weight.dtype)).float()
            loss = (F.cross_entropy(logits, y, reduction="none") * w).sum()
            hit = logits.argmax(-1) == y
            is_pad = y == pad_id
            return loss, (hit & ~is_pad).sum(), (hit & is_pad).sum()

        total = hidden.new_zeros((), dtype=torch.float)
        text_hit = pad_hit = 0
        size = max(int(self.config.lm_loss_chunk), 1)
        for start in range(0, states.shape[0], size):
            args = (states[start : start + size], targets[start : start + size],
                    weights[start : start + size])
            if self.training and states.requires_grad:
                # Recompute the vocabulary projection on backward: a 248k vocabulary
                # over thousands of slots does not fit otherwise.
                loss, a, b = checkpoint(chunk, *args, use_reentrant=False)
            else:
                loss, a, b = chunk(*args)
            total = total + loss
            text_hit, pad_hit = text_hit + int(a), pad_hit + int(b)
        n_pad = int((targets == pad_id).sum())
        n_text = int(targets.numel()) - n_pad
        metrics = {
            "text_token_acc": text_hit / max(n_text, 1),
            "pad_token_acc": pad_hit / max(n_pad, 1),
        }
        return total / weights.sum().clamp_min(1e-8), metrics

    def _drop_mask(self, writing: torch.Tensor) -> torch.Tensor:
        """Frames on which the yield head trains without the Thinker state."""
        config = self.config
        drop = torch.rand(writing.shape, device=writing.device) < config.yield_hidden_drop_frame
        prev = F.pad(writing[:, :-1], (1, 0), value=False)
        span = (writing & ~prev).cumsum(dim=1) * writing  # 0 outside writing spans
        dropped_span = (
            torch.rand(writing.shape[0], int(span.max()) + 1, device=writing.device)
            < config.yield_hidden_drop_span
        )
        dropped_span[:, 0] = False
        return drop | dropped_span.gather(1, span)

    # ----------------------------------------------------------------- forward

    def forward(
        self,
        input_ids: torch.LongTensor,
        attention_mask: torch.Tensor,
        closed: torch.Tensor,
        after_yield: torch.Tensor,
        input_features: torch.Tensor,
        feature_lens: torch.Tensor,
        frame_slots: torch.LongTensor,
        frame_mask: torch.Tensor,
        writing: torch.Tensor | None = None,
        labels: torch.LongTensor | None = None,
        yield_targets: torch.Tensor | None = None,
        **kwargs,
    ) -> DuplexOutput:
        """Teacher-forced pass over a batch of sessions.

        Slot tensors are (B, L); frame tensors are (B, F), right-padded, with
        `frame_slots` giving the slot of each physical frame and `frame_mask` marking
        real frames. `input_features` (B, T_mel, n_mels) must encode to at least F frames.
        """
        batch, length = input_ids.shape
        frames = frame_slots.shape[1]
        enc, user_frames = self.encode_user(input_features, feature_lens)
        if enc.shape[1] < frames:
            raise ValueError(f"audio encodes to {enc.shape[1]} frames, sequence has {frames}")
        enc, user_frames = enc[:, :frames], user_frames[:, :frames]

        rows = torch.arange(batch, device=input_ids.device)[:, None].expand(batch, frames)
        user = user_frames.new_zeros(batch, length, user_frames.shape[-1])
        user[rows[frame_mask], frame_slots[frame_mask]] = user_frames[frame_mask]

        inputs_embeds, _ = self.fuse(input_ids, user, closed, after_yield)
        hidden = self.decoder()(
            inputs_embeds=inputs_embeds, attention_mask=attention_mask, return_dict=True,
            **self.ple_inputs(input_ids, closed),
        ).last_hidden_state

        frame_hidden = hidden[rows, frame_slots.clamp_min(0)]
        if writing is None:
            writing = torch.zeros_like(frame_mask)
        null = self._drop_mask(writing) if self.training else writing
        yield_logits, _ = self.yield_logits(frame_hidden, enc, null)

        loss = text_loss = yield_loss = None
        metrics: dict = {}
        if labels is not None:
            text_loss, metrics = self._text_loss(hidden, labels)
            loss = text_loss
        if yield_targets is not None:
            scope = frame_mask & (yield_targets >= 0)
            if scope.any():
                yield_loss = F.binary_cross_entropy_with_logits(
                    yield_logits[scope],
                    yield_targets[scope].float(),
                    pos_weight=yield_logits.new_tensor(self.config.yield_pos_weight),
                )
            else:
                yield_loss = yield_logits.sum() * 0.0
            weighted = self.config.yield_loss_weight * yield_loss
            loss = weighted if loss is None else loss + weighted
            metrics["yield_loss"] = float(yield_loss.detach())
        if text_loss is not None:
            metrics["text_loss"] = float(text_loss.detach())
        self.last_metrics = metrics
        return DuplexOutput(
            loss=loss,
            text_loss=text_loss,
            yield_loss=yield_loss,
            hidden=hidden,
            yield_logits=yield_logits,
            metrics=metrics,
        )


class DuplexStream:
    """One session decoded slot by slot, with the same math as `DuplexThinker.forward`.

    This is the reference for serving code and for tests; it leaves out everything a
    server adds on top (voice-activity gates, forced replies, the Talker).
    """

    def __init__(self, model: DuplexThinker):
        self.model = model
        dtype = model.fusion.carrier_proj.weight.dtype
        self.fusion_history = model.fusion.initial_history(1, dtype)
        self.yield_history = None
        self.past = None

    @torch.no_grad()
    def slot(
        self,
        input_id: int,
        encoder_frame: torch.Tensor | None = None,
        *,
        closed: bool = False,
        after_yield: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Advance one slot; returns `(next-token logits (V,), hidden (H,))`.

        `encoder_frame` (D,) is the user's audio for a physical frame, `None` for a
        zero-time text slot.
        """
        model = self.model
        device = model.get_input_embeddings().weight.device
        ids = torch.tensor([[input_id]], device=device)
        hidden_size = model.get_input_embeddings().weight.shape[1]
        if encoder_frame is None:
            user = torch.zeros(1, 1, hidden_size, device=device)
        else:
            frame = encoder_frame.to(device)[None, None]
            user, _ = model.connector(frame, torch.ones(1, dtype=torch.long, device=device))
        flag = lambda value: torch.tensor([[value]], device=device)
        x, z = model.fuse(ids, user, flag(closed), flag(after_yield), self.fusion_history)
        keep = model.fusion.window_frames - 1
        self.fusion_history = torch.cat([self.fusion_history, z], dim=1)[:, -keep:]
        out = model.decoder()(
            inputs_embeds=x, past_key_values=self.past, use_cache=True, return_dict=True,
            **model.ple_inputs(ids, flag(closed)),
        )
        self.past = out.past_key_values
        hidden = out.last_hidden_state[0, -1]
        head = model.language_model.get_output_embeddings()
        return head(hidden.to(head.weight.dtype)), hidden

    @torch.no_grad()
    def yield_logit(self, hidden: torch.Tensor, encoder_frame: torch.Tensor, *, writing: bool):
        """Yield logit of the physical frame just decoded; call once per frame, in order."""
        device = hidden.device
        logits, self.yield_history = self.model.yield_logits(
            hidden[None, None],
            encoder_frame.to(device)[None, None],
            torch.tensor([[writing]], device=device),
            self.yield_history,
        )
        return logits[0, 0]


def apply_lora(model: DuplexThinker, rank: int, alpha: int, dropout: float, targets: list[str]):
    """Add LoRA adapters to the language model in place; module names stay unchanged."""
    from peft import LoraConfig, inject_adapter_in_model

    config = LoraConfig(r=rank, lora_alpha=alpha, lora_dropout=dropout, target_modules=targets)
    inject_adapter_in_model(config, model.language_model)
    # Adapters follow the frozen weights' dtype by default; bf16 cannot hold their updates.
    for name, parameter in model.language_model.named_parameters():
        if "lora_" in name:
            parameter.data = parameter.data.float()
    return model


def set_trainable(model: DuplexThinker, *, connector: bool, audio_tower: bool = False,
                  only_connector: bool = False):
    """Freeze the backbone; train LoRA, fusion, the control modules and the yield head.

    `only_connector` (S1 alignment) trains the connector and nothing else."""
    for name, parameter in model.named_parameters():
        if only_connector:
            parameter.requires_grad = name.startswith("connector.")
        elif name.startswith("language_model."):
            parameter.requires_grad = "lora_" in name
        elif name.startswith("audio_tower."):
            parameter.requires_grad = audio_tower
        elif name.startswith("connector."):
            parameter.requires_grad = connector
        else:
            parameter.requires_grad = True
    return model
