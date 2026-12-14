"""Configuration for the full-duplex Thinker."""

from __future__ import annotations

from open_audio_llm.configuration_audio_llm import AudioLLMConfig


class DuplexConfig(AudioLLMConfig):
    """`AudioTower + Connector + CausalLM` on an 80 ms frame clock.

    One sequence position ("slot") is either a physical audio frame or a zero-time
    text slot (prompt, inserted message, reply header, tool call). The sub-module
    names match `AudioLLMConfig`, so an aligned `audio_llm` checkpoint loads into
    the audio tower, connector and language model unchanged.
    """

    model_type = "audio_llm_duplex"

    def __init__(
        self,
        frame_pad_token_id: int | None = None,
        turn_start_token_id: int | None = None,
        turn_end_token_id: int | None = None,
        sample_rate: int = 16000,
        frame_samples: int = 1280,
        # Frame f hears the encoder frame over audio block f - user_frame_lag.
        user_frame_lag: int = 1,
        fusion_dim: int = 1024,
        fusion_window: int = 37,
        fusion_layers: int = 2,
        fusion_heads: int = 8,
        yield_dim: int = 1024,
        yield_window: int = 37,
        yield_layers: int = 4,
        yield_heads: int = 8,
        ffn_mult: int = 4,
        control_slots: int = 5,
        # The defaults are AmphionLive-1.0's published loss: padding, which is nearly every
        # frame, weighted down to 0.05, and nothing weighted up. A weight w on a class moves
        # its logit by about log w, so each of these also moves the decoding thresholds.
        # D2 (arXiv 2610.17124) puts 20 on the tokens that open and close a reply; here
        # that, and a weight on the one positive frame of an interruption, are arms to
        # compare at a fixed rate of early starts and false stops.
        pad_loss_weight: float = 0.05,
        turn_token_loss_weight: float = 1.0,
        yield_loss_weight: float = 1.0,
        yield_pos_weight: float = 1.0,
        # The yield head reads a learned null state instead of the Thinker state on
        # this share of frames, and on whole text-writing spans with the span rate.
        yield_hidden_drop_frame: float = 0.3,
        yield_hidden_drop_span: float = 0.5,
        # Positions per chunk when projecting hidden states to the vocabulary.
        lm_loss_chunk: int = 512,
        # Token id a per-layer-embedding LM (Qwen4's hashed n-grams) reads at audio slots,
        # where the input is an audio vector rather than a token; None for other LMs.
        ple_audio_token_id: int | None = None,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.frame_pad_token_id = frame_pad_token_id
        self.turn_start_token_id = turn_start_token_id
        self.turn_end_token_id = turn_end_token_id
        self.sample_rate = sample_rate
        self.frame_samples = frame_samples
        self.user_frame_lag = user_frame_lag
        self.fusion_dim = fusion_dim
        self.fusion_window = fusion_window
        self.fusion_layers = fusion_layers
        self.fusion_heads = fusion_heads
        self.yield_dim = yield_dim
        self.yield_window = yield_window
        self.yield_layers = yield_layers
        self.yield_heads = yield_heads
        self.ffn_mult = ffn_mult
        self.control_slots = control_slots
        self.pad_loss_weight = pad_loss_weight
        self.turn_token_loss_weight = turn_token_loss_weight
        self.yield_loss_weight = yield_loss_weight
        self.yield_pos_weight = yield_pos_weight
        self.yield_hidden_drop_frame = yield_hidden_drop_frame
        self.yield_hidden_drop_span = yield_hidden_drop_span
        self.lm_loss_chunk = lm_loss_chunk
        self.ple_audio_token_id = ple_audio_token_id
        self.architectures = kwargs.get("architectures", ["DuplexThinker"])
        self.auto_map = {
            "AutoConfig": "duplex.configuration_duplex.DuplexConfig",
            "AutoModel": "duplex.modeling_duplex.DuplexThinker",
        }
