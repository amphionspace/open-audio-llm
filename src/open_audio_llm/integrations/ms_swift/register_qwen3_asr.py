"""Qwen3-ASR-1.7B registration plugin for ms-swift.

Registers model architecture, loader, and template so that ms-swift can
load Qwen3-ASR-1.7B HuggingFace checkpoints for SFT / GRPO training.

Usage::

    swift sft --model /path/to/Qwen3-ASR-1.7B \
        --external_plugins src/open_audio_llm/integrations/ms_swift/register_qwen3_asr.py ...

Model structure
---------------
The Qwen3-ASR-1.7B model wraps everything under a ``thinker`` sub-module:

    thinker.audio_tower   — Whisper-style encoder + proj1/proj2 (frozen)
    thinker.model         — Qwen3 causal LLM (LoRA target)
    thinker.lm_head       — tied output projection

Audio tokens (from tokenizer_config.json)::

    <|audio_start|>  id=151669
    <|audio_pad|>    id=151676   ← placeholder in prompt
    <|audio_end|>    id=151670

Chat template (exact token sequence)
-------------------------------------
This template strictly follows the original Qwen3-ASR ``chat_template.json``
behavior, which:

  1. Puts **all text** in the system turn.
  2. Puts **all audio tokens** (from every message) in the user turn.
  3. **Completely ignores user-turn text** — the user turn is pure audio.

Training and vLLM-inference token sequences are therefore identical::

    <|im_start|>system
    {enrollment notice if applicable}
    {Language: X  if applicable}
    {Hotwords: w1,w2  if applicable}
    <|im_end|>
    <|im_start|>user
    <|audio_start|><|audio_pad|>...<|audio_pad|><|audio_end|>  ← one clip, or enroll+SEP+mix
    <|im_end|>
    <|im_start|>assistant
    language English<asr_text>{transcription text}
    <|im_end|>

Runtime sample format expected by this native-model template::

    {
      "messages": [
        {"role": "system",    "content": "<TS system or hotwords>"},
        {"role": "user",      "content": "<audio>"},
        {"role": "assistant", "content": "language Chinese<asr_text>转写文本"}
      ],
      "audios": ["enroll.wav"],
      "mix_wav": "mixture.wav"   ← TS only; omitted for plain ASR
    }

For basic ASR (no enrollment, no hotwords, no language), system is empty
and user has a single ``<audio>`` placeholder.

Compared to Amphion-4B
-----------------------
Amphion-4B embeds instruction text directly in the user turn
(``"Given the speaker's voice:<audio>\\nTranscribe...\\nHotwords: xxx\\n<audio>"``).
This plugin follows Qwen3-ASR's original design: all text → system,
all audio → user.

Model forward signature::

    forward(input_ids, attention_mask, input_features, feature_attention_mask, ...)

    input_features        : (B, n_mels, T)  — native feature extractor format, NOT transposed
    feature_attention_mask: (B, T) bool/int — 1 for valid frames, 0 for padding

CRITICAL — audio placeholder expansion
--------------------------------------
``Qwen3ASRThinkerForConditionalGeneration.forward()`` uses ``masked_scatter`` to
inject audio encoder output embeddings into the ``<|audio_pad|>`` token positions.
The number of ``<|audio_pad|>`` tokens in the sequence MUST equal the encoder output
length for each audio, computed by ``_get_feat_extract_output_lengths(n_frames)``.

The original ``Qwen3ASRProcessor`` does this expansion automatically.  In ms-swift
we must replicate it in ``replace_tag``: instead of returning a single placeholder
``<|audio_start|><|audio_pad|><|audio_end|>``, return
``<|audio_start|> + <|audio_pad|> × N + <|audio_end|>`` where N is computed from
the audio file's duration.

Without this expansion only the first audio frame is used per audio, the model gets
no useful audio signal, and loss plateaus around 3.0 with no convergence.
"""

from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional

import os
import torch
import torch.nn.functional as F
from transformers import PreTrainedModel
from transformers import __version__ as transformers_version

from swift.model import (
    Model,
    ModelGroup,
    ModelLoader,
    ModelMeta,
    MultiModelKeys,
    register_model,
    register_model_arch,
)
from swift.template import Template, TemplateMeta, register_template
from swift.template.utils import StopWordsCriteria
from swift.template.vision_utils import load_audio, load_batch
from swift.utils import get_env_args, get_logger

from open_audio_llm.data.augment import augment_features
from open_audio_llm.data.think import THINK_OPEN
from open_audio_llm.integrations.hf.qwen3_audio import (
    qwen3_audio_window,
    qwen3_cu_seqlens,
    qwen3_output_lengths as _get_feat_extract_output_lengths,
)
from open_audio_llm.integrations.ms_swift import apply_patches
from open_audio_llm.integrations.ms_swift.template import (
    whisper_window_samples,
)
from open_audio_llm.tsasr.concat_audio import mono_waveform

apply_patches()

# ---------------------------------------------------------------------------
# Audio token count helpers (mirrors Qwen3ASRProcessor logic)
# ---------------------------------------------------------------------------

def _get_n_audio_tokens(wav, hop_length: int, min_length: int, n_window: int) -> int:
    """Count placeholders from the same decoded waveform used for features."""
    # Fixed-window padding keeps the final partial hop in the attention mask.
    # Speed perturbation frequently produces these non-aligned lengths.
    n_frames = (max(len(wav), min_length) + hop_length - 1) // hop_length
    return max(1, _get_feat_extract_output_lengths(n_frames, n_window))


logger = get_logger()
NATIVE_ASR = transformers_version.startswith('5.')

# -----------------------------------------------------------------------
# 1. Architecture mapping
# -----------------------------------------------------------------------

register_model_arch(
    MultiModelKeys(
        'amphion_asr_1.7b',
        language_model=['model.language_model', 'lm_head'] if NATIVE_ASR else ['thinker.model', 'thinker.lm_head'],
        vision_tower='model.audio_tower' if NATIVE_ASR else 'thinker.audio_tower',
        aligner=['model.multi_modal_projector'] if NATIVE_ASR else [
            'thinker.audio_tower.proj1',
            'thinker.audio_tower.proj2',
            'thinker.audio_tower.sep_token',
        ],
    ))


# -----------------------------------------------------------------------
# 2. Model loader
# -----------------------------------------------------------------------

def _set_audio_boundaries(encoder, args, kwargs):
    """Supply per-clip boundaries where Transformers assumes 13 outputs per full chunk."""
    if kwargs.get('cu_seqlens') is None:
        mask = kwargs['input_features_mask'] if 'input_features_mask' in kwargs else args[1]
        sizes = _get_feat_extract_output_lengths(mask.sum(-1), encoder.n_window)
        kwargs['cu_seqlens'] = qwen3_cu_seqlens(encoder, sizes.tolist(), mask.device)


class Qwen3ASRLoader(ModelLoader):
    """Load a Qwen3-ASR HuggingFace checkpoint.

    ``qwen_asr`` registers ``Qwen3ASRConfig`` / ``Qwen3ASRForConditionalGeneration``
    with HuggingFace's ``AutoConfig`` / ``AutoModel`` at import time.  We just need
    to import it first (with the sys.path guard to avoid the nagisa/k2 collision),
    then use ``AutoModel.from_pretrained`` as usual.

    Also handles ModelScope / HuggingFace Hub cache layouts where the actual model
    lives in a nested subdirectory (e.g. ``…/Qwen/Qwen3-ASR-1___7B/``).
    """

    @staticmethod
    def _import_qwen_asr() -> None:
        """Import qwen_asr to register Qwen3ASRConfig/Model with AutoConfig/AutoModel.

        Must be called before any AutoConfig.from_pretrained() or
        AutoModel.from_pretrained() call, because qwen3_asr is not built into
        the transformers library and requires the qwen_asr package to register it.

        Guards against the nagisa / k2 collision caused by AmphionASR's src/
        directory shadowing qwen_asr's internal 'import model'.

        Also patches Qwen3ASRForConditionalGeneration.get_input_embeddings /
        set_input_embeddings, which are not implemented by the top-level wrapper
        class but are required by the transformers library.
        """
        import sys
        from pathlib import Path

        # In source checkouts, remove only this repository's ./src while
        # importing qwen_asr so qwen_asr's internal top-level imports cannot
        # be shadowed by legacy source-layout packages.
        _this_file = Path(__file__).resolve()
        _source_root = _this_file.parents[3]
        _remove_path = str(_source_root) if _source_root.name == 'src' else None
        _saved = sys.path.copy()
        if _remove_path is not None:
            while _remove_path in sys.path:
                sys.path.remove(_remove_path)
        try:
            import qwen_asr as _qwen_asr  # noqa: F401
        finally:
            sys.path[:] = _saved

        # Patch missing methods on the top-level wrapper class.
        # Qwen3ASRForConditionalGeneration wraps Qwen3ASRThinkerForConditionalGeneration
        # (self.thinker) that implements these, but the wrapper itself does not.
        # ms-swift / PEFT / transformers all require these to be present on the
        # top-level model for training.
        from qwen_asr.core.transformers_backend.modeling_qwen3_asr import (
            Qwen3ASRForConditionalGeneration as _Cls,
            Qwen3ASRAudioEncoder as _AudioCls,
        )
        # qwen-asr 0.0.6 exposes a stale conv1 accessor although its first
        # convolution is conv2d1. Swift also disables input hooks on frozen
        # towers where no hook was installed in the first place.
        def _get_audio_input_embeddings(self):
            return self.conv2d1

        def _set_audio_input_embeddings(self, value):
            self.conv2d1 = value

        def _disable_audio_input_require_grads(self):
            hook = getattr(self, '_require_grads_hook', None)
            if hook is not None:
                hook.remove()
                del self._require_grads_hook

        _AudioCls.get_input_embeddings = _get_audio_input_embeddings
        _AudioCls.set_input_embeddings = _set_audio_input_embeddings
        _AudioCls.disable_input_require_grads = _disable_audio_input_require_grads
        if not getattr(_Cls, '_swift_patched', False):
            def _get_input_embeddings(self):
                return self.thinker.get_input_embeddings()

            def _set_input_embeddings(self, value):
                return self.thinker.set_input_embeddings(value)

            def _forward(self, *args, position_ids=None, **kwargs):
                # position_ids is named: ms-swift's pre_forward_hook drops inputs that the base model's
                # forward signature does not list, and the thinker does take explicit positions.
                # GRPO's log-prob forward skips the Trainer's cast of float inputs to the DeepSpeed dtype.
                features = kwargs.get('input_features')
                if torch.is_tensor(features) and features.is_floating_point():
                    kwargs['input_features'] = features.to(self.dtype)
                return self.thinker.forward(*args, position_ids=position_ids, **kwargs)

            _Cls.get_input_embeddings = _get_input_embeddings
            _Cls.set_input_embeddings = _set_input_embeddings
            _Cls.forward = _forward
            _Cls._swift_patched = True

    def get_config(self, model_dir: str):
        if NATIVE_ASR:
            from transformers import Qwen3ASRConfig

            config = Qwen3ASRConfig.from_pretrained(model_dir)
            if getattr(config, 'thinker_config', None) is not None:
                raise ValueError('Convert the thinker checkpoint with open_audio_llm.scripts.convert_qwen3_asr first')
            if getattr(config, 'target_sot_audio', False) or os.environ.get('OPEN_AUDIO_LLM_TARGET_SOT') == '1':
                raise ValueError('Target SOT requires the qwen-asr training environment')
            return config
        # AutoConfig.from_pretrained() is called here by ms-swift.
        # qwen3_asr must be registered in AutoConfig BEFORE this call.
        self._import_qwen_asr()
        return super().get_config(model_dir)

    def get_model(self, model_dir: str, *args, **kwargs) -> PreTrainedModel:
        if NATIVE_ASR:
            from transformers import Qwen3ASRForConditionalGeneration

            self.auto_model_cls = Qwen3ASRForConditionalGeneration
            model = super().get_model(model_dir, *args, **kwargs)
            encoder = model.model.audio_tower
            if encoder.n_window != 50:
                encoder.register_forward_pre_hook(_set_audio_boundaries, with_kwargs=True)
            return model

        from pathlib import Path
        from transformers import AutoModel

        # ------------------------------------------------------------------
        # 1. Resolve ModelScope / HF Hub cache nested path.
        #    e.g. /models/Qwen3-ASR-1.7B  →  /models/Qwen3-ASR-1.7B/Qwen/Qwen3-ASR-1___7B
        # ------------------------------------------------------------------
        model_path = Path(model_dir)
        if not (model_path / 'config.json').exists():
            found = next(
                (p.parent for p in sorted(model_path.rglob('config.json'))
                 if '.lock' not in str(p)),
                None,
            )
            if found:
                logger.info(f'Qwen3ASRLoader: resolved nested model dir: {model_dir!r} -> {found}')
                model_dir = str(found)

        # ------------------------------------------------------------------
        # 2. Import qwen_asr (idempotent; get_config already called it).
        # ------------------------------------------------------------------
        self._import_qwen_asr()

        # ------------------------------------------------------------------
        # 3. Load via AutoModel (registered by qwen_asr at import time).
        # ------------------------------------------------------------------
        self.auto_model_cls = self.auto_model_cls or AutoModel
        model = super().get_model(model_dir, *args, **kwargs)
        from open_audio_llm.tsasr.sep_token import attach_sep_token

        # Before any swift forward rebinding. Plain ASR leaves enroll_n_frames at 0.
        model = attach_sep_token(model, model_dir)
        # swift sft has no catalog flag. AUDIO_ENCODER_BATCHING=1 turns on the
        # SEP-aware batched encoder for this v3 path.
        if get_env_args('audio_encoder_batching', bool, False):
            from open_audio_llm.integrations.ms_swift.audio_batching import enable_batched_audio

            enable_batched_audio(model, skip_frozen_backward=os.environ.get('AUDIO_SKIP_FROZEN_BACKWARD') == '1')
            logger.info('Qwen3ASRLoader: audio encoder batching enabled')
        if os.environ.get('OPEN_AUDIO_LLM_TARGET_SOT') == '1' or getattr(model.config, 'target_sot_audio', False):
            from open_audio_llm.audio.target_sot import enable_target_audio

            # Reuses the SEP parameter attached above for multi-enrollment SOT.
            enable_target_audio(model)
        return model


# -----------------------------------------------------------------------
# 3. Template
# -----------------------------------------------------------------------

def _last_token_only(module, inputs):
    """Legacy qwen-asr projects every prefill position even though sampling uses only the last one."""
    return (inputs[0][:, -1:],)


class _BatchStopWords(StopWordsCriteria):
    """Check the same 20-token text window as ms-swift, skipping already finished rows."""

    def __call__(self, input_ids, scores, **kwargs):
        if self.start_idx == -1:
            self.start_idx = input_ids.shape[1] - 1
            self.is_done = [False] * input_ids.shape[0]
        start = max(self.start_idx, input_ids.shape[1] - 20)
        rows = input_ids[:, start:].tolist()
        active = [index for index, done in enumerate(self.is_done) if not done]
        texts = self.tokenizer.backend_tokenizer.decode_batch([rows[index] for index in active],
                                                              skip_special_tokens=False)
        for index, text in zip(active, texts, strict=True):
            self.is_done[index] = any(word in text for word in self.stop_words)
        return torch.tensor(self.is_done, device=input_ids.device, dtype=torch.bool)


def _batch_stop_words(rule):
    from transformers import Qwen2TokenizerFast

    if (type(rule) is StopWordsCriteria and rule.start_idx == -1 and not rule.tokenizer_kwargs
            and type(rule.tokenizer) is Qwen2TokenizerFast and not rule.tokenizer.clean_up_tokenization_spaces
            and all(isinstance(word, str) for word in rule.stop_words)):
        return _BatchStopWords(rule.tokenizer, rule.stop_words)
    return rule


class Qwen3ASRTemplate(Template):
    """Template for Qwen3-ASR-1.7B audio-to-text model.

    Each audio is represented by the placeholder token ``<|audio_pad|>``,
    which ``replace_tag`` wraps into ``<|audio_start|><|audio_pad|><|audio_end|>``.
    Audio features are extracted with WhisperFeatureExtractor (128 mel bins)
    and passed to the model as ``input_features`` / ``feature_lens``.
    """

    placeholder_tokens = ['<|audio_pad|>']
    _grpo_audio_cache = None
    _grpo_kv_cache = False

    def init_env_args(self) -> None:
        super().init_env_args()
        fe = getattr(self.processor, 'feature_extractor', None)
        if fe is None:
            from transformers import WhisperFeatureExtractor
            model_dir = getattr(self.processor, 'name_or_path', None)
            if model_dir:
                try:
                    fe = WhisperFeatureExtractor.from_pretrained(model_dir)
                except Exception:
                    fe = None
            if fe is None:
                fe = WhisperFeatureExtractor(
                    feature_size=128, sampling_rate=16000
                )
            self._feature_extractor = fe
        self.sampling_rate = get_env_args('sampling_rate', int, fe.sampling_rate)
        # Use the same hop size for placeholder counts and feature padding.
        self._hop_length = getattr(fe, 'hop_length', 160)
        # AUDIO_FEATURE_DEVICE=cuda computes the log-Mel STFT on this rank's GPU (GRPO encodes
        # in the trainer process and its thread pool). The CUDA current device is per thread,
        # so name the rank's card explicitly instead of "cuda", which pool threads map to card 0.
        device = get_env_args('audio_feature_device', str, 'cpu')
        if device == 'cuda':
            device = f"cuda:{int(os.environ.get('LOCAL_RANK', 0))}"
        self._feature_device = device

    @property
    def feature_extractor(self):
        return self._grpo_audio_cache or getattr(self, '_feature_extractor', None) or self.processor.feature_extractor

    def generate(self, model, *args, **kwargs):
        # Training casts float inputs to the DeepSpeed dtype; GRPO rollouts call generate directly.
        features = kwargs.get('input_features')
        if torch.is_tensor(features) and features.is_floating_point():
            kwargs['input_features'] = features.to(model.dtype)
        if self._grpo_kv_cache:
            kwargs['use_cache'] = True
            if kwargs.get('stopping_criteria'):
                from transformers import StoppingCriteriaList

                kwargs['stopping_criteria'] = StoppingCriteriaList(map(_batch_stop_words, kwargs['stopping_criteria']))
            with model.thinker.lm_head.register_forward_pre_hook(_last_token_only):
                graph = getattr(self, "_grpo_decode_graph", None)
                config = kwargs.get("generation_config")
                limit = kwargs.get("max_new_tokens") or getattr(config, "max_new_tokens", None)
                if (graph is not None and limit and kwargs.get("num_beams", getattr(config, "num_beams", 1)) == 1
                        and not kwargs.get("past_key_values") and not kwargs.get("assistant_model")):
                    with graph.rollout(model.thinker.model, limit):
                        return super().generate(model, *args, **kwargs)
                return super().generate(model, *args, **kwargs)
        return super().generate(model, *args, **kwargs)

    def _mix_source(self, inputs):
        cached = getattr(inputs, '_ts_mix_wav', None)
        if cached is not None:
            return cached
        extra = getattr(inputs, 'extra_kwargs', None) or {}
        mix = extra.get('mix_wav')
        if mix is None:
            # GRPO passes dataset columns to rollout and loss encoding only through
            # chat_template_kwargs, which ms-swift 4.5 keeps as an input attribute.
            for nested in (extra.get('chat_template_kwargs'), getattr(inputs, 'chat_template_kwargs', None)):
                if isinstance(nested, dict) and nested.get('mix_wav') is not None:
                    return nested['mix_wav']
        return mix

    def _drop_mix_source(self, inputs) -> None:
        extra = getattr(inputs, 'extra_kwargs', None) or {}
        extra.pop('mix_wav', None)
        extra.pop('ts_activity', None)
        # Rebind instead of popping: GRPO encodes the same sample for rollout and for the loss,
        # and these dicts are shared with the sample.
        nested = extra.get('chat_template_kwargs')
        if isinstance(nested, dict):
            extra['chat_template_kwargs'] = {k: v for k, v in nested.items() if k != 'mix_wav'}
        nested = getattr(inputs, 'chat_template_kwargs', None)
        if isinstance(nested, dict):
            inputs.chat_template_kwargs = {k: v for k, v in nested.items() if k != 'mix_wav'}

    def _waveform(self, value, *, enroll: bool):
        from io import BytesIO

        import numpy as np
        import soundfile as sf

        from open_audio_llm.tsasr.concat_audio import load_enroll_wav, load_mix_wav

        if isinstance(value, np.ndarray):
            return mono_waveform(value)
        if isinstance(value, str) and not os.path.exists(value):
            # GRPO rollout requests carry decoded clips as base64 WAV strings.
            import base64

            value = base64.b64decode(value)
        if isinstance(value, (bytes, bytearray)):
            wav, rate = sf.read(BytesIO(value), dtype='float32', always_2d=False)
            wav = np.asarray(wav, dtype=np.float32)
            if wav.ndim > 1:
                wav = wav.mean(axis=-1)
            wav = wav.reshape(-1)
            if int(rate) != int(self.sampling_rate):
                raise ValueError(
                    f'TS-ASR audio rate {rate} != {self.sampling_rate}')
            return wav
        if enroll:
            return load_enroll_wav(str(value), sr=self.sampling_rate, full=True)
        return load_mix_wav(str(value), sr=self.sampling_rate)

    def _plain_audio(self, value):
        import numpy as np

        if isinstance(value, np.ndarray):
            return mono_waveform(value)
        if self._grpo_audio_cache is not None:
            return self._grpo_audio_cache.decode(load_audio, value, self.sampling_rate)
        return load_audio(value, sampling_rate=self.sampling_rate)

    def _cache_ts_mel(self, inputs, enroll_wav) -> None:
        if getattr(inputs, '_ts_sep_mel', None) is not None:
            return
        from open_audio_llm.tsasr.sep_token import extract_enroll_mix_mel

        mix_wav = self._mix_source(inputs)
        if not hasattr(mix_wav, 'shape'):
            mix_wav = self._waveform(mix_wav, enroll=False)
        inputs._ts_sep_mel = extract_enroll_mix_mel(
            self.feature_extractor, enroll_wav, mix_wav, self.sampling_rate,
            device=self._feature_device)

    def _twin_enroll_mel(self, twin, enroll_n, policy) -> torch.Tensor:
        """Enrollment Mel frames of the twin, extracted and augmented exactly like the real enrollment's."""
        from open_audio_llm.tsasr.sep_token import extract_wav_mel

        feat, _mask, twin_n = extract_wav_mel(
            self.feature_extractor, self._waveform(twin, enroll=True), self.sampling_rate,
            device=self._feature_device)
        if int(twin_n) != enroll_n:
            raise ValueError(f'twin enrollment has {int(twin_n)} Mel frames, the enrollment {enroll_n}')
        return augment_features(feat, torch.tensor([enroll_n]), policy).contiguous()

    def _clean_mel(self, clean, feat, enroll_n) -> torch.Tensor:
        """Pair the unaugmented enrollment with the clean target for the teacher."""
        from open_audio_llm.tsasr.sep_token import extract_wav_mel

        clean_feat, _mask, clean_n = extract_wav_mel(
            self.feature_extractor, self._waveform(clean, enroll=False), self.sampling_rate,
            device=self._feature_device)
        if clean_n != feat.shape[-1] - enroll_n:
            raise ValueError(f'clean target Mel has {clean_n} frames, the mixture {feat.shape[-1] - enroll_n}')
        return torch.cat([feat[..., :enroll_n], clean_feat], dim=-1)

    def replace_tag(
        self,
        media_type: Literal['image', 'video', 'audio'],
        index: int,
        inputs,
    ) -> list:
        assert media_type == 'audio'
        target_tokens = getattr(inputs, '_target_audio_tokens', None)
        if target_tokens is not None:
            if index != 0:
                raise ValueError('Conditional SOT uses one packed audio placeholder')
            return ['<|audio_start|>'] + ['<|audio_pad|>'] * target_tokens + ['<|audio_end|>']
        wavs = getattr(inputs, '_audio_llm_waveforms', None)
        wav = (wavs[index] if wavs is not None else
               self._plain_audio(inputs.audios[index]))
        # Expand <|audio_pad|> to exactly the number of tokens the audio encoder
        # will produce, so that masked_scatter in forward() can replace every
        # placeholder position with a real audio frame embedding.
        # (One placeholder → only 1 frame used → audio ignored → loss stuck at ~3.)
        window = qwen3_audio_window(getattr(self, 'config', None))
        if self._mix_source(inputs) is not None and index == 0:
            from open_audio_llm.tsasr.sep_token import audio_token_count

            self._cache_ts_mel(inputs, wav)
            feat, _mask, enroll_n = inputs._ts_sep_mel
            n_tokens = audio_token_count(int(feat.shape[-1]), True, enroll_n, window)
        else:
            n_tokens = _get_n_audio_tokens(
                wav,
                hop_length=self._hop_length,
                min_length=getattr(self.feature_extractor, 'min_length', 0),
                n_window=window,
            )
        return ['<|audio_start|>'] + ['<|audio_pad|>'] * n_tokens + ['<|audio_end|>']

    def _tokenize(self, context, **kwargs):
        cache = self._grpo_audio_cache
        if cache is not None and not NATIVE_ASR and not kwargs and isinstance(context, str):
            from transformers import Qwen2TokenizerFast

            tokenizer = self.tokenizer
            if type(tokenizer) is Qwen2TokenizerFast and not getattr(tokenizer.backend_tokenizer.model, 'dropout', None):
                tokenize = super()._tokenize
                return cache._once(('text', id(tokenizer), context), lambda: tokenize(context)).copy()
        return super()._tokenize(context, **kwargs)

    def _encode(self, inputs) -> Dict[str, Any]:
        encoded = self._encode_audio(inputs)
        self._prefill_think_open(encoded)
        return encoded

    def _prefill_think_open(self, encoded) -> None:
        """Leave an answer's opening ``<think>\n`` unsupervised, as if the prompt held it (data/think.py).

        The model then opens a think block only when the prompt does, and answers without one
        (the existing ``language X<asr_text>`` output) otherwise.
        """
        labels = encoded.get('labels')
        if labels is None:
            return
        first = next((i for i, label in enumerate(labels) if label != -100), None)
        opening = self.tokenizer.encode(THINK_OPEN, add_special_tokens=False)
        if first is None or encoded['input_ids'][first:first + len(opening)] != opening:
            return
        labels[first:first + len(opening)] = [-100] * len(opening)
        if isinstance(encoded.get('loss_scale'), list):
            encoded['loss_scale'][first:first + len(opening)] = [0] * len(opening)

    def _encode_audio(self, inputs) -> Dict[str, Any]:
        if not inputs.audios:
            return super()._encode(inputs)
        if self._mix_source(inputs) is not None:
            # Do not set AMPHION_TSASR_INSERT_SEP during training. That env
            # splits a single concat waveform; this path already has two clips.
            enroll = self._waveform(inputs.audios[0], enroll=True)
            # Mixture speaker activity per 10 ms from catalog online mixing, for the auxiliary loss.
            activity = (getattr(inputs, 'extra_kwargs', None) or {}).get('ts_activity')
            # The same mixture with a look-alike speaker's enrollment, for the paired look-alike loss.
            twin = (getattr(inputs, 'extra_kwargs', None) or {}).get('twin_enroll_wav')
            # The target alone on the mixture's timeline, for the clean-teacher KL.
            clean = (getattr(inputs, 'extra_kwargs', None) or {}).get('clean_mix_wav')
            inputs._ts_mix_wav = self._waveform(self._mix_source(inputs), enroll=False)
            inputs._audio_llm_waveforms = [enroll]
            self._drop_mix_source(inputs)
            try:
                encoded = super()._encode(inputs)
                feat, mask, enroll_n = inputs._ts_sep_mel
            finally:
                del inputs._audio_llm_waveforms
                del inputs._ts_mix_wav
                if hasattr(inputs, '_ts_sep_mel'):
                    del inputs._ts_sep_mel
            if clean is not None:
                encoded['clean_input_features'] = self._clean_mel(clean, feat, enroll_n)
            policy = (getattr(inputs, 'extra_kwargs', None) or {}).get('audio_augmentation')
            if policy:
                mix_n = feat.shape[-1] - enroll_n
                enroll_feat = augment_features(feat[..., :enroll_n], torch.tensor([enroll_n]), policy)
                mix_feat = augment_features(feat[..., enroll_n:], torch.tensor([mix_n]), policy)
                feat = torch.cat([enroll_feat, mix_feat], dim=-1)
            encoded['input_features'] = feat.contiguous()
            encoded['feature_attention_mask'] = mask.contiguous()
            encoded['enroll_n_frames'] = int(enroll_n)
            if twin is not None:
                encoded['twin_enroll_features'] = self._twin_enroll_mel(twin, enroll_n, policy)
            if activity is not None:
                # One code per mixture Mel frame (same 10 ms hop); -1 where the mixture has none.
                mix_frames = int(feat.shape[-1]) - int(enroll_n)
                codes = torch.as_tensor(activity, dtype=torch.long)[:mix_frames]
                encoded['ts_activity'] = F.pad(codes, (0, mix_frames - len(codes)), value=-1)
            return encoded
        extra = getattr(inputs, 'extra_kwargs', None) or {}
        # ms-swift 4.5 keeps chat_template_kwargs as an input attribute.
        template_kwargs = getattr(inputs, 'chat_template_kwargs', None) or extra.get('chat_template_kwargs') or {}
        enrollments = template_kwargs.get('enroll_wavs')
        if enrollments:
            from open_audio_llm.audio.target_sot import extract_segments, segment_tokens

            if len(inputs.audios) != 1 or not 1 <= len(enrollments) <= 3:
                raise ValueError('Conditional SOT needs 1--3 enrollments and one mixture')
            wavs = [self._plain_audio(p) for p in [*enrollments, inputs.audios[0]]]
            features, lengths = extract_segments(self.feature_extractor, wavs)
            inputs._target_audio_tokens = segment_tokens(lengths)
            try:
                encoded = super()._encode(inputs)
            finally:
                del inputs._target_audio_tokens
            encoded['input_features'] = augment_features(
                features, torch.tensor([sum(lengths)]), extra.get('audio_augmentation'))
            encoded['feature_attention_mask'] = torch.ones((1, sum(lengths)), dtype=torch.long)
            encoded['enrollment_lengths'] = torch.tensor([lengths[:-1] + [0] * (4 - len(lengths))])
            return encoded
        try:
            audios = load_batch(inputs.audios, load_func=self._plain_audio)
        except Exception as e:
            raise ValueError(
                f'Qwen3ASRTemplate: load_audio failed for '
                f'{inputs.audios!r}: {e}') from e
        if any(len(wav) == 0 for wav in audios):
            raise ValueError('Qwen3ASRTemplate: zero-length audio before feature extraction')

        # replace_tag and feature extraction share this decode. Keep the
        # waveforms off extra_kwargs so they cannot leak into training rows.
        inputs._audio_llm_waveforms = audios
        try:
            encoded = super()._encode(inputs)
        finally:
            del inputs._audio_llm_waveforms

        audio_inputs = self.feature_extractor(
            audios,
            sampling_rate=self.sampling_rate,
            return_attention_mask=True,
            return_tensors='pt',
            padding='max_length',
            max_length=whisper_window_samples(self.feature_extractor, audios, truncate=False),
            truncation=False,
            device=self._feature_device,
        )
        # feature_attention_mask: (B, T) bool mask — 1=valid frame, 0=padding.
        # This is what Qwen3ASRForConditionalGeneration.forward() expects.
        feature_attention_mask = audio_inputs['attention_mask']

        # Guard against zero-length audio (silently truncated files).
        feat_lens = feature_attention_mask.sum(dim=-1)
        if (feat_lens <= 0).any():
            raise ValueError(
                f'Qwen3ASRTemplate: zero-length audio '
                f'(feat_lens={feat_lens.tolist()}) for audios={inputs.audios!r}')

        # Keep input_features in the native (B, n_mels, T) format from the feature extractor.
        # Qwen3ASRThinkerForConditionalGeneration.get_audio_features() iterates over the batch
        # and slices each audio as input_feature[:, :feature_len] — i.e., (n_mels, T) → ✓
        # Do NOT transpose here (Amphion-4B transposes because its encoder handles (B,T,F)
        # internally, but Qwen3-ASR's encoder expects (n_mels, T) directly).
        max_frames = int(feat_lens.max().item())
        encoded['input_features'] = (
            augment_features(
                audio_inputs['input_features'][..., :max_frames], feat_lens,
                (getattr(inputs, 'extra_kwargs', None) or {}).get('audio_augmentation'),
            ).contiguous()
        )
        encoded['feature_attention_mask'] = (
            feature_attention_mask[..., :max_frames].contiguous()
        )
        return encoded

    def _data_collator(
        self,
        batch: List[Dict[str, Any]],
        *,
        padding_to: Optional[int] = None,
    ) -> Dict[str, Any]:
        res = super()._data_collator(batch, padding_to=padding_to)
        if any('catalog_task' in b for b in batch):
            res['catalog_task'] = torch.tensor([b['catalog_task'] for b in batch], dtype=torch.long)
        input_features = [
            b['input_features'] for b in batch
            if b.get('input_features') is not None
        ]
        feature_attention_mask = [
            b['feature_attention_mask'] for b in batch
            if b.get('feature_attention_mask') is not None
        ]
        if any('enroll_n_frames' in b for b in batch):
            res['enroll_n_frames'] = torch.tensor(
                [int(b.get('enroll_n_frames', 0) or 0) for b in batch],
                dtype=torch.long,
            )
        if input_features:
            max_frames = max(features.shape[-1] for features in input_features)
            if NATIVE_ASR:
                if 'enroll_n_frames' in res or any('enrollment_lengths' in item for item in batch):
                    raise ValueError('SEP audio requires the qwen-asr training environment')
                chunk = 2 * qwen3_audio_window(self.config)
                max_frames += -max_frames % chunk
            input_features = [
                F.pad(features, (0, max_frames - features.shape[-1]))
                for features in input_features
            ]
            feature_attention_mask = [
                F.pad(mask, (0, max_frames - mask.shape[-1]))
                for mask in feature_attention_mask
            ]
            res['input_features'] = torch.concat(input_features)
            if NATIVE_ASR:
                res['input_features'] = res['input_features'].to(self.model_info.torch_dtype)
            mask_key = 'input_features_mask' if NATIVE_ASR else 'feature_attention_mask'
            res[mask_key] = torch.concat(feature_attention_mask)
        if any(b.get('twin_enroll_features') is not None for b in batch):
            twins = [b.get('twin_enroll_features') for b in batch]
            reference = next(t for t in twins if t is not None)
            width = max(t.shape[-1] for t in twins if t is not None)
            res['twin_enroll_features'] = torch.cat([
                F.pad(t, (0, width - t.shape[-1])) if t is not None
                else reference.new_zeros((1, reference.shape[1], width))
                for t in twins
            ])
            res['twin_rows'] = torch.tensor([t is not None for b, t in zip(batch, twins)])
        if any(b.get('clean_input_features') is not None for b in batch):
            # Same width as input_features; rows without a clean target are zeros and never read.
            width = res['input_features'].shape[-1]
            res['clean_input_features'] = torch.cat([
                F.pad(b['clean_input_features'], (0, width - b['clean_input_features'].shape[-1]))
                if b.get('clean_input_features') is not None else torch.zeros_like(features)
                for b, features in zip(batch, res['input_features'].split(1))
            ])
            res['clean_rows'] = torch.tensor([b.get('clean_input_features') is not None for b in batch])
        if any(b.get('ts_activity') is not None for b in batch):
            width = max(len(b['ts_activity']) for b in batch if b.get('ts_activity') is not None)
            res['ts_activity'] = torch.stack([
                F.pad(b['ts_activity'], (0, width - len(b['ts_activity'])), value=-1)
                if b.get('ts_activity') is not None else torch.full((width,), -1, dtype=torch.long)
                for b in batch
            ])
        if any('enrollment_lengths' in b for b in batch):
            res['enrollment_lengths'] = torch.cat([
                b.get('enrollment_lengths', torch.zeros((b['input_features'].shape[0], 3), dtype=torch.long))
                for b in batch
            ])
        return res


# -----------------------------------------------------------------------
# 4. Registration
# -----------------------------------------------------------------------

register_model(
    ModelMeta(
        'amphion_asr_1.7b',
        [
            ModelGroup([
                Model('', 'qwen3-asr'),
            ], 'amphion_asr_1.7b'),
        ],
        Qwen3ASRLoader,
        template='amphion_asr_1.7b',
        model_arch='amphion_asr_1.7b',
        architectures=['Qwen3ASRForConditionalGeneration'],
        is_multimodal=True,
        requires=['transformers>=5.19', 'librosa'] if NATIVE_ASR else ['qwen_asr', 'librosa'],
        tags=['audio'],
    ))

register_template(
    TemplateMeta(
        'amphion_asr_1.7b',
        # System turn: all instruction text (enrollment notice, Language, Hotwords).
        # Matches the original chat_template.json which ALWAYS renders the system
        # turn and puts NO text in the user turn.
        prefix=['<|im_start|>system\n{{SYSTEM}}<|im_end|>\n'],
        # User turn: ONLY audio placeholder tokens — no text.
        # Runtime messages contain one placeholder per audio slot.
        prompt=['<|im_start|>user\n{{QUERY}}<|im_end|>\n<|im_start|>assistant\n'],
        chat_sep=['<|im_end|>\n'],
        suffix=['<|im_end|>'],
        default_system='',   # empty system for basic ASR; data populates it
        template_cls=Qwen3ASRTemplate,
    ))


# -----------------------------------------------------------------------
# Convenience entry point
# -----------------------------------------------------------------------

def register_all():
    """No-op — registrations happen at import time via module-level calls."""
