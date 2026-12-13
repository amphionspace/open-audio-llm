"""Processor for AmphionASR.

Combines audio feature extraction with an ``AutoTokenizer``
(Qwen-family) and provides helpers for building the chat-template
prompt that the model expects.

Feature extraction strategy depends on the encoder type:
- **Qwen3 / OmniMoe** → ``WhisperFeatureExtractor`` (Whisper mel scale)
- **Zipformer** → ``torchaudio.compliance.kaldi.fbank`` (Kaldi mel scale)
"""

from __future__ import annotations

import json
from typing import List, Optional, Tuple, Union

import numpy as np
import torch
from transformers import AutoTokenizer, WhisperFeatureExtractor
from transformers.feature_extraction_utils import BatchFeature
from transformers.processing_utils import ProcessorMixin
from transformers.utils import CONFIG_NAME, cached_file

from .constants import (
    DEFAULT_SPEECH_TOKEN,
    END_SPEECH_TOKEN,
    END_TEXT_TOKEN,
    SPECIAL_TOKENS,
    START_SPEECH_TOKEN,
    START_TEXT_TOKEN,
)


# ======================================================================
# Kaldi-compatible Fbank (matches lhotse FbankConfig defaults)
# ======================================================================

def kaldi_feature_dim(encoder_config) -> int:
    if isinstance(encoder_config, dict):
        return encoder_config.get("feature_dim", 80)
    return getattr(encoder_config, "feature_dim", 80)


def kaldi_fbank_extract(
    audio: Union[np.ndarray, torch.Tensor],
    num_mel_bins: int = 80,
    sample_frequency: float = 16000.0,
) -> torch.Tensor:
    """Extract Kaldi-compatible log-mel filterbank features.

    Uses ``torchaudio.compliance.kaldi.fbank`` with the same defaults as
    ``lhotse.features.FbankConfig(num_mel_bins=80)`` to guarantee
    feature-level compatibility with Zipformer training.

    Parameters
    ----------
    audio : 1-D waveform (numpy or torch)
    num_mel_bins : number of mel bins
    sample_frequency : expected sample rate

    Returns
    -------
    features : ``(T, num_mel_bins)`` float32 tensor (already log-mel)
    """
    import torchaudio

    if isinstance(audio, np.ndarray):
        audio = torch.from_numpy(audio).float()
    if audio.dim() == 1:
        audio = audio.unsqueeze(0)  # (1, samples)

    features = torchaudio.compliance.kaldi.fbank(
        audio,
        sample_frequency=sample_frequency,
        frame_length=25.0,
        frame_shift=10.0,
        num_mel_bins=num_mel_bins,
        preemphasis_coefficient=0.97,
        window_type="povey",
        dither=0.0,
        snip_edges=False,
        energy_floor=1e-10,
        raw_energy=True,
        use_energy=False,
        low_freq=20.0,
        high_freq=-400.0,
        remove_dc_offset=True,
    )
    return features  # (T, num_mel_bins)

CHAT_TEMPLATE = (
    "{% for message in messages %}"
    "{{'<|im_start|>' + message['role'] + '\n' + message['content']}}"
    "{% if loop.last %}{{ '<|im_end|>'}}"
    "{% else %}{{ '<|im_end|>\n' }}"
    "{% endif %}"
    "{% endfor %}"
)

TASK_PROMPTS = {
    "asr": "Transcribe the following audio:{speech}",
    "asr_en": "Transcribe the following English audio:{speech}",
    "asr_zh": "Transcribe the following Chinese audio:{speech}",
    "asr_hotwords": "Hotwords:{hotwords}\nTranscribe the following audio:{speech}",
    "ser": "Classify the emotion of the following audio:{speech}",
    "sec": "Describe the emotion of the following audio:{speech}",
}


def _audio_waveforms(audio, padding):
    if (isinstance(audio, (np.ndarray, torch.Tensor)) and audio.ndim == 1) or (
        isinstance(audio, (list, tuple)) and audio and np.isscalar(audio[0])
    ):
        audio = [audio]
    waveforms = [np.asarray(waveform, dtype=np.float32) for waveform in audio]
    if not waveforms or any(waveform.size == 0 for waveform in waveforms):
        raise ValueError("Cannot extract features from empty audio")
    if any(waveform.ndim != 1 for waveform in waveforms):
        raise ValueError("Expected one-dimensional audio waveforms")
    if not padding and any(len(waveform) != len(waveforms[0]) for waveform in waveforms):
        raise ValueError("Unequal audio lengths require padding=True")
    return waveforms


def extract_whisper_features(extractor, audio, sampling_rate, padding=True):
    """Keep the last STFT window in zero padding and return only valid frames."""
    audio = [clip[:extractor.n_samples] for clip in _audio_waveforms(audio, padding)]
    batch = extractor(
        audio, sampling_rate=sampling_rate, padding="max_length",
        max_length=min(max(map(len, audio)) + extractor.n_fft, extractor.n_samples),
        pad_to_multiple_of=extractor.hop_length, return_attention_mask=True, return_tensors="pt",
    )
    batch["feature_lens"] = batch.pop("attention_mask").sum(-1).long()
    frames = int(batch["feature_lens"].max())
    batch["input_features"] = batch["input_features"][..., :frames].transpose(1, 2).contiguous()
    return batch


class AmphionASRProcessor(ProcessorMixin):
    """Processor that bundles audio feature extraction and tokenisation.

    Usage::

        processor = AmphionASRProcessor.from_pretrained("path/to/model")
        inputs = processor(audio=waveform, task="asr", sampling_rate=16000)
    """

    attributes = ["feature_extractor", "tokenizer"]
    feature_extractor_class = "WhisperFeatureExtractor"
    tokenizer_class = "AutoTokenizer"

    @classmethod
    def get_attributes(cls):
        return cls.attributes

    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path, **kwargs):
        config_path = cached_file(
            pretrained_model_name_or_path, CONFIG_NAME, _raise_exceptions_for_missing_entries=False, **kwargs
        )
        if config_path is not None:
            with open(config_path, encoding="utf-8") as config_file:
                config = json.load(config_file)
            backend = config.get("feature_extractor_type")
            if backend == "kaldi_fbank":
                tokenizer = AutoTokenizer.from_pretrained(pretrained_model_name_or_path, **kwargs)
                extractor = WhisperFeatureExtractor(
                    feature_size=kaldi_feature_dim(config.get("audio_encoder_config")), sampling_rate=16000,
                )
                return cls.from_args_and_dict([extractor, tokenizer], {"feature_extractor_type": backend}, **kwargs)
        return super().from_pretrained(pretrained_model_name_or_path, **kwargs)

    def __init__(
        self,
        feature_extractor: WhisperFeatureExtractor = None,
        tokenizer: AutoTokenizer = None,
        feature_extractor_type: str = "whisper",
    ):
        if feature_extractor is None:
            feature_extractor = WhisperFeatureExtractor(
                sampling_rate=16000,
            )
        if tokenizer is None:
            raise ValueError("tokenizer is required")
        super().__init__(feature_extractor=feature_extractor, tokenizer=tokenizer)
        self.feature_extractor_type = feature_extractor_type
        self._ensure_special_tokens()

    def _ensure_special_tokens(self):
        """Add Amphion special tokens to the tokenizer if missing."""
        existing = set(self.tokenizer.all_special_tokens)
        to_add = [token for token in SPECIAL_TOKENS if token not in existing]
        if to_add:
            self.tokenizer.add_tokens(to_add, special_tokens=True)

    @staticmethod
    def build_speech_placeholder() -> str:
        return f"{START_SPEECH_TOKEN}{DEFAULT_SPEECH_TOKEN}{END_SPEECH_TOKEN}"

    def get_task_prompt(self, task: str = "asr", **kwargs) -> str:
        """Build the user-role prompt for a given task."""
        if task not in TASK_PROMPTS:
            raise ValueError(f"Unknown task {task!r}. Available: {sorted(TASK_PROMPTS)}")
        return TASK_PROMPTS[task].format(
            speech=self.build_speech_placeholder(), **kwargs
        )

    def build_chat_messages(
        self,
        task: str = "asr",
        answer: Optional[str] = None,
        **kwargs,
    ) -> list:
        """Build a list of chat messages for the model.

        Parameters
        ----------
        task : str
            Task key (``"asr"``, ``"asr_en"``, etc.).
        answer : str, optional
            If provided, an assistant turn is appended (for training).
        """
        user_content = self.get_task_prompt(task, **kwargs)
        messages = [{"role": "user", "content": user_content}]
        if answer is not None:
            messages.append({"role": "assistant", "content": answer})
        return messages

    def __call__(
        self,
        audio: Union[np.ndarray, List[np.ndarray], torch.Tensor] = None,
        text: Union[str, List[str]] = None,
        task: str = "asr",
        sampling_rate: int = 16000,
        return_tensors: str = "pt",
        padding: bool = True,
        answer: Optional[str] = None,
        **kwargs,
    ) -> dict:
        """Process audio + text into model-ready tensors.

        Parameters
        ----------
        audio : array-like
            Raw waveform(s) at ``sampling_rate``. A 2-D array or tensor is a
            batch with shape ``(batch, samples)``.
        text : str or list[str], optional
            If provided, used directly as the text prompt.  Otherwise
            ``task`` is used to build the prompt automatically.
        task : str
            Task key used when ``text`` is *not* provided.
        answer : str, optional
            Assistant answer (for training data preparation).
        """
        result = {}

        # --- Audio features ---------------------------------------------------
        if audio is not None:
            if self.feature_extractor_type == "kaldi_fbank":
                result["input_features"], result["feature_lens"] = self._extract_kaldi_fbank(
                    audio, sampling_rate, padding
                )
            else:
                result.update(extract_whisper_features(self.feature_extractor, audio, sampling_rate, padding))

        # --- Text tokenisation ------------------------------------------------
        if text is None:
            messages = self.build_chat_messages(task=task, answer=answer, **kwargs)
            prompt = self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=(answer is None),
                chat_template=self.tokenizer.chat_template or CHAT_TEMPLATE,
            )
            text = [prompt] * (len(result["feature_lens"]) if audio is not None else 1)

        if isinstance(text, str):
            text = [text]

        tok_out = self.tokenizer(
            text,
            return_tensors=return_tensors,
            padding="longest",
            truncation=True,
        )
        result["input_ids"] = tok_out["input_ids"]
        result["attention_mask"] = tok_out["attention_mask"]

        return BatchFeature(data=result, tensor_type=return_tensors).data

    # --- Feature extraction backends -----------------------------------------

    def _extract_kaldi_fbank(
        self, audio, sampling_rate, padding
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Extract Kaldi-compatible fbank for one or more waveforms."""
        feats_list = []
        for wav in _audio_waveforms(audio, padding):
            if len(wav) < int(sampling_rate * 0.025):
                raise ValueError("Audio is too short for a 25 ms Kaldi frame")
            feats_list.append(kaldi_fbank_extract(
                wav, num_mel_bins=self.feature_extractor.feature_size, sample_frequency=float(sampling_rate),
            ))

        lens = torch.tensor([f.shape[0] for f in feats_list], dtype=torch.long)
        max_len = int(lens.max().item())
        n_mels = feats_list[0].shape[1]

        padded = torch.zeros(len(feats_list), max_len, n_mels)
        for i, f in enumerate(feats_list):
            padded[i, : f.shape[0], :] = f

        return padded, lens

    def batch_decode(self, *args, **kwargs):
        return self.tokenizer.batch_decode(*args, **kwargs)

    def decode(self, *args, **kwargs):
        return self.tokenizer.decode(*args, **kwargs)

    @property
    def model_input_names(self):
        return ["input_ids", "attention_mask", "input_features", "feature_lens"]
