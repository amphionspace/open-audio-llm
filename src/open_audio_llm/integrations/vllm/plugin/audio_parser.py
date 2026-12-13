"""Normalize raw audio before vLLM resamples the last axis."""

from transformers import WhisperFeatureExtractor
from vllm.model_executor.models.qwen3_asr import Qwen3ASRMultiModalDataParser
from vllm.multimodal.audio import AudioSpec, normalize_audio
from vllm.multimodal.parse import MultiModalDataParser
from vllm.transformers_utils.repo_utils import get_hf_file_to_dict


def load_whisper_extractor(model_config, default_width: int) -> WhisperFeatureExtractor:
    settings = get_hf_file_to_dict(
        "preprocessor_config.json", model_config.model, model_config.revision,
    ) or {}
    settings.setdefault("feature_size", default_width)
    return WhisperFeatureExtractor.from_dict(settings)


class MonoAudioDataParser(MultiModalDataParser):
    def _get_audio_with_sr(self, audio):
        waveform, rate = super()._get_audio_with_sr(audio)
        if waveform.ndim != 1:
            waveform = normalize_audio(waveform, AudioSpec(target_channels=1))
        return waveform, rate


class MonoQwen3ASRDataParser(Qwen3ASRMultiModalDataParser, MonoAudioDataParser):
    """Keep native Qwen3-ASR feature dictionaries and downmix raw clips."""
