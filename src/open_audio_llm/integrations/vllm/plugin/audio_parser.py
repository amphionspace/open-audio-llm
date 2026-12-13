"""Normalize raw audio before vLLM resamples the last axis."""

from vllm.model_executor.models.qwen3_asr import Qwen3ASRMultiModalDataParser
from vllm.multimodal.audio import AudioSpec, normalize_audio
from vllm.multimodal.parse import MultiModalDataParser


class MonoAudioDataParser(MultiModalDataParser):
    def _get_audio_with_sr(self, audio):
        waveform, rate = super()._get_audio_with_sr(audio)
        if waveform.ndim != 1:
            waveform = normalize_audio(waveform, AudioSpec(target_channels=1))
        return waveform, rate


class MonoQwen3ASRDataParser(Qwen3ASRMultiModalDataParser, MonoAudioDataParser):
    """Keep native Qwen3-ASR feature dictionaries and downmix raw clips."""
