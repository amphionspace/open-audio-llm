"""Normalize raw audio before vLLM resamples the last axis."""

from transformers import WhisperFeatureExtractor
from vllm.model_executor.models.qwen3_asr import (
    Qwen3ASRMultiModalDataParser,
    Qwen3ASRMultiModalProcessor,
)
from vllm.multimodal.audio import AudioSpec, normalize_audio
from vllm.multimodal.parse import AudioProcessorItems, MultiModalDataParser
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


class Qwen3AudioProcessor(Qwen3ASRMultiModalProcessor):
    def _get_hf_mm_inputs(self, mm_items, hf_kwargs):
        """Resolve audio limits before vLLM adds truncation=False for dummy text."""
        if isinstance(mm_items.get("audio"), AudioProcessorItems):
            hf_kwargs = self.info._merge_and_resolve_mm_processor_kwargs(hf_kwargs)
            hf_kwargs["audio_kwargs"] = {
                "sampling_rate": self.info.get_feature_extractor().sampling_rate,
                **hf_kwargs.get("audio_kwargs", {}),
            }
        return super()._get_hf_mm_inputs(mm_items, hf_kwargs)

    def _merge_mm_kwargs(self, cache, mm_hashes, mm_is_cached, mm_missing_kwargs, mm_missing_prompt_updates):
        """Keep a cached clip from retaining the concatenated features of other clips."""
        missing = mm_missing_kwargs.get("audio", ())
        if len(missing) > 1:
            for item in missing:
                features = item["input_audio_features"]
                features.data = features.data.contiguous()
        return super()._merge_mm_kwargs(cache, mm_hashes, mm_is_cached, mm_missing_kwargs, mm_missing_prompt_updates)
