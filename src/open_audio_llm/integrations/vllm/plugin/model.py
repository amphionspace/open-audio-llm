"""AudioLLM rollout with the checkpoint's audio stack and vLLM text decoder."""

from __future__ import annotations

from functools import cached_property

from torch import nn
from torch.nn.utils.rnn import pad_sequence
from transformers.models.auto.modeling_auto import MODEL_FOR_CAUSAL_LM_MAPPING_NAMES
from vllm.config import VllmConfig
from vllm.model_executor.models.interfaces import SupportsMultiModal
from vllm.model_executor.models.utils import (
    AutoWeightsLoader,
    init_vllm_registered_model,
    maybe_prefix,
)
from vllm.multimodal import MULTIMODAL_REGISTRY
from vllm.multimodal.inputs import MultiModalFieldConfig
from vllm.multimodal.processing import (
    BaseDummyInputsBuilder,
    BaseMultiModalProcessor,
    BaseProcessingInfo,
    PromptReplacement,
)

from open_audio_llm.integrations.hf.processing_amphion_asr import (
    extract_whisper_features,
)
from open_audio_llm.integrations.vllm.plugin.audio_parser import (
    MonoAudioDataParser,
    load_whisper_extractor,
)
from open_audio_llm.integrations.vllm.processor import estimate_audio_tokens
from open_audio_llm.merge import SlotMerger
from open_audio_llm.modeling_audio_llm import audio_tower_registry, connector_registry


class AudioLLMProcessingInfo(BaseProcessingInfo):
    @cached_property
    def extractor(self):
        tower = self.get_hf_config().audio_tower_config
        return load_whisper_extractor(self.ctx.model_config, tower.input_dim)

    def get_data_parser(self):
        return MonoAudioDataParser(target_sr=self.extractor.sampling_rate)

    def get_supported_mm_limits(self):
        return {"audio": self.get_hf_config().merge_config.max_audio_slots}

    def audio_tokens(self, frames):
        config = self.get_hf_config()
        if config.connector_config.type == "mean_pool":
            return int(frames > 0)
        tower = audio_tower_registry.resolve(config.audio_tower_config.type)
        if config.audio_tower_config.type in ("qwen3asr", "qwen3omni", "qwen3omni_captioner"):
            window = getattr(config.audio_tower_config, "n_window", 50)
            return tower.get_output_lengths(frames, window) // config.connector_config.downsample_rate
        return estimate_audio_tokens(tower, frames, config.connector_config.downsample_rate)


class AudioLLMDummyInputs(BaseDummyInputsBuilder[AudioLLMProcessingInfo]):
    def get_dummy_text(self, mm_counts):
        token = self.info.get_hf_config().default_speech_token_id
        return self.info.get_tokenizer().convert_ids_to_tokens(token) * mm_counts.get("audio", 0)

    def get_dummy_mm_data(self, seq_len, mm_counts, mm_options):
        return {"audio": self._get_dummy_audios(
            length=self.info.extractor.n_samples,
            num_audios=mm_counts.get("audio", 0),
            overrides=mm_options.get("audio"),
        )}


class AudioLLMProcessor(BaseMultiModalProcessor[AudioLLMProcessingInfo]):
    def _call_hf_processor(self, hf_data, hf_kwargs):
        extractor = self.info.extractor
        batch = extract_whisper_features(extractor, hf_data["audio"], extractor.sampling_rate)
        if len(batch["feature_lens"]) > 1:
            batch["input_features"] = [
                features[:length].clone()
                for features, length in zip(batch["input_features"], batch["feature_lens"].tolist(), strict=True)
            ]
        return batch

    def _get_mm_fields_config(self, hf_inputs, hf_processor_mm_kwargs):
        return {key: MultiModalFieldConfig.batched("audio") for key in ("input_features", "feature_lens")}

    def _get_prompt_updates(self, mm_items, hf_processor_mm_kwargs, out_mm_kwargs):
        token = self.info.get_hf_config().default_speech_token_id
        lengths = out_mm_kwargs.get_data().get("feature_lens")

        def replace(item_idx):
            count = self.info.audio_tokens(int(lengths[item_idx]))
            if count < 1:
                raise ValueError("Audio is too short for the configured tower and connector")
            return [token] * count

        return [PromptReplacement(modality="audio", target=[token], replacement=replace)]


@MULTIMODAL_REGISTRY.register_processor(
    AudioLLMProcessor, info=AudioLLMProcessingInfo, dummy_inputs=AudioLLMDummyInputs,
)
class AudioLLMForVLLM(nn.Module, SupportsMultiModal):
    @classmethod
    def get_placeholder_str(cls, modality, index):
        return "<start_speech><speech><end_speech>"

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        super().__init__()
        config = vllm_config.model_config.hf_config
        self.config = config
        with self._mark_tower_model(vllm_config, "audio"):
            tower = config.audio_tower_config
            connector = config.connector_config
            self.audio_tower = audio_tower_registry.build(tower.type, tower)
            self.connector = connector_registry.build(connector.type, connector)
        text = config.text_config
        with self._mark_language_model(vllm_config):
            self.language_model = init_vllm_registered_model(
                vllm_config, prefix=maybe_prefix(prefix, "language_model"), hf_config=text,
                architectures=text.architectures or [MODEL_FOR_CAUSAL_LM_MAPPING_NAMES[text.model_type]],
            )
        self.slot_merger = SlotMerger(config, hidden_size=text.hidden_size)

    def embed_multimodal(self, **kwargs):
        if "input_features" not in kwargs:
            return []
        lengths = kwargs["feature_lens"].long()
        features = kwargs["input_features"]
        if isinstance(features, list):
            features = pad_sequence(features, batch_first=True)
        dtype = next(self.connector.parameters()).dtype
        hidden, lengths = self.audio_tower(features.to(dtype), lengths)
        projected, lengths = self.connector(hidden, lengths)
        return [item[:length] for item, length in zip(projected, lengths.tolist(), strict=True)]

    def embed_input_ids(self, input_ids, multimodal_embeddings=None, *, is_multimodal=None):
        embeddings = super().embed_input_ids(
            input_ids, multimodal_embeddings, is_multimodal=is_multimodal,
        )
        self.slot_merger._inject_prompt_embeddings(input_ids, embeddings)
        return embeddings

    def forward(self, input_ids, positions, intermediate_tensors=None, inputs_embeds=None, **kwargs):
        return self.language_model.model(
            input_ids, positions, intermediate_tensors, inputs_embeds=inputs_embeds,
        )

    def compute_logits(self, hidden_states):
        return self.language_model.compute_logits(hidden_states)

    def load_weights(self, weights):
        return AutoWeightsLoader(self).load_weights(weights)
