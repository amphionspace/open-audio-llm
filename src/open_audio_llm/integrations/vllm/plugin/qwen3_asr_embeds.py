"""Qwen3-ASR vLLM adapter with pre-computed audio embedding support.

vLLM's native Qwen3-ASR implementation accepts raw audio and internally
produces ``input_audio_features``. RAG-ASR can already expose the post-projector
audio frames through Triton, so this adapter adds an ``audio_embeds`` branch
that feeds those frames directly into the LLM placeholder positions.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import torch
from transformers.feature_extraction_utils import BatchFeature

from vllm.config.multimodal import BaseDummyOptions
from vllm.inputs import ModalityData, MultiModalDataDict
from vllm.model_executor.models.interfaces import MultiModalEmbeddings
from vllm.model_executor.models.qwen3_asr import (
    Qwen3ASRDummyInputsBuilder,
    Qwen3ASRForConditionalGeneration,
    Qwen3ASRProcessingInfo,
    _qwen3asr_field_config,
)
from vllm.multimodal import MULTIMODAL_REGISTRY
from vllm.multimodal.inputs import (
    AudioItem,
    MultiModalFeatureSpec,
    MultiModalFieldConfig,
    MultiModalKwargsItems,
)
from vllm.multimodal.parse import (
    AudioEmbeddingItems,
    ModalityDataItems,
    MultiModalDataItems,
    MultiModalDataParser,
)
from vllm.multimodal.processing import PromptReplacement, PromptUpdate
from vllm.utils.torch_utils import async_tensor_h2d

from open_audio_llm.integrations.hf.qwen3_audio import qwen3_output_lengths
from open_audio_llm.integrations.vllm.plugin.audio_parser import (
    MonoQwen3ASRDataParser,
    Qwen3AudioProcessor,
)
from open_audio_llm.integrations.vllm.processor import process_qwen3_waveforms


def _qwen3asr_embed_field_config(hf_inputs: Mapping[str, torch.Tensor]):
    fields = _qwen3asr_field_config(hf_inputs)
    fields["audio_embeds"] = MultiModalFieldConfig.batched("audio")
    return fields


def _split_audio_embeds(audio_embeds) -> list[torch.Tensor]:
    if isinstance(audio_embeds, torch.Tensor):
        if audio_embeds.ndim == 4:
            return [item.squeeze(0) for item in audio_embeds]
        if audio_embeds.ndim == 3:
            return list(audio_embeds.unbind(0))
        if audio_embeds.ndim == 2:
            return [audio_embeds]
        raise ValueError(f"unexpected audio_embeds ndim={audio_embeds.ndim}")

    out: list[torch.Tensor] = []
    for item in audio_embeds:
        if item.ndim == 3 and item.shape[0] == 1:
            item = item.squeeze(0)
        out.append(item)
    return out


class Qwen3ASREmbedMultiModalDataParser(MonoQwen3ASRDataParser):
    def _parse_audio_data(
        self,
        data: dict[str, torch.Tensor] | ModalityData[AudioItem],
    ) -> ModalityDataItems[Any, Any] | None:
        if isinstance(data, dict) and "audio_embeds" in data:
            embeds = data["audio_embeds"]
        elif self.is_embeddings(data) or (
            isinstance(data, torch.Tensor)
            and (data.ndim >= 4 or (data.ndim == 2 and data.shape[-1] == self.expected_hidden_size))
        ):
            embeds = data
        else:
            return super()._parse_audio_data(data)

        if isinstance(embeds, torch.Tensor):
            if embeds.ndim == 2:
                embeds = embeds.unsqueeze(0)
            elif embeds.ndim == 4 and embeds.shape[1] == 1:
                embeds = embeds.squeeze(1)
        else:
            embeds = _split_audio_embeds(embeds)
        items = AudioEmbeddingItems(embeds, self.expected_hidden_size)
        if not items.get_count() or any(items.get_feature_size(index) == 0 for index in range(items.get_count())):
            raise ValueError("Cannot use empty audio embeddings")
        return items


class Qwen3ASREmbedProcessingInfo(Qwen3ASRProcessingInfo):
    def get_data_parser(self) -> MultiModalDataParser:
        feature_extractor = self.get_feature_extractor()
        return Qwen3ASREmbedMultiModalDataParser(
            target_sr=feature_extractor.sampling_rate,
            expected_hidden_size=self._get_expected_hidden_size(),
        )


class Qwen3ASREmbedDummyInputsBuilder(Qwen3ASRDummyInputsBuilder):
    def get_dummy_mm_data(
        self,
        seq_len: int,
        mm_counts: Mapping[str, int],
        mm_options: Mapping[str, BaseDummyOptions],
    ) -> MultiModalDataDict:
        return super().get_dummy_mm_data(seq_len, mm_counts, mm_options)


class Qwen3ASREmbedMultiModalProcessor(Qwen3AudioProcessor):
    def _call_hf_processor(self, hf_data, hf_kwargs):
        return process_qwen3_waveforms(self, hf_data, hf_kwargs, super()._call_hf_processor)

    def _get_mm_fields_config(
        self,
        hf_inputs: BatchFeature,
        hf_processor_mm_kwargs: Mapping[str, object],
    ) -> Mapping[str, MultiModalFieldConfig]:
        return _qwen3asr_embed_field_config(hf_inputs)

    def _get_prompt_updates(
        self,
        mm_items: MultiModalDataItems,
        hf_processor_mm_kwargs: Mapping[str, Any],
        out_mm_kwargs: MultiModalKwargsItems,
    ) -> Sequence[PromptUpdate]:
        out_mm_data = out_mm_kwargs.get_data()
        audio_embeds = out_mm_data.get("audio_embeds")
        if audio_embeds is not None:
            embed_lens = [len(clip) for clip in _split_audio_embeds(audio_embeds)]
        else:
            window = self.info.get_hf_config().audio_config.n_window
            lengths = out_mm_data.get("audio_feature_lengths")
            if window == 50 or lengths is None:
                return super()._get_prompt_updates(mm_items, hf_processor_mm_kwargs, out_mm_kwargs)
            embed_lens = qwen3_output_lengths(lengths, window).tolist()

        processor = self.info.get_hf_processor(**hf_processor_mm_kwargs)
        tokenizer = self.info.get_tokenizer()
        audio_token_id = tokenizer.get_vocab()[processor.audio_token]

        def get_replacement(item_idx: int):
            if embed_lens[item_idx] < 1:
                raise ValueError("Audio is too short to be represented inside the model")
            return [audio_token_id] * embed_lens[item_idx]

        return [
            PromptReplacement(
                modality="audio",
                target=[audio_token_id],
                replacement=get_replacement,
            )
        ]


@MULTIMODAL_REGISTRY.register_processor(
    Qwen3ASREmbedMultiModalProcessor,
    info=Qwen3ASREmbedProcessingInfo,
    dummy_inputs=Qwen3ASREmbedDummyInputsBuilder,
)
class Qwen3ASRForVLLMWithEmbeds(Qwen3ASRForConditionalGeneration):
    """Qwen3-ASR with an ``audio_embeds`` branch for vLLM mm embeds."""

    def _parse_and_validate_audio_input(self, **kwargs: object):
        audio_embeds = kwargs.pop("audio_embeds", None)
        if audio_embeds is not None:
            return {
                "type": "audio_embeds",
                "audio_embeds": audio_embeds,
            }
        return super()._parse_and_validate_audio_input(**kwargs)

    def _parse_and_validate_multimodal_inputs(self, **kwargs: object) -> dict:
        mm_input_by_modality = {}
        for input_key in kwargs:
            if (
                input_key in ("input_audio_features", "audio_embeds")
                and "audio" not in mm_input_by_modality
            ):
                mm_input_by_modality["audio"] = self._parse_and_validate_audio_input(
                    **kwargs
                )
        return mm_input_by_modality

    def _process_audio_input(self, audio_input, *args, **kwargs):
        if audio_input["type"] == "audio_embeds":
            return _split_audio_embeds(audio_input["audio_embeds"])
        if self.audio_tower.n_window == 50:
            return super()._process_audio_input(audio_input, *args, **kwargs)

        features = audio_input["input_features"]
        lengths = audio_input["audio_feature_lengths"]
        output_lengths = qwen3_output_lengths(lengths, self.audio_tower.n_window)
        encoded = self.audio_tower(
            features.to(self.audio_tower.dtype),
            feature_lens=async_tensor_h2d(lengths, features.device),
            aftercnn_lens=async_tensor_h2d(output_lengths, features.device),
        )
        return encoded.split(output_lengths.tolist())

    def embed_multimodal(self, **kwargs: object) -> MultiModalEmbeddings | None:
        mm_input_by_modality = self._parse_and_validate_multimodal_inputs(**kwargs)
        if not mm_input_by_modality:
            return []

        multimodal_embeddings: tuple[torch.Tensor, ...] = ()
        for modality in mm_input_by_modality:
            multimodal_input = mm_input_by_modality[modality]
            if modality == "audio":
                audio_embeddings = self._process_audio_input(multimodal_input)
                multimodal_embeddings += tuple(audio_embeddings)
        return multimodal_embeddings

    def get_mrope_input_positions(
        self,
        input_tokens: list[int],
        mm_features: list[MultiModalFeatureSpec],
    ) -> tuple[torch.Tensor, int]:
        """Each expanded audio token advances all three position axes by one."""
        seq_len = len(input_tokens)
        previous_end = 0
        for feature in sorted(mm_features, key=lambda item: item.mm_position.offset):
            span = feature.mm_position
            if span.offset < previous_end or span.length <= 0 or span.offset + span.length > seq_len:
                raise ValueError(f"Invalid audio placeholder at offset {span.offset} with length {span.length}")
            previous_end = span.offset + span.length
        positions = torch.arange(seq_len, dtype=torch.long).expand(3, -1)
        return positions.clone(), 0


@MULTIMODAL_REGISTRY.register_processor(
    Qwen3ASREmbedMultiModalProcessor,
    info=Qwen3ASREmbedProcessingInfo,
    dummy_inputs=Qwen3ASREmbedDummyInputsBuilder,
)
class Qwen3ASRTargetSOTForVLLM(Qwen3ASRForVLLMWithEmbeds):
    """Decode enrollment-conditioned embeddings from the checkpoint audio tower."""

    def load_weights(self, weights):
        # SEP is loaded and applied by the independent audio frontend. The vLLM
        # native tower has no SEP and is not used for conditional request audio.
        return super().load_weights((name, value) for name, value in weights
                                    if name != "thinker.audio_tower.sep_token.weight")
