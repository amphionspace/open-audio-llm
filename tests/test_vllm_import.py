from types import SimpleNamespace

import numpy as np
import pytest
import torch

from open_audio_llm.audio.base import IdentityAudioTower
from open_audio_llm.configuration_audio_llm import AudioLLMConfig, AudioTowerConfig
from open_audio_llm.integrations.vllm.processor import estimate_audio_tokens


def test_vllm_token_estimate_uses_tower_and_connector_rate():
    tower = IdentityAudioTower(AudioTowerConfig(input_dim=4, output_dim=4))
    out = estimate_audio_tokens(tower, torch.tensor([10, 6]), connector_downsample=2)
    assert out.tolist() == [5, 3]


@pytest.mark.parametrize(
    "connector_type, counts", [("mlp_downsample", [50, 10]), ("mean_pool", [1, 1])]
)
def test_audio_rollout_matches_placeholder_counts_to_projected_slots(connector_type, counts):
    pytest.importorskip("vllm")
    from vllm.multimodal.inputs import MultiModalKwargsItems

    from open_audio_llm.integrations.vllm.plugin.model import (
        AudioLLMDummyInputs,
        AudioLLMForVLLM,
        AudioLLMProcessingInfo,
        AudioLLMProcessor,
    )
    from open_audio_llm.registry import audio_tower_registry, connector_registry

    config = AudioLLMConfig(
        audio_tower_config={"input_dim": 4, "output_dim": 4},
        connector_config={
            "type": connector_type, "input_dim": 4, "output_dim": 8, "downsample_rate": 2,
        },
        default_speech_token_id=13,
    )
    info = AudioLLMProcessingInfo(SimpleNamespace(get_hf_config=lambda: config, tokenizer=object()))
    processor = AudioLLMProcessor(info, AudioLLMDummyInputs(info))
    audio = [np.zeros(samples, dtype=np.float32) for samples in (16000, 3200)]
    batch = processor._call_hf_processor({"audio": audio}, {})
    fields = processor._get_mm_fields_config(batch, {})
    inputs = MultiModalKwargsItems.from_hf_inputs(batch, fields)
    (update,) = processor._get_prompt_updates({}, {}, inputs)
    assert update.target == [13]
    assert [update.replacement(index) for index in range(2)] == [[13] * count for count in counts]

    model = AudioLLMForVLLM.__new__(AudioLLMForVLLM)
    torch.nn.Module.__init__(model)
    model.audio_tower = audio_tower_registry.build("identity", config.audio_tower_config)
    model.connector = connector_registry.build(connector_type, config.connector_config).bfloat16()
    slots = model.embed_multimodal(**inputs.get_data())
    assert [slot.shape for slot in slots] == [(count, 8) for count in counts]
    assert all(slot.dtype == torch.bfloat16 for slot in slots)


@pytest.mark.parametrize("connector_type, frames", [("mean_pool", 0), ("mlp_downsample", 1)])
def test_rollout_rejects_audio_without_a_projected_token(connector_type, frames):
    pytest.importorskip("vllm")
    from open_audio_llm.integrations.vllm.plugin.model import (
        AudioLLMDummyInputs,
        AudioLLMProcessingInfo,
        AudioLLMProcessor,
    )

    config = AudioLLMConfig(
        connector_config={"type": connector_type, "downsample_rate": 2},
        default_speech_token_id=13,
    )
    info = AudioLLMProcessingInfo(SimpleNamespace(get_hf_config=lambda: config, tokenizer=object()))
    processor = AudioLLMProcessor(info, AudioLLMDummyInputs(info))
    inputs = SimpleNamespace(get_data=lambda: {"feature_lens": [frames + 1, frames]})
    (update,) = processor._get_prompt_updates({}, {}, inputs)
    assert update.replacement(0) == [13]
    with pytest.raises(ValueError, match="too short"):
        update.replacement(1)
