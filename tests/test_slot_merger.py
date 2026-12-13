import pytest
import torch

from open_audio_llm.configuration_audio_llm import AudioLLMConfig
from open_audio_llm.integrations.hf.configuration_amphion_asr import AmphionASRConfig
from open_audio_llm.integrations.hf.modeling_amphion_asr import (
    AmphionASRForConditionalGeneration,
)
from open_audio_llm.merge.slot_merger import SlotMerger


def test_slot_merger_supports_multiple_speech_slots():
    cfg = AudioLLMConfig(
        default_speech_token_id=9,
        start_text_token_id=6,
        end_text_token_id=7,
        start_speech_token_id=8,
        end_speech_token_id=10,
    )
    merger = SlotMerger(cfg, hidden_size=4)
    input_ids = torch.tensor([[6, 1, 9, 2, 9, 7]])
    attention_mask = torch.ones_like(input_ids, dtype=torch.bool)
    inputs_embeds = torch.randn(1, 6, 4)
    first = torch.randn(1, 3, 4)
    second = torch.randn(1, 2, 4)
    merged, mask, labels = merger(
        [first, second],
        [torch.tensor([3]), torch.tensor([2])],
        inputs_embeds,
        input_ids,
        attention_mask,
    )
    assert labels is None
    assert merged.shape == (1, 9, 4)
    assert mask.sum().item() == 9


def test_empty_projected_slot_cannot_silently_remove_a_speech_marker():
    merger = SlotMerger(AudioLLMConfig(default_speech_token_id=9), hidden_size=4)
    ids = torch.tensor([[1, 9, 2], [1, 9, 2]])
    with pytest.raises(ValueError, match="too short"):
        merger(
            [torch.randn(2, 3, 4)], [torch.tensor([3, 0])],
            torch.randn(2, 3, 4), ids, torch.ones_like(ids),
        )


@pytest.fixture
def amphion_model():
    model = AmphionASRForConditionalGeneration.__new__(AmphionASRForConditionalGeneration)
    torch.nn.Module.__init__(model)
    model.config = AudioLLMConfig(
        default_speech_token_id=9, start_text_token_id=5, end_text_token_id=6,
        start_speech_token_id=7, end_speech_token_id=8,
    )
    model.prompt_embedding = torch.nn.Embedding(4, 4)
    return model


@pytest.mark.parametrize("ids, lengths, error", [
    ([1, 2], [2], "<speech>"),
    ([1, 9, 2], [2, 1], "<speech>"),
    ([1, 9, 9, 2], [2], "<speech>"),
    ([1, 9, 2], [0], "too short"),
])
def test_amphion_rejects_unmatched_or_empty_audio(amphion_model, ids, lengths, error):
    tokens = torch.tensor([ids])
    with pytest.raises(ValueError, match=error):
        amphion_model._merge_input_ids_with_speech_features(
            torch.randn(len(lengths), 2, 4), torch.tensor(lengths),
            torch.randn(1, len(ids), 4), tokens, torch.ones_like(tokens),
        )


@pytest.mark.parametrize("with_labels", [False, True])
def test_projected_lengths_cannot_exceed_available_frames(amphion_model, with_labels):
    ids = torch.tensor([[1, 9, 2, 9]])
    labels = ids if with_labels else None
    text = torch.randn(1, 4, 4)
    features = torch.randn(2, 2, 4)
    lengths = torch.tensor([2, 3])
    merger = SlotMerger(amphion_model.config, hidden_size=4)
    with pytest.raises(ValueError, match="slot 1 declares 3 projected frames but only 2"):
        merger(features.split(1), lengths.split(1), text, ids, None, labels)
    with pytest.raises(ValueError, match="index 1 declares 3 projected frames but only 2"):
        amphion_model._merge_input_ids_with_speech_features(features, lengths, text, ids, None, labels)


def test_amphion_only_injects_configured_boundaries(amphion_model):
    amphion_model.config = AmphionASRConfig(default_speech_token_id=9, start_speech_token_id=0)
    ids = torch.tensor([[0, 9, 1]])
    text = torch.randn(1, 3, 4)
    features = torch.randn(1, 2, 4)
    merged, _, _ = amphion_model._merge_input_ids_with_speech_features(
        features, torch.tensor([2]), text, ids,
    )
    torch.testing.assert_close(merged[0, 0], amphion_model.prompt_embedding.weight[2])
    torch.testing.assert_close(merged[:, 1:3], features)
    torch.testing.assert_close(merged[:, 3], text[:, 2])

    amphion_model.config = AmphionASRConfig()
    with pytest.raises(ValueError, match="default_speech_token_id"):
        amphion_model._merge_input_ids_with_speech_features(features, torch.tensor([2]), text, ids)


def test_amphion_assigns_active_slots_in_batch_order(amphion_model):
    ids = torch.tensor([[9, 1, 9, 2], [1, 9, 9, 2]])
    attention = torch.tensor([[0, 1, 1, 1], [1, 1, 1, 1]])
    features = torch.randn(3, 2, 4)
    merged, mask, labels = amphion_model._merge_input_ids_with_speech_features(
        features, torch.tensor([2, 1, 2]), torch.randn(2, 4, 4), ids, attention, ids,
    )
    assert mask.sum(-1).tolist() == [4, 5]
    torch.testing.assert_close(merged[0, 2:4], features[0])
    torch.testing.assert_close(merged[1, 1], features[1, 0])
    torch.testing.assert_close(merged[1, 2:4], features[2])
    assert labels.tolist() == [[-100, 1, -100, -100, 2], [1, -100, -100, -100, 2]]


@pytest.mark.parametrize("implementation", ["generic", "amphion"])
def test_unpadded_audio_input_can_omit_attention_mask(amphion_model, implementation):
    ids = torch.tensor([[1, 9, 2]])
    text = torch.randn(1, 3, 4)
    features = torch.randn(1, 2, 4)
    lengths = torch.tensor([2])
    if implementation == "generic":
        merger = SlotMerger(amphion_model.config, hidden_size=4)
        merged, mask, _ = merger([features], [lengths], text, ids, None)
    else:
        merged, mask, _ = amphion_model._merge_input_ids_with_speech_features(
            features, lengths, text, ids, None,
        )
    torch.testing.assert_close(merged, torch.cat((text[:, :1], features, text[:, 2:]), dim=1))
    assert mask.tolist() == [[1, 1, 1, 1]]
