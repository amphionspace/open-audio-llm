from types import SimpleNamespace

import numpy as np
import pytest
import torch

pytest.importorskip("vllm")


def test_embeddings_bypass_hf_processor():
    from open_audio_llm.integrations.vllm.plugin.qwen3_asr_embeds import (
        Qwen3ASREmbedMultiModalDataParser,
        Qwen3ASREmbedMultiModalProcessor,
    )

    embeds = torch.randn(1, 7, 16)
    parser = Qwen3ASREmbedMultiModalDataParser(target_sr=16000, expected_hidden_size=16)
    items = parser.parse_mm_data({"audio": {"audio_embeds": embeds}})
    assert items.get_all_counts() == {"audio": 1}
    processor = object.__new__(Qwen3ASREmbedMultiModalProcessor)
    result = processor._apply_hf_processor_main(items, {})
    torch.testing.assert_close(result["audio_embeds"], embeds)
    processor.info = SimpleNamespace(
        get_hf_processor=lambda: SimpleNamespace(audio_token="<|audio_pad|>"),
        get_tokenizer=lambda: SimpleNamespace(get_vocab=lambda: {"<|audio_pad|>": 42}),
    )
    (update,) = processor._get_prompt_updates(items, {}, SimpleNamespace(get_data=lambda: result))
    assert update.target == [42]
    assert update.replacement(0) == [42] * 7


def test_amphion_spec_handles_raw_audio_without_tokenizing_text():
    from vllm.multimodal.parse import MultiModalDataParser

    from open_audio_llm.integrations.vllm.plugin.legacy_amphion_asr.amphion_asr import (
        AmphionASRMultiModalProcessor,
    )

    parser = MultiModalDataParser(target_sr=16000, target_channels=1)
    items = parser.parse_mm_data({"audio": [np.ones(3, dtype=np.float32), np.ones(5, dtype=np.float32)]})
    processor = object.__new__(AmphionASRMultiModalProcessor)
    processor.info = SimpleNamespace(_get_feat_type=lambda: "whisper")
    processor._extract_features_single = lambda audio, rate, kind: (torch.ones(len(audio), 2), len(audio))
    result = processor._apply_hf_processor_main(items, {})
    assert set(result) == {"audio_features", "audio_lens"}
    assert result["audio_lens"].tolist() == [3, 5]
    assert result["audio_features"].shape == (2, 5, 2)
    assert not result["audio_features"][0, 3:].any()
    config = SimpleNamespace(default_speech_token_id=23, projector_config={})
    processor.info.ctx = SimpleNamespace(model_config=SimpleNamespace(hf_config=config))
    (update,) = processor._get_prompt_updates(items, {}, SimpleNamespace(get_data=lambda: result))
    assert update.target == [23]


def test_funasr_transcription_uses_request_metadata():
    from vllm.config.speech_to_text import SpeechToTextParams

    from open_audio_llm.integrations.vllm.plugin.funasr.funasr_model import FunASRForVLLM

    params = SpeechToTextParams(
        audio=np.zeros(16000, dtype=np.float32), stt_config=SimpleNamespace(sample_rate=16000),
        model_config=None, language="en", request_prompt="Language: zh\nHotwords: Amphion",
    )
    result = FunASRForVLLM.get_generation_prompt(params)
    assert "Amphion" in result["prompt"] and "中文" in result["prompt"]
    audio, rate = result["multi_modal_data"]["audio"]
    assert audio is params.audio and rate == 16000
