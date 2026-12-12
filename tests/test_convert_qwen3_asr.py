import json
from unittest.mock import patch

import pytest
import torch


def test_convert_thinker_preserves_weights_and_refuses_sep(tmp_path):
    pytest.importorskip("transformers", minversion="5.19.0")
    from safetensors.torch import save_file
    from transformers import Qwen3ASRConfig, Qwen3ASRForConditionalGeneration

    from open_audio_llm.scripts.convert_qwen3_asr import Qwen3ASRProcessor, convert

    audio = {"encoder_layers": 1, "d_model": 16, "encoder_attention_heads": 2,
             "encoder_ffn_dim": 32, "output_dim": 16, "downsample_hidden_size": 8}
    text = {"vocab_size": 32, "hidden_size": 16, "intermediate_size": 32, "num_hidden_layers": 1,
            "num_attention_heads": 2, "num_key_value_heads": 2, "head_dim": 8, "tie_word_embeddings": True}
    config = Qwen3ASRConfig(audio_config=dict(audio), text_config=dict(text), audio_token_id=30)
    original = Qwen3ASRForConditionalGeneration(config).state_dict()
    thinker = {"audio_config": audio, "text_config": text, "audio_token_id": 30}
    source = tmp_path / "source"
    source.mkdir()
    (source / "config.json").write_text(json.dumps({"model_type": "qwen3_asr", "thinker_config": thinker}))
    weights = {}
    for name, tensor in original.items():
        legacy = name.replace("model.language_model.", "model.").replace("model.audio_tower.", "audio_tower.")
        legacy = legacy.replace("model.multi_modal_projector.linear_", "audio_tower.proj")
        weights["thinker." + legacy] = tensor.clone()
    save_file(weights, source / "model.safetensors")
    output = tmp_path / "converted"
    with patch.object(Qwen3ASRProcessor, "from_pretrained"):
        convert(source, output)
    restored = Qwen3ASRForConditionalGeneration.from_pretrained(output)
    assert restored.config.audio_token_id == 30
    torch.testing.assert_close(restored.state_dict(), original, rtol=0, atol=0)
    with pytest.raises(FileExistsError):
        convert(source, output)
    weights["thinker.audio_tower.sep_token.weight"] = torch.zeros(16)
    save_file(weights, source / "model.safetensors")
    with pytest.raises(ValueError, match="SEP"):
        convert(source, tmp_path / "unsupported")
    assert not (tmp_path / "unsupported").exists()
