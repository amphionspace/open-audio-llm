import importlib.util
import json

import pytest
import torch

from open_audio_llm.audio.base import IdentityAudioTower
from open_audio_llm.audio.qwen3_asr import Qwen3ASRAudioTower
from open_audio_llm.audio.qwen3_omni import Qwen3OmniAudioTower
from open_audio_llm.configuration_audio_llm import AudioTowerConfig


def test_identity_audio_tower_contract():
    tower = IdentityAudioTower(AudioTowerConfig(input_dim=4, output_dim=4))
    features = torch.randn(2, 5, 4)
    lengths = torch.tensor([5, 3])
    hidden, hidden_lens = tower(features, lengths)
    assert hidden.shape == features.shape
    assert hidden_lens.tolist() == [5, 3]
    assert IdentityAudioTower.get_output_lengths(torch.tensor([5])).item() == 5


@pytest.mark.parametrize("tower_class", [Qwen3ASRAudioTower, Qwen3OmniAudioTower])
def test_qwen_tower_returns_unprojected_features_and_ignores_padding(tower_class):
    if tower_class is Qwen3ASRAudioTower and not importlib.util.find_spec(
        "transformers.models.qwen3_asr"
    ):
        pytest.importorskip("qwen_asr")
    config = AudioTowerConfig(
        input_dim=128, output_dim=16, d_model=32, encoder_layers=1,
        encoder_attention_heads=4, encoder_ffn_dim=64, downsample_hidden_size=8,
    )
    tower = tower_class(config).eval()
    lengths = torch.tensor([101, 23])
    features = torch.randn(2, 107, 128, requires_grad=True)
    hidden, encoded_lengths = tower(features, lengths)
    assert tower.output_dim == 32
    assert hidden.shape == (2, 14, 32)
    assert encoded_lengths.tolist() == [14, 3]
    torch.testing.assert_close(encoded_lengths, tower.get_output_lengths(lengths))
    assert hidden[1, 3:].count_nonzero() == 0
    isolated, _ = tower(features[1:, :23], lengths[1:])
    torch.testing.assert_close(hidden[1, :3], isolated[0])
    hidden[..., 0].sum().backward()
    assert features.grad[1, :23].count_nonzero() > 0
    assert features.grad[1, 23:].count_nonzero() == 0


@pytest.mark.parametrize("window", [48, 52])
@pytest.mark.parametrize("omni", [False, True])
def test_qwen3_custom_windows_keep_clip_boundaries(window, omni):
    if not omni and not importlib.util.find_spec("transformers.models.qwen3_asr"):
        pytest.importorskip("qwen_asr")
    from open_audio_llm.integrations.hf.modeling_amphion_asr import (
        OmniMoeAudioEncoderWrapper,
        Qwen3AudioEncoderWrapper,
    )

    config = {
        "n_window": window, "n_window_infer": 4 * window,
        "d_model": 32, "encoder_layers": 1, "encoder_attention_heads": 4,
        "encoder_ffn_dim": 64, "downsample_hidden_size": 8, "output_dim": 16,
    }
    features = torch.randn(3, 219, 128)
    lengths = torch.tensor([216, 101, 23])
    towers = (Qwen3OmniAudioTower, OmniMoeAudioEncoderWrapper) if omni else (Qwen3ASRAudioTower, Qwen3AudioEncoderWrapper)
    for tower_class in towers:
        tower = tower_class(config.copy()).eval()
        with torch.no_grad():
            hidden, encoded_lengths = tower(features, lengths)
            assert encoded_lengths.tolist() == [27, 13, 3]
            torch.testing.assert_close(tower.get_output_lengths(lengths), encoded_lengths)
            prefix, _ = tower(features[:1, :4 * window], torch.tensor([4 * window]))
            torch.testing.assert_close(hidden[0, :prefix.shape[1]], prefix[0])
            for index, frames in enumerate(lengths.tolist()):
                isolated, _ = tower(features[index:index + 1, :frames], lengths[index:index + 1])
                torch.testing.assert_close(hidden[index, :encoded_lengths[index]], isolated[0])


@pytest.mark.parametrize("tower_type", ["qwen3asr", "qwen3omni", "qwen3omni_captioner"])
def test_converted_qwen_connector_uses_encoder_width(tmp_path, tower_type):
    from open_audio_llm.integrations.hf.convert_legacy_checkpoint import (
        build_config,
        build_parser,
    )

    legacy = {"audio_encoder_config": {"d_model": 896, "output_dim": 1024}}
    (tmp_path / "config.json").write_text(json.dumps(legacy))
    args = build_parser().parse_args([
        "--legacy-hf-dir", str(tmp_path), "--encoder-type", tower_type,
        "--output-dir", str(tmp_path / "converted"),
    ])
    config = build_config(args)
    assert config.audio_tower_config.output_dim == 896
    assert config.connector_config.input_dim == 896
