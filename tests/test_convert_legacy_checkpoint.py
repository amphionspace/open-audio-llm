import importlib.util
import json
import sys

import numpy as np
import pytest
import torch
from safetensors.torch import load_file
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    PreTrainedTokenizerFast,
    Qwen3Config,
    Qwen3ForCausalLM,
    WhisperFeatureExtractor,
)

from open_audio_llm import AudioLLMForConditionalGeneration
from open_audio_llm.constants import SPECIAL_TOKENS
from open_audio_llm.integrations.hf import convert_amphion_to_hf
from open_audio_llm.integrations.hf.convert_legacy_checkpoint import (
    build_parser,
    convert_checkpoint,
)
from open_audio_llm.integrations.hf.processing_amphion_asr import AmphionASRProcessor


def _save_text_model(source, vocab_size, tied):
    tokens = ["[UNK]", "[PAD]", "[EOS]", "a", "b", "c", "d", "e"]
    vocab = {token: index for index, token in enumerate(tokens)}
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(WordLevel(vocab, unk_token="[UNK]")),
        unk_token="[UNK]", pad_token="[PAD]", eos_token="[EOS]",
    )
    tokenizer.save_pretrained(source)
    base = Qwen3ForCausalLM(Qwen3Config(
        vocab_size=vocab_size, hidden_size=16, intermediate_size=32,
        num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=2,
        head_dim=8, tie_word_embeddings=tied, eos_token_id=2, pad_token_id=1,
    ))
    base.save_pretrained(source)
    return base, len(tokens)


@pytest.mark.parametrize("vocab_size, tied", [(8, False), (8, True), (16, False)])
def test_conversion_preserves_text_rows_and_embeds_added_audio_tokens(
    tmp_path, vocab_size, tied
):
    source = tmp_path / "base"
    output = tmp_path / "converted"
    base, token_count = _save_text_model(source, vocab_size, tied)
    args = build_parser().parse_args([
        "--llm-path", str(source), "--output-dir", str(output),
        "--audio-tower-type", "identity", "--audio-input-dim", "4", "--audio-output-dim", "4",
    ])
    convert_checkpoint(args)
    converted = AudioLLMForConditionalGeneration.from_pretrained(output)
    tokenizer = AutoTokenizer.from_pretrained(output)
    ids = tokenizer.convert_tokens_to_ids(SPECIAL_TOKENS)
    assert ids == list(range(token_count, token_count + len(SPECIAL_TOKENS)))
    assert converted.config.default_speech_token_id == ids[0]
    assert converted.get_input_embeddings()(torch.tensor(ids)).shape == (len(ids), 16)
    size = max(vocab_size, len(tokenizer))
    assert converted.config.text_config.vocab_size == size
    inputs = converted.get_input_embeddings().weight
    outputs = converted.get_output_embeddings().weight
    assert (inputs.data_ptr() == outputs.data_ptr()) == tied
    for original, restored in (
        (base.get_input_embeddings(), converted.get_input_embeddings()),
        (base.get_output_embeddings(), converted.get_output_embeddings()),
    ):
        assert restored.weight.shape == (size, 16)
        torch.testing.assert_close(restored.weight[:vocab_size], original.weight)


def _export_amphion(tmp_path, monkeypatch, encoder_type="qwen3asr"):
    source = tmp_path / "base"
    output = tmp_path / "amphion"
    monkeypatch.setattr(sys, "argv", [
        "convert_amphion_to_hf", "--llm-path", str(source), "--output-dir", str(output),
        "--amphion-ckpt", str(tmp_path / "checkpoint.pt"), "--encoder-type", encoder_type,
        "--encoder-weights", str(tmp_path / "encoder.pt"),
        "--encoder-config", str(tmp_path / "encoder.json"),
    ])
    convert_amphion_to_hf.main()
    return output


@pytest.mark.parametrize("vocab_size, tied", [(8, False), (8, True), (16, False)])
def test_amphion_export_preserves_base_vocabulary(tmp_path, monkeypatch, vocab_size, tied):
    base, token_count = _save_text_model(tmp_path / "base", vocab_size, tied)
    torch.save({"prompt_embedding.weight": torch.randn(4, 16)}, tmp_path / "checkpoint.pt")
    torch.save({}, tmp_path / "encoder.pt")
    (tmp_path / "encoder.json").write_text(json.dumps({"d_model": 32}))
    output = _export_amphion(tmp_path, monkeypatch)
    config = json.loads((output / "config.json").read_text())
    weights = load_file(output / "model.safetensors")
    size = max(vocab_size, token_count + len(SPECIAL_TOKENS))
    assert config["text_config"]["vocab_size"] == size
    assert config["default_speech_token_id"] == token_count
    inputs = weights["language_model.model.embed_tokens.weight"]
    assert inputs.shape == (size, 16)
    torch.testing.assert_close(inputs[:vocab_size], base.get_input_embeddings().weight)
    if tied:
        assert "language_model.lm_head.weight" not in weights
    else:
        outputs = weights["language_model.lm_head.weight"]
        assert outputs.shape == inputs.shape
        torch.testing.assert_close(outputs[:vocab_size], base.get_output_embeddings().weight)


@pytest.mark.parametrize("tied, window", [(False, 50), (True, 50), (False, 52)])
def test_amphion_export_loads_with_auto_model(tmp_path, monkeypatch, tied, window):
    if not importlib.util.find_spec("transformers.models.qwen3_asr"):
        pytest.importorskip("qwen_asr")
    from open_audio_llm.audio.qwen3_asr import Qwen3ASRAudioTower
    from open_audio_llm.configuration_audio_llm import ConnectorConfig
    from open_audio_llm.connectors.mlp_downsample import MLPDownsampleConnector

    _save_text_model(tmp_path / "base", 16, tied)
    config = {
        "d_model": 32, "encoder_layers": 1, "encoder_attention_heads": 4,
        "encoder_ffn_dim": 64, "downsample_hidden_size": 8, "output_dim": 16,
    }
    if window != 50:
        config.update(n_window=window, n_window_infer=4 * window)
    tower = Qwen3ASRAudioTower(config).eval()
    projector = MLPDownsampleConnector(ConnectorConfig(input_dim=32, output_dim=16, downsample_rate=1))
    state = {f"encoder_projector.{key}": value for key, value in projector.state_dict().items()}
    state["prompt_embedding.weight"] = torch.randn(4, 16)
    torch.save(state, tmp_path / "checkpoint.pt")
    torch.save(tower.encoder.state_dict(), tmp_path / "encoder.pt")
    (tmp_path / "encoder.json").write_text(json.dumps(config))
    output = _export_amphion(tmp_path, monkeypatch)
    model, info = AutoModelForCausalLM.from_pretrained(
        output, trust_remote_code=True, local_files_only=True, output_loading_info=True,
    )
    assert not any(info.values()), info
    inputs = model.get_input_embeddings().weight
    outputs = model.get_output_embeddings().weight
    assert (inputs.data_ptr() == outputs.data_ptr()) == tied
    features = torch.randn(2, 101, 128)
    lengths = torch.tensor([101, 25])
    with torch.inference_mode():
        expected = tower(features, lengths)
        actual = model._encode(features, lengths)
    assert actual[1].tolist() == [14 if window == 50 else 13, 4]
    torch.testing.assert_close(actual, expected)


@pytest.mark.parametrize("mel_bins", [80, 128])
def test_amphion_processor_batches_default_prompts_and_preserves_explicit_slots(tmp_path, monkeypatch, mel_bins):
    _save_text_model(tmp_path / "base", 16, False)
    torch.save({}, tmp_path / "checkpoint.pt")
    torch.save({}, tmp_path / "encoder.pt")
    (tmp_path / "encoder.json").write_text(json.dumps({"d_model": 32, "num_mel_bins": mel_bins}))
    output = _export_amphion(tmp_path, monkeypatch)
    processor = AmphionASRProcessor.from_pretrained(output, trust_remote_code=True, local_files_only=True)
    speech_id = json.loads((output / "config.json").read_text())["default_speech_token_id"]
    generator = np.random.default_rng(2718)
    audio = [generator.standard_normal(samples, dtype=np.float32) for samples in (3200, 16001)]
    batch = processor(audio=audio)
    assert batch["input_ids"].shape[0] == 2
    assert (batch["input_ids"] == speech_id).sum(-1).tolist() == [1, 1]
    assert batch["feature_lens"].tolist() == [20, 101]
    assert batch["input_features"].shape == (2, 101, mel_bins)
    single = processor(audio=audio[0])
    torch.testing.assert_close(single["input_features"], batch["input_features"][:1, :20])
    unpadded = processor(audio=audio[1], padding=False)
    torch.testing.assert_close(unpadded["input_features"], batch["input_features"][1:])
    with pytest.raises(ValueError, match="padding=True"):
        processor(audio=audio, padding=False)
    combined = processor(audio=audio, text=processor.build_speech_placeholder() * 2)
    assert (combined["input_ids"] == speech_id).sum(-1).tolist() == [2]
    short = processor(audio=np.zeros(160, dtype=np.float32))
    assert short["feature_lens"].tolist() == [1]
    assert short["input_features"].shape == (1, 1, mel_bins)
    with pytest.raises(ValueError, match="empty audio"):
        processor(audio=np.zeros(0, dtype=np.float32))


@pytest.mark.parametrize("samples, frames", [(160, 1), (201, 2), (16001, 101)])
def test_amphion_hf_example_keeps_partial_whisper_frames(samples, frames):
    from open_audio_llm.integrations.hf.test_hf_inference import ASREngine

    engine = object.__new__(ASREngine)
    engine.feat_type = "whisper"
    engine.feature_extractor = WhisperFeatureExtractor(feature_size=128)
    waveform = np.linspace(-1, 1, samples, dtype=np.float32)
    features, lengths = engine._extract_features(waveform)
    reference = engine.feature_extractor(waveform, sampling_rate=16000, return_tensors="pt")
    assert lengths.tolist() == [frames]
    torch.testing.assert_close(features, reference.input_features[:, :, :frames].transpose(1, 2))


@pytest.mark.parametrize("width", [80, 64])
def test_amphion_zipformer_processor_uses_kaldi_fbank(tmp_path, monkeypatch, width):
    _save_text_model(tmp_path / "base", 16, False)
    torch.save({}, tmp_path / "checkpoint.pt")
    torch.save({}, tmp_path / "encoder.pt")
    output = _export_amphion(tmp_path, monkeypatch, encoder_type="zipformer")
    if width != 80:
        config_path = output / "config.json"
        config = json.loads(config_path.read_text())
        config["audio_encoder_config"]["feature_dim"] = width
        config_path.write_text(json.dumps(config))
    processor = AmphionASRProcessor.from_pretrained(output, trust_remote_code=True, local_files_only=True)
    assert processor.feature_extractor_type == "kaldi_fbank"
    audio = [np.zeros(samples, dtype=np.float32) for samples in (3200, 16001)]
    batch = processor(audio=audio)
    assert batch["input_ids"].shape[0] == 2
    assert batch["feature_lens"].tolist() == [20, 100]
    assert batch["input_features"].shape == (2, 100, width)
    single = processor(audio=audio[0])
    torch.testing.assert_close(single["input_features"], batch["input_features"][:1, :20])


@pytest.mark.parametrize("backend", ["whisper", "kaldi_fbank"])
def test_amphion_processor_preserves_waveform_batches(tmp_path, backend):
    _save_text_model(tmp_path / "base", 16, False)
    processor = AmphionASRProcessor(
        tokenizer=AutoTokenizer.from_pretrained(tmp_path / "base"), feature_extractor_type=backend,
    )
    waveforms = torch.stack([torch.zeros(3200), torch.linspace(-1, 1, 3200)])
    expected = processor(audio=list(waveforms.numpy()))
    unpadded = processor(audio=waveforms, padding=False)
    torch.testing.assert_close(unpadded["input_features"], expected["input_features"])
    with pytest.raises(ValueError, match="padding=True"):
        processor(audio=[waveforms[0], waveforms[1, :1600]], padding=False)
    for audio in (waveforms, waveforms.numpy()):
        batch = processor(audio=audio)
        assert batch["input_ids"].shape[0] == 2
        assert batch["feature_lens"].tolist() == [20, 20]
        torch.testing.assert_close(batch["input_features"], expected["input_features"])
    single = processor(audio=waveforms[1].tolist())
    torch.testing.assert_close(single["input_features"], expected["input_features"][1:])
    with pytest.raises(ValueError, match="empty audio"):
        processor(audio=[waveforms[0], waveforms[1, :0]])
    if backend == "kaldi_fbank":
        with pytest.raises(ValueError, match="25 ms"):
            processor(audio=waveforms[:, :160])


@pytest.mark.parametrize("backend", ["whisper", "kaldi_fbank"])
def test_amphion_processor_returns_numpy_for_audio_and_text(tmp_path, backend):
    _save_text_model(tmp_path / "base", 16, False)
    processor = AmphionASRProcessor(
        tokenizer=AutoTokenizer.from_pretrained(tmp_path / "base"), feature_extractor_type=backend,
    )
    audio = np.ones(3200, dtype=np.float32)
    tensors = processor(audio=audio, text="a")
    arrays = processor(audio=audio, text="a", return_tensors="np")
    for name, tensor in tensors.items():
        assert isinstance(arrays[name], np.ndarray)
        np.testing.assert_array_equal(arrays[name], tensor.numpy())


@pytest.mark.parametrize("override, expected", [([], 80), (["--feature-size", "128"], 128)])
def test_audio_llm_export_infers_whisper_width_unless_overridden(tmp_path, override, expected):
    source = tmp_path / "base"
    output = tmp_path / "converted"
    _save_text_model(source, 16, False)
    encoder = tmp_path / "encoder.json"
    encoder.write_text(json.dumps({"num_mel_bins": 80, "d_model": 32}))
    args = build_parser().parse_args([
        "--llm-path", str(source), "--output-dir", str(output),
        "--encoder-type", "qwen3asr", "--encoder-config", str(encoder), *override,
    ])
    convert_checkpoint(args)
    extractor = WhisperFeatureExtractor.from_pretrained(output)
    assert extractor.feature_size == expected
