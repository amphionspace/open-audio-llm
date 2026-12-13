from types import SimpleNamespace

import numpy as np
import pytest
import torch

from open_audio_llm.audio.base import IdentityAudioTower
from open_audio_llm.configuration_audio_llm import AudioLLMConfig, AudioTowerConfig
from open_audio_llm.integrations.vllm.processor import (
    estimate_audio_tokens,
    process_qwen3_waveforms,
)
from open_audio_llm.integrations.vllm.triton_audio_embed import TritonAudioEmbedding


def test_triton_embedding_only_forwards_valid_projector_frames():
    padded = np.arange(40, dtype=np.float16).reshape(5, 8)
    frames = TritonAudioEmbedding(padded, 3, []).frames
    assert frames.dtype == np.float32
    np.testing.assert_array_equal(frames, padded[:3])


def test_triton_audio_blocks_serialize_only_selected_frames():
    pytest.importorskip("vllm")
    from vllm.multimodal.media.audio import AudioEmbeddingMediaIO

    from open_audio_llm.integrations.vllm.triton_audio_embed import (
        tensor_to_vllm_audio_embeds_block,
    )

    media = AudioEmbeddingMediaIO()
    padded = np.arange(128 * 16, dtype=np.float32).reshape(128, 16)
    for frames in (padded[:3], padded[::32], padded[:, :4], padded[::-1], padded[:1][::-1]):
        block = tensor_to_vllm_audio_embeds_block(frames, uuid="clip")
        assert block["type"] == "audio_embeds" and block["uuid"] == "clip"
        decoded = media.load_base64("", block["audio_embeds"])
        assert decoded.untyped_storage().nbytes() == frames.nbytes
        np.testing.assert_array_equal(decoded.numpy(), frames)


@pytest.mark.parametrize("length", [-1, 0, 6])
def test_triton_embedding_rejects_invalid_projector_lengths(length):
    with pytest.raises(ValueError, match="PROJECTOR_LEN"):
        _ = TritonAudioEmbedding(np.zeros((5, 8)), length, []).frames


@pytest.mark.parametrize("shape", [(5,), (5, 0), (1, 5, 8)])
def test_triton_embedding_requires_a_single_frame_matrix(shape):
    with pytest.raises(ValueError, match="PROJECTOR_OUT"):
        _ = TritonAudioEmbedding(np.zeros(shape), 1, []).frames


def test_vllm_token_estimate_uses_tower_and_connector_rate():
    tower = IdentityAudioTower(AudioTowerConfig(input_dim=4, output_dim=4))
    out = estimate_audio_tokens(tower, torch.tensor([10, 6]), connector_downsample=2)
    assert out.tolist() == [5, 3]


def test_whisper_ignores_samples_after_unaligned_window():
    from transformers import WhisperFeatureExtractor

    from open_audio_llm.integrations.hf.processing_amphion_asr import (
        extract_whisper_features,
    )

    extractor = WhisperFeatureExtractor(feature_size=80, sampling_rate=22050, chunk_length=1)
    prefix = np.zeros(extractor.n_samples, dtype=np.float32)
    extra = np.concatenate([prefix, np.ones(100, dtype=np.float32)])
    batch = extract_whisper_features(extractor, [prefix, extra], 22050)
    assert batch["feature_lens"].tolist() == [138, 138]
    torch.testing.assert_close(batch["input_features"][0], batch["input_features"][1])


@pytest.mark.parametrize("limit", [160, 201, 16001])
def test_qwen3_truncates_before_aligning_partial_hops(limit):
    from transformers import WhisperFeatureExtractor

    extractor = WhisperFeatureExtractor(feature_size=128)
    processor = SimpleNamespace(info=SimpleNamespace(get_feature_extractor=lambda: extractor))

    def process(data, kwargs):
        return extractor(data["audio"], sampling_rate=16000, return_attention_mask=True,
                         return_tensors="pt", **kwargs["audio_kwargs"])

    options = {"audio_kwargs": {"truncation": True, "padding": True, "max_length": limit}}
    audio = np.linspace(-1, 1, 17000, dtype=np.float32)
    actual = process_qwen3_waveforms(processor, {"audio": [audio]}, options, process)
    expected = process_qwen3_waveforms(
        processor, {"audio": [audio[:limit]]}, {"audio_kwargs": {"padding": True, "truncation": False}}, process,
    )
    assert options["audio_kwargs"]["max_length"] == limit
    assert actual["attention_mask"].sum().item() == (limit + 159) // 160
    torch.testing.assert_close(actual["input_features"], expected["input_features"])


@pytest.mark.parametrize("padding, limit", [(True, None), ("max_length", 1281), (False, 1281)])
def test_qwen3_normalization_excludes_hop_padding(padding, limit):
    from transformers import WhisperFeatureExtractor

    extractor = WhisperFeatureExtractor(feature_size=128, chunk_length=1)
    processor = SimpleNamespace(info=SimpleNamespace(get_feature_extractor=lambda: extractor))
    options = {"padding": padding, "truncation": limit is not None, "max_length": limit, "do_normalize": True}

    def process(data, kwargs):
        return extractor(data["audio"], sampling_rate=16000, return_attention_mask=True,
                         return_tensors="pt", **kwargs["audio_kwargs"])

    for size in (1, 161, 3201, 16001):
        clip = np.linspace(-0.1, 0.4, size, dtype=np.float32)
        actual = process_qwen3_waveforms(processor, {"audio": [clip]}, {"audio_kwargs": options}, process)
        expected = extractor([clip[:limit]], sampling_rate=16000, padding="max_length", do_normalize=True,
                             max_length=actual["input_features"].shape[-1] * extractor.hop_length,
                             return_attention_mask=True, return_tensors="pt")
        assert actual["attention_mask"].sum().item() == (len(clip[:limit]) + 159) // 160
        torch.testing.assert_close(actual["input_features"], expected["input_features"])


@pytest.mark.parametrize("hop, limit, frames", [
    (160, 160, 1), (160, 161, 2), (160, 16000, 50), (240, 1000, 5), (240, 16000, 34),
])
def test_qwen3_native_minimum_is_preserved_with_truncation(hop, limit, frames):
    native = pytest.importorskip("transformers.models.qwen3_asr")
    extractor = native.Qwen3ASRFeatureExtractor(hop_length=hop)
    processor = SimpleNamespace(info=SimpleNamespace(get_feature_extractor=lambda: extractor))
    options = {"audio_kwargs": {"truncation": True, "padding": True, "max_length": limit}}

    def process(data, kwargs):
        batch = extractor(data["audio"], sampling_rate=16000, return_attention_mask=True,
                          return_tensors="pt", **kwargs["audio_kwargs"])
        batch["input_features_mask"] = batch.pop("attention_mask")
        return batch

    data = {"audio": [np.ones(160, dtype=np.float32)]}
    actual = process_qwen3_waveforms(processor, data, options, process)
    assert actual["input_features_mask"].sum().item() == frames
    if limit == 16000 and hop == 160:
        expected = process(data, options)
        torch.testing.assert_close(actual["input_features_mask"], expected["input_features_mask"])
        torch.testing.assert_close(actual["input_features"], expected["input_features"])


@pytest.mark.parametrize("truncation", [False, True])
def test_qwen3_waveforms_keep_partial_hops_and_mask_short_clip_padding(truncation):
    from transformers import WhisperFeatureExtractor

    extractor = WhisperFeatureExtractor(feature_size=128)
    info = SimpleNamespace(get_feature_extractor=lambda: extractor)
    processor = SimpleNamespace(info=info, _get_hf_mm_text=lambda counts: "<audio>")
    sizes = [1, 160, 200, 201, 480, 1281, 16001]
    clips = [np.linspace(-1, 1, size, dtype=np.float32) for size in sizes]
    options = {"audio_kwargs": {"truncation": truncation, "padding": True, "max_length": 16000}}

    def process(data, kwargs):
        if len(data["audio"][0]) == 480:
            assert data["audio"][0] is clips[4]
        batch = extractor(
            data["audio"], sampling_rate=16000, return_attention_mask=True, return_tensors="pt",
            **kwargs["audio_kwargs"],
        )
        batch["input_features_mask"] = batch.pop("attention_mask")
        return batch

    mixed = process_qwen3_waveforms(processor, {"audio": clips}, options, process)
    assert list(map(len, clips)) == sizes
    assert options["audio_kwargs"]["max_length"] == 16000
    for index, clip in enumerate(clips):
        single = process_qwen3_waveforms(processor, {"audio": [clip]}, options, process)
        size = min(len(clip), 16000) if truncation else len(clip)
        assert mixed["input_features_mask"][index].sum().item() == (size + 159) // 160
        torch.testing.assert_close(mixed["input_features"][index], single["input_features"][0])
    with pytest.raises(ValueError, match="empty audio"):
        process_qwen3_waveforms(processor, {"audio": [clips[0], clips[0][:0]]}, {}, process)


def _rollout_context(config, model_path):
    return SimpleNamespace(
        get_hf_config=lambda: config, tokenizer=object(),
        model_config=SimpleNamespace(model=str(model_path), revision=None),
    )


@pytest.mark.parametrize("legacy", [False, True])
def test_vllm_audio_cache_keeps_only_each_clips_valid_frames(tmp_path, legacy):
    pytest.importorskip("vllm")
    from vllm.multimodal.cache.base import MultiModalProcessorOnlyCache
    from vllm.multimodal.processing.context import TimingContext
    from vllm.multimodal.processing.inputs import ProcessorInputs

    from open_audio_llm.integrations.hf.configuration_amphion_asr import (
        AmphionASRConfig,
    )
    from open_audio_llm.integrations.vllm.plugin.legacy_amphion_asr.amphion_asr import (
        AmphionASRDummyInputsBuilder,
        AmphionASRMultiModalProcessor,
        AmphionASRProcessingInfo,
    )
    from open_audio_llm.integrations.vllm.plugin.model import (
        AudioLLMDummyInputs,
        AudioLLMProcessingInfo,
        AudioLLMProcessor,
    )

    config = AmphionASRConfig(default_speech_token_id=13) if legacy else AudioLLMConfig(default_speech_token_id=13)
    context = _rollout_context(config, tmp_path)
    context.model_config.hf_config = config
    context.get_mm_config = lambda: SimpleNamespace(
        mm_processor_cache_gb=0.05, mm_hasher_algorithm="sha256", enable_mm_embeds=False,
    )
    context.model_config.get_multimodal_config = context.get_mm_config
    if legacy:
        info = AmphionASRProcessingInfo(context)
        processor = AmphionASRMultiModalProcessor(info, AmphionASRDummyInputsBuilder(info))
        key = "audio_features"
    else:
        info = AudioLLMProcessingInfo(context)
        processor = AudioLLMProcessor(info, AudioLLMDummyInputs(info))
        key = "input_features"
    cache = MultiModalProcessorOnlyCache(context.model_config)

    def process(clips):
        inputs = ProcessorInputs(
            prompt=[13] * len(clips), mm_data_items=info.parse_mm_data({"audio": clips}, validate=False), cache=cache,
        )
        return processor.apply(inputs, TimingContext(enabled=False))

    generator = np.random.default_rng(42)
    short, medium, longest = [generator.standard_normal(size, dtype=np.float32) for size in (3200, 16000, 480000)]
    original = process([short, longest])
    hit = process([short])
    mixed = process([medium, short])
    assert cache.make_stats().hits == 2
    assert [item.length for item in mixed["mm_placeholders"]["audio"]] == ([13, 3] if legacy else [100, 20])
    cached = hit["mm_kwargs"]["audio"][0][key].data
    assert cached.shape == (20, 128)
    assert cached.untyped_storage().nbytes() == cached.nbytes
    reference = processor._call_hf_processor({"audio": [short]}, {})[key][0]
    torch.testing.assert_close(cached, reference)
    torch.testing.assert_close(cached, original["mm_kwargs"]["audio"][0][key].data)
    torch.testing.assert_close(cached, mixed["mm_kwargs"]["audio"][1][key].data)


@pytest.mark.parametrize(
    "connector_type, counts", [("mlp_downsample", [50, 10]), ("mean_pool", [1, 1])]
)
def test_audio_rollout_matches_placeholder_counts_to_projected_slots(tmp_path, connector_type, counts):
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
    info = AudioLLMProcessingInfo(_rollout_context(config, tmp_path))
    processor = AudioLLMProcessor(info, AudioLLMDummyInputs(info))
    generator = np.random.default_rng(47)
    audio = [generator.standard_normal(samples, dtype=np.float32) for samples in (16001, 3200)]
    batch = processor._call_hf_processor({"audio": audio}, {})
    assert batch["feature_lens"].tolist() == [101, 20]
    assert [item.shape for item in batch["input_features"]] == [(101, 4), (20, 4)]
    fields = processor._get_mm_fields_config(batch, {})
    inputs = MultiModalKwargsItems.from_hf_inputs(batch, fields)
    (update,) = processor._get_prompt_updates({}, {}, inputs)
    assert update.target == [13]
    assert [update.replacement(index) for index in range(2)] == [[13] * count for count in counts]

    model = AudioLLMForVLLM.__new__(AudioLLMForVLLM)
    torch.nn.Module.__init__(model)
    model.audio_tower = audio_tower_registry.build("identity", config.audio_tower_config)
    model.connector = connector_registry.build(connector_type, config.connector_config).bfloat16()
    model.eval()
    slots = model.embed_multimodal(**inputs.get_data())
    assert [slot.shape for slot in slots] == [(count, 8) for count in counts]
    assert all(slot.dtype == torch.bfloat16 for slot in slots)

    items = []
    for waveform in audio:
        single = processor._call_hf_processor({"audio": [waveform]}, {})
        items.extend(MultiModalKwargsItems.from_hf_inputs(single, fields)["audio"])
    combined = MultiModalKwargsItems({"audio": items}).get_data()
    torch.testing.assert_close(model.embed_multimodal(**combined), slots)


@pytest.mark.parametrize("enabled", [False, True])
def test_mtp_target_requires_separator_only_for_tsasr(monkeypatch, enabled):
    pytest.importorskip("vllm")
    from open_audio_llm.tsasr import vllm_backend as backend

    def init_tower(tower, config, prefix):
        torch.nn.Module.__init__(tower)
        tower.conv2d1 = torch.nn.Linear(2, 2, bias=False)

    monkeypatch.setattr(backend.Qwen3OmniMoeAudioEncoder, "__init__", init_tower)
    monkeypatch.setenv("AMPHION_TSASR_INSERT_SEP", str(int(enabled)))
    model = object.__new__(backend.Qwen3ASRForConditionalGeneration)
    torch.nn.Module.__init__(model)
    model.audio_tower = backend.Qwen3ASRAudioEncoder(SimpleNamespace(d_model=2))
    conv = ("model.audio_tower.conv2d1.weight", torch.ones(2, 2))
    separator = ("thinker.audio_tower.sep_token.weight", torch.tensor([0.25, 0.5]))
    required = set(dict(model.named_parameters()))
    missing = required - model.load_weights(iter([conv]))
    assert missing == ({"audio_tower.sep_token.weight"} if enabled else set())
    assert model.load_weights(iter([conv, separator])) == required
    torch.testing.assert_close(model.audio_tower.conv2d1.weight, conv[1])
    if enabled:
        torch.testing.assert_close(model.audio_tower.sep_token.weight, separator[1])


def test_tsasr_validates_each_requests_enrollment_before_extraction(monkeypatch):
    pytest.importorskip("vllm")
    from transformers import WhisperFeatureExtractor

    from open_audio_llm.tsasr import vllm_backend as backend

    monkeypatch.setenv("AMPHION_TSASR_INSERT_SEP", "1")
    monkeypatch.setenv("AMPHION_TSASR_ENROLL_SEC", "3")
    extractor = WhisperFeatureExtractor(feature_size=128)
    hf_processor = SimpleNamespace(feature_extractor=extractor)
    context = SimpleNamespace(
        get_hf_processor=lambda *args, **kwargs: hf_processor,
        call_hf_processor=lambda processor, data, kwargs: processor.feature_extractor(
            data["audio"], sampling_rate=16000, return_tensors="pt", padding=True, return_attention_mask=True,
        ),
    )
    processor = object.__new__(backend.Qwen3ASRMultiModalProcessor)
    processor.info = backend.Qwen3ASRProcessingInfo(context)
    assert processor.info.get_supported_mm_limits() == {"audio": 1}
    data = {"audio": [np.zeros(64000, dtype=np.float32)]}
    for invalid in (1e-9, 0.005, 3.001, 30.01, [], True, "invalid", float("nan")):
        with pytest.raises(ValueError, match="enroll_seconds"):
            processor._call_hf_processor(data, {"enroll_seconds": invalid})
    for options, frames in [({"enroll_seconds": 0.01}, 1), ({"enroll_seconds": 2.35}, 235), ({}, 300)]:
        batch = processor._call_hf_processor(data, options)
        assert batch["enroll_feature_lengths"].tolist() == [frames]
        assert backend.REQUEST_ENROLL_SEC.get() is None
    for options, split in [({}, 48000), ({"enroll_seconds": 0.01}, 160), ({"enroll_seconds": 30}, 480000)]:
        audio = np.zeros(split + extractor.n_samples + 1, dtype=np.float32)
        for samples in (0, split - 1, split):
            with pytest.raises(ValueError, match="needs mixture audio"):
                processor._call_hf_processor({"audio": [audio[:samples]]}, options)
        batch = processor._call_hf_processor({"audio": [audio[:split + 1]]}, options)
        assert batch["attention_mask"].sum().item() == split // extractor.hop_length + 1
        with pytest.raises(ValueError, match="mixture exceeds 30 seconds"):
            processor._call_hf_processor({"audio": [audio]}, options)
        batch = processor._call_hf_processor({"audio": [audio[:-1]]}, options)
        assert batch["attention_mask"].sum().item() == split // extractor.hop_length + 3000
    monkeypatch.setenv("AMPHION_TSASR_INSERT_SEP", "0")
    assert processor.info.get_supported_mm_limits() == {"audio": None}


def test_tsasr_profile_reserves_enrollment_and_mixture(monkeypatch):
    pytest.importorskip("vllm")
    from transformers import WhisperFeatureExtractor
    from vllm.multimodal.parse import AudioProcessorItems, MultiModalDataParser

    from open_audio_llm.tsasr import vllm_backend as backend

    extractor = WhisperFeatureExtractor(feature_size=128)
    parser = MultiModalDataParser(target_sr=extractor.sampling_rate)
    processor = object.__new__(backend.Qwen3ASRMultiModalProcessor)
    processor.info = SimpleNamespace(
        ctx=SimpleNamespace(tokenizer=None),
        get_hf_config=lambda: SimpleNamespace(audio_config=SimpleNamespace(n_window=50)),
        get_hf_processor=lambda: SimpleNamespace(audio_token="<audio>"),
        get_feature_extractor=lambda: extractor,
        parse_mm_data=lambda data, validate: parser.parse_mm_data(data),
    )
    processor.dummy_inputs = backend.Qwen3ASRDummyInputsBuilder(processor.info)
    for enabled, options, samples, tokens in [
        ("1", {}, 960000, 781),
        ("1", {"audio": SimpleNamespace(length=96000)}, 96000, 80),
        ("1", {"audio": SimpleNamespace(length=800000)}, 800000, 652),
        ("1", {"audio": SimpleNamespace(length=1601)}, 1601, 4),
        ("1", {"audio": SimpleNamespace(length=161)}, 161, 3),
        ("0", {}, 480000, None),
    ]:
        monkeypatch.setenv("AMPHION_TSASR_INSERT_SEP", enabled)
        inputs = processor.get_dummy_inputs(8192, {"audio": 1}, options)
        waveform = inputs.mm_data_items.get_items("audio", AudioProcessorItems).get(0)
        assert len(waveform) == samples
        if tokens is None:
            assert inputs.hf_processor_mm_kwargs == {}
            continue
        split = backend.transport_split_samples(inputs.hf_processor_mm_kwargs["enroll_seconds"])
        assert 0 < split <= extractor.n_samples and 0 < samples - split <= extractor.n_samples
        frames = (samples + extractor.hop_length - 1) // extractor.hop_length
        assert backend._audio_pad_count(frames, split // extractor.hop_length) == tokens
    monkeypatch.setenv("AMPHION_TSASR_INSERT_SEP", "1")
    with pytest.raises(ValueError, match="one enrollment hop"):
        processor.get_dummy_inputs(8192, {"audio": 1}, {"audio": SimpleNamespace(length=160)})


def test_rollout_uses_exported_whisper_settings_for_audio_and_placeholders(tmp_path):
    pytest.importorskip("vllm")
    from transformers import WhisperFeatureExtractor
    from vllm.multimodal.parse import AudioProcessorItems

    from open_audio_llm.integrations.vllm.plugin.model import (
        AudioLLMDummyInputs,
        AudioLLMProcessingInfo,
        AudioLLMProcessor,
    )

    extractor = WhisperFeatureExtractor(feature_size=80, sampling_rate=24000, hop_length=320, chunk_length=2)
    extractor.save_pretrained(tmp_path)
    config = AudioLLMConfig(
        audio_tower_config={"input_dim": 80, "output_dim": 80},
        connector_config={"downsample_rate": 2}, default_speech_token_id=13,
    )
    info = AudioLLMProcessingInfo(_rollout_context(config, tmp_path))
    processor = AudioLLMProcessor(info, AudioLLMDummyInputs(info))
    waveform = np.random.default_rng(47).standard_normal(24000, dtype=np.float32)
    parsed = info.get_data_parser().parse_mm_data({"audio": [(waveform, 24000)]})
    audio = parsed.get_items("audio", AudioProcessorItems).get(0)
    batch = processor._call_hf_processor({"audio": [audio]}, {})
    reference = extractor(waveform, sampling_rate=24000, return_tensors="pt")
    assert info.extractor.n_samples == 48000
    assert batch["feature_lens"].tolist() == [75]
    torch.testing.assert_close(batch["input_features"], reference.input_features[:, :, :75].transpose(1, 2))
    (update,) = processor._get_prompt_updates({}, {}, SimpleNamespace(get_data=lambda: batch))
    assert update.replacement(0) == [13] * 37


def test_rollout_preserves_whisper_frames_with_bounded_padding(tmp_path):
    pytest.importorskip("vllm")
    from open_audio_llm.integrations.vllm.plugin.model import (
        AudioLLMDummyInputs,
        AudioLLMProcessingInfo,
        AudioLLMProcessor,
    )

    config = AudioLLMConfig(audio_tower_config={"input_dim": 128})
    info = AudioLLMProcessingInfo(_rollout_context(config, tmp_path))
    processor = AudioLLMProcessor(info, AudioLLMDummyInputs(info))
    generator = np.random.default_rng(47)
    for samples in (1, 201, 16001, info.extractor.n_samples + 1):
        audio = [generator.standard_normal(samples, dtype=np.float32)]
        reference = info.extractor(audio, sampling_rate=16000, return_tensors="pt", return_attention_mask=True)
        frames = int(reference.attention_mask.sum())
        batch = processor._call_hf_processor({"audio": audio}, {})
        assert batch["feature_lens"].tolist() == [frames]
        torch.testing.assert_close(batch["input_features"], reference.input_features[..., :frames].transpose(1, 2))


@pytest.mark.parametrize("connector_type, frames", [("mean_pool", 0), ("mlp_downsample", 1)])
def test_rollout_rejects_audio_without_a_projected_token(tmp_path, connector_type, frames):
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
    info = AudioLLMProcessingInfo(_rollout_context(config, tmp_path))
    processor = AudioLLMProcessor(info, AudioLLMDummyInputs(info))
    inputs = SimpleNamespace(get_data=lambda: {"feature_lens": [frames + 1, frames]})
    (update,) = processor._get_prompt_updates({}, {}, inputs)
    assert update.replacement(0) == [13]
    with pytest.raises(ValueError, match="too short"):
        update.replacement(1)
