from types import SimpleNamespace

import numpy as np
import pytest
import torch

pytest.importorskip("vllm")


@pytest.mark.parametrize("rate", [8000, 16000])
def test_stereo_clips_are_downmixed_before_resampling(rate):
    from vllm.multimodal.parse import AudioProcessorItems

    from open_audio_llm.integrations.vllm.plugin.legacy_amphion_asr.amphion_asr import (
        AmphionASRProcessingInfo,
    )
    from open_audio_llm.integrations.vllm.plugin.model import AudioLLMProcessingInfo
    from open_audio_llm.integrations.vllm.plugin.qwen3_asr_embeds import (
        Qwen3ASREmbedProcessingInfo,
    )
    from open_audio_llm.tsasr.vllm_backend import Qwen3ASRProcessingInfo

    extractor = SimpleNamespace(sampling_rate=16000)
    info = SimpleNamespace(extractor=extractor, sampling_rate=16000, get_feature_extractor=lambda: extractor,
                           _get_expected_hidden_size=lambda: 16)
    stereo = np.random.default_rng(17).standard_normal((2, rate), dtype=np.float32)
    for processing in (AmphionASRProcessingInfo, AudioLLMProcessingInfo,
                       Qwen3ASREmbedProcessingInfo, Qwen3ASRProcessingInfo):
        parser = processing.get_data_parser(info)
        clips = [(waveform, rate) for waveform in (stereo, stereo.T, stereo.mean(axis=0))]
        parsed = parser.parse_mm_data({"audio": clips}).get_items("audio", AudioProcessorItems)
        assert parsed.get(2).shape == (16000,)
        for index in (0, 1):
            np.testing.assert_allclose(parsed.get(index), parsed.get(2))
        with pytest.raises(ValueError, match="audio shape"):
            parser.parse_mm_data({"audio": (stereo[None], rate)})


@pytest.mark.parametrize("hidden_size, shape", [(16, (3200,)), (16, (2, 3200)), (None, (2, 3200))])
def test_qwen3_tensor_waveform_uses_audio_processor(hidden_size, shape):
    from vllm.multimodal.parse import AudioProcessorItems

    from open_audio_llm.integrations.vllm.plugin.qwen3_asr_embeds import (
        Qwen3ASREmbedMultiModalDataParser,
    )

    parser = Qwen3ASREmbedMultiModalDataParser(target_sr=16000, expected_hidden_size=hidden_size)
    waveform = torch.linspace(-1, 1, int(np.prod(shape))).reshape(shape)
    items = parser.parse_mm_data({"audio": waveform})
    clips = waveform.reshape(-1, 3200)
    assert items.get_all_counts() == {"audio": len(clips)}
    raw = items.get_items("audio", AudioProcessorItems)
    for index, clip in enumerate(clips):
        np.testing.assert_array_equal(raw.get(index), clip.numpy())


@pytest.mark.parametrize("shape", [(7, 16), (1, 7, 16), (1, 1, 7, 16)])
@pytest.mark.parametrize("wrapped", [False, True])
def test_embeddings_bypass_hf_processor(shape, wrapped):
    from open_audio_llm.integrations.vllm.plugin.qwen3_asr_embeds import (
        Qwen3ASREmbedMultiModalDataParser,
        Qwen3ASREmbedMultiModalProcessor,
    )

    embeds = torch.randn(*shape)
    parser = Qwen3ASREmbedMultiModalDataParser(target_sr=16000, expected_hidden_size=16)
    items = parser.parse_mm_data({"audio": {"audio_embeds": embeds} if wrapped else embeds})
    assert items.get_all_counts() == {"audio": 1}
    processor = object.__new__(Qwen3ASREmbedMultiModalProcessor)
    result = processor._apply_hf_processor_main(items, {})
    torch.testing.assert_close(result["audio_embeds"], embeds.reshape(1, 7, 16))
    processor.info = SimpleNamespace(
        get_hf_processor=lambda: SimpleNamespace(audio_token="<|audio_pad|>"),
        get_tokenizer=lambda: SimpleNamespace(get_vocab=lambda: {"<|audio_pad|>": 42}),
    )
    (update,) = processor._get_prompt_updates(items, {}, SimpleNamespace(get_data=lambda: result))
    assert update.target == [42]
    assert update.replacement(0) == [42] * 7


@pytest.mark.parametrize("embeds", [
    torch.zeros(7, 15), torch.zeros(1, 7, 15), [torch.zeros(5, 16), torch.zeros(3, 15)],
])
def test_qwen3_embedding_width_matches_model(embeds):
    from open_audio_llm.integrations.vllm.plugin.qwen3_asr_embeds import (
        Qwen3ASREmbedMultiModalDataParser,
    )

    parser = Qwen3ASREmbedMultiModalDataParser(target_sr=16000, expected_hidden_size=16)
    with pytest.raises(ValueError, match="hidden dimension"):
        parser.parse_mm_data({"audio": {"audio_embeds": embeds}})


def test_qwen3_ragged_embeddings_keep_one_slot_per_clip():
    from open_audio_llm.integrations.vllm.plugin.qwen3_asr_embeds import (
        Qwen3ASREmbedMultiModalDataParser,
        Qwen3ASREmbedMultiModalProcessor,
        Qwen3ASRForVLLMWithEmbeds,
    )

    parser = Qwen3ASREmbedMultiModalDataParser(target_sr=16000, expected_hidden_size=16)
    clips = [torch.randn(7, 16), torch.randn(3, 16)]
    items = parser.parse_mm_data({"audio": {"audio_embeds": clips}})
    assert items.get_all_counts() == {"audio": 2}
    processor = object.__new__(Qwen3ASREmbedMultiModalProcessor)
    processor.info = SimpleNamespace(
        get_hf_processor=lambda: SimpleNamespace(audio_token="<|audio_pad|>"),
        get_tokenizer=lambda: SimpleNamespace(get_vocab=lambda: {"<|audio_pad|>": 42}),
    )
    result = processor._apply_hf_processor_main(items, {})
    (update,) = processor._get_prompt_updates(items, {}, SimpleNamespace(get_data=lambda: result))
    model = object.__new__(Qwen3ASRForVLLMWithEmbeds)
    slots = model.embed_multimodal(**result)
    torch.testing.assert_close(slots, tuple(clips))
    assert [update.replacement(index) for index in range(2)] == [[42] * 7, [42] * 3]
    with pytest.raises(ValueError, match="empty"):
        parser.parse_mm_data({"audio": {"audio_embeds": [clips[0], clips[1][:0]]}})


@pytest.mark.parametrize("spans", [[], [(0, 12)], [(3, 5)], [(8, 4), (1, 7)], [(6, 2), (2, 1)]])
def test_qwen3_positions_match_native_with_cached_audio(spans):
    from vllm.model_executor.models.qwen3_asr import Qwen3ASRForConditionalGeneration

    from open_audio_llm.integrations.vllm.plugin.qwen3_asr_embeds import (
        Qwen3ASRForVLLMWithEmbeds,
    )

    features = [SimpleNamespace(mm_position=SimpleNamespace(offset=start, length=size), data=None)
                for start, size in spans]
    model = object.__new__(Qwen3ASRForVLLMWithEmbeds)
    tokens = list(range(12))
    expected = Qwen3ASRForConditionalGeneration.get_mrope_input_positions(model, tokens, features)
    positions, delta = model.get_mrope_input_positions(tokens, features)
    torch.testing.assert_close((positions, delta), expected)
    assert positions.is_contiguous()


@pytest.mark.parametrize("spans", [[(-1, 1)], [(4, 0)], [(3, 5), (7, 2)], [(11, 2)]])
def test_qwen3_positions_reject_invalid_audio_spans(spans):
    from open_audio_llm.integrations.vllm.plugin.qwen3_asr_embeds import (
        Qwen3ASRForVLLMWithEmbeds,
    )

    features = [SimpleNamespace(mm_position=SimpleNamespace(offset=start, length=size)) for start, size in spans]
    model = object.__new__(Qwen3ASRForVLLMWithEmbeds)
    with pytest.raises(ValueError, match="Invalid audio placeholder"):
        model.get_mrope_input_positions(list(range(12)), features)


@pytest.fixture
def qwen3_context(monkeypatch):
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from transformers import PreTrainedTokenizerFast, WhisperFeatureExtractor
    from transformers.models.qwen3_asr import (
        Qwen3ASRFeatureExtractor,
        Qwen3ASRProcessor,
    )
    from vllm.config.multimodal import MultiModalConfig
    from vllm.model_executor.models.qwen3_asr import Qwen3ASRConfig
    from vllm.multimodal.processing.context import InputProcessingContext

    vocab = {"[UNK]": 0, "[PAD]": 1, "<audio>": 2, "<bos>": 3, "<eos>": 4}
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(WordLevel(vocab=vocab, unk_token="[UNK]")),
        unk_token="[UNK]", pad_token="[PAD]",
        extra_special_tokens={"audio_token": "<audio>", "audio_bos_token": "<bos>", "audio_eos_token": "<eos>"},
    )

    def make_context(native=False, window=50, sampling_rate=16000, hop_length=160):
        extractor_type = Qwen3ASRFeatureExtractor if native else WhisperFeatureExtractor
        extractor = extractor_type(feature_size=128, sampling_rate=sampling_rate, hop_length=hop_length)
        hf_processor = Qwen3ASRProcessor(feature_extractor=extractor, tokenizer=tokenizer)
        monkeypatch.setattr(InputProcessingContext, "get_hf_processor", lambda *args, **kwargs: hf_processor)
        config = MultiModalConfig()
        hf_config = Qwen3ASRConfig()
        hf_config.thinker_config.audio_config.n_window = window
        hf_config.thinker_config.audio_config.n_window_infer = 4 * window
        model = SimpleNamespace(
            model="local", dtype=torch.float32, hf_config=hf_config, multimodal_config=config,
            get_multimodal_config=lambda: config,
        )
        return InputProcessingContext(model, tokenizer)

    return make_context


@pytest.mark.parametrize("native", [False, True])
def test_qwen3_audio_request_options_match_scoped_options(native, qwen3_context):
    from vllm.multimodal.processing.context import TimingContext
    from vllm.multimodal.processing.inputs import ProcessorInputs

    from open_audio_llm.integrations.vllm.plugin.qwen3_asr_embeds import (
        Qwen3ASREmbedDummyInputsBuilder,
        Qwen3ASREmbedMultiModalProcessor,
        Qwen3ASREmbedProcessingInfo,
    )

    info = Qwen3ASREmbedProcessingInfo(qwen3_context(native))
    processor = Qwen3ASREmbedMultiModalProcessor(info, Qwen3ASREmbedDummyInputsBuilder(info))
    clips = [np.linspace(-1, 1, size, dtype=np.float32) for size in (17000, 1281)]
    items = info.parse_mm_data({"audio": clips}, validate=False)
    options = {"truncation": True, "max_length": 16001}
    for kwargs in ({"audio_kwargs": options}, options, {"max_length": 3200, "audio_kwargs": options}):
        inputs = ProcessorInputs(prompt=[2, 2], mm_data_items=items, hf_processor_mm_kwargs=kwargs)
        result = processor.apply(inputs, TimingContext(enabled=False))
        lengths = result["mm_kwargs"].get_data()["audio_feature_lengths"]
        assert lengths.tolist() == [101, 50 if native else 9]
        assert [slot.length for slot in result["mm_placeholders"]["audio"]] == [14, 7 if native else 2]
    info.ctx.get_mm_config().mm_processor_kwargs = options
    for kwargs, expected in [({}, 101), ({"truncation": False}, 107), ({"max_length": 12801}, 81)]:
        inputs = ProcessorInputs(prompt=[2, 2], mm_data_items=items, hf_processor_mm_kwargs=kwargs)
        result = processor.apply(inputs, TimingContext(enabled=False))
        assert result["mm_kwargs"].get_data()["audio_feature_lengths"][0].item() == expected


@pytest.mark.parametrize("native", [False, True])
@pytest.mark.parametrize("sampling_rate, hop_length", [(16000, 160), (24000, 160), (24000, 240)])
def test_qwen3_waveform_tail_matches_training_padding(qwen3_context, native, sampling_rate, hop_length):
    from vllm.multimodal.processing.context import TimingContext
    from vllm.multimodal.processing.inputs import ProcessorInputs

    from open_audio_llm.integrations.vllm.plugin.qwen3_asr_embeds import (
        Qwen3ASREmbedDummyInputsBuilder,
        Qwen3ASREmbedMultiModalProcessor,
        Qwen3ASREmbedProcessingInfo,
    )

    context = qwen3_context(native, sampling_rate=sampling_rate, hop_length=hop_length)
    info = Qwen3ASREmbedProcessingInfo(context)
    processor = Qwen3ASREmbedMultiModalProcessor(info, Qwen3ASREmbedDummyInputsBuilder(info))
    extractor = info.get_feature_extractor()
    generator = np.random.default_rng(12)
    clips = [generator.standard_normal(size, dtype=np.float32) for size in (3200, 16000, 16001, 16159)]
    items = info.parse_mm_data({"audio": clips}, validate=False)
    inputs = ProcessorInputs(prompt=[2] * len(clips), mm_data_items=items)
    result = processor.apply(inputs, TimingContext(enabled=False))
    reference = extractor(clips, sampling_rate=sampling_rate, padding="max_length", max_length=384 * extractor.hop_length,
                          truncation=False, return_attention_mask=True, return_tensors="pt")
    for index, item in enumerate(result["mm_kwargs"]["audio"]):
        valid = reference["attention_mask"][index].bool()
        torch.testing.assert_close(item["input_audio_features"].data, reference["input_features"][index][:, valid])


@pytest.mark.parametrize("native, frames, tokens", [(False, 20, 3), (True, 50, 7)])
def test_qwen3_cached_clip_releases_other_clips_storage(qwen3_context, native, frames, tokens):
    from vllm.multimodal.cache.base import MultiModalProcessorOnlyCache
    from vllm.multimodal.processing.context import TimingContext
    from vllm.multimodal.processing.inputs import ProcessorInputs

    from open_audio_llm.integrations.vllm.plugin.qwen3_asr_embeds import (
        Qwen3ASREmbedDummyInputsBuilder,
        Qwen3ASREmbedMultiModalProcessor,
        Qwen3ASREmbedProcessingInfo,
    )

    context = qwen3_context(native)
    info = Qwen3ASREmbedProcessingInfo(context)
    processor = Qwen3ASREmbedMultiModalProcessor(info, Qwen3ASREmbedDummyInputsBuilder(info))
    cache = MultiModalProcessorOnlyCache(context.model_config)

    def process(clips, cache=None):
        items = info.parse_mm_data({"audio": clips}, validate=False)
        inputs = ProcessorInputs(prompt=[2] * len(clips), mm_data_items=items, cache=cache)
        return processor.apply(inputs, TimingContext(enabled=False))

    short, medium, longest = [np.linspace(-1, 1, size, dtype=np.float32) for size in (3200, 16000, 480000)]
    process([short, longest], cache)
    hit = process([short], cache)
    mixed = process([medium, short], cache)
    assert cache.make_stats().hits == 2
    cached = hit["mm_kwargs"]["audio"][0]["input_audio_features"].data
    assert cached.shape == (128, frames)
    assert cached.untyped_storage().nbytes() == cached.nbytes
    assert [slot.length for slot in mixed["mm_placeholders"]["audio"]] == [13, tokens]
    reference = process([medium, short])["mm_kwargs"].get_data()["input_audio_features"]
    torch.testing.assert_close(cached, reference[:, -frames:])
    torch.testing.assert_close(mixed["mm_kwargs"].get_data()["input_audio_features"], reference)


def _local_audio_tower(monkeypatch, tower_class, config):
    from vllm.model_executor.models import qwen3_omni_moe_thinker

    def local_linear(input_size, output_size, bias, **kwargs):
        return torch.nn.Linear(input_size, output_size, bias=bias)

    monkeypatch.setattr(qwen3_omni_moe_thinker, "ReplicatedLinear", local_linear)
    monkeypatch.setattr(qwen3_omni_moe_thinker, "get_vit_attn_backend", lambda **kwargs: None)
    monkeypatch.setattr(qwen3_omni_moe_thinker, "_ACTIVATION_REGISTRY", {"gelu": torch.nn.GELU()})
    config.d_model, config.encoder_layers, config.downsample_hidden_size, config.output_dim = 32, 0, 8, 16
    return tower_class(config)


@pytest.mark.parametrize("window, expected", [(50, [28, 14]), (48, [27, 13]), (52, [27, 13])])
def test_qwen3_embeds_waveform_slots_match_encoder_windows(qwen3_context, monkeypatch, window, expected):
    from vllm.model_executor.models.qwen3_omni_moe_thinker import (
        Qwen3OmniMoeAudioEncoder,
    )
    from vllm.multimodal.processing.context import TimingContext
    from vllm.multimodal.processing.inputs import ProcessorInputs

    from open_audio_llm.integrations.vllm.plugin.qwen3_asr_embeds import (
        Qwen3ASREmbedDummyInputsBuilder,
        Qwen3ASREmbedMultiModalProcessor,
        Qwen3ASREmbedProcessingInfo,
        Qwen3ASRForVLLMWithEmbeds,
    )

    monkeypatch.setattr("vllm.utils.torch_utils.is_pin_memory_available", lambda: False)
    info = Qwen3ASREmbedProcessingInfo(qwen3_context(window=window))
    processor = Qwen3ASREmbedMultiModalProcessor(info, Qwen3ASREmbedDummyInputsBuilder(info))
    clips = [np.linspace(-1, 1, frames * 160, dtype=np.float32) for frames in (216, 101)]
    items = info.parse_mm_data({"audio": clips}, validate=False)
    result = processor.apply(ProcessorInputs(prompt=[2, 2], mm_data_items=items), TimingContext(enabled=False))
    model = object.__new__(Qwen3ASRForVLLMWithEmbeds)
    torch.nn.Module.__init__(model)
    model.audio_tower = _local_audio_tower(monkeypatch, Qwen3OmniMoeAudioEncoder, info.get_hf_config().audio_config)
    with torch.no_grad():
        slots = model.embed_multimodal(**result["mm_kwargs"].get_data())
    assert [len(slot) for slot in slots] == expected
    assert [slot.length for slot in result["mm_placeholders"]["audio"]] == expected


@pytest.mark.parametrize("length, enroll_frames", [(None, 2756), (1322700, 2755)])
def test_tsasr_profile_keeps_partial_mixture_window(qwen3_context, monkeypatch, length, enroll_frames):
    from vllm.multimodal.parse import AudioProcessorItems
    from vllm.multimodal.processing.context import TimingContext

    from open_audio_llm.tsasr import vllm_backend as backend

    monkeypatch.setenv("AMPHION_TSASR_INSERT_SEP", "1")
    info = backend.Qwen3ASRProcessingInfo(qwen3_context(sampling_rate=22050, hop_length=240))
    processor = backend.Qwen3ASRMultiModalProcessor(info, backend.Qwen3ASRDummyInputsBuilder(info))
    options = {"audio": SimpleNamespace(length=length)} if length else {}
    inputs = processor.get_dummy_inputs(8192, {"audio": 1}, options)
    waveform = inputs.mm_data_items.get_items("audio", AudioProcessorItems).get(0)
    assert len(waveform) == enroll_frames * 240 + 30 * 22050
    result = processor.apply(inputs, TimingContext(enabled=False))
    data = result["mm_kwargs"].get_data()
    assert data["enroll_feature_lengths"].tolist() == [enroll_frames]
    assert data["audio_feature_lengths"].tolist() == [enroll_frames + 2757]
    assert result["mm_placeholders"]["audio"][0].length == 718


@pytest.mark.parametrize("window, rate, samples, enroll, frames, tokens", [
    (50, 16000, 17000, 10, 107, 16), (50, 24000, 25600, 15, 160, 22),
    (48, 16000, 34560, 101, 216, 29), (52, 16000, 34560, 101, 216, 29),
])
def test_tsasr_audio_options_preserve_request_split(
    qwen3_context, monkeypatch, window, rate, samples, enroll, frames, tokens,
):
    from vllm.multimodal.processing.context import TimingContext
    from vllm.multimodal.processing.inputs import ProcessorInputs

    from open_audio_llm.tsasr import vllm_backend as backend

    monkeypatch.setenv("AMPHION_TSASR_INSERT_SEP", "1")
    info = backend.Qwen3ASRProcessingInfo(qwen3_context(window=window, sampling_rate=rate))
    config = info.get_hf_config().audio_config
    processor = backend.Qwen3ASRMultiModalProcessor(info, backend.Qwen3ASRDummyInputsBuilder(info))
    audio = np.linspace(-1, 1, samples, dtype=np.float32)
    items = info.parse_mm_data({"audio": [audio]}, validate=False)
    seconds = enroll * info.get_feature_extractor().hop_length / rate
    inputs = ProcessorInputs(prompt=[2], mm_data_items=items, hf_processor_mm_kwargs={"enroll_seconds": seconds})
    result = processor.apply(inputs, TimingContext(enabled=False))
    data = result["mm_kwargs"].get_data()
    assert data["enroll_feature_lengths"].tolist() == [enroll]
    assert data["audio_feature_lengths"].tolist() == [frames]
    assert result["mm_placeholders"]["audio"][0].length == tokens

    model = object.__new__(backend.Qwen3ASRForConditionalGeneration)
    torch.nn.Module.__init__(model)
    model.audio_tower = _local_audio_tower(monkeypatch, backend.Qwen3ASRAudioEncoder, config)
    assert backend.transformer_window_aftercnn(model.audio_tower) == 2 * ((2 * window + 7) // 8)
    with torch.no_grad():
        (slot,) = model.embed_multimodal(**data)
    assert slot.shape == (tokens, 16)


def test_amphion_spec_handles_raw_audio_without_tokenizing_text():
    from vllm.multimodal.parse import MultiModalDataParser

    from open_audio_llm.integrations.vllm.plugin.legacy_amphion_asr.amphion_asr import (
        AmphionASRForVLLM,
        AmphionASRMultiModalProcessor,
    )

    parser = MultiModalDataParser(target_sr=16000, target_channels=1)
    items = parser.parse_mm_data({"audio": [np.ones(3, dtype=np.float32), np.ones(5, dtype=np.float32)]})
    processor = object.__new__(AmphionASRMultiModalProcessor)
    processor.info = SimpleNamespace(_get_feat_type=lambda: "whisper", sampling_rate=16000)
    processor._extract_features_single = lambda audio, rate, kind: (torch.ones(len(audio), 2), len(audio))
    result = processor._apply_hf_processor_main(items, {})
    assert set(result) == {"audio_features", "audio_lens"}
    assert result["audio_lens"].tolist() == [3, 5]
    assert [item.shape for item in result["audio_features"]] == [(3, 2), (5, 2)]
    model = object.__new__(AmphionASRForVLLM)
    padded = model._parse_audio_input(**result)["data"]
    assert padded.shape == (2, 5, 2)
    assert not padded[0, 3:].any()
    config = SimpleNamespace(default_speech_token_id=23, projector_config={})
    processor.info.ctx = SimpleNamespace(model_config=SimpleNamespace(hf_config=config))
    (update,) = processor._get_prompt_updates(items, {}, SimpleNamespace(get_data=lambda: result))
    assert update.target == [23]


def test_amphion_reuses_whisper_extractor_only_within_model(tmp_path):
    from transformers import WhisperFeatureExtractor

    from open_audio_llm.integrations.vllm.plugin.legacy_amphion_asr.amphion_asr import (
        AmphionASRProcessingInfo,
    )

    def processing_info(path, backend):
        config = SimpleNamespace(
            model=path, revision=None,
            hf_config=SimpleNamespace(feature_extractor_type=backend, audio_encoder_config={}),
        )
        return AmphionASRProcessingInfo(SimpleNamespace(model_config=config, tokenizer=object()))

    for width in (80, 128):
        path = tmp_path / str(width)
        WhisperFeatureExtractor(feature_size=width).save_pretrained(path)
        info = processing_info(path, "whisper")
        extractor = info.get_feature_extractor()
        assert extractor.feature_size == width
        assert info.get_feature_extractor() is extractor
    assert processing_info(tmp_path / "no-whisper-config", "kaldi_fbank").get_feature_extractor() is None


def test_amphion_parser_and_dummy_audio_use_checkpoint_window(tmp_path):
    from transformers import WhisperFeatureExtractor
    from vllm.multimodal.parse import AudioProcessorItems

    from open_audio_llm.integrations.vllm.plugin.legacy_amphion_asr.amphion_asr import (
        AmphionASRDummyInputsBuilder,
        AmphionASRMultiModalProcessor,
        AmphionASRProcessingInfo,
    )

    extractor = WhisperFeatureExtractor(feature_size=80, sampling_rate=24000, hop_length=320, chunk_length=2)
    extractor.save_pretrained(tmp_path)
    model = SimpleNamespace(
        model=tmp_path, revision=None, hf_config=SimpleNamespace(audio_encoder_config={"num_mel_bins": 80}),
        get_multimodal_config=lambda: SimpleNamespace(enable_mm_embeds=False),
    )
    info = AmphionASRProcessingInfo(SimpleNamespace(model_config=model, tokenizer=object()))
    builder = AmphionASRDummyInputsBuilder(info)
    assert builder.get_dummy_mm_data(8192, {"audio": 1}, {})["audio"][0].shape == (48000,)
    processor = AmphionASRMultiModalProcessor(info, builder)
    waveform = np.random.default_rng(47).standard_normal(24000, dtype=np.float32)
    parsed = info.get_data_parser().parse_mm_data({"audio": [(waveform, 24000)]})
    assert parsed.get_items("audio", AudioProcessorItems).get(0).shape == waveform.shape
    batch = processor._apply_hf_processor_main(parsed, {})
    assert batch["audio_lens"].tolist() == [75]
    reference = extractor(waveform, sampling_rate=24000, return_tensors="pt")
    torch.testing.assert_close(batch["audio_features"], reference.input_features[:, :, :75].transpose(1, 2))


def test_amphion_whisper_handles_short_audio_without_counting_padding():
    from transformers import WhisperFeatureExtractor

    from open_audio_llm.integrations.vllm.plugin.legacy_amphion_asr.amphion_asr import (
        AmphionASRMultiModalProcessor,
    )

    processor = object.__new__(AmphionASRMultiModalProcessor)
    extractor = WhisperFeatureExtractor(feature_size=128)
    processor.info = SimpleNamespace(get_feature_extractor=lambda: extractor)
    generator = np.random.default_rng(2718)
    for samples, frames in [(160, 1), (200, 2), (201, 2), (1281, 9), (3200, 20), (16001, 101)]:
        audio = generator.standard_normal(samples, dtype=np.float32)
        features, length = processor._extract_features_single(audio, 16000, "whisper")
        assert length == frames
        assert features.shape == (frames, 128)
        assert torch.isfinite(features).all()
        reference = extractor(audio, sampling_rate=16000, return_tensors="pt")
        torch.testing.assert_close(features, reference.input_features[0, :, :frames].T)
    with pytest.raises(ValueError, match="empty audio"):
        processor._extract_features_single(np.zeros(0, dtype=np.float32), 16000, "whisper")
    with pytest.raises(ValueError, match="too short"):
        processor._extract_features_single(np.zeros(160, dtype=np.float32), 16000, "kaldi_fbank")


@pytest.mark.parametrize("width", [80, 64])
def test_zipformer_batch_uses_configured_feature_width(width):
    from open_audio_llm.integrations.hf.configuration_amphion_asr import (
        AmphionASRConfig,
    )
    from open_audio_llm.integrations.hf.processing_amphion_asr import (
        kaldi_fbank_extract,
    )
    from open_audio_llm.integrations.vllm.plugin.legacy_amphion_asr.amphion_asr import (
        AmphionASRMultiModalProcessor,
        AmphionASRProcessingInfo,
    )

    config = AmphionASRConfig(encoder_type="zipformer", audio_encoder_config={"feature_dim": width})
    processor = object.__new__(AmphionASRMultiModalProcessor)
    processor.info = AmphionASRProcessingInfo(SimpleNamespace(model_config=SimpleNamespace(hf_config=config)))
    generator = np.random.default_rng(42)
    audio = [generator.standard_normal(size, dtype=np.float32) for size in (3200, 16001)]
    batch = processor._call_hf_processor({"audio": audio}, {})
    assert batch["audio_lens"].tolist() == [20, 100]
    assert [item.shape for item in batch["audio_features"]] == [(20, width), (100, width)]
    torch.testing.assert_close(batch["audio_features"][0], kaldi_fbank_extract(audio[0], num_mel_bins=width))


@pytest.mark.parametrize("rate, expected", [(1, [1, 2, 11, 23]), (2, [0, 1, 5, 11])])
def test_zipformer_prompt_lengths_match_projected_features(rate, expected):
    from open_audio_llm.integrations.vllm.plugin.legacy_amphion_asr.amphion_asr import (
        AmphionASRMultiModalProcessor,
    )

    processor = object.__new__(AmphionASRMultiModalProcessor)
    config = SimpleNamespace(
        default_speech_token_id=23, encoder_type="zipformer", projector_config={"downsample_rate": rate},
    )
    processor.info = SimpleNamespace(ctx=SimpleNamespace(model_config=SimpleNamespace(hf_config=config)))
    inputs = SimpleNamespace(get_data=lambda: {"audio_lens": torch.tensor([9, 13, 50, 100])})
    (update,) = processor._get_prompt_updates({}, {}, inputs)
    for index, count in enumerate(expected):
        if count:
            assert update.replacement(index) == [23] * count
        else:
            with pytest.raises(ValueError, match="too short"):
                update.replacement(index)


@pytest.mark.parametrize("data", [
    {"audio_lens": torch.tensor([9, 8])},
    {"audio_embeds": [torch.zeros(1, 8), torch.zeros(0, 8)]},
])
def test_amphion_rejects_audio_without_projected_tokens(data):
    from open_audio_llm.integrations.vllm.plugin.legacy_amphion_asr.amphion_asr import (
        AmphionASRMultiModalProcessor,
    )

    processor = object.__new__(AmphionASRMultiModalProcessor)
    config = SimpleNamespace(default_speech_token_id=23, projector_config={"downsample_rate": 2})
    processor.info = SimpleNamespace(ctx=SimpleNamespace(model_config=SimpleNamespace(hf_config=config)))
    (update,) = processor._get_prompt_updates({}, {}, SimpleNamespace(get_data=lambda: data))
    assert update.replacement(0) == [23]
    with pytest.raises(ValueError, match="too short"):
        update.replacement(1)


def test_amphion_ragged_embeddings_validate_width_and_keep_projected_lengths(tmp_path):
    from vllm.multimodal.inputs import MultiModalKwargsItems

    from open_audio_llm.integrations.vllm.plugin.legacy_amphion_asr.amphion_asr import (
        AmphionASRDummyInputsBuilder,
        AmphionASRForVLLM,
        AmphionASRMultiModalProcessor,
        AmphionASRProcessingInfo,
    )

    config = SimpleNamespace(
        default_speech_token_id=23, projector_config={"downsample_rate": 2}, audio_encoder_config={},
    )
    model = SimpleNamespace(
        model=tmp_path, revision=None, hf_config=config, get_inputs_embeds_size=lambda: 8,
        get_multimodal_config=lambda: SimpleNamespace(enable_mm_embeds=True),
    )
    info = AmphionASRProcessingInfo(SimpleNamespace(model_config=model, tokenizer=object()))
    parser = info.get_data_parser()
    processor = AmphionASRMultiModalProcessor(info, AmphionASRDummyInputsBuilder(info))
    clips = [torch.randn(5, 8), torch.randn(3, 8)]
    items = parser.parse_mm_data({"audio": clips})
    batch = processor._apply_hf_processor_main(items, {})
    inputs = MultiModalKwargsItems.from_hf_inputs(batch, processor._get_mm_fields_config(batch, {}))
    (update,) = processor._get_prompt_updates(items, {}, inputs)
    assert [update.replacement(index) for index in range(2)] == [[23] * 5, [23] * 3]
    adapter = object.__new__(AmphionASRForVLLM)
    torch.testing.assert_close(adapter.embed_multimodal(**inputs.get_data()), clips)
    torch.testing.assert_close(adapter.embed_multimodal(audio_embeds=clips[0]), clips[0].unsqueeze(0))
    with pytest.raises(ValueError, match="hidden dimension"):
        parser.parse_mm_data({"audio": [clips[0], torch.randn(3, 7)]})


@pytest.mark.parametrize("data", [{}, {"audio_lens": torch.tensor([])}, {"audio_embeds": []}])
def test_amphion_missing_audio_lengths_do_not_generate_placeholders(data):
    from open_audio_llm.integrations.vllm.plugin.legacy_amphion_asr.amphion_asr import (
        AmphionASRMultiModalProcessor,
    )

    processor = object.__new__(AmphionASRMultiModalProcessor)
    config = SimpleNamespace(default_speech_token_id=23, projector_config={})
    processor.info = SimpleNamespace(ctx=SimpleNamespace(model_config=SimpleNamespace(hf_config=config)))
    (update,) = processor._get_prompt_updates({}, {}, SimpleNamespace(get_data=lambda: data))
    with pytest.raises(ValueError, match="index 0"):
        update.replacement(0)


@pytest.mark.parametrize("tower_type", ["qwen3asr", "qwen3omni", "qwen3omni_captioner"])
@pytest.mark.parametrize("window, count", [(50, 7), (48, 6), (52, 6)])
def test_amphion_qwen3_tower_matches_projected_placeholder_counts(tower_type, window, count):
    from open_audio_llm.configuration_audio_llm import AudioLLMConfig
    from open_audio_llm.integrations.hf.configuration_amphion_asr import (
        AmphionASRConfig,
    )
    from open_audio_llm.integrations.vllm.plugin.legacy_amphion_asr.amphion_asr import (
        AmphionASRForVLLM,
        AmphionASRMultiModalProcessor,
        AmphionASRMultiModalProjector,
    )
    from open_audio_llm.integrations.vllm.plugin.model import AudioLLMProcessingInfo

    config = AmphionASRConfig(
        encoder_type=tower_type,
        audio_encoder_config={
            "n_window": window, "n_window_infer": 4 * window,
            "d_model": 32, "encoder_layers": 1, "encoder_attention_heads": 4,
            "encoder_ffn_dim": 64, "downsample_hidden_size": 8, "output_dim": 16,
        },
        projector_config={"encoder_dim": 32, "llm_dim": 8, "downsample_rate": 2},
        default_speech_token_id=23,
    )
    model = AmphionASRForVLLM.__new__(AmphionASRForVLLM)
    torch.nn.Module.__init__(model)
    model.config = config
    model._build_audio_tower(config)
    model.multi_modal_projector = AmphionASRMultiModalProjector(config)
    model.eval()
    processor = object.__new__(AmphionASRMultiModalProcessor)
    processor.info = SimpleNamespace(ctx=SimpleNamespace(model_config=SimpleNamespace(hf_config=config)))
    data = {"audio_features": torch.randn(2, 101, 128), "audio_lens": torch.tensor([101, 23])}
    (update,) = processor._get_prompt_updates({}, {}, SimpleNamespace(get_data=lambda: data))
    with torch.inference_mode():
        slots = model.embed_multimodal(**data)
    assert [slot.shape for slot in slots] == [(count, 8), (1, 8)]
    rollout = AudioLLMConfig(
        audio_tower_config={"type": tower_type, "n_window": window},
        connector_config={"downsample_rate": 2},
    )
    info = AudioLLMProcessingInfo(SimpleNamespace(get_hf_config=lambda: rollout))
    for index, slot in enumerate(slots):
        assert update.replacement(index) == [23] * len(slot)
        assert info.audio_tokens(int(data["audio_lens"][index])) == len(slot)
    features = data["audio_features"][:1, :80]
    lengths = torch.tensor([80])
    with torch.inference_mode():
        expected = model._encode_audio(features, lengths)
        actual = model._encode_audio(features.transpose(1, 2), lengths)
    torch.testing.assert_close(actual, expected)


def test_amphion_uses_checkpoint_prompt_embeddings_around_audio(monkeypatch):
    from contextlib import nullcontext

    from open_audio_llm.integrations.hf.configuration_amphion_asr import (
        AmphionASRConfig,
    )
    from open_audio_llm.integrations.vllm.plugin.legacy_amphion_asr import amphion_asr

    config = AmphionASRConfig(
        text_config={"model_type": "qwen3", "vocab_size": 32, "hidden_size": 8},
        projector_config={"encoder_dim": 4, "llm_dim": 8},
        default_speech_token_id=9, start_text_token_id=5, end_text_token_id=6,
        start_speech_token_id=7, end_speech_token_id=8,
    )
    model_class = amphion_asr.AmphionASRForVLLM
    language = SimpleNamespace(embed_input_ids=torch.nn.Embedding(32, 8), make_empty_intermediate_tensors=None)
    monkeypatch.setattr(model_class, "_build_audio_tower", lambda *args: None)
    monkeypatch.setattr(model_class, "_mark_language_model", lambda *args: nullcontext())
    monkeypatch.setattr(model_class, "get_language_model", lambda self: language)
    monkeypatch.setattr(amphion_asr, "init_vllm_registered_model", lambda **kwargs: language)
    model = model_class(vllm_config=SimpleNamespace(model_config=SimpleNamespace(hf_config=config)))
    prompts = torch.randn(4, 8)
    model.load_weights([("prompt_embedding.weight", prompts)])
    ids = torch.tensor([5, 1, 6, 7, 9, 9, 8])
    audio = torch.randn(2, 8)
    embeddings = model.embed_input_ids(ids, [audio], is_multimodal=ids == 9)
    torch.testing.assert_close(embeddings[[0, 2, 3, 6]], prompts)
    torch.testing.assert_close(embeddings[1], language.embed_input_ids.weight[1])
    torch.testing.assert_close(embeddings[4:6], audio)
    torch.testing.assert_close(model.embed_input_ids(ids[:4]), embeddings[:4])


@pytest.mark.parametrize("prompt, language, hotwords", [
    ("Language: zh\nHotwords: Amphion", "中文", "Amphion"),
    ("Hotwords: \r\nLanguage: zh\r\n", "中文", None),
    ("Language:\nHotwords:甲,乙", "英文", "甲, 乙"),
    ("Hotwords:\nTranscribe the following audio.", "英文", None),
])
def test_funasr_transcription_uses_request_metadata(prompt, language, hotwords):
    from vllm.config.speech_to_text import SpeechToTextParams

    from open_audio_llm.integrations.vllm.plugin.funasr.funasr_model import FunASRForVLLM

    params = SpeechToTextParams(
        audio=np.zeros(16000, dtype=np.float32), stt_config=SimpleNamespace(sample_rate=16000),
        model_config=None, language="en", request_prompt=prompt,
    )
    result = FunASRForVLLM.get_generation_prompt(params)
    assert f"语音转写成{language}" in result["prompt"]
    if hotwords:
        assert f"热词列表：[{hotwords}]" in result["prompt"]
    else:
        assert "热词列表" not in result["prompt"]
    audio, rate = result["multi_modal_data"]["audio"]
    assert audio is params.audio and rate == 16000
