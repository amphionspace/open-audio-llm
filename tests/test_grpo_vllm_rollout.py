import base64
import os
import pickle
import runpy
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import pytest
import torch

from open_audio_llm.integrations.ms_swift.grpo_vllm_rollout import (
    VllmAudioRolloutEngine,
    _RolloutAudioCache,
    _share_rollout_audio,
    _unique_requests,
    collapse_audio_pads,
    group_prompts,
    install_vllm_rollout,
    policy_weights,
    share_hf_rollout_inputs,
)

PAD = 9


def test_the_expanded_audio_run_becomes_one_placeholder():
    assert collapse_audio_pads([1, 2, PAD, PAD, PAD, 3, 4], PAD, 3) == [1, 2, PAD, 3, 4]


def test_a_text_only_prompt_is_unchanged():
    assert collapse_audio_pads([1, 2, 3], PAD, 0) == [1, 2, 3]


def test_pad_count_must_match_the_encoder_frames():
    with pytest.raises(ValueError, match="encoder produced 2"):
        collapse_audio_pads([1, PAD, PAD, PAD, 2], PAD, 2)


def test_split_audio_runs_are_rejected():
    with pytest.raises(ValueError, match="contiguous"):
        collapse_audio_pads([PAD, 1, PAD], PAD, 2)


def encoded(ids, features, enroll=0):
    return {"input_ids": ids, "input_features": torch.tensor(features, dtype=torch.float32), "enroll_n_frames": enroll}


def test_generations_of_one_prompt_share_a_group_in_first_seen_order():
    items = [
        encoded([1, PAD], [[0.5]]),
        encoded([1, PAD], [[0.25]]),  # same text, different audio
        encoded([1, PAD], [[0.5]]),
        encoded([1, PAD], [[0.5]], enroll=3),  # same audio, a TS split
    ]
    assert list(group_prompts(items).values()) == [[0, 2], [1], [3]]


@pytest.mark.parametrize("mask_key", ["feature_attention_mask", "input_features_mask"])
def test_grouping_keeps_enrollment_boundaries_and_valid_frames_separate(mask_key):
    item = encoded([1, PAD], [[0.5] * 10])
    item["enrollment_lengths"] = torch.tensor([[2, 3, 0]])
    item[mask_key] = torch.ones(1, 10)
    changed_split = dict(item, enrollment_lengths=torch.tensor([[3, 2, 0]]))
    shorter = {**item, mask_key: torch.tensor([[1] * 9 + [0]])}
    assert list(group_prompts([item, changed_split, shorter, item]).values()) == [[0, 3], [1], [2]]


def test_rollout_decodes_only_inline_audio_once_per_sample_rate(tmp_path):
    cache = _RolloutAudioCache(None)
    load = Mock(return_value=np.ones(3))
    audio = base64.b64encode(b"RIFF\x00\x00\x00\x00WAVE").decode()
    cache.decode(load, audio, 16000)[0] = 0
    assert cache.decode(load, audio, 16000).tolist() == [1, 1, 1]
    cache.decode(load, audio, 8000)
    assert load.call_count == 2
    for _ in range(2):
        cache.decode(load, str(tmp_path / "sample.wav"), 16000)
    assert load.call_count == 4


def test_rollout_skips_path_probes_only_for_long_inline_wavs():
    cache = _RolloutAudioCache(None)
    load = Mock(return_value=np.ones(3))
    with patch("os.path.exists", return_value=True) as exists:
        for _ in range(2):
            cache.decode(load, "UklGR" + "A" * 2000, 16000)
        exists.assert_not_called()
        for _ in range(2):
            cache.decode(load, "UklGR-local.wav", 16000)
    assert load.call_count == 3


def test_rollout_mels_match_waveform_and_options_and_isolate_rows():
    extractor = Mock(dither=0, hop_length=160, return_value={"input_features": torch.ones(2)})
    cache = _RolloutAudioCache(extractor)
    assert cache.hop_length == 160
    waveform = np.ones(200, dtype=np.float32)
    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(lambda audio: cache([audio], return_tensors="pt"), [waveform.copy() for _ in range(8)]))
    assert extractor.call_count == 1
    results[0]["input_features"].zero_()
    assert results[1]["input_features"].tolist() == [1, 1]
    cache([waveform], return_tensors="pt", padding=True)
    waveform[0] = 0
    cache([waveform], return_tensors="pt")
    assert extractor.call_count == 3
    extractor.dither = 0.01
    cache([waveform], return_tensors="pt")
    cache([waveform], return_tensors="pt")
    assert extractor.call_count == 5


@pytest.mark.parametrize("enabled", [True, False])
def test_hf_rollout_transfers_cached_mel_once_to_the_rank_device(enabled):
    source = Mock()
    source.to.return_value = torch.ones(3)
    source.clone.return_value = torch.ones(3)
    extractor = Mock(dither=0, side_effect=lambda *args, **kwargs: {
        "input_features": source, "attention_mask": torch.ones(3),
    })
    cache = _RolloutAudioCache(extractor, keep_on_device=enabled)
    for _ in range(2):
        output = cache([np.zeros(8)], device="cuda:2", return_tensors="pt")
        assert output["attention_mask"].device.type == "cpu"
    assert extractor.call_count == 1
    if enabled:
        source.to.assert_called_once_with("cuda:2")
    else:
        source.to.assert_not_called()


def test_rollout_mels_are_released_after_failures_and_success():
    extractor = Mock(dither=0, side_effect=[ValueError("invalid audio"), {"input_features": torch.ones(1)}])
    training = SimpleNamespace(feature_extractor=extractor, _grpo_audio_cache=None)
    rollout = SimpleNamespace(feature_extractor=extractor, _grpo_audio_cache=None)

    def generate(waveform):
        rollout._grpo_audio_cache([waveform], return_tensors="pt")
        return training._grpo_audio_cache([waveform], return_tensors="pt")

    trainer = SimpleNamespace(template=training, _generate_and_score_completions=generate)
    _share_rollout_audio(trainer, rollout)
    waveform = np.ones(200)
    with pytest.raises(ValueError, match="invalid audio"):
        trainer._generate_and_score_completions(waveform)
    assert training._grpo_audio_cache is rollout._grpo_audio_cache is None
    assert trainer._generate_and_score_completions(waveform)["input_features"].item() == 1
    assert extractor.call_count == 2
    assert training._grpo_audio_cache is rollout._grpo_audio_cache is None


@pytest.mark.parametrize("native", [False, True])
@pytest.mark.parametrize("window, first_tokens", [(50, 28), (48, 27), (52, 27)])
def test_rollout_checks_each_audio_boundary_even_when_the_total_matches(native, window, first_tokens):
    pytest.importorskip("swift.utils")
    engine = object.__new__(VllmAudioRolloutEngine)
    engine.pad_id = PAD
    config = SimpleNamespace(audio_config=SimpleNamespace(n_window=window))
    width = 216 if native else 220
    mask = torch.arange(width)[None, :] < torch.tensor([width, 8])[:, None]
    batch = {"input_features": torch.zeros(2, 128, width)}
    if native:
        batch["input_features_mask"] = mask
        counts = [first_tokens, 1]
    else:
        batch.update(feature_attention_mask=mask, enroll_n_frames=torch.tensor([4, 0]))
        counts = [first_tokens + 2, 1]
        config = SimpleNamespace(thinker_config=config)
    flat = torch.arange(sum(counts)).view(-1, 1)
    encode = Mock(return_value=SimpleNamespace(pooler_output=flat) if native else flat)
    model = SimpleNamespace(device="cpu", dtype=torch.float32, get_audio_features=encode, config=config)
    engine.hf_engine = SimpleNamespace(model=model, template=SimpleNamespace(data_collator=lambda rows: batch))
    items = [{"input_ids": [PAD] * count} for count in counts]
    with pytest.raises(ValueError, match="Per-prompt audio pads"):
        engine._audio_embeddings(items[::-1])
    encode.assert_not_called()
    torch.testing.assert_close(engine._audio_embeddings(items), list(flat.split(counts)))


@pytest.fixture
def rollout_engine():
    swift_engine = pytest.importorskip("swift.infer_engine.infer_engine")
    engine = object.__new__(VllmAudioRolloutEngine)
    engine.pad_id = PAD
    engine.tokenizer = SimpleNamespace(pad_token_id=0)
    engine.hf_engine = Mock()
    engine.hf_engine._update_metrics = swift_engine.InferEngine._update_metrics
    engine.hf_engine.template.use_model = False
    engine.hf_engine.template.decode_generate_ids.return_value = ""
    engine.llm = Mock()
    engine.llm.model_config.max_model_len = 32
    modules = {
        "vllm": SimpleNamespace(SamplingParams=SimpleNamespace),
        "vllm.sampling_params": SimpleNamespace(StructuredOutputsParams=SimpleNamespace),
    }
    with patch.dict("sys.modules", modules):
        yield engine


def test_rollout_defaults_use_the_expanded_prompt_length(rollout_engine):
    from swift.infer_engine.protocol import RequestConfig

    engine = rollout_engine
    ids = [1, PAD, PAD, 2]
    engine.hf_engine._batch_encode.side_effect = lambda *args, **kwargs: ([{"input_ids": ids, "template_inputs": None}], None)
    engine._audio_embeddings = Mock(return_value=[torch.zeros(2, 4)])
    completion = SimpleNamespace(token_ids=[], logprobs=[], finish_reason="stop")
    engine.llm.generate.return_value = [SimpleNamespace(prompt_token_ids=ids, outputs=[completion])]
    engine.infer([{}])
    engine.infer([{}], RequestConfig())
    engine.infer([{}], RequestConfig(max_tokens=7))
    engine.infer([{}], RequestConfig(max_tokens=0, repetition_penalty=0.0))
    params = [call.args[1][0] for call in engine.llm.generate.call_args_list]
    assert params[0] == params[1]
    assert params[0].structured_outputs is None
    assert not params[0].detokenize
    assert params[0].seed is None
    assert [param.max_tokens for param in params] == [28, 28, 7, 0]
    assert params[-1].repetition_penalty == 0.0


def test_rollout_keeps_request_sampling_controls_for_each_group(rollout_engine):
    from swift.infer_engine.protocol import RequestConfig

    engine = rollout_engine
    items = [{"input_ids": [token, PAD], "template_inputs": None} for token in (1, 2, 1)]
    engine.hf_engine._batch_encode.return_value = items, None
    engine._audio_embeddings = Mock(return_value=[torch.zeros(1, 4)] * 2)
    completion = SimpleNamespace(token_ids=[], logprobs=[], finish_reason="stop")
    engine.llm.generate.return_value = [
        SimpleNamespace(prompt_token_ids=[1, PAD], outputs=[completion, completion]),
        SimpleNamespace(prompt_token_ids=[2, PAD], outputs=[completion]),
    ]
    config = RequestConfig(seed=0, frequency_penalty=0.4, presence_penalty=-0.5, structured_outputs_regex="yes|no",
                           stop=["END"])
    engine.infer([{}, {}, {}], config)
    params = engine.llm.generate.call_args.args[1]
    assert [param.n for param in params] == [2, 1]
    for param in params:
        assert param.detokenize and param.stop == ["END"]
        assert param.bad_words == ["<|audio_start|>", "<|audio_end|>", "<|audio_pad|>"]
        assert param.structured_outputs.regex == "yes|no"
        assert param.seed == 0
        assert param.frequency_penalty == 0.4
        assert param.presence_penalty == -0.5
    assert params[0].structured_outputs is not params[1].structured_outputs


@pytest.mark.parametrize("early_group", [False, True])
def test_rollout_metrics_follow_request_order_after_grouping(rollout_engine, early_group):
    from swift.infer_engine.protocol import RolloutInferRequest

    engine = rollout_engine
    tokens = (1, 2, 1)
    requests = [RolloutInferRequest(messages=[{"role": "user", "content": str(token)}], audios=["UklGRw=="],
                                   uuid=str(index)) for index, token in enumerate(tokens)]
    engine.hf_engine.template._grpo_audio_cache = _RolloutAudioCache(SimpleNamespace(dither=not early_group))
    engine.hf_engine.template.tokenizer.backend_tokenizer.model.dropout = None
    items = [{"input_ids": [token, PAD], "template_inputs": token} for token in (tokens[:2] if early_group else tokens)]
    engine.hf_engine._batch_encode.return_value = items, None
    engine._audio_embeddings = Mock(return_value=[torch.zeros(1, 4)] * 2)
    engine.tokenizer.convert_ids_to_tokens = str

    def completion(token):
        return SimpleNamespace(token_ids=[token], logprobs=[{token: SimpleNamespace(logprob=-0.5)}], finish_reason="stop")

    engine.llm.generate.return_value = [
        SimpleNamespace(prompt_token_ids=[1, PAD], outputs=[completion(11), completion(13)]),
        SimpleNamespace(prompt_token_ids=[2, PAD], outputs=[completion(12)]),
    ]
    metric = Mock()
    responses = engine.infer(requests, metrics=[metric])
    engine.hf_engine._batch_encode.assert_called_once_with(requests[:2] if early_group else requests, strict=True)
    decoded = engine.hf_engine.template.decode_generate_ids.call_args_list
    assert {call.args[0][0]: call.kwargs["template_inputs"] for call in decoded} == {11: 1, 12: 2, 13: 1}
    assert [response.choices[0].token_ids for response in responses] == [[11], [12], [13]]
    assert [call.args[0] for call in metric.update.call_args_list] == responses


def test_hf_rollout_restores_independent_rows_and_preserves_non_strict_errors():
    template = SimpleNamespace(_grpo_audio_cache=None, feature_extractor=SimpleNamespace(dither=0))
    requests = [SimpleNamespace(messages=[{"role": "user", "content": text}], audios=["UklGRw=="])
                for text in ("first", "second", "first")]
    encoded = [{"template_inputs": ["first"], "input_features": torch.ones(2)}, {"template_inputs": ["second"]}]
    encode = Mock(return_value=(encoded, []))
    engine = SimpleNamespace(template=template, _batch_encode=encode)
    trainer = SimpleNamespace(template=template, engine=engine,
                              _generate_and_score_completions=lambda strict: engine._batch_encode(requests, strict))
    share_hf_rollout_inputs(trainer)
    rows, errors = trainer._generate_and_score_completions(True)
    encode.assert_called_once_with(requests[:2], strict=True)
    assert not errors and [row["template_inputs"][0] for row in rows] == ["first", "second", "first"]
    rows[0]["input_features"].zero_()
    rows[0]["template_inputs"].clear()
    assert rows[2]["input_features"].sum() == 2 and rows[2]["template_inputs"] == ["first"]
    encode.return_value = (encoded, [(1, ValueError("bad audio"))])
    assert trainer._generate_and_score_completions(False) is encode.return_value
    encode.assert_called_with(requests, strict=False)


def test_early_grouping_keeps_non_plain_requests_separate():
    template = SimpleNamespace(_grpo_audio_cache=_RolloutAudioCache(SimpleNamespace(dither=0)))
    request = dict(messages=[{"role": "user", "content": "<audio>"}], audios=["UklGRw=="])
    for extra in (dict(audios=["clip.wav"]), dict(chat_template_kwargs={"mix_wav": "mix.wav"}),
                  dict(data_dict={"audio_augmentation": True}), dict(audios=["UklGRw==", "UklGRw=="])):
        item = SimpleNamespace(**{**request, **extra})
        unique, order = _unique_requests(template, [item, item])
        assert len(unique) == 2 and list(order) == [0, 1]
    template.tokenizer = SimpleNamespace(backend_tokenizer=SimpleNamespace(model=SimpleNamespace(dropout=0.1)))
    item = SimpleNamespace(**request)
    unique, order = _unique_requests(template, [item, item])
    assert len(unique) == 2 and list(order) == [0, 1]


@pytest.mark.parametrize("failure", ["abort", "error", "missing output", "missing logprob"])
def test_rollout_does_not_return_partial_training_samples(rollout_engine, failure):
    engine = rollout_engine
    ids = [1, PAD]
    engine.hf_engine._batch_encode.return_value = [{"input_ids": ids, "template_inputs": None}], None
    engine._audio_embeddings = Mock(return_value=[torch.zeros(1, 4)])
    reason = failure if failure in {"abort", "error"} else "stop"
    tokens = [11] if failure == "missing logprob" else []
    completion = SimpleNamespace(token_ids=tokens, logprobs=[], finish_reason=reason)
    output = SimpleNamespace(prompt_token_ids=ids, outputs=[completion])
    engine.llm.generate.return_value = [] if failure == "missing output" else [output]
    metric = Mock()
    with pytest.raises(RuntimeError, match=failure.split()[-1]):
        engine.infer([{}], metrics=[metric])
    metric.update.assert_not_called()


def test_policy_weights_skip_the_audio_tower_and_unwrap_checkpoint_names():
    model = torch.nn.Module()
    model.thinker = torch.nn.Module()
    model.thinker.audio_tower = torch.nn.Linear(1, 1)
    model.thinker.model = torch.nn.Module()
    model.thinker.model._checkpoint_wrapped_module = torch.nn.Linear(1, 1, bias=False)
    assert [name for name, _ in policy_weights(model)] == ["thinker.model.weight"]


def test_native_policy_maps_only_the_decoder_to_vllm():
    policy = torch.nn.Module()
    policy.model = torch.nn.Module()
    policy.model.audio_tower = torch.nn.Linear(1, 1)
    policy.model.multi_modal_projector = torch.nn.Linear(1, 1)
    policy.model.language_model = torch.nn.Linear(1, 1, bias=False)
    policy.lm_head = torch.nn.Linear(1, 1, bias=False)
    assert list(dict(policy_weights(policy))) == ["thinker.model.weight", "thinker.lm_head.weight"]


def test_weight_sync_checks_coverage_before_resetting_prefix_cache():
    policy = torch.nn.Linear(2, 2)
    decoder = torch.nn.Linear(2, 2)
    decoder.audio_tower = torch.nn.Linear(1, 1)
    events = []

    def load_weights(weights):
        tensors = dict(weights)
        assert torch.equal(tensors["weight"], policy.weight)
        events.append("load")
        return set(tensors)

    decoder.load_weights = load_weights
    engine = object.__new__(VllmAudioRolloutEngine)
    engine.synced_step = None
    engine.llm = SimpleNamespace(
        apply_model=lambda load: [load(decoder)],
        reset_prefix_cache=lambda: events.append("reset") or True,
    )
    assert engine.sync_weights(policy) == 2
    assert events == ["load", "reset"]
    decoder.load_weights = lambda weights: {"weight"}
    for step in (None, 0):
        engine.synced_step = step
        with pytest.raises(ValueError, match="bias"):
            engine.sync_weights(policy)
    assert events == ["load", "reset"]
    decoder.load_weights = load_weights
    engine.llm.reset_prefix_cache = lambda: False
    with pytest.raises(RuntimeError, match="prefix cache reset failed"):
        engine.sync_weights(policy)


@pytest.mark.parametrize("sep, unknown, message", [
    ("1", None, "AMPHION_TSASR_INSERT_SEP"),
    ("0", None, "audio special tokens"),
    ("0", 0, "audio special tokens"),
])
def test_rollout_preflight_preserves_environment_on_failure(monkeypatch, sep, unknown, message):
    monkeypatch.setenv("AMPHION_TSASR_INSERT_SEP", sep)
    monkeypatch.setenv("OPEN_AUDIO_LLM_TARGET_SOT_VLLM", "0")
    monkeypatch.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", "1")
    tokenizer = SimpleNamespace(unk_token_id=unknown, convert_tokens_to_ids=lambda tokens: [1, 2, unknown])
    engine = SimpleNamespace(template=SimpleNamespace(tokenizer=tokenizer))
    with (
        patch("open_audio_llm.integrations.ms_swift.grpo_vllm_rollout.version", return_value="0.32.0"),
        pytest.raises(ValueError, match=message),
    ):
        VllmAudioRolloutEngine(engine, "unused", gpu_memory_utilization=0.1, max_model_len=32, max_num_seqs=1, seed=0)
    assert os.environ["OPEN_AUDIO_LLM_TARGET_SOT_VLLM"] == "0"
    assert os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] == "1"


@pytest.mark.parametrize("fail", [False, True])
def test_rollout_startup_leaves_the_training_allocator_unchanged(monkeypatch, fail):
    config = "expandable_segments:False,max_split_size_mb:256"
    monkeypatch.setenv("PYTORCH_CUDA_ALLOC_CONF", config)
    monkeypatch.setenv("AMPHION_TSASR_INSERT_SEP", "0")
    monkeypatch.setenv("OPEN_AUDIO_LLM_TARGET_SOT_VLLM", "0")
    monkeypatch.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", "1")
    tokenizer = SimpleNamespace(unk_token_id=None, convert_tokens_to_ids=lambda tokens: [1, 2, 3])
    engine = SimpleNamespace(template=SimpleNamespace(tokenizer=tokenizer))
    constructor = Mock(side_effect=RuntimeError("startup") if fail else None)
    allocator = Mock()
    modules = {"vllm": SimpleNamespace(LLM=constructor), "swift.rlhf_trainers.utils": allocator}
    with (
        patch.dict("sys.modules", modules),
        patch("open_audio_llm.integrations.ms_swift.grpo_vllm_rollout.version", return_value="0.32.0"),
        patch("open_audio_llm.integrations.vllm.plugin.register"),
    ):
        options = {"gpu_memory_utilization": 0.1, "max_model_len": 32, "max_num_seqs": 1, "seed": 0}
        if fail:
            with pytest.raises(RuntimeError, match="startup"):
                VllmAudioRolloutEngine(engine, "unused", **options)
        else:
            VllmAudioRolloutEngine(engine, "unused", **options)
    allocator.set_expandable_segments.assert_not_called()
    assert os.environ["PYTORCH_CUDA_ALLOC_CONF"] == config


@pytest.mark.parametrize("temperature", [0.0, 0.001, 2.1, float("nan")])
def test_rollout_rejects_incompatible_temperatures_before_engine_init(temperature):
    trainer = SimpleNamespace(args=SimpleNamespace(temperature=temperature))
    with pytest.raises(ValueError, match="--temperature"):
        install_vllm_rollout(trainer, {"engine": "vllm"})


@pytest.mark.parametrize("seed,rank,temperature", [(42, 0, 0.01), (123, 0, 0.7), (123, 1, 2.0)])
def test_rollout_uses_the_training_seed_per_rank(seed, rank, temperature):
    trainer = SimpleNamespace(
        args=SimpleNamespace(per_device_train_batch_size=2, seed=seed, temperature=temperature),
        accelerator=SimpleNamespace(process_index=rank), model=SimpleNamespace(model_dir="model"),
        engine=object(), _rollout_samples=None,
    )
    with patch("open_audio_llm.integrations.ms_swift.grpo_vllm_rollout.VllmAudioRolloutEngine") as constructor:
        install_vllm_rollout(trainer, {"engine": "vllm"})
    assert constructor.call_args.kwargs["seed"] == seed + rank


def test_rollout_syncs_once_per_step_and_retries_a_failed_sync():
    events = []
    trainer = SimpleNamespace(
        args=SimpleNamespace(per_device_train_batch_size=2, seed=42, temperature=0.7),
        accelerator=SimpleNamespace(process_index=0),
        model=SimpleNamespace(model_dir="model"), engine=object(), state=SimpleNamespace(global_step=0),
        _rollout_samples=lambda inputs: events.append(("rollout", inputs)),
    )

    def sync(model):
        assert model is trainer.model
        events.append(("sync", trainer.state.global_step))
        if len(events) == 4:
            raise RuntimeError("load failed")

    with patch("open_audio_llm.integrations.ms_swift.grpo_vllm_rollout.VllmAudioRolloutEngine") as constructor:
        constructor.return_value = SimpleNamespace(synced_step=None, sync_weights=sync)
        install_vllm_rollout(trainer, {"engine": "vllm"})
    trainer._rollout_samples("first")
    trainer._rollout_samples("repeat")
    trainer.state.global_step = 1
    with pytest.raises(RuntimeError, match="load failed"):
        trainer._rollout_samples("failed")
    trainer._rollout_samples("retry")
    assert events == [
        ("sync", 0), ("rollout", "first"), ("rollout", "repeat"),
        ("sync", 1), ("sync", 1), ("rollout", "retry"),
    ]


@pytest.mark.parametrize("fail", [False, True])
def test_catalog_shuts_down_in_process_vllm_only_after_success(fail):
    from open_audio_llm.integrations.ms_swift.train import CatalogTrainingMixin

    events = []
    core = SimpleNamespace(shutdown=lambda: events.append("shutdown"))
    engine = object.__new__(VllmAudioRolloutEngine)
    engine.llm = SimpleNamespace(llm_engine=SimpleNamespace(engine_core=core))

    class ParentPipeline:
        def train(self, trainer):
            events.append("train")
            if fail:
                raise RuntimeError("rank failed")
            return "finished"

    class Pipeline(CatalogTrainingMixin, ParentPipeline):
        pass

    pipeline = Pipeline()
    pipeline.args = SimpleNamespace(rlhf_type="grpo", _catalog_config={"train": [{}], "rollout": {"engine": "vllm"}})
    trainer = SimpleNamespace(args=SimpleNamespace(deepspeed=None), train_dataset=[], add_callback=lambda callback: None)
    with patch("open_audio_llm.integrations.ms_swift.grpo_vllm_rollout.install_vllm_rollout", return_value=engine):
        if fail:
            with pytest.raises(RuntimeError, match="rank failed"):
                pipeline.train(trainer)
            assert events == ["train"]
        else:
            assert pipeline.train(trainer) == "finished"
            assert events == ["train", "shutdown"]


def test_rollout_worker_can_unpickle_external_plugin_metadata():
    swift_model = pytest.importorskip("swift.model")
    from swift.template import TEMPLATE_MAPPING

    import open_audio_llm.integrations.ms_swift as integration

    plugin = Path(integration.__file__).with_name("register_audio_llm.py")
    with (
        patch.dict(swift_model.MODEL_MAPPING),
        patch.dict(swift_model.MODEL_ARCH_MAPPING),
        patch.dict(TEMPLATE_MAPPING),
    ):
        runpy.run_path(str(plugin))
        metadata = swift_model.MODEL_MAPPING["audio_llm"]
        assert pickle.loads(pickle.dumps(metadata)).loader is metadata.loader


@pytest.mark.skipif(
    not os.environ.get("OAL_TEST_QWEN3_ASR_DIR"),
    reason="requires a local Qwen3-ASR checkpoint and CUDA",
)
def test_vllm_gpu_rollout_reloads_text_weights(monkeypatch):
    from transformers import AutoTokenizer

    from open_audio_llm.audio.target_sot import checkpoint_tensors

    model_dir = os.environ["OAL_TEST_QWEN3_ASR_DIR"]
    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    monkeypatch.setenv("OPEN_AUDIO_LLM_TARGET_SOT_VLLM", "1")
    monkeypatch.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    engine = VllmAudioRolloutEngine(
        SimpleNamespace(template=SimpleNamespace(tokenizer=tokenizer)),
        model_dir, gpu_memory_utilization=0.15, max_model_len=1024,
        max_num_seqs=4, seed=42, external_launcher=False,
    )

    def parameters():
        for name, tensor in checkpoint_tensors(model_dir, "thinker."):
            if name == "model.norm.weight":
                tensor = torch.full_like(tensor, 0.25)
            yield "thinker." + name, tensor

    assert engine.sync_weights(SimpleNamespace(named_parameters=parameters)) > 0
    assert engine.llm.apply_model(lambda decoder: decoder.language_model.model.norm.weight[0].item()) == [0.25]


@pytest.mark.skipif(
    not os.environ.get("OAL_TEST_QWEN3_ASR_HF_DIR"),
    reason="requires a native Transformers Qwen3-ASR checkpoint and CUDA",
)
def test_native_policy_training_and_rollout_share_audio_and_weights(monkeypatch, tmp_path):
    import numpy as np
    from accelerate.utils.other import get_free_port

    monkeypatch.setenv("OPEN_AUDIO_LLM_TARGET_SOT_VLLM", "1")
    monkeypatch.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    if "RANK" not in os.environ:
        monkeypatch.setenv("MASTER_ADDR", "127.0.0.1")
        monkeypatch.setenv("MASTER_PORT", str(get_free_port()))
        monkeypatch.setenv("WORLD_SIZE", "1")
        monkeypatch.setenv("LOCAL_RANK", "0")
        monkeypatch.setenv("RANK", "0")

    from swift.model import get_model_processor
    from swift.rlhf_trainers import GRPOConfig, GRPOTrainer
    from swift.template import get_template
    from swift.utils import to_device

    from open_audio_llm.integrations.ms_swift import register_qwen3_asr
    from open_audio_llm.integrations.ms_swift.grpo_prompts import prepare_grpo_prompt

    model_dir = os.environ["OAL_TEST_QWEN3_ASR_HF_DIR"]
    assert register_qwen3_asr.NATIVE_ASR
    model, processor = get_model_processor(
        model_dir, model_type="amphion_asr_1.7b", torch_dtype=torch.bfloat16,
        device_map="cuda:0", attn_impl="sdpa", use_hf=True,
    )
    template = get_template(processor)
    template.set_mode("train")
    item = template.encode({
        "messages": [
            {"role": "user", "content": "<audio>"},
            {"role": "assistant", "content": "language None<asr_text>"},
        ],
        "audios": [np.zeros(112 * 160, dtype=np.float32)],
    })
    batch = to_device(template.data_collator([dict(item)]), model.device)
    assert batch["input_features_mask"].sum().item() == 112
    assert batch["input_features"].shape[-1] == 200
    assert batch["input_features"].dtype == model.dtype
    model.train()
    output = model(**batch, use_cache=False)
    output.loss.backward()
    weight = model.model.language_model.norm.weight
    gradient = weight.grad
    assert torch.isfinite(gradient).all() and gradient.abs().sum() > 0
    request = prepare_grpo_prompt({
        "messages": [{"role": "user", "content": "<audio>"}],
        "audios": [np.zeros(112 * 160, dtype=np.float32)],
    }, sampling_rate=16000)
    trainer = GRPOTrainer(
        model=model, template=template, train_dataset=[request], reward_funcs=["format"],
        args=GRPOConfig(
            output_dir=str(tmp_path), report_to="none", check_model=False, bf16=True, beta=0.0,
            per_device_train_batch_size=2, num_generations=2, max_completion_length=1, temperature=0.7,
        ),
    )
    engine = install_vllm_rollout(trainer, {"engine": "vllm", "gpu_memory_utilization": 0.15, "max_model_len": 1024})
    (embedding,) = engine._audio_embeddings([item])
    torch.testing.assert_close(embedding, output.audio_hidden_states.detach())

    def decoder_weight():
        return engine.llm.apply_model(lambda decoder: decoder.language_model.model.norm.weight.detach().clone())[0]

    before = weight.detach().clone()
    with patch.object(engine, "sync_weights", wraps=engine.sync_weights) as sync:
        trainer._rollout_samples([request, request])
        assert torch.equal(decoder_weight(), before)
        trainer._rollout_samples([request, request])
        sync.assert_called_once_with(model)
        optimizer = torch.optim.SGD([weight], lr=0.03125 / gradient.abs().max().item())
        optimizer.step()
        model.zero_grad(set_to_none=True)
        assert not torch.equal(weight, before)
        trainer.state.global_step += 1
        samples = trainer._rollout_samples([request, request])
        assert sync.call_count == 2
        assert torch.equal(decoder_weight(), weight)
    assert len(samples) == 2
    for sample in samples:
        assert len(sample.response_token_ids) == len(sample.rollout_logprobs[0]) == 1
    responses = engine.infer([request, request], trainer.request_config)
    assert len(responses) == 2
    prompt = item["input_ids"][:next(index for index, label in enumerate(item["labels"]) if label != -100)]
    for response in responses:
        assert response.prompt_token_ids == prompt
        assert response.usage.prompt_tokens == len(prompt)
        choice = response.choices[0]
        assert len(choice.token_ids) == len(choice.logprobs["content"]) == 1
