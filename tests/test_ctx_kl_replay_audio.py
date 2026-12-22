from pathlib import Path
from types import SimpleNamespace

import pytest
import torch


@pytest.fixture
def trainer(monkeypatch):
    pytest.importorskip("qwen_asr")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "runs/ts-overlap-20261119/scripts"))
    import ctx_kl_train

    return ctx_kl_train


def make_model(text_layers=1):
    from qwen_asr.core.transformers_backend.configuration_qwen3_asr import Qwen3ASRThinkerConfig
    from qwen_asr.core.transformers_backend.modeling_qwen3_asr import Qwen3ASRThinkerForConditionalGeneration
    from open_audio_llm.tsasr.sep_token import (
        AudioSepToken, _patch_get_audio_features, _patch_hf_encoder_forward, _patch_thinker_forward,
    )

    config = Qwen3ASRThinkerConfig(
        audio_config=dict(d_model=32, encoder_layers=2, encoder_attention_heads=4, encoder_ffn_dim=64,
                          output_dim=16, downsample_hidden_size=8, n_window=50),
        text_config=dict(hidden_size=16, intermediate_size=32, num_hidden_layers=text_layers, num_attention_heads=2,
                         num_key_value_heads=2, head_dim=8, vocab_size=32, rope_scaling={"rope_type": "default"}),
        audio_token_id=27,
    )
    config.audio_config._attn_implementation = "sdpa"
    thinker = Qwen3ASRThinkerForConditionalGeneration(config)
    thinker.audio_tower.add_module("sep_token", AudioSepToken(config.audio_config.d_model))
    _patch_hf_encoder_forward(thinker.audio_tower)
    _patch_get_audio_features(thinker)
    _patch_thinker_forward(thinker)
    thinker.audio_tower.requires_grad_(False)
    model = torch.nn.Module()
    model.thinker = thinker
    model.forward = thinker.forward
    return model.train()


def make_batch():
    return {
        "input_features": torch.randn(2, 128, 24),
        "feature_attention_mask": torch.arange(24)[None, :] < torch.tensor([[16], [24]]),
        "enroll_n_frames": torch.tensor([0, 8]),
        "input_ids": torch.tensor([[1, 27, 27, 2, 3, 4, 0, 0], [1, 27, 27, 27, 27, 2, 3, 5]]),
        "attention_mask": torch.tensor([[1, 1, 1, 1, 1, 1, 0, 0], [1, 1, 1, 1, 1, 1, 1, 1]]),
        "labels": torch.tensor([[-100, -100, -100, -100, 3, 4, -100, -100], [-100] * 6 + [3, 5]]),
    }


def test_grpo_completion_logits_with_sep_keep_projection_and_decoder_gradients():
    pytest.importorskip("qwen_asr")
    from trl.trainer.utils import selective_log_softmax

    from open_audio_llm.integrations.ms_swift.grpo_shared_prefix import _completion_logps

    torch.manual_seed(15)
    model = make_model()
    model.thinker.audio_tower.proj2.requires_grad_(True)
    inputs = make_batch()
    mask = inputs.pop("labels")[:, -4:] != -100
    tokens = inputs["input_ids"][:, -4:]
    expected = selective_log_softmax(model(**inputs, use_cache=False).logits[:, -5:-1] / 0.7, tokens)
    expected[mask].sum().backward()
    gradients = {name: param.grad.clone() for name, param in model.named_parameters() if param.requires_grad}
    model.zero_grad()
    actual, _ = _completion_logps(model, inputs, mask, 0.7)
    torch.testing.assert_close(actual, expected.masked_fill(~mask, 0))
    actual.sum().backward()
    for name, param in model.named_parameters():
        if param.requires_grad:
            torch.testing.assert_close(param.grad, gradients[name])
    assert model(**inputs, use_cache=False).logits.shape[:2] == inputs["input_ids"].shape


def test_grpo_retained_decoder_layers_match_checkpointed_backward():
    pytest.importorskip("qwen_asr")
    from open_audio_llm.integrations.ms_swift.grpo_shared_prefix import _completion_logps, _retain_decoder_activations

    torch.manual_seed(15)
    model = make_model(text_layers=3)
    model.thinker.audio_tower.proj2.requires_grad_(True)
    model.thinker.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": True})
    inputs = make_batch()
    mask = inputs.pop("labels")[:, -4:] != -100
    expected, _ = _completion_logps(model, inputs, mask, 0.7)
    expected.sum().backward()
    gradients = {name: param.grad.clone() for name, param in model.named_parameters() if param.requires_grad}
    model.zero_grad()
    layers = model.thinker.model.layers
    with _retain_decoder_activations(model, inputs["input_ids"].numel(), 33) as retained:
        assert retained == 2
        assert [layer.gradient_checkpointing for layer in layers] == [True, False, False]
        actual, _ = _completion_logps(model, inputs, mask, 0.7)
    assert all(layer.gradient_checkpointing for layer in layers)
    torch.testing.assert_close(actual, expected)
    actual.sum().backward()
    for name, param in model.named_parameters():
        if param.requires_grad:
            torch.testing.assert_close(param.grad, gradients[name])


def test_grpo_retention_restores_mixed_flags_after_error():
    pytest.importorskip("qwen_asr")
    from open_audio_llm.integrations.ms_swift.grpo_shared_prefix import _retain_decoder_activations

    model = make_model(text_layers=2)
    layers = model.thinker.model.layers
    layers[1].gradient_checkpointing = True
    wrapped = SimpleNamespace(module=model)
    with torch.no_grad(), _retain_decoder_activations(wrapped, 16, 32) as retained:
        assert retained == 0 and layers[1].gradient_checkpointing
    with _retain_decoder_activations(wrapped, 33, 32) as retained:
        assert retained == 0 and layers[1].gradient_checkpointing
    with pytest.raises(RuntimeError, match="interrupted"), _retain_decoder_activations(wrapped, 16, 100) as retained:
        assert retained == 1 and not layers[1].gradient_checkpointing
        raise RuntimeError("interrupted")
    assert [layer.gradient_checkpointing for layer in layers] == [False, True]


def test_grpo_cached_decode_matches_full_prefix_with_left_padding_and_sep():
    pytest.importorskip("qwen_asr")
    from open_audio_llm.integrations.ms_swift.register_qwen3_asr import Qwen3ASRTemplate
    from open_audio_llm.tsasr.sep_token import _patch_prepare_inputs

    torch.manual_seed(12)
    thinker = make_model().thinker.eval()
    _patch_prepare_inputs(thinker)
    model = SimpleNamespace(dtype=thinker.dtype, thinker=thinker, generate=thinker.generate)
    template = object.__new__(Qwen3ASRTemplate)
    inputs = make_batch()
    del inputs["labels"]
    for key in ("input_ids", "attention_mask"):
        inputs[key][0] = inputs[key][0].roll(2)
    options = dict(use_cache=False, max_new_tokens=4, do_sample=False, suppress_tokens=[27],
                   return_dict_in_generate=True, output_logits=True, pad_token_id=0, eos_token_id=None)
    full = template.generate(model, **inputs, **options)
    template._grpo_kv_cache = True
    widths = []

    def record_width(module, args, kwargs):
        widths.append(kwargs["inputs_embeds"].shape[1])

    with thinker.model.register_forward_pre_hook(record_width, with_kwargs=True):
        cached = template.generate(model, **inputs, **options)
    assert widths == [8, 1, 1, 1]
    assert torch.equal(full.sequences, cached.sequences)
    torch.testing.assert_close(torch.stack(full.logits), torch.stack(cached.logits))


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_fixed_decode_matches_fresh_dynamic_cache_after_training_update(device):
    pytest.importorskip("qwen_asr")
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA graph test requires a GPU")
    from open_audio_llm.integrations.ms_swift.grpo_decode import DecodeGraph
    from open_audio_llm.integrations.ms_swift.register_qwen3_asr import Qwen3ASRTemplate
    from open_audio_llm.tsasr.sep_token import _patch_prepare_inputs

    torch.manual_seed(12)
    thinker = make_model().thinker.eval().to(device)
    thinker.model.config._attn_implementation = "sdpa"
    _patch_prepare_inputs(thinker)
    model = SimpleNamespace(dtype=thinker.dtype, thinker=thinker, generate=thinker.generate)
    template = object.__new__(Qwen3ASRTemplate)
    template._grpo_kv_cache = True
    graph = DecodeGraph(20)
    inputs = {key: value.to(device) for key, value in make_batch().items() if key != "labels"}
    for key in ("input_ids", "attention_mask"):
        inputs[key][0] = inputs[key][0].roll(2)
    options = dict(max_new_tokens=4, do_sample=False, suppress_tokens=[27],
                   return_dict_in_generate=True, output_logits=True, pad_token_id=0, eos_token_id=None)
    original = thinker.model.forward
    base = inputs.copy()
    projection = thinker.model.layers[0].mlp.down_proj
    for iteration, padding in enumerate((0, 2, 0, 0)):
        if iteration == 3:
            projection.weight = torch.nn.Parameter(projection.weight.detach().clone())
        with torch.no_grad():
            projection.weight.add_(0.01)
        for key in ("input_ids", "attention_mask"):
            inputs[key] = torch.nn.functional.pad(base[key], (padding, 0))
        template._grpo_decode_graph = None
        expected = template.generate(model, **inputs, **options)
        template._grpo_decode_graph = graph
        actual = template.generate(model, **inputs, **options)
        assert graph.signature is not None and thinker.model.forward == original
        assert torch.equal(expected.sequences, actual.sequences)
        torch.testing.assert_close(torch.stack(actual.logits), torch.stack(expected.logits), atol=1e-5, rtol=1e-4)
    if device == "cuda":
        assert graph.graph is not None
    template._grpo_decode_graph = DecodeGraph(8)
    uncaptured = template.generate(model, **inputs, **options)
    assert template._grpo_decode_graph.signature is None
    assert torch.equal(uncaptured.sequences, expected.sequences)


@pytest.mark.parametrize("batched", [False, True])
def test_replay_reuses_only_audio_and_preserves_gradients(trainer, batched):
    from open_audio_llm.integrations.ms_swift.audio_batching import enable_batched_audio

    torch.manual_seed(12)
    model = make_model()
    teacher = make_model().eval().requires_grad_(False)
    tower = model.thinker.audio_tower
    teacher.thinker.audio_tower.load_state_dict(tower.state_dict())
    if batched:
        enable_batched_audio(model)
        enable_batched_audio(teacher)
    batch = make_batch()
    expected = trainer.decision_kl(model, teacher, batch, language=3)
    expected.sum().backward()
    gradients = {name: param.grad.clone() for name, param in model.named_parameters() if param.requires_grad}
    model.zero_grad(set_to_none=True)

    assert trainer.configure_replay_audio(model, teacher)
    assert model.thinker.model.training and not tower.training
    student_calls, teacher_calls = [], []
    tower.register_forward_hook(lambda module, args, output: student_calls.append(output.last_hidden_state.requires_grad))
    teacher.thinker.audio_tower.register_forward_hook(lambda module, args, output: teacher_calls.append(1))
    actual = trainer.decision_kl(model, teacher, batch, language=3, share_audio=True)
    actual.sum().backward()
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    for name, param in model.named_parameters():
        if param.requires_grad:
            torch.testing.assert_close(param.grad, gradients[name], rtol=0, atol=0)
    assert not student_calls
    calls = 1 if batched else 2
    assert len(teacher_calls) == calls
    changed = trainer.decision_kl(model, teacher, make_batch(), language=3, share_audio=True)
    assert len(teacher_calls) == calls * 2 and not torch.equal(changed, actual)
    model(**batch, use_cache=False).loss.backward()
    assert student_calls == [False] * calls


@pytest.mark.parametrize("share_audio", [False, True])
def test_serial_replay_targets_match_supervised_tokens(trainer, share_audio):
    model = make_model()
    teacher = make_model().eval().requires_grad_(False)
    if share_audio:
        teacher.thinker.audio_tower.load_state_dict(model.thinker.audio_tower.state_dict())
    assert trainer.configure_replay_audio(model, teacher) is share_audio
    batch = make_batch()
    mask = batch["labels"][:, 1:] != -100
    inputs, logits, (coords, decisions, sizes) = trainer.replay_targets(model, teacher, batch, 3, share_audio, None)
    assert "labels" not in inputs
    torch.testing.assert_close(logits, teacher(**batch, use_cache=False).logits[:, :-1][mask], rtol=0, atol=0)
    assert coords.tolist() == mask.nonzero().T.tolist()
    assert decisions.tolist() == [1, 3] and sizes.tolist() == [2, 2]
    student = model(**inputs, use_cache=False).logits
    torch.testing.assert_close(student, model(**batch, use_cache=False).logits, rtol=0, atol=0)
    assert student.requires_grad and not logits.requires_grad


def test_replay_requires_matching_deterministic_frozen_towers(trainer):
    model = make_model()
    teacher = make_model().eval().requires_grad_(False)
    tower = model.thinker.audio_tower
    teacher.thinker.audio_tower.load_state_dict(tower.state_dict())
    tower.sep_token.requires_grad_(True)
    assert not trainer.configure_replay_audio(model, teacher) and tower.training
    trainer.decision_kl(model, teacher, make_batch(), language=3).sum().backward()
    assert tower.sep_token.weight.grad is not None
    tower.requires_grad_(False)
    tower.config.attention_dropout = 0.1
    assert not trainer.configure_replay_audio(model, teacher) and tower.training
    tower.config.attention_dropout = 0.0
    teacher.thinker.audio_tower.sep_token.weight.add_(1)
    assert not trainer.configure_replay_audio(model, teacher) and not tower.training


def test_replay_keeps_custom_audio_inputs_on_the_native_path(trainer):
    batch = make_batch()
    for inputs in (dict(batch, enrollment_lengths=[[8, 8], [8, 8]]),
                   dict(batch, inputs_embeds=torch.randn(2, 8, 16)),
                   dict(batch, input_features=batch["input_features"].clone().requires_grad_())):
        teacher_inputs, student_inputs = trainer.replay_inputs(None, None, inputs, share_audio=True)
        assert teacher_inputs is inputs and student_inputs is inputs


def test_frozen_audio_preserves_native_convolution_shapes(trainer):
    from open_audio_llm.integrations.ms_swift.audio_batching import FrozenAudioGraphs, _conv_utterance
    from open_audio_llm.tsasr.sep_token import conv_pack_features, expand_enroll_mix_lens, stitch_sep_between_segments

    model = make_model()
    with pytest.raises(ValueError, match="eval mode"):
        FrozenAudioGraphs(model.thinker.audio_tower)
    tower = model.thinker.audio_tower.eval()
    assert trainer.frozen_audio_graphs(model, model, True) is None
    for length, enroll in ((37, 0), (60, 15), (240, 15), (315, 202), (100, 100), (32, 40)):
        features = torch.randn(128, length)
        segments, groups = expand_enroll_mix_lens(torch.tensor([length]), enroll)
        hidden, sizes = conv_pack_features(tower, features, segments)
        expected, _ = stitch_sep_between_segments(hidden, sizes, groups, tower.sep_token.weight)
        torch.testing.assert_close(_conv_utterance(tower, features, enroll), expected, rtol=0, atol=0)


def test_replay_positions_preserve_shifted_logits_and_decisions(trainer):
    labels = torch.tensor([[-100, 3, -100, 4, 5], [3, 6, -100, -100, -100]])
    (rows, cols), decisions, sizes = trainer.replay_positions(labels, 3, "cpu")
    logits = torch.randn(2, 6, 7, requires_grad=True)
    selected = logits[rows, cols]
    expected = logits[:, :-1][labels != -100]
    torch.testing.assert_close(selected, expected)
    torch.testing.assert_close(selected[decisions], expected[[1, 4]])
    assert sizes.tolist() == [3, 2]
    with pytest.raises(AssertionError, match="presence-decision"):
        trainer.replay_positions(labels[:, :3], 3, "cpu")
    with pytest.raises(AssertionError, match="language"):
        trainer.replay_positions(labels, 4, "cpu")


def test_replay_mask_preserves_padding_and_causality(trainer):
    model = make_model()
    batch = make_batch()
    mask = batch["attention_mask"]
    prepared = trainer.prepare_sdpa_mask(model.thinker, batch, mask)
    assert prepared["attention_mask"].shape == (2, 1, 8, 8)
    assert not prepared["attention_mask"][0, 0, :, 6:].any()
    assert not prepared["attention_mask"].triu(1).any()
    expected = model(**batch, use_cache=False).logits
    actual = model(**prepared, use_cache=False).logits
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    plain = dict(batch, attention_mask=torch.ones_like(mask))
    fast = trainer.prepare_sdpa_mask(model.thinker, plain, plain["attention_mask"])
    assert fast["attention_mask"] is plain["attention_mask"]
    assert fast["cache_position"].tolist() == list(range(mask.shape[-1]))
    torch.testing.assert_close(model(**fast, use_cache=False).logits, model(**plain, use_cache=False).logits,
                               atol=0, rtol=0)
    assert trainer.prepare_sdpa_mask(model.thinker, prepared, mask) is prepared


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Overlapping audio and CE requires a GPU")
def test_overlapped_replay_audio_matches_serial_ce_and_replay(trainer, monkeypatch):
    model = make_model().cuda().bfloat16().train()
    teacher = make_model().cuda().bfloat16().eval().requires_grad_(False)
    teacher.thinker.audio_tower.load_state_dict(model.thinker.audio_tower.state_dict())
    graphs = trainer.frozen_audio_graphs(model, teacher, trainer.configure_replay_audio(model, teacher))
    graphs.max_graphs = 4
    overlap = trainer.ReplayOverlap(teacher, 3, "cuda")
    batch = make_batch()
    for key in ("input_ids", "attention_mask", "labels"):
        batch[key] = batch[key].cuda()
    batch["input_features"] = batch["input_features"].cuda().bfloat16()
    replay = dict(batch, input_features=torch.randn_like(batch["input_features"]), labels=batch["labels"].cpu())
    with torch.autocast("cuda", dtype=torch.bfloat16):
        graphs.prewarm()
    expected, empty = trainer.backward_ce(model, batch, graphs, 2)
    assert empty is None
    gradients = [param.grad for param in model.parameters() if param.requires_grad]
    model.zero_grad(set_to_none=True)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        original = trainer.replay_targets(model, teacher, replay, 3, True, graphs)
    with overlap.executor:
        actual, prefetched = trainer.backward_ce(model, batch, graphs, 2, replay, overlap)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        trainer.graph_features(batch, graphs)
        monkeypatch.setattr(trainer, "graph_features", lambda *_: pytest.fail("duplicate replay encode"))
        monkeypatch.setattr(teacher, "forward", lambda **_: pytest.fail("duplicate teacher forward"))
        reused = trainer.replay_targets(model, teacher, replay, 3, True, graphs, prefetched)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close([param.grad for param in model.parameters() if param.requires_grad], gradients,
                               rtol=0, atol=0)
    torch.testing.assert_close(reused, original, rtol=0, atol=0)
    assert not reused[1].requires_grad
    assert reused[0]["inputs_embeds"].requires_grad


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA graph replay requires a GPU")
def test_prewarmed_graphs_share_input_and_isolate_mixed_lengths(trainer):
    model = make_model().cuda().bfloat16().eval().requires_grad_(False)
    graphs = trainer.frozen_audio_graphs(model, model, True)
    graphs.max_graphs = 4
    with torch.autocast("cuda", dtype=torch.bfloat16):
        graphs.prewarm()
        assert set(graphs.graphs) == {1, 2, 3, 4}
        assert len({static.data_ptr() for _, static, _ in graphs.graphs.values()}) == 1
        features = torch.randn(4, 128, 48, device="cuda", dtype=torch.bfloat16)
        lengths = [16, 24, 16, 48]
        enrolls = [0, 8, 0, 0]
        expected = model.thinker.get_audio_features(features, audio_feature_lengths=torch.tensor(lengths),
                                                    enroll_n_frames=enrolls)
        actual = graphs(features, lengths, enrolls)
        graphs(features.flip(0), lengths, enrolls)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA graph replay requires a GPU")
def test_frozen_graph_replay_preserves_gradients_and_isolates_equal_lengths(trainer, monkeypatch):
    model = make_model().cuda().bfloat16()
    teacher = make_model().cuda().bfloat16().eval().requires_grad_(False)
    teacher.thinker.audio_tower.load_state_dict(model.thinker.audio_tower.state_dict())
    assert trainer.configure_replay_audio(model, teacher)
    graphs = trainer.frozen_audio_graphs(model, teacher, True)
    assert graphs is not None
    graphs.max_graphs = 1
    batch = {key: value.cuda() for key, value in make_batch().items()}
    batch["input_features"] = batch["input_features"].bfloat16()
    host = dict(batch, feature_attention_mask=batch["feature_attention_mask"].cpu(),
                enroll_n_frames=batch["enroll_n_frames"].cpu())
    with torch.autocast("cuda", dtype=torch.bfloat16):
        expected = trainer.decision_kl(model, teacher, batch, 3, True)
        expected_ce = model(**batch, use_cache=False).loss
        trainer.graph_features(host, graphs)
        with monkeypatch.context() as patch:
            patch.setattr(torch.cuda, "synchronize", lambda: pytest.fail("device-wide sync on capture"))
            patch.setattr(torch.cuda, "empty_cache", lambda: pytest.fail("allocator flush on capture"))
            actual = trainer.decision_kl(model, teacher, host, 3, True, graphs)
        prepared = trainer.prepare_sdpa_mask(model.thinker, host, host["attention_mask"].cpu())
        actual_ce = model(**trainer.ce_inputs(model, prepared, graphs), use_cache=False).loss
        plain = dict(host, attention_mask=torch.ones_like(host["attention_mask"]))
        fast = trainer.prepare_sdpa_mask(model.thinker, plain, plain["attention_mask"].cpu())
        assert fast["cache_position"].device.type == fast["attention_mask"].device.type == "cpu"
        torch.testing.assert_close(model(**fast, use_cache=False).loss, model(**plain, use_cache=False).loss,
                                   rtol=0, atol=0)
        assert len(graphs.graphs) == 1
        features = torch.randn(3, 128, 16, device="cuda", dtype=torch.bfloat16)
        reference = teacher.thinker.get_audio_features(features, audio_feature_lengths=torch.tensor([16] * 3),
                                                       enroll_n_frames=[0] * 3)
        torch.cuda.set_sync_debug_mode("error")
        try:
            repeated = graphs(features, [16] * 3, [0] * 3)
        finally:
            torch.cuda.set_sync_debug_mode("default")
    torch.testing.assert_close(repeated, reference, rtol=0, atol=0)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(actual_ce, expected_ce, rtol=0, atol=0)
    params = [param for param in model.parameters() if param.requires_grad]
    expected_grads = torch.autograd.grad(expected.sum() + expected_ce, params)
    actual_grads = torch.autograd.grad(actual.sum() + actual_ce, params)
    torch.testing.assert_close(actual_grads, expected_grads, rtol=0, atol=0)
