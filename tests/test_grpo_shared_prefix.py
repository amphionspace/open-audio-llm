from collections import defaultdict
from copy import deepcopy
from types import SimpleNamespace

import pytest
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM
from trl.trainer.utils import selective_log_softmax

from open_audio_llm.integrations.ms_swift.grpo_shared_prefix import (
    _completion_logps,
    _matching_audio,
    _supports_completion_logits,
    install_efficient_logps,
    pack_shared_prefix,
    shared_prefix_logps,
)

PAD = 0


def tiny_model():
    torch.manual_seed(0)
    config = Qwen3Config(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                         num_attention_heads=4, num_key_value_heads=2, head_dim=8, max_position_embeddings=128)
    config._attn_implementation = "sdpa"
    return Qwen3ForCausalLM(config).float().eval()


def batch(prompt, completions):
    """ms-swift's layout: one shared prompt, right-padded completions, logits_to_keep = longest completion."""
    keep = max(len(c) for c in completions)
    ids = torch.full((len(completions), len(prompt) + keep), PAD)
    mask = torch.zeros_like(ids)
    for row, completion in enumerate(completions):
        ids[row, :len(prompt) + len(completion)] = torch.tensor(prompt + completion)
        mask[row, :len(prompt) + len(completion)] = 1
    return {"input_ids": ids, "attention_mask": mask}, keep


def separate_logps(model, inputs, keep, temperature):
    """ms-swift's own path (_get_logps_via_local_forward), one padded batch."""
    logits = model(**inputs).logits[:, -(keep + 1):-1, :] / temperature
    return selective_log_softmax(logits, inputs["input_ids"][:, -keep:])


def test_packed_scores_equal_separate_scores_and_gradients():
    model = tiny_model()
    inputs, keep = batch([5, 6, 7, 8, 9, 10], [[11, 12, 13], [14], [15, 16, 17, 18], [19, 20]])
    mask = inputs["attention_mask"][:, -keep:].bool()
    reference = separate_logps(model, inputs, keep, 0.7)
    (reference * mask).sum().backward()
    reference_grad = {n: p.grad.clone() for n, p in model.named_parameters()}
    model.zero_grad()

    packed = pack_shared_prefix(inputs, keep, torch.float32)
    assert packed is not None
    assert packed[0]["input_ids"].shape == (1, 6 + 3 + 1 + 4 + 2)
    logps, _ = shared_prefix_logps(model, *packed, keep, 0.7)
    assert torch.allclose(logps[mask], reference[mask], atol=1e-5)
    assert (logps[~mask] == 0).all()
    (logps * mask).sum().backward()
    for name, param in model.named_parameters():
        assert torch.allclose(param.grad, reference_grad[name], atol=1e-5), name


def test_rows_that_differ_fall_back():
    inputs, keep = batch([5, 6, 7], [[11, 12], [13]])
    inputs["input_ids"][1, 0] = 9  # another prompt
    assert pack_shared_prefix(inputs, keep, torch.float32) is None

    inputs, keep = batch([5, 6, 7], [[11, 12], [13]])
    inputs["input_features"] = torch.stack([torch.zeros(4, 3), torch.ones(4, 3)])  # another clip
    assert pack_shared_prefix(inputs, keep, torch.float32) is None

    inputs, keep = batch([5, 6, 7], [[11, 12], [13]])
    inputs["pixel_values"] = torch.zeros(2, 3)  # an input whose batching is unknown here
    assert pack_shared_prefix(inputs, keep, torch.float32) is None


def test_completion_projection_limits_legacy_deepspeed_to_zero_one():
    legacy = type("Qwen3ASRForConditionalGeneration", (), {
        "__module__": "qwen_asr.core.transformers_backend.modeling_qwen3_asr",
    })()
    state = SimpleNamespace(deepspeed_plugin=None)
    trainer = SimpleNamespace(args=SimpleNamespace(deepspeed=True), accelerator=SimpleNamespace(state=state))
    wrapped = SimpleNamespace(module=legacy)
    inputs = {"feature_attention_mask": torch.ones(2, 4)}
    assert not _supports_completion_logits(trainer, wrapped, inputs)
    state.deepspeed_plugin = SimpleNamespace(zero_stage=1)
    assert _supports_completion_logits(trainer, wrapped, inputs)
    assert not _supports_completion_logits(trainer, wrapped, {})
    assert not _supports_completion_logits(trainer, tiny_model(), inputs)
    for stage in (2, 3):
        state.deepspeed_plugin.zero_stage = stage
        assert not _supports_completion_logits(trainer, wrapped, inputs)
    trainer.args.deepspeed = None
    assert _supports_completion_logits(trainer, legacy, inputs)


def test_completion_projection_preserves_scores_entropy_and_gradients():
    model = tiny_model()
    inputs, keep = batch([5, 6, 7], [[11, 12, 13, 14], [15], [16, 17, 18]])
    mask = inputs["attention_mask"][:, -keep:].bool()
    mask[0, :2] = False
    mask[1, :] = False
    mask[2, 1] = False

    def entropy(logits):
        return -(logits.log_softmax(-1) * logits.softmax(-1)).sum(-1)

    expected = separate_logps(model, inputs, keep, 0.7)
    expected_entropy = entropy(model(**inputs).logits[:, -keep - 1:-1] / 0.7)
    expected[mask].sum().backward()
    gradients = {name: param.grad.clone() for name, param in model.named_parameters()}
    model.zero_grad()
    projected = []
    with model.lm_head.register_forward_hook(lambda module, args, output: projected.append(output.shape)):
        actual, entropies = _completion_logps(model, inputs, mask, 0.7, entropy)
    assert projected == [(1, int(mask.sum()), model.config.vocab_size)]
    torch.testing.assert_close(actual, expected.masked_fill(~mask, 0))
    torch.testing.assert_close(entropies, expected_entropy.masked_fill(~mask, 0))
    actual.sum().backward()
    for name, param in model.named_parameters():
        torch.testing.assert_close(param.grad, gradients[name])
    assert _completion_logps(model, inputs, torch.zeros_like(mask), 0.7) is None
    assert model(**inputs).logits.shape[:2] == inputs["input_ids"].shape


def test_per_row_audio_inputs_are_sent_once():
    inputs, keep = batch([5, 6, 7], [[11, 12], [13]])
    inputs["input_features"] = torch.ones(2, 4, 3)
    inputs["feature_attention_mask"] = torch.ones(2, 3, dtype=torch.long)
    inputs["enroll_n_frames"] = torch.tensor([2, 2])
    inputs["use_cache"] = False  # ms-swift writes this into the shared dict
    packed, predictor, tokens, lens = pack_shared_prefix(inputs, keep, torch.float32)
    assert packed["input_features"].shape == (1, 4, 3)
    assert packed["enroll_n_frames"].tolist() == [2]
    assert "use_cache" not in packed
    assert packed["position_ids"].tolist() == [[0, 1, 2, 3, 4, 3]]
    assert predictor.tolist() == [2, 3, 2]
    assert tokens.tolist() == [11, 12, 13] and lens.tolist() == [2, 1]
    allowed = packed["attention_mask"][0, 0] == 0
    assert allowed.tolist() == [
        [True, False, False, False, False, False],
        [True, True, False, False, False, False],
        [True, True, True, False, False, False],
        [True, True, True, True, False, False],
        [True, True, True, True, True, False],
        [True, True, True, False, False, True],  # the second completion does not see the first
    ]


def test_left_padded_prompts_fall_back():
    inputs, keep = batch([5, 6, 7], [[11, 12], [13]])
    inputs["attention_mask"][:, 0] = 0
    assert pack_shared_prefix(inputs, keep, torch.float32) is None


@pytest.fixture
def native_audio_batch():
    pytest.importorskip("transformers", minversion="5.19.0")
    from transformers import Qwen3ASRConfig, Qwen3ASRForConditionalGeneration

    torch.manual_seed(0)
    config = Qwen3ASRConfig(
        audio_config=dict(encoder_layers=1, d_model=16, encoder_attention_heads=2, encoder_ffn_dim=32,
                          output_dim=16, downsample_hidden_size=8),
        text_config=dict(vocab_size=32, hidden_size=16, intermediate_size=32, num_hidden_layers=1,
                         num_attention_heads=2, num_key_value_heads=2, head_dim=8),
        audio_token_id=30,
    )
    model = Qwen3ASRForConditionalGeneration(config).train()
    model.model.audio_tower.requires_grad_(False)
    model.model.multi_modal_projector.requires_grad_(False)
    ids = torch.tensor([[1, 30, 30, 2, 3, 4], [1, 30, 30, 2, 5, 6], [1, 30, 30, 30, 7, 8], [1, 30, 30, 30, 9, 10]])
    inputs = dict(input_ids=ids, attention_mask=torch.ones_like(ids),
                  input_features=torch.randn(2, 128, 100).repeat_interleave(2, 0),
                  input_features_mask=torch.arange(100)[None] < torch.tensor([15, 15, 23, 23])[:, None])
    return model, inputs


def test_reference_audio_preserves_logits_and_trainable_gradients(native_audio_batch):
    model, inputs = native_audio_batch
    reference = deepcopy(model).requires_grad_(False).eval()
    with torch.no_grad():
        reference.model.get_input_embeddings().weight.add_(1)

    def local_forward(model, batch_inputs, keep, input_ids, compute_entropy=False):
        return separate_logps(model, batch_inputs, keep, 0.7), None

    def logps(model, batch_inputs, batch, compute_entropy=False, origin_data=None):
        return trainer._get_logps_via_local_forward(model, batch_inputs, 2, batch_inputs["input_ids"], compute_entropy)

    trainer = SimpleNamespace(model=model, ref_model=reference, _metrics={"train": defaultdict(list)},
                              old_policy=lambda: False, dynamic_num_samples=False,
                              template=SimpleNamespace(sequence_parallel_size=1),
                              args=SimpleNamespace(deepspeed=None, sync_ref_model=False),
                              _get_logps_via_local_forward=local_forward, _get_per_token_logps_and_entropies=logps)
    install_efficient_logps(trainer)
    expected = separate_logps(model, inputs, 2, 0.7)
    expected.sum().backward()
    grads = {name: param.grad.clone() for name, param in model.named_parameters() if param.requires_grad}
    model.zero_grad()
    batch = SimpleNamespace()
    score = trainer._get_per_token_logps_and_entropies
    with torch.no_grad():
        score(reference, inputs, batch)
    calls = []
    with model.model.audio_tower.register_forward_hook(lambda *args: calls.append(1)):
        actual, _ = score(model, inputs, batch)
        assert not calls and not hasattr(batch, "_reference_audio")
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        with torch.no_grad():
            score(reference, inputs, batch)
            inputs["input_features"].add_(0.1)
        score(model, inputs, batch)
        assert calls == [1]
        with torch.no_grad():
            score(reference, inputs, batch)
            next(model.model.multi_modal_projector.parameters()).requires_grad_(True)
        score(model, inputs, batch)
        assert calls == [1, 1]
        next(model.model.multi_modal_projector.parameters()).requires_grad_(False)
        with torch.no_grad():
            score(reference, inputs, batch)
            next(reference.model.audio_tower.parameters()).add_(1)
        score(model, inputs, batch)
        assert calls == [1, 1, 1]
    actual.sum().backward()
    for name, param in model.named_parameters():
        if param.requires_grad:
            torch.testing.assert_close(param.grad, grads[name])


def test_shared_audio_requires_identical_frozen_encoder_and_projector(native_audio_batch):
    model, _ = native_audio_batch
    reference = deepcopy(model).requires_grad_(False).eval()
    assert _matching_audio(model, reference)
    for module in (model.model.audio_tower, model.model.multi_modal_projector):
        param = next(module.parameters())
        param.requires_grad_(True)
        assert not _matching_audio(model, reference)
        param.requires_grad_(False)
        saved = param.clone()
        param.add_(1)
        assert not _matching_audio(model, reference)
        param.copy_(saved)
    for network in (model, reference):
        network.model.audio_tower.config.attention_dropout = 0.1
    assert not _matching_audio(model, reference)
