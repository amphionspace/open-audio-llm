import os
import pickle
import runpy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from open_audio_llm.integrations.ms_swift.grpo_vllm_rollout import (
    VllmAudioRolloutEngine,
    collapse_audio_pads,
    group_prompts,
    policy_weights,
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


def test_grouping_keeps_enrollment_boundaries_and_valid_frames_separate():
    item = encoded([1, PAD], [[0.5] * 10])
    item["enrollment_lengths"] = torch.tensor([[2, 3, 0]])
    item["feature_attention_mask"] = torch.ones(1, 10)
    changed_split = dict(item, enrollment_lengths=torch.tensor([[3, 2, 0]]))
    shorter = dict(item, feature_attention_mask=torch.tensor([[1] * 9 + [0]]))
    assert list(group_prompts([item, changed_split, shorter, item]).values()) == [[0, 3], [1], [2]]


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
        reset_prefix_cache=lambda: events.append("reset"),
    )
    assert engine.sync_weights(policy) == 2
    assert events == ["load", "reset"]
    decoder.load_weights = lambda weights: {"weight"}
    with pytest.raises(ValueError, match="bias"):
        engine.sync_weights(policy)
    assert events == ["load", "reset"]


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
def test_native_policy_training_and_rollout_share_audio_and_weights(monkeypatch):
    import numpy as np
    from swift.infer_engine import TransformersEngine
    from swift.infer_engine.protocol import RequestConfig
    from swift.model import get_model_processor
    from swift.template import get_template
    from swift.utils import to_device

    from open_audio_llm.integrations.ms_swift import register_qwen3_asr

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
    gradient = model.model.language_model.norm.weight.grad
    assert torch.isfinite(gradient).all() and gradient.abs().sum() > 0
    model.zero_grad(set_to_none=True)
    model.eval()
    monkeypatch.setenv("OPEN_AUDIO_LLM_TARGET_SOT_VLLM", "1")
    monkeypatch.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    engine = VllmAudioRolloutEngine(
        TransformersEngine(model, template=template), model_dir,
        gpu_memory_utilization=0.15, max_model_len=1024, max_num_seqs=4,
        seed=42, external_launcher=False,
    )
    (embedding,) = engine._audio_embeddings([item])
    torch.testing.assert_close(embedding, output.audio_hidden_states.detach())
    with torch.no_grad():
        model.model.language_model.norm.weight[0] = 0.25
    assert engine.sync_weights(model) > 0
    assert engine.llm.apply_model(lambda decoder: decoder.language_model.model.norm.weight[0].item()) == [0.25]
    request = {
        "messages": [{"role": "user", "content": "<audio>"}],
        "audios": [np.zeros(112 * 160, dtype=np.float32)],
    }
    responses = engine.infer([request, request], RequestConfig(temperature=0.7, max_tokens=1))
    assert len(responses) == 2
    prompt = item["input_ids"][:next(index for index, label in enumerate(item["labels"]) if label != -100)]
    for response in responses:
        assert response.prompt_token_ids == prompt
        assert response.usage.prompt_tokens == len(prompt)
        choice = response.choices[0]
        assert len(choice.token_ids) == len(choice.logprobs["content"]) == 1
