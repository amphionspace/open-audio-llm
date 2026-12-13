import json
from types import SimpleNamespace

import pytest

from open_audio_llm.integrations.ms_swift.checkpoint_handoff import (
    CheckpointHandoffCallback,
)


def test_grpo_accepts_checkpoint_delivery_arguments(monkeypatch):
    from swift.utils import parse_args

    from open_audio_llm.integrations.ms_swift.train import CatalogRLHFArguments

    monkeypatch.setattr(CatalogRLHFArguments, "__post_init__", lambda self: None)
    args, remaining = parse_args(CatalogRLHFArguments, [
        "--checkpoint_handoff", "handoff.json",
        "--checkpoint_selection", "best",
        "--amphion_eval_check", "preflight.json",
    ])
    assert not remaining
    assert args.checkpoint_handoff == "handoff.json"
    assert args.checkpoint_selection == "best"
    assert args.amphion_eval_check == "preflight.json"


def test_final_checkpoint_is_explicit_and_includes_lora_base(tmp_path):
    checkpoint = tmp_path / "checkpoint-10"
    checkpoint.mkdir()
    # A newer-looking directory must never affect selection.
    (tmp_path / "checkpoint-999").mkdir()
    output = tmp_path / "handoff.json"
    callback = CheckpointHandoffCallback(output, base_model="org/base@revision", tuner_type="lora")
    args = SimpleNamespace(output_dir=str(tmp_path))
    state = SimpleNamespace(global_step=10, is_world_process_zero=True)
    callback.on_save(args, state, None)
    callback.on_train_end(args, state, None)
    saved = json.loads(output.read_text())
    assert saved["checkpoint"] == str(checkpoint)
    assert saved["base_model"] == "org/base@revision"
    assert saved["tuner_type"] == "lora"
    assert saved["selection"] == "final"
    assert saved["framework"] == "open-audio-llm"
    assert saved["schema_version"] == 2


def test_no_directory_scan_when_final_step_was_not_saved(tmp_path):
    (tmp_path / "checkpoint-10").mkdir()
    callback = CheckpointHandoffCallback(tmp_path / "handoff.json", base_model="base", tuner_type="full")
    args = SimpleNamespace(output_dir=str(tmp_path))
    state = SimpleNamespace(global_step=10, is_world_process_zero=True)
    callback.on_save(args, state, None)
    state.global_step = 11
    with pytest.raises(RuntimeError, match="No saved checkpoint"):
        callback.on_train_end(args, state, None)
    assert not (tmp_path / "handoff.json").exists()


def test_best_requires_explicit_selection_and_only_rank_zero_writes(tmp_path):
    checkpoint = tmp_path / "checkpoint-2"
    checkpoint.mkdir()
    output = tmp_path / "handoff.json"
    callback = CheckpointHandoffCallback(output, base_model="base", tuner_type="full", selection="best")
    args = SimpleNamespace(output_dir=str(tmp_path))
    state = SimpleNamespace(global_step=10, is_world_process_zero=False, best_model_checkpoint=str(checkpoint))
    callback.on_train_end(args, state, None)
    assert not output.exists()
    state.is_world_process_zero = True
    callback.on_train_end(args, state, None)
    assert json.loads(output.read_text())["checkpoint"] == str(checkpoint)


def test_handoff_records_the_checked_amphion_eval_version(tmp_path):
    (tmp_path / "checkpoint-10").mkdir()
    check = tmp_path / "amphion-eval-check.json"
    check.write_text(json.dumps({"ok": True, "amphion_eval_version": "0.3.0", "handoff_schema": 2}))
    output = tmp_path / "handoff.json"
    callback = CheckpointHandoffCallback(output, base_model="base", tuner_type="full",
                                         amphion_eval_check=check)
    args = SimpleNamespace(output_dir=str(tmp_path))
    state = SimpleNamespace(global_step=10, is_world_process_zero=True)
    callback.on_save(args, state, None)
    callback.on_train_end(args, state, None)
    assert json.loads(output.read_text())["amphion_eval_version"] == "0.3.0"
