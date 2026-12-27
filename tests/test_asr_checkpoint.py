import json

import pytest
import torch
from safetensors import SafetensorError
from safetensors.torch import save_file

from open_audio_llm.scripts.check_asr_checkpoint import (
    EMBEDDINGS,
    HEAD,
    check_checkpoint,
)


def checkpoint(directory, *, tied=True, compact=False, **changes):
    directory.mkdir()
    text = {"tie_word_embeddings": tied}
    config = {"model_type": "qwen3_asr", "thinker_config": {"text_config": text}}
    (directory / "config.json").write_text(json.dumps(config))
    weights = {EMBEDDINGS: torch.ones(4, 3, dtype=torch.bfloat16), "encoder": torch.zeros(2, 3, dtype=torch.bfloat16)}
    if not compact:
        weights[HEAD] = weights[EMBEDDINGS].clone()
    weights.update(changes)
    save_file(weights, directory / "model.safetensors", metadata={"format": "pt"})
    return directory


@pytest.mark.parametrize("compact", [True, False])
def test_tied_output_head_can_be_saved_once_or_twice(tmp_path, compact):
    base = checkpoint(tmp_path / "base", compact=not compact)
    candidate = checkpoint(tmp_path / "candidate", compact=compact, encoder=torch.ones(2, 3, dtype=torch.bfloat16))
    assert check_checkpoint(base, candidate) == 2


def test_untied_output_head_cannot_be_omitted(tmp_path):
    base = checkpoint(tmp_path / "base", tied=False)
    candidate = checkpoint(tmp_path / "candidate", tied=False, compact=True)
    with pytest.raises(ValueError, match="untied output head"):
        check_checkpoint(base, candidate)


@pytest.mark.parametrize("changes,reason", [
    ({HEAD: torch.zeros(4, 3, dtype=torch.bfloat16)}, "differs from embeddings"),
    ({"encoder": torch.zeros(3, 2, dtype=torch.bfloat16)}, "layout differs"),
    ({"encoder": torch.zeros(2, 3, dtype=torch.float16)}, "Expected BF16"),
    ({"extra": torch.zeros(1, dtype=torch.bfloat16)}, "layout differs"),
])
def test_asr_checkpoint_rejects_incompatible_tensors(tmp_path, changes, reason):
    base = checkpoint(tmp_path / "base")
    candidate = checkpoint(tmp_path / "candidate", **changes)
    with pytest.raises(ValueError, match=reason):
        check_checkpoint(base, candidate)


def test_truncated_asr_checkpoint_is_rejected(tmp_path):
    base = checkpoint(tmp_path / "base")
    candidate = checkpoint(tmp_path / "candidate", compact=True)
    with (candidate / "model.safetensors").open("r+b") as stream:
        stream.truncate(stream.seek(0, 2) - 1)
    with pytest.raises(SafetensorError):
        check_checkpoint(base, candidate)
