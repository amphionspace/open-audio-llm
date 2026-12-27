"""Check a single-file BF16 Qwen3-ASR checkpoint against its training base on CPU."""

import argparse
import json
from pathlib import Path

import torch
from safetensors import safe_open

EMBEDDINGS = "thinker.model.embed_tokens.weight"
HEAD = "thinker.lm_head.weight"


def tensor_layout(directory, tied):
    path = directory / "model.safetensors"
    with safe_open(path, framework="pt", device="cpu") as weights:
        if weights.metadata() != {"format": "pt"}:
            raise ValueError(f"Expected PyTorch weights in {path}")
        layout = {}
        for name in sorted(weights.keys()):
            tensor = weights.get_slice(name)
            if tensor.get_dtype() != "BF16":
                raise ValueError(f"Expected BF16 for {name} in {path}")
            layout[name] = tensor.get_shape()
        if EMBEDDINGS not in layout or (not tied and HEAD not in layout):
            raise ValueError(f"Missing input embeddings or untied output head in {path}")
        if tied and HEAD in layout:
            if not torch.equal(weights.get_tensor(HEAD).view(torch.int16),
                               weights.get_tensor(EMBEDDINGS).view(torch.int16)):
                raise ValueError(f"Tied output head differs from embeddings in {path}")
            del layout[HEAD]
        return layout


def check_checkpoint(base, candidate):
    config = json.loads((base / "config.json").read_text())
    if config.get("model_type") != "qwen3_asr" or "thinker_config" not in config:
        raise ValueError(f"Expected Qwen3-ASR thinker config in {base}")
    if (base / "config.json").read_bytes() != (candidate / "config.json").read_bytes():
        raise ValueError(f"Model config differs from base in {candidate}")
    tied = config["thinker_config"]["text_config"].get("tie_word_embeddings") is True
    expected = tensor_layout(base, tied)
    actual = tensor_layout(candidate, tied)
    if expected != actual:
        changed = sorted(name for name in expected.keys() | actual.keys() if expected.get(name) != actual.get(name))
        raise ValueError(f"Tensor layout differs in {candidate}: {changed}")
    return len(actual)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("candidate", type=Path)
    args = parser.parse_args()
    print(f"{check_checkpoint(args.base, args.candidate)} BF16 tensors checked")
