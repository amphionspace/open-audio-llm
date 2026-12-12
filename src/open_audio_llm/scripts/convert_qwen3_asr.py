"""Convert a local Qwen3-ASR thinker checkpoint to the Transformers 5 layout."""

import argparse
import shutil
from pathlib import Path

import torch
from transformers import (
    Qwen3ASRConfig,
    Qwen3ASRForConditionalGeneration,
    Qwen3ASRProcessor,
)

from open_audio_llm.audio.target_sot import checkpoint_tensors


def convert(source: Path, output: Path):
    if output.exists():
        raise FileExistsError(output)
    raw, _ = Qwen3ASRConfig.get_config_dict(source)
    if raw.get("model_type") != "qwen3_asr" or not raw.get("thinker_config") or raw.get("target_sot_audio"):
        raise ValueError("Expected a plain Qwen3-ASR thinker checkpoint without SEP")
    thinker = raw["thinker_config"]
    audio = thinker["audio_config"]
    audio["model_type"] = "qwen3_asr_encoder"
    text = thinker["text_config"]
    config = Qwen3ASRConfig(
        audio_config=audio, text_config=text, audio_token_id=thinker["audio_token_id"],
        tie_word_embeddings=text["tie_word_embeddings"], support_languages=raw.get("support_languages"),
    )
    prefixes = {
        "thinker.audio_tower.proj1.": "model.multi_modal_projector.linear_1.",
        "thinker.audio_tower.proj2.": "model.multi_modal_projector.linear_2.",
        "thinker.audio_tower.": "model.audio_tower.",
        "thinker.model.": "model.language_model.",
        "thinker.lm_head.": "lm_head.",
    }
    weights = {}
    for name, tensor in checkpoint_tensors(source, ""):
        if name == "thinker.audio_tower.sep_token.weight":
            raise ValueError("Cannot convert a checkpoint with a learned SEP token")
        for old, new in prefixes.items():
            if name.startswith(old):
                weights[new + name.removeprefix(old)] = tensor
                break
        else:
            raise ValueError(f"Unexpected Qwen3-ASR parameter: {name}")
    if config.tie_word_embeddings:
        embeddings = weights["model.language_model.embed_tokens.weight"]
        if "lm_head.weight" in weights and not torch.equal(weights["lm_head.weight"], embeddings):
            raise ValueError("Tied lm_head and input embeddings differ")
        weights["lm_head.weight"] = embeddings
    with torch.device("meta"):
        model = Qwen3ASRForConditionalGeneration(config)
    model.load_state_dict(weights, strict=True, assign=True)
    processor = Qwen3ASRProcessor.from_pretrained(source)
    output.mkdir(parents=True, exist_ok=False)
    model.save_pretrained(output)
    processor.save_pretrained(output)
    if (source / "generation_config.json").is_file():
        shutil.copy2(source / "generation_config.json", output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    convert(args.source, args.output)


if __name__ == "__main__":
    main()
