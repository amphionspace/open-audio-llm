"""Train the full-duplex Thinker, or distil its causal audio encoder.

    python -m open_audio_llm.duplex.train duplex  --data_config data.yaml --text_model LLM ...
    python -m open_audio_llm.duplex.train distill --data_config data.yaml --audio_tower_weights DIR ...

Both stages run on the Hugging Face `Trainer` and take its arguments (`--output_dir`,
`--max_steps`, `--bf16`, ...). Checkpoints hold the trained tensors only; the frozen
language model is read from `--text_model` again on resume and on export.
"""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass, field
from pathlib import Path

import torch
import yaml
from torch.utils.data import DataLoader
from transformers import HfArgumentParser, Trainer, TrainerCallback, TrainingArguments

from open_audio_llm.audio.streaming_aut import StreamingAuTTower, load_aut_weights
from open_audio_llm.configuration_audio_llm import AudioTowerConfig
from open_audio_llm.duplex.configuration_duplex import DuplexConfig
from open_audio_llm.duplex.data import EmiliaDuplexCompact, FrameBudgetSampler, collate
from open_audio_llm.duplex.distill import EncoderDistiller, WaveDataset, collate_waves
from open_audio_llm.duplex.modeling_duplex import (
    DuplexThinker,
    apply_lora,
    set_trainable,
)

TRAINED = "trained.safetensors"
_DUPLEX_MODULES = ("audio_tower.", "connector.", "fusion.", "control_embedding.",
                   "control_head.", "yield_head.")


@dataclass
class TowerArguments:
    data_config: str = field(metadata={"help": "YAML with the train / validation sources"})
    # A Qwen3-Omni or Qwen3-ASR checkpoint directory, or a distilled tower's safetensors file.
    audio_tower_weights: str | None = None
    audio_tower_config: str | None = field(
        default=None, metadata={"help": "JSON of AuT sizes when they differ from Qwen3-Omni's"})
    audio_tower_window: int = 96
    storage_sync: str | None = None


@dataclass
class DuplexArguments(TowerArguments):
    text_model: str | None = field(default=None, metadata={"help": "causal LM directory"})
    # Tensors to start from: an aligned `audio_llm` checkpoint (connector) or an earlier
    # duplex run's trained.safetensors.
    init_from: str | None = None
    lora_rank: int = 64
    lora_alpha: int = 32
    lora_dropout: float = 0.0
    lora_targets: list[str] = field(default_factory=lambda: [
        "q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
    lora_lr: float = 2e-5
    head_lr: float = 1e-4
    # 0 keeps the connector frozen at its aligned weights.
    connector_lr: float = 0.0
    llm_gradient_checkpointing: bool = True


def _tower_config(args: TowerArguments, attention: str) -> dict:
    sizes = json.loads(args.audio_tower_config) if args.audio_tower_config else {}
    return {"type": "streaming_aut", "attention": attention,
            "window_frames": args.audio_tower_window, **sizes}


def load_tower(tower: StreamingAuTTower, weights: str | None) -> StreamingAuTTower:
    """Fill a tower from a Qwen3 checkpoint directory or a distilled tower file."""
    if weights and Path(weights).is_dir():
        load_aut_weights(tower, weights)
    elif weights:
        from safetensors.torch import load_file

        state = load_file(weights)
        # A distillation checkpoint stores the student under its own name.
        state = {k.removeprefix("student."): v for k, v in state.items()}
        tower.load_state_dict(state, strict=True)
    return tower


def _tower(args: TowerArguments, attention: str) -> StreamingAuTTower:
    tower = StreamingAuTTower(AudioTowerConfig(**_tower_config(args, attention)))
    return load_tower(tower, args.audio_tower_weights)


def trained_state(model: torch.nn.Module) -> dict[str, torch.Tensor]:
    return {name: p.detach().cpu() for name, p in model.named_parameters() if p.requires_grad}


def build_duplex(args: DuplexArguments, bf16: bool) -> DuplexThinker:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.text_model)
    special = {name: tokenizer.convert_tokens_to_ids(token) for name, token in (
        ("frame_pad_token_id", "<|endoftext|>"), ("turn_start_token_id", "<|im_start|>"),
        ("turn_end_token_id", "<|im_end|>"))}
    if None in special.values() or tokenizer.unk_token_id in special.values():
        raise ValueError(f"{args.text_model}: tokenizer lacks the chat control tokens")
    language_model = AutoModelForCausalLM.from_pretrained(
        args.text_model, torch_dtype=torch.bfloat16 if bf16 else torch.float32)
    hidden = language_model.get_input_embeddings().weight.shape[1]
    tower_config = _tower_config(args, "causal")
    tower_dim = StreamingAuTTower(AudioTowerConfig(**{**tower_config, "encoder_layers": 0})).output_dim
    config = DuplexConfig(
        audio_tower_config=tower_config,
        connector_config={"type": "ln_mlp", "input_dim": tower_dim, "output_dim": hidden},
        text_config=language_model.config,
        **special,
    )
    model = DuplexThinker(config, language_model=language_model)
    load_tower(model.audio_tower, args.audio_tower_weights)
    apply_lora(model, args.lora_rank, args.lora_alpha, args.lora_dropout, args.lora_targets)
    if args.init_from:
        from safetensors.torch import load_file

        # The frozen language model always comes from --text_model.
        state = {key: value for key, value in load_file(args.init_from).items()
                 if "lora_" in key or key.startswith(_DUPLEX_MODULES)}
        unexpected = model.load_state_dict(state, strict=False).unexpected_keys
        if unexpected:
            raise ValueError(f"{args.init_from}: unexpected tensors {unexpected[:5]}")
    set_trainable(model, connector=args.connector_lr > 0)
    if args.llm_gradient_checkpointing:
        language_model.gradient_checkpointing_enable()
    return model


class SamplerEpoch(TrainerCallback):
    """Reshuffle the frame-budget batches at each epoch."""

    def __init__(self, sampler=None):
        self.sampler = sampler

    def on_epoch_begin(self, args, state, control, **kwargs):
        if self.sampler is not None:
            self.sampler.set_epoch(int(state.epoch or 0))


class StageTrainer(Trainer):
    """`Trainer` with frame-budget batches, per-module learning rates and small checkpoints."""

    def __init__(self, *args, learning_rates=None, batch_sampler=None, eval_batch_sampler=None,
                 collate_fn=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.learning_rates = learning_rates or {}
        self.batch_sampler, self.eval_batch_sampler = batch_sampler, eval_batch_sampler
        self.collate_fn = collate_fn

    def create_optimizer(self):
        groups: dict[float, list] = {}
        for name, parameter in self.model.named_parameters():
            if not parameter.requires_grad:
                continue
            rate = next((lr for prefix, lr in self.learning_rates.items() if prefix in name),
                        self.args.learning_rate)
            groups.setdefault(rate, []).append(parameter)
        self.optimizer = torch.optim.AdamW(
            [{"params": params, "lr": rate} for rate, params in groups.items()],
            betas=(self.args.adam_beta1, self.args.adam_beta2), eps=self.args.adam_epsilon,
            weight_decay=self.args.weight_decay)
        return self.optimizer

    def _loader(self, dataset, sampler, batch_size, shuffle):
        workers = self.args.dataloader_num_workers
        common = {"collate_fn": self.collate_fn, "num_workers": workers, "pin_memory": True,
                  "persistent_workers": workers > 0}
        if sampler is not None:
            return DataLoader(dataset, batch_sampler=sampler, **common)
        return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, **common)

    def get_train_dataloader(self):
        return self._loader(self.train_dataset, self.batch_sampler,
                            self.args.per_device_train_batch_size, True)

    def get_eval_dataloader(self, eval_dataset=None):
        return self._loader(eval_dataset or self.eval_dataset, self.eval_batch_sampler,
                            self.args.per_device_eval_batch_size, False)

    def prediction_step(self, model, inputs, prediction_loss_only, ignore_keys=None):
        inputs = self._prepare_inputs(inputs)
        with torch.no_grad():
            loss = model(**inputs)["loss"]
        return loss.detach(), None, None

    def log(self, logs, *args, **kwargs):
        metrics = getattr(self.model, "last_metrics", None)
        if metrics and "loss" in logs:
            logs.update(metrics)
        super().log(logs, *args, **kwargs)

    def _save(self, output_dir=None, state_dict=None):
        from safetensors.torch import save_file

        output_dir = Path(output_dir or self.args.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        save_file(trained_state(self.model), str(output_dir / TRAINED))
        config = getattr(self.model, "config", None)
        if config is not None:
            config.save_pretrained(str(output_dir))

    def _load_from_checkpoint(self, resume_from_checkpoint, model=None):
        from safetensors.torch import load_file

        state = load_file(str(Path(resume_from_checkpoint) / TRAINED))
        (model or self.model).load_state_dict(state, strict=False)


def _rank_and_world() -> tuple[int, int]:
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        return torch.distributed.get_rank(), torch.distributed.get_world_size()
    import os

    return int(os.environ.get("RANK", "0")), int(os.environ.get("WORLD_SIZE", "1"))


def _callbacks(stage: TowerArguments, training: TrainingArguments, sampler):
    callbacks = [SamplerEpoch(sampler)]
    if stage.storage_sync:
        if training.save_total_limit:
            raise ValueError("storage_sync removes uploaded checkpoints itself; unset save_total_limit")
        from open_audio_llm.integrations.ms_swift.checkpoint_upload import (
            CheckpointUploadCallback,
        )

        callbacks.append(CheckpointUploadCallback(json.loads(stage.storage_sync)))
    return callbacks


def train_duplex(argv: list[str]):
    stage, training = HfArgumentParser((DuplexArguments, TrainingArguments)).parse_args_into_dataclasses(argv)
    if not stage.text_model:
        raise ValueError("--text_model is required")
    data = yaml.safe_load(Path(stage.data_config).read_text())
    model = build_duplex(stage, training.bf16)
    config = model.config
    ids = {"pad_id": config.frame_pad_token_id, "turn_start_id": config.turn_start_token_id,
           "turn_end_id": config.turn_end_token_id, "user_frame_lag": config.user_frame_lag}
    rank, world = _rank_and_world()
    batch = data.get("batch", {})

    def source(section, **sampler_options):
        if section not in data:
            return None, None
        dataset = EmiliaDuplexCompact(
            data[section]["patterns"], max_frames=data[section].get("max_frames"),
            index_cache=data[section].get("index_cache"), **ids)
        sampler = FrameBudgetSampler(
            dataset.frames, batch.get("frames", 9000), max_batch=batch.get("max_sessions", 16),
            seed=training.seed, **sampler_options)
        return dataset, sampler

    train_set, train_sampler = source("train", rank=rank, world_size=world)
    eval_set, eval_sampler = source("validation")
    trainer = StageTrainer(
        model=model, args=training, train_dataset=train_set, eval_dataset=eval_set,
        learning_rates={"lora_": stage.lora_lr, "connector.": stage.connector_lr},
        batch_sampler=train_sampler, eval_batch_sampler=eval_sampler,
        collate_fn=lambda items: collate(items, config.frame_pad_token_id),
        callbacks=_callbacks(stage, training, train_sampler),
    )
    trainer.args.learning_rate = stage.head_lr
    trainer.train(resume_from_checkpoint=training.resume_from_checkpoint)
    trainer.save_model()


def train_distill(argv: list[str]):
    stage, training = HfArgumentParser((TowerArguments, TrainingArguments)).parse_args_into_dataclasses(argv)
    data = yaml.safe_load(Path(stage.data_config).read_text())
    model = EncoderDistiller(_tower(stage, "block"), _tower(stage, "causal"))

    def source(section):
        if section not in data:
            return None
        return WaveDataset(compact=data[section].get("compact"), manifests=data[section].get("manifests"),
                           seconds=data[section].get("seconds", 30.0),
                           index_cache=data[section].get("index_cache"), seed=training.seed)

    trainer = StageTrainer(
        model=model, args=training, train_dataset=source("train"), eval_dataset=source("validation"),
        collate_fn=collate_waves, callbacks=_callbacks(stage, training, None),
    )
    trainer.train(resume_from_checkpoint=training.resume_from_checkpoint)
    trainer.save_model()


def main():
    stages = {"duplex": train_duplex, "distill": train_distill}
    if len(sys.argv) < 2 or sys.argv[1] not in stages:
        raise SystemExit("Usage: python -m open_audio_llm.duplex.train {duplex,distill} --data_config CONFIG ...")
    stages[sys.argv[1]](sys.argv[2:])
    # As in the ms-swift entry: only a successful rank tears the process group down.
    if torch.distributed.is_initialized():
        torch.distributed.destroy_process_group()


if __name__ == "__main__":
    main()
