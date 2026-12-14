"""Train the full-duplex Thinker, or distil its causal audio encoder.

    python -m open_audio_llm.duplex.train duplex  --data_config data.yaml --text_model LLM ...
    python -m open_audio_llm.duplex.train distill --data_config data.yaml --audio_tower_weights DIR ...

Both stages run on the Hugging Face `Trainer` and take its arguments (`--output_dir`,
`--max_steps`, `--bf16`, ...). Checkpoints hold the trained tensors only; the frozen
language model is read from `--text_model` again on resume and on export.
"""

from __future__ import annotations

import json
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader
from transformers import HfArgumentParser, Trainer, TrainerCallback, TrainingArguments, set_seed

from open_audio_llm.audio.streaming_aut import StreamingAuTTower, load_aut_weights
from open_audio_llm.configuration_audio_llm import AudioTowerConfig
from open_audio_llm.duplex.configuration_duplex import DuplexConfig
from open_audio_llm.duplex.data import EmiliaDuplexCompact, FrameBudgetSampler, collate
from open_audio_llm.duplex.distill import (
    EncoderDistiller,
    ReleasedAuTTeacher,
    WaveDataset,
    collate_waves,
    merged_state,
    prepare_student,
)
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
    # Frames of a chunk that may see each other in the causal tower; 1 is frame by frame.
    audio_tower_chunk_frames: int = 1
    storage_sync: str | None = None


@dataclass
class DistillArguments(TowerArguments):
    # D2's values: attention in full at 2e-6, feed-forward LoRA of rank 32 at 1e-4.
    attention_lr: float = 2e-6
    ffn_lr: float = 1e-4
    ffn_lora_rank: int = 32
    # Train this layer and the ones above it (numbered from 1); the rest stay as released.
    train_from_layer: int = 1
    # Intermediate layers that also match the teacher, and the weight of each (block teacher).
    distill_layers: list[int] = field(default_factory=list)
    distill_layer_weight: float = 0.5
    # Train one tower for these causal chunk sizes (one drawn per step); it then streams
    # with any of them. Empty: only --audio_tower_chunk_frames, which must be among them.
    audio_tower_dynamic_chunks: list[int] = field(default_factory=list)
    teacher: str = field(default="block", metadata={
        "help": "block: this tower attending in blocks; released: the released AuT read on the 80 ms "
                "grid (needs a Qwen3-Omni checkpoint directory and flash-attention)"})


@dataclass
class DuplexArguments(TowerArguments):
    text_model: str | None = field(default=None, metadata={"help": "causal LM directory"})
    tokenizer: str | None = field(default=None, metadata={
        "help": "tokenizer directory, default --text_model (Qwen4: <text_model>/tokenizer-compat)"})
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
    # S1: train only the connector on Catalog samples (`duplex.align`); --data_config is then
    # a Catalog data config and no LoRA is added.
    align: bool = False
    # ln_mlp (AmphionLive-1.0's projector) or ln_linear (the S1 single-layer control).
    connector_type: str = "ln_mlp"
    llm_gradient_checkpointing: bool = True


def _tower_config(args: TowerArguments, attention: str) -> dict:
    sizes = json.loads(args.audio_tower_config) if args.audio_tower_config else {}
    return {"type": "streaming_aut", "attention": attention,
            "window_frames": args.audio_tower_window,
            "causal_chunk_frames": args.audio_tower_chunk_frames, **sizes}


# Settings that are not in a tower's weights but change what the weights compute.
TOWER_SETTINGS = ("chunk_frames", "window_frames", "causal_chunk_frames")


def tower_settings(tower: StreamingAuTTower) -> dict[str, int]:
    return {name: getattr(tower, name) for name in TOWER_SETTINGS}


def load_tower(tower: StreamingAuTTower, weights: str | None) -> StreamingAuTTower:
    """Fill a tower from a Qwen3 checkpoint directory or a distilled tower file.

    A distilled file comes with `<name>.json`, the settings it was trained with; loading it
    into a tower set up differently would run without error and give wrong frames.
    """
    if weights and Path(weights).is_dir():
        load_aut_weights(tower, weights)
    elif weights:
        from safetensors.torch import load_file

        sidecar = Path(weights).with_suffix(".json")
        if not sidecar.exists():
            raise ValueError(f"{weights}: no {sidecar.name} with the settings the tower was trained with")
        recorded = json.loads(sidecar.read_text())
        missing = [name for name in TOWER_SETTINGS if name not in recorded]
        if missing:
            raise ValueError(f"{sidecar}: lacks {missing}")
        trained = {name: recorded[name] for name in TOWER_SETTINGS}
        choices = recorded.get("causal_chunk_choices")
        if choices is not None:  # trained for several chunk sizes: any of them will do
            if recorded["causal_chunk_frames"] not in choices or tower.causal_chunk_frames not in choices:
                raise ValueError(f"{weights} was trained for causal chunks {choices}, "
                                 f"this tower has {tower.causal_chunk_frames}")
            trained["causal_chunk_frames"] = tower.causal_chunk_frames
        if trained != tower_settings(tower):
            raise ValueError(f"{weights} was trained with {trained}, this tower has {tower_settings(tower)}")
        tower.load_state_dict(load_file(weights), strict=True)
    return tower


def _tower(args: TowerArguments, attention: str) -> StreamingAuTTower:
    tower = StreamingAuTTower(AudioTowerConfig(**_tower_config(args, attention)))
    return load_tower(tower, args.audio_tower_weights)


def trained_state(model: torch.nn.Module) -> dict[str, torch.Tensor]:
    return {name: p.detach().cpu() for name, p in model.named_parameters() if p.requires_grad}


def _ngram_device_map(text_config, tables: list[str], device) -> dict:
    """Place the n-gram tables on the CPU and every other module or tensor on `device`, with no
    key covering a table: accelerate moves a GPU-mapped parent's whole subtree to the GPU before
    it offloads the children, which for Qwen4 would put the 38 GiB table on the card first."""
    from accelerate import init_empty_weights
    from transformers import AutoModelForCausalLM

    with init_empty_weights():
        skeleton = AutoModelForCausalLM.from_config(text_config)
    ancestors = {".".join(table.split(".")[:depth]) for table in tables for depth in range(len(table.split(".")))}
    device_map = dict.fromkeys(tables, "cpu")
    for path in sorted(ancestors):
        module = skeleton.get_submodule(path)
        prefix = f"{path}." if path else ""
        for name, _ in module.named_children():
            if f"{prefix}{name}" not in ancestors and f"{prefix}{name}" not in device_map:
                device_map[f"{prefix}{name}"] = device
        for name, _ in [*module.named_parameters(recurse=False), *module.named_buffers(recurse=False)]:
            device_map[f"{prefix}{name}"] = device
    return device_map


def _detach_ngram_tables(language_model: torch.nn.Module, device) -> None:
    """Keep the frozen n-gram tables in host memory and out of the module tree.

    Loaded with `_ngram_device_map`, the tables are offloaded: a meta tensor plus a hook that
    would copy the whole table to the GPU on every call. Removing the hooks puts the host copy
    back in place; rows are then looked up on the CPU (the n-gram module moves ids to the
    table's device and the rows back). Outside the module tree, moving the model to a GPU,
    DDP's start-up broadcast and checkpoints all leave the tables alone.
    """
    from accelerate.hooks import remove_hook_from_module

    remove_hook_from_module(language_model, recurse=True)
    found = 0
    for module in language_model.modules():
        table = module._modules.get("ngram_embedding")
        if table is None:
            continue
        if table.weight.device.type != "cpu":
            raise RuntimeError(f"n-gram table came back on {table.weight.device}, expected the CPU")
        table.requires_grad_(False)
        del module._modules["ngram_embedding"]
        object.__setattr__(module, "ngram_embedding", table)  # plain attribute, not a sub-module
        found += 1
    if not found:
        raise ValueError("per-layer embeddings configured but no ngram_embedding module found")
    # The placement is gone with the hooks; a stale multi-device map would make accelerate
    # refuse DDP.
    for module in language_model.modules():
        module.__dict__.pop("hf_device_map", None)
    elsewhere = [name for name, tensor in [*language_model.named_parameters(), *language_model.named_buffers()]
                 if tensor.device != torch.device(device)]
    if elsewhere:
        raise RuntimeError(f"tensors off {device} after loading: {elsewhere[:5]}")


def build_duplex(args: DuplexArguments, bf16: bool) -> DuplexThinker:
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer or args.text_model)
    tokens = [("frame_pad_token_id", "<|endoftext|>"), ("turn_start_token_id", "<|im_start|>"),
              ("turn_end_token_id", "<|im_end|>")]
    text_config = AutoConfig.from_pretrained(args.text_model)
    ple_layers = getattr(getattr(text_config, "text_config", text_config), "ple_layer_ids", None)
    if ple_layers:
        tokens.append(("ple_audio_token_id", "<|audio_pad|>"))
    special = {name: tokenizer.convert_tokens_to_ids(token) for name, token in tokens}
    if None in special.values() or tokenizer.unk_token_id in special.values():
        raise ValueError(f"{args.text_model}: tokenizer lacks the control tokens {[t for _, t in tokens]}")
    load, device = {}, None
    if ple_layers:
        # Qwen4's hashed n-gram tables (38 GiB) stay in host memory; the rest (65 GiB) goes
        # straight to this process's GPU, as there is not host memory for one full copy per rank.
        device = torch.device("cuda", int(os.environ.get("LOCAL_RANK", 0)))
        tables = [f"model.layers.{layer - 1}.ple.ple_embedding.ngram_embedding" for layer in ple_layers]
        load["device_map"] = _ngram_device_map(getattr(text_config, "text_config", text_config), tables, device)
    language_model = AutoModelForCausalLM.from_pretrained(
        args.text_model, torch_dtype=torch.bfloat16 if bf16 else torch.float32, **load)
    if ple_layers:
        _detach_ngram_tables(language_model, device)
    hidden = language_model.get_input_embeddings().weight.shape[1]
    tower_config = _tower_config(args, "causal")
    tower_dim = StreamingAuTTower(AudioTowerConfig(**{**tower_config, "encoder_layers": 0})).output_dim
    config = DuplexConfig(
        audio_tower_config=tower_config,
        connector_config={"type": args.connector_type, "input_dim": tower_dim, "output_dim": hidden},
        text_config=language_model.config,
        **special,
    )
    model = DuplexThinker(config, language_model=language_model)
    load_tower(model.audio_tower, args.audio_tower_weights)
    if not args.align:
        apply_lora(model, args.lora_rank, args.lora_alpha, args.lora_dropout, args.lora_targets)
    state = {}
    if args.init_from:
        from safetensors.torch import load_file

        # The frozen language model always comes from --text_model.
        state = {key: value for key, value in load_file(args.init_from).items()
                 if "lora_" in key or key.startswith(_DUPLEX_MODULES)}
        if args.audio_tower_weights and any(key.startswith("audio_tower.") for key in state):
            raise ValueError(f"{args.init_from} also holds audio tower tensors; give the tower "
                             "through --audio_tower_weights or --init_from, not both")
        result = model.load_state_dict(state, strict=False)
        if result.unexpected_keys:
            raise ValueError(f"{args.init_from}: unexpected tensors {result.unexpected_keys[:5]} "
                             "(another --connector_type?)")
        missing = [key for key in result.missing_keys if key.startswith("connector.")]
        if missing:
            # Every stage after S1 starts from an aligned connector; a missing one would stay random.
            raise ValueError(f"{args.init_from}: connector lacks {missing[:5]} (another --connector_type, "
                             "or not a duplex checkpoint?)")
    if args.align and args.connector_lr <= 0:
        raise ValueError("--align trains only the connector: set --connector_lr")
    if args.align and not (args.audio_tower_weights and Path(args.audio_tower_weights).is_file()):
        # The tower stays frozen and S1 checkpoints hold the connector only: a random tower
        # would train silently and could not be restored on resume.
        raise ValueError("--align needs --audio_tower_weights: the distilled tower file")
    if args.connector_lr <= 0 and not any(key.startswith("connector.") for key in state):
        raise ValueError("the connector would stay frozen at its random start: give --init_from "
                         "a checkpoint with an aligned connector, or set --connector_lr")
    set_trainable(model, connector=args.connector_lr > 0, only_connector=args.align)
    if args.llm_gradient_checkpointing:
        language_model.gradient_checkpointing_enable()
    return model


class ChunkStep(TrainerCallback):
    """Give a dynamic-chunk distiller the update step it draws its chunk size from."""

    def __init__(self, distiller):
        self.distiller = distiller

    def on_step_begin(self, args, state, control, **kwargs):
        self.distiller.update = state.global_step


class SamplerEpoch(TrainerCallback):
    """Reshuffle the frame-budget batches at each epoch."""

    def __init__(self, sampler=None, dataset=None):
        self.sampler, self.dataset = sampler, dataset

    def on_epoch_begin(self, args, state, control, **kwargs):
        if self.sampler is not None:
            self.sampler.set_epoch(int(state.epoch or 0))
        if hasattr(self.dataset, "set_epoch"):
            self.dataset.set_epoch(int(state.epoch or 0))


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
            # The frame-budget sampler deals its batches out to the ranks itself.
            return DataLoader(dataset, batch_sampler=sampler, **common)
        # As in `Trainer`: accelerate gives each rank its own share of a plain loader.
        return self.accelerator.prepare(
            DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, **common))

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
        model = model or self.model
        expected = {name for name, p in model.named_parameters() if p.requires_grad}
        if set(state) != expected:
            # e.g. resuming an ln_linear run without --connector_type ln_linear
            raise ValueError(f"{resume_from_checkpoint}: trained tensors differ from this run's; "
                             f"missing {sorted(expected - set(state))[:5]}, extra {sorted(set(state) - expected)[:5]}")
        model.load_state_dict(state, strict=False)


def _rank_and_world() -> tuple[int, int]:
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        return torch.distributed.get_rank(), torch.distributed.get_world_size()
    import os

    return int(os.environ.get("RANK", "0")), int(os.environ.get("WORLD_SIZE", "1"))


class GpuPeak(TrainerCallback):
    """Print the CUDA peak of each node's first rank at every log, to size frame budgets."""

    def on_log(self, args, state, control, logs=None, **kwargs):
        if torch.cuda.is_available() and state.is_local_process_zero:
            print(f"gpu_peak_gib step {state.global_step} {torch.cuda.max_memory_allocated() / 2**30:.2f}",
                  flush=True)


def _callbacks(stage: TowerArguments, training: TrainingArguments, sampler, dataset=None):
    callbacks = [SamplerEpoch(sampler, dataset), GpuPeak()]
    if stage.storage_sync:
        if training.save_total_limit:
            raise ValueError("storage_sync removes uploaded checkpoints itself; unset save_total_limit")
        from open_audio_llm.integrations.ms_swift.checkpoint_upload import (
            CheckpointUploadCallback,
        )

        callbacks.append(CheckpointUploadCallback(json.loads(stage.storage_sync)))
    return callbacks


def _alignment_set(stage: DuplexArguments, section: str):
    from transformers import AutoTokenizer

    from open_audio_llm.data.catalog_dataset import CatalogSwiftDataset, read_data_config
    from open_audio_llm.duplex.align import AlignmentDataset, frame_budget

    catalog = read_data_config(stage.data_config)
    rate = int(catalog.get("sampling_rate", 16000))
    if rate != 16000:
        raise ValueError("S1 frames and mel filters assume 16 kHz audio")
    # FrameBudgetSampler only sees frame counts: refuse Catalog sampling settings it would ignore.
    ignored = [key for key in ("replay", "batching") if key in catalog]
    ignored += [f"{entry.get('dataset_id')}.{key}" for group in ("train", "validation")
                for entry in catalog.get(group) or [] for key in ("weight", "reps", "shard_rotation")
                if key in entry]
    if (catalog.get("augmentation") or {}).get("spec_aug_prob"):
        ignored.append("augmentation.spec_aug_prob")
    if ignored:
        raise ValueError(f"S1 alignment does not apply these Catalog settings: {ignored}")
    source = CatalogSwiftDataset(catalog, training=section == "train")
    if hasattr(source.records, "durations") and hasattr(source.records, "slots"):
        # Indexed (also behind a validation subset): costs are stored, no table is opened here.
        seconds, slots = np.asarray(source.records.durations), np.asarray(source.records.slots)
    else:
        from open_audio_llm.data.catalog_cache import sampling_cost

        seconds, slots = map(np.asarray, zip(*(sampling_cost(row, source) for row in source.records)))
    if (slots != 1).any():
        raise ValueError("S1 samples carry exactly one clip; drop multi-slot sources")
    speed = source.augmentation
    frames, short = frame_budget(seconds, rate, speed.speed_factors if speed.speed_prob else (1.0,))
    if short.any():
        raise ValueError(f"{int(short.sum())} clips may be shorter than one 80 ms frame after "
                         "speed perturbation: raise min_duration")
    tokenizer = AutoTokenizer.from_pretrained(stage.tokenizer or stage.text_model)
    ids = {name: tokenizer.convert_tokens_to_ids(token) for name, token in (
        ("pad_id", "<|endoftext|>"), ("turn_start_id", "<|im_start|>"), ("turn_end_id", "<|im_end|>"))}
    return AlignmentDataset(source, tokenizer, frames=frames, **ids)


def train_duplex(argv: list[str]):
    stage, training = HfArgumentParser((DuplexArguments, TrainingArguments)).parse_args_into_dataclasses(argv)
    if not stage.text_model:
        raise ValueError("--text_model is required")
    data = yaml.safe_load(Path(stage.data_config).read_text())
    # Seed before the LoRA adapters are created: `Trainer` seeds only later.
    set_seed(training.seed)
    model = build_duplex(stage, training.bf16)
    config = model.config
    ids = {"pad_id": config.frame_pad_token_id, "turn_start_id": config.turn_start_token_id,
           "turn_end_id": config.turn_end_token_id, "user_frame_lag": config.user_frame_lag}
    rank, world = _rank_and_world()
    batch = data.get("batch", {})

    def source(section, **sampler_options):
        if not data.get(section):
            return None, None
        if stage.align:
            dataset = _alignment_set(stage, section)
        else:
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
        callbacks=_callbacks(stage, training, train_sampler, train_set),
    )
    trainer.args.learning_rate = stage.head_lr
    trainer.train(resume_from_checkpoint=training.resume_from_checkpoint)
    trainer.save_model()


def train_distill(argv: list[str]):
    stage, training = HfArgumentParser((DistillArguments, TrainingArguments)).parse_args_into_dataclasses(argv)
    data = yaml.safe_load(Path(stage.data_config).read_text())
    # Seed before the student's LoRA is created: `Trainer` seeds only later, and runs that
    # differ in the teacher alone must start from the same student.
    set_seed(training.seed)
    student = prepare_student(_tower(stage, "causal"), train_from_layer=stage.train_from_layer,
                              ffn_lora_rank=stage.ffn_lora_rank)
    if stage.teacher == "released":
        if not (stage.audio_tower_weights and Path(stage.audio_tower_weights).is_dir()):
            raise ValueError("the released teacher needs --audio_tower_weights to be a Qwen3-Omni checkpoint directory")
        teacher = ReleasedAuTTeacher.from_pretrained(stage.audio_tower_weights)
    elif stage.teacher == "block":
        teacher = _tower(stage, "block")
    else:
        raise ValueError(f"--teacher must be block or released, not {stage.teacher!r}")
    model = EncoderDistiller(teacher, student, tuple(stage.distill_layers), stage.distill_layer_weight,
                             chunk_choices=tuple(stage.audio_tower_dynamic_chunks), seed=training.seed)

    def source(section):
        if section not in data:
            return None
        return WaveDataset(data[section]["manifests"], seconds=data[section].get("seconds", 30.0),
                           fixed_crops=section == "validation")

    training.learning_rate = stage.attention_lr
    trainer = StageTrainer(
        model=model, args=training, train_dataset=source("train"), eval_dataset=source("validation"),
        learning_rates={"lora_": stage.ffn_lr},
        collate_fn=collate_waves,
        callbacks=_callbacks(stage, training, None) + ([ChunkStep(model)] if model.chunk_choices else []),
    )
    trainer.train(resume_from_checkpoint=training.resume_from_checkpoint)
    trainer.save_model()
    if trainer.is_world_process_zero():
        from safetensors.torch import save_file

        # The tower the duplex stage loads: the student with its LoRA folded in, and the
        # settings it has to be loaded with.
        out = Path(training.output_dir)
        save_file(merged_state(student), str(out / "audio_tower.safetensors"))
        student.causal_chunk_frames = model.chunk
        choices = {"causal_chunk_choices": sorted(model.chunk_choices)} if model.chunk_choices else {}
        (out / "audio_tower.json").write_text(json.dumps(
            {**tower_settings(student), **choices, "teacher": stage.teacher}, indent=1))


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
