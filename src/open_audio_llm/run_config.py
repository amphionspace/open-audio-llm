"""Resolve YAML recipes without importing model runtimes or reading business env vars."""

from __future__ import annotations

import json
import os
import shlex
from pathlib import Path

import yaml

# Retired launcher variables must never leak into historical training adapters.
BUSINESS_ENV = {
    "MODEL",
    "DATA_CONFIG",
    "OUTPUT_DIR",
    "MAX_STEPS",
    "PYTHON",
    "DEEPSPEED",
    "RESUME_FROM_CHECKPOINT",
    "RAY_SWIFT_ARGS",
    "RETENTION_TEACHER",
    "PREVIOUS_DATA_CONFIG",
    "AUDIO_DATA_CONTRACT_ROOT",
    "AUDIO_DATA_CATALOG",
    "AUDIO_DATA_ROOTS_FILE",
    "AUDIO_DATA_METADATA_CACHE",
    "AUDIO_FEATURE_DEVICE",
    "CUDA_VISIBLE_DEVICES",
    "NPROC_PER_NODE",
    "MASTER_PORT",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "TOKENIZERS_PARALLELISM",
    "OPEN_AUDIO_LLM_MODEL",
    "OPEN_AUDIO_LLM_TARGET_SOT",
    "OPEN_AUDIO_LLM_TARGET_SOT_VLLM",
    "AMPHION_CONFIDENCE_THRESHOLD",
    "PORT",
    "ROLLOUT_MODEL",
    "TP_SIZE",
    "DP_SIZE",
    "GPU_MEMORY_UTILIZATION",
    "MAX_MODEL_LEN",
    "ENCODER_LR",
    "ALIGNER_LR",
    "LLM_LR",
    "USE_VLLM",
    "MODEL_IMAGE_TAG",
    "OPEN_AUDIO_LLM_IMAGE_TAG",
    "QWEN_GPU",
    "AMPHION_SPEC_GPU",
    "QWEN3_ASR_PORT",
    "AMPHION_SPEC_PORT",
    "WANDB_MODE",
    "WANDB_DISABLED",
    "WANDB_RUN_ID",
}


def absolute(value, base):
    path = Path(value).expanduser()
    # Keep symlink names: resolving them would erase snapshot provenance.
    return str(Path(os.path.abspath(path if path.is_absolute() else base / path)))


def resolve_data_paths(config, base):
    def resolve_fields(mapping, fields):
        for field in fields:
            if mapping.get(field):
                mapping[field] = absolute(mapping[field], base)

    resolve_fields(config, ("catalog", "roots", "metadata_cache", "experiment_plan"))
    holdouts = config.get("holdouts")
    if holdouts is not None:
        if not isinstance(holdouts, dict) or not holdouts or set(holdouts) - {"catalog", "roots"}:
            raise ValueError("holdouts takes a catalog and/or roots path")
        for key, value in holdouts.items():
            holdouts[key] = absolute(value, base)
    think = config.get("think")
    if think is not None:
        if not isinstance(think, dict) or not isinstance(think.get("files"), list):
            raise ValueError("think takes files (a list of think.jsonl.gz paths) and probabilities")
        think["files"] = [absolute(value, base) for value in think["files"]]
    for section in ("train", "validation", "evaluation"):
        sources = config.get(section, [])
        if isinstance(sources, dict):
            from .data_streams import manifest_files

            sources["manifests"] = [absolute(name, base) for name in manifest_files(section, sources)]
            continue
        for source in sources:
            resolve_fields(source, ("sot_alignment_index", "exclude_records", "include_records"))
    for section in ("noise_sources", "rir_sources", "interference_sources"):
        for source in config.get(section, []):
            resolve_fields(source, ("exclude_media", "lookalike_table"))


def resolve_values(value, base, attempt=None):
    if isinstance(value, dict):
        if set(value) == {"path"}:
            raw = value["path"]
            if "{attempt}" in raw:
                if attempt is None:
                    raise ValueError("{attempt} requires an execution record")
                raw = raw.replace("{attempt}", str(attempt))
            return absolute(raw, base)
        return {k: resolve_values(v, base, attempt) for k, v in value.items()}
    if isinstance(value, list):
        return [resolve_values(v, base, attempt) for v in value]
    return value


def check_environment_credentials(environment):
    for name in environment:
        if name in {
            "TOKENIZERS_PARALLELISM",
            "VLLM_USE_FASTOKENS",
            "VLLM_MAX_BAD_WORDS_TOTAL_TOKENS",
            "VLLM_MAX_TOKENS_PER_EXPERT_FP4_MOE",
            "VLLM_SHARED_EXPERTS_STREAM_TOKEN_THRESHOLD",
            "VLLM_MULTI_STREAM_GEMM_TOKEN_THRESHOLD",
        }:
            continue
        if any(marker in name.upper() for marker in ("KEY", "TOKEN", "SECRET", "PASSWORD")):
            raise ValueError("Credentials belong in the inherited environment, not YAML")


def check_argument_credentials(tokens):
    for index, token in enumerate(tokens):
        name, separator, _ = str(token).partition("=")
        name = name.replace("_", "-")
        if name not in {"--api-key", "--hf-token"}:
            continue
        has_value = index + 1 < len(tokens) and not str(tokens[index + 1]).startswith("--")
        if name == "--api-key" or separator or has_value:
            raise ValueError("Pass credentials through the VLLM_API_KEY or HF_TOKEN environment variable")


def check_credentials(config):
    for section in ("runtime", "cluster"):
        check_environment_credentials(config.get(section, {}).get("environment", {}))
    for task in (config["task"], *config.get("preflight", [])):
        check_argument_credentials(task_arguments(task, task.get("arguments", {})))


def load_effective_config(attempt, *, allow_parameters_only=False):
    """Read the frozen task without re-resolving the current recipe."""
    path = attempt / "effective.yaml"
    try:
        config = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (UnicodeDecodeError, yaml.YAMLError):
        config = None
    if isinstance(config, dict):
        task = config.get("task")
        if isinstance(task, dict) and task.get("kind"):
            return config
        if allow_parameters_only and "task" not in config and isinstance(config.get("parameters"), dict):
            return config
    raise ValueError(f"{path} is empty or invalid. Recover the saved task configuration before retrying.")


TRAINING_WEIGHT_FIELDS = (
    "model", "resume_from_checkpoint", "retention_teacher", "ref_model", "teacher_model",
    "reward_model", "adapters", "ref_adapters", "teacher_adapters", "reward_adapters",
    "draft_head_init", "joint_mtp_init",
)


def training_weight_directories(value, runtime):
    cwd = Path(runtime["cwd"])
    expanded = value
    if value.startswith("~"):
        environment = runtime.get("environment", {})
        if "HOME" in environment and (value == "~" or value.startswith("~/")):
            expanded = str(environment["HOME"]) + value[1:]
        else:
            expanded = os.path.expanduser(value)
        expanded = os.path.abspath(cwd / expanded)
    if ":" in expanded and not (cwd / expanded).exists():
        expanded = expanded.replace(":", "/", 1)
    for path in {cwd / value, Path(os.path.abspath(cwd / expanded))}:
        if path.is_file():
            yield path.parent
            if path.parent.name == "mtp":
                yield path.parent.parent
        else:
            yield path


def check_weight_sources(inputs, runtime):
    from .data_streams import is_control_only

    for group in inputs:
        for value in group if isinstance(group, (list, tuple)) else [group]:
            if not isinstance(value, (str, Path)) or not value:
                continue
            for directory in training_weight_directories(str(value), runtime):
                source = directory / "SOURCE.json"
                if source.is_file() and is_control_only(json.loads(source.read_text())):
                    raise ValueError(f"{source} is control_only and cannot initialize ordinary training")


def check_sft_feature_workers(device, workers, eval_workers=None):
    """Catalog SFT calls the audio template inside each dataset worker."""
    if str(device).partition(":")[0] != "cuda":
        return
    for flag, count in (("--dataloader_num_workers", workers), ("--dataloader_eval_num_workers", eval_workers)):
        if count is not None and str(count) != "0":
            raise ValueError(
                f"AUDIO_FEATURE_DEVICE={device} cannot run in SFT DataLoader workers. "
                f"Set {flag} to 0 or use AUDIO_FEATURE_DEVICE=cpu."
            )


def check_audio_arguments(device, tokens):
    if str(device).partition(":")[0] != "cuda" or tokens[:1] == ["grpo"]:
        return
    options = {}
    for token, following in zip(tokens, [*tokens[1:], None]):
        flag, separator, value = token.partition("=")
        if flag.startswith("--"):
            options[flag[2:].replace("-", "_")] = value if separator else following
    if options.get("model_type") != "amphion_asr_1.7b" or options.get("rlhf_type") == "grpo":
        return
    check_sft_feature_workers(device, options.get("dataloader_num_workers", 1))


def check_training_inputs(config, worker=None):
    from .code_snapshot import check_swift_trainer

    task = config["task"]
    if task["kind"] != "train":
        return
    check_swift_trainer(config, worker)
    environment = config["runtime"].get("environment", {})
    if "RAY_SWIFT_ARGS" in environment:
        raise ValueError("RAY_SWIFT_ARGS cannot replace the checked training arguments")
    control_only = config.get("training_scope") == "control_only"
    parameters = config.get("parameters") or {}
    inputs = [parameters.get("init_model"), parameters.get("export_base")]
    options = task.get("arguments", {})
    tokens = task_arguments(task, options)
    check_audio_arguments(environment.get("AUDIO_FEATURE_DEVICE"), tokens)
    weight_flags = ["--" + field.replace("_", "-") for field in TRAINING_WEIGHT_FIELDS]
    reading_weights = False
    output_seen = False
    for token in tokens:
        flag, separator, value = str(token).partition("=")
        flag = flag.replace("_", "-")
        if not flag.startswith("--"):
            if reading_weights:
                inputs.append(token)
            continue
        if flag == "--":
            reading_weights = False
            continue
        if "--config".startswith(flag):
            raise ValueError("Training cannot override the frozen --config. Use task.accepts_config instead")
        if task.get("accepts_config") and "--output-dir".startswith(flag):
            if flag != "--output-dir" or options.get("--output_dir") is None or output_seen:
                raise ValueError("Training cannot override the output directory")
            output_seen = True
        if control_only and "--checkpoint-handoff".startswith(flag):
            raise ValueError("control_only cannot override the checkpoint handoff")
        reading_weights = any(option.startswith(flag) for option in weight_flags)
        if reading_weights and separator:
            inputs.append(value)
    if not control_only:
        check_weight_sources(inputs, config["runtime"])


def load_config(path, attempt=None):
    config = load_record_config(path, attempt)
    task = config["task"]
    if "training_scope" in config and task["kind"] != "train":
        raise ValueError("training_scope is only supported for training")
    if task["kind"] == "train":
        from .code_snapshot import check_control_export
        from .data_streams import launch_problems as stream_problems
        from .evidence import launch_problems

        problems = launch_problems(config)
        if problems:
            raise ValueError("Evidence gate: " + "; ".join(problems))
        problems = stream_problems(config)
        if problems:
            raise ValueError("Data stream gate: " + "; ".join(problems))
        check_control_export(config)
        check_training_inputs(config)
        options = task.get("arguments", {})
        if (
            attempt is not None
            and task.get("module") == "open_audio_llm.integrations.ms_swift.train"
            and options.get("--output_dir") == str(Path(attempt) / "artifacts/training")
        ):
            options.setdefault("--add_version", False)
        if config.get("storage", {}).get("defer_final") and (
            task.get("module") != "open_audio_llm.integrations.ms_swift.train"
            or options.get("--add_version") or not options.get("--output_dir")
            or (attempt is not None and options["--output_dir"] != str(Path(attempt) / "artifacts/training"))
        ):
            raise ValueError("storage.defer_final requires ms-swift training under {attempt}/artifacts/training")
    return config


def load_record_config(path, attempt):
    """Resolve and validate a recipe for record operations. Launches use load_config."""
    path = Path(path).expanduser().absolute()
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(config, dict) or config.get("version") != 1:
        raise ValueError(f"{path}: expected YAML mapping with version: 1")
    for stream in config.get("data_streams") or []:
        benefit = stream.get("real_benefit")
        if isinstance(benefit, dict) and "waiver" in benefit and not isinstance(benefit["waiver"], str):
            raise ValueError(f"data stream {stream.get('name')}: real_benefit.waiver must be a literal string")
    config = resolve_values(config, path.parent, attempt)
    experiment = config.get("experiment", {})
    if experiment:
        root = Path(experiment["root"])
        selected_producers = set()
        for name, producer in experiment.get("producers", {}).items():
            for record in sorted(
                (root / "tasks" / producer / "attempts").glob("[0-9]*"), reverse=True
            ):
                status, effective = record / "status.json", record / "effective.yaml"
                if not status.is_file() or not effective.is_file():
                    continue
                if json.loads(status.read_text()).get("execution") != "completed":
                    continue
                original = yaml.safe_load(effective.read_text())
                value = original.get("experiment", {}).get("files", {}).get(name)
                if value:
                    experiment["files"][name] = value
                    selected_producers.add(name)
                    break
        arm = experiment.get("training_arm")
        if arm:
            if arm in selected_producers:
                config["data"]["config"] = str(
                    Path(experiment["files"][arm]) / "train-data.yaml"
                )
            experiment["files"][arm] = str(attempt / "artifacts")
        if config["task"].get("kind") == "eval" and config.get("parameters", {}).get(
            "models"
        ):
            for name in ("control", "treatment"):
                if name in selected_producers:
                    config["parameters"]["models"][name] = str(
                        Path(experiment["files"][name]) / "training/checkpoint-1000"
                    )
                    if "storage" in config:
                        # Uploaded training checkpoints no longer exist locally.
                        config["storage"].setdefault("restore", []).append(
                            config["parameters"]["models"][name]
                        )
        copies = {}
        for name in experiment.get("copy_inputs", []):
            destination = str(attempt / "artifacts" / name)
            copies[experiment["files"][name]] = destination
            experiment["files"][name] = destination
        experiment["copies"] = copies
    runtime = config.get("runtime", {})
    if not runtime.get("python") or not runtime.get("cwd"):
        raise ValueError(f"{path}: runtime.python and runtime.cwd are required")
    task = config.get("task", {})
    if not task.get("kind"):
        raise ValueError(f"{path}: task.kind is required")
    check_credentials(config)
    if task["kind"] in {"eval", "serve", "rollout"} and task.get("backend") != "vllm":
        raise ValueError("ASR evaluation, serving and rollout require backend: vllm")
    if task["kind"] in {"train", "eval"} and not config.get("tracking", {}).get(
        "enabled"
    ):
        raise ValueError("Training and evaluation require W&B tracking")
    if "storage" in config:
        from .storage import check

        check(config["storage"])
        if config["storage"].get("defer_final") and task["kind"] != "train":
            raise ValueError("storage.defer_final is only supported for training")
    evaluation = config.get("evaluation")
    if evaluation is not None:
        if task["kind"] != "train" or not evaluation.get("python") or not evaluation.get("config"):
            raise ValueError("evaluation needs python and config on a train task")
    config["config_file"] = str(path)
    if "cluster" in config:
        from .cluster import check as check_cluster

        check_cluster(config)
    return config


def arguments(options):
    result = []
    for flag, value in options.items():
        if not flag.startswith("-"):
            raise ValueError(f"Argument must be an explicit CLI flag: {flag}")
        if value is None:
            continue
        result.append(flag)
        for item in value if isinstance(value, list) else [value]:
            if isinstance(item, bool):
                result.append(str(item).lower())
            elif isinstance(item, dict):
                result.append(json.dumps(item, separators=(",", ":")))
            else:
                result.append(str(item))
    return result


def task_arguments(task, options):
    tokens = [str(item) for item in task.get("positional", [])]
    tokens += arguments(options) + task.get("flags", [])
    for flag, values in task.get("repeated_arguments", {}).items():
        for value in values:
            tokens += arguments({flag: value})
    return tokens


def tracking_run_id(tracking, attempt):
    if tracking.get("run_id"):
        return str(tracking["run_id"])
    if tracking.get("name"):
        return f"{tracking['name']}-{attempt.name}"
    return None


def runtime_environment(config, effective_file=None):
    runtime = config["runtime"]
    settings = {}
    for name, value in runtime.get("environment", {}).items():
        if isinstance(value, bool):
            numeric = (
                name.startswith("OPEN_AUDIO_LLM_ENABLE_")
                or name in {"OPEN_AUDIO_LLM_TARGET_SOT", "OPEN_AUDIO_LLM_TARGET_SOT_VLLM"}
                or (name.startswith("VLLM_") and name != "VLLM_DEBUG_LOG_API_SERVER_RESPONSE")
            )
            value = int(value) if numeric else str(value).lower()
        settings[name] = str(value)
    check_environment_credentials(settings)
    settings["CUDA_VISIBLE_DEVICES"] = ",".join(map(str, runtime.get("gpus", [])))
    if "pythonpath" in runtime:
        settings["PYTHONPATH"] = os.pathsep.join(runtime["pythonpath"])
    for key, env in (
        ("omp", "OMP_NUM_THREADS"),
        ("mkl", "MKL_NUM_THREADS"),
        ("openblas", "OPENBLAS_NUM_THREADS"),
    ):
        if key in runtime.get("threads", {}):
            settings[env] = str(runtime["threads"][key])
    distributed = runtime.get("distributed", {})
    if distributed:
        settings["NPROC_PER_NODE"] = str(distributed["processes"])
        settings["MASTER_PORT"] = str(distributed["port"])
    if config["task"]["kind"] == "train" and effective_file is not None:
        # Trainers check online streams against the declared ones (data_streams.approve).
        from .data_streams import ENV

        settings[ENV] = str(effective_file)
        tracking = config.get("tracking", {})
        if tracking.get("enabled"):
            run_id = tracking_run_id(tracking, Path(effective_file).parent)
            if run_id:
                settings["WANDB_RUN_ID"] = run_id
    if config["task"]["kind"] == "train":
        # The CPU recorder owns W&B; DDP workers only write their existing metrics.
        settings.update(WANDB_MODE="disabled", WANDB_DISABLED="true")
    return settings


def child_environment(config, effective_file=None):
    env = {
        k: v
        for k, v in os.environ.items()
        if k not in BUSINESS_ENV
        and (not k.startswith("VLLM_") or k == "VLLM_API_KEY")
        and not k.startswith("OPEN_AUDIO_LLM_ENABLE_")
        and not k.startswith("AMPHION_TSASR_")
        and k not in {"COT_AUDIO_CHUNKED_ATTN", "COT_TSASR_ENROLL_RANDOM"}
    }
    env.update(runtime_environment(config, effective_file))
    if effective_file and config.get("cluster") and config["task"]["kind"] == "train":
        processes = config["runtime"].get("distributed", {}).get("processes", 1)
        if processes * config["cluster"].get("nodes", 1) > 1:
            if "TORCH_FR_BUFFER_SIZE" not in env:
                env.setdefault("TORCH_NCCL_TRACE_BUFFER_SIZE", "2000")
            env.setdefault("TORCH_NCCL_DUMP_ON_TIMEOUT", "1")
            env.setdefault("TORCH_NCCL_ENABLE_MONITORING", "1")
            if "TORCH_FR_DUMP_TEMP_FILE" not in env:
                env.setdefault("TORCH_NCCL_DEBUG_INFO_TEMP_FILE", str(Path(effective_file).parent / "logs/nccl-rank"))
    return env


def with_credentials(cmd, credentials_file):
    if not credentials_file:
        return cmd
    return [
        "bash",
        "-c",
        (
            'source "$1" >/dev/null 2>&1 || { echo "Failed to load credentials file" >&2; exit 1; }; '
            'shift; exec "$@"'
        ),
        "credentials",
        credentials_file,
        *cmd,
    ]


def command(config, effective_file=None):
    runtime, task = config["runtime"], config["task"]
    python = runtime["python"]
    if task["kind"] == "serve":
        cmd = [python, "-m", "vllm.entrypoints.cli.main", "serve", task["model"]]
    elif task.get("executable"):
        cmd = [task["executable"]]
    elif task.get("script"):
        cmd = [python, task["script"]]
    elif task.get("module"):
        if task["kind"] == "train":
            dist = runtime["distributed"]
            cmd = [
                python,
                "-m",
                "torch.distributed.run",
                "--nproc_per_node",
                str(dist["processes"]),
                "--master_port",
                str(dist["port"]),
            ]
            if "nodes" in dist:
                # Filled from the cluster's node layout when the job starts.
                cmd += [
                    "--nnodes",
                    str(dist["nodes"]),
                    "--node_rank",
                    str(dist["node_rank"]),
                    "--master_addr",
                    dist["master_addr"],
                ]
            if config.get("training_scope") == "control_only":
                cmd.append(config["recording"]["control_export"]["path"])
            else:
                cmd += ["--module", task["module"]]
        else:
            cmd = [python, "-m", task["module"]]
    else:
        raise ValueError("task requires module, script or executable")
    options = dict(task.get("arguments", {}))
    data = config.get("data", {})
    if data.get("config"):
        options["--data_config"] = data["config"]
    if config.get("evaluation") and task["kind"] == "train":
        # Written by the launcher's pre-training AmphionEval check.
        options["--amphion_eval_check"] = (
            str(Path(effective_file).parent / "amphion-eval-check.json")
            if effective_file else "<attempt>/amphion-eval-check.json"
        )
    storage = config.get("storage")
    if storage and task["kind"] == "train":
        options["--storage_sync"] = {
            k: storage[k] for k in ("executable", "remote", "local_root")
        }
        if storage.get("defer_final"):
            options["--storage_sync"]["defer_final"] = True
    if task.get("accepts_config"):
        options["--config"] = str(effective_file or "<effective.yaml>")
    cmd += task_arguments(task, options)
    return with_credentials(cmd, runtime.get("credentials_file"))


def preview(config, effective_file=None):
    if "cluster" in config:
        from .cluster import submit_command
        from .code_snapshot import pin_source

        attempt = Path(effective_file).parent
        config = pin_source(config, dry_run=True)
        return {
            "config": config,
            "cluster_submit_command": submit_command(config, attempt, dry_run=True),
        }
    from .gpu_guard import guarded_gpus, policy

    rule = policy()
    return {
        "config": config,
        "gpu_cap": (
            {**rule, "guarded": guarded_gpus(config["runtime"].get("gpus", []), rule),
             "declared_peak_mib": config["runtime"].get("gpu_memory_mib")}
            if rule and guarded_gpus(config["runtime"].get("gpus", []), rule) else None
        ),
        "command": command(config, effective_file),
        "shell_command": shlex.join(command(config, effective_file)),
        "runtime_settings": runtime_environment(config, effective_file),
        "preflight_commands": [
            command({**config, "task": task}, effective_file)
            for task in config.get("preflight", [])
        ],
    }
