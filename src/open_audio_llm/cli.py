"""Configuration-only public launcher and experiment execution records."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import shlex
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from contextlib import ExitStack, contextmanager, nullcontext
from datetime import datetime, timezone
from pathlib import Path

import yaml

from .code_snapshot import check_control_export
from .data_streams import scope_status, verify_scope
from .gpu_guard import (
    EXIT_BREACH,
    ROOT_ENV,
    Watchdog,
    guarded_gpus,
    policy,
    register,
    unregister,
)
from .gpu_guard import preflight as gpu_preflight
from .handoff import HANDOFF_SCHEMA_VERSION
from .integrations.vllm import require_vllm_version
from .run_config import (
    absolute,
    check_credentials,
    check_training_inputs,
    child_environment,
    command,
    load_config,
    load_effective_config,
    load_record_config,
    preview,
    resolve_data_paths,
    with_credentials,
)
from .storage import StorageError, archive_checkpoints, checkpoint_manifest, preflight_problems, push, remote_path, restored_input

# W&B is only a record (user, 2026-12-04): a recorder that cannot reach W&B never fails, stops or delays the run. A dead
# recorder is restarted this often; it resumes the same W&B run and uploads what it has not seen from the saved logs.
TRACKER_RESTART_SECONDS = 600
TRACKER_FORBIDDEN = 77
TRACKING_DENIED = "W&B 未核实，HTTP 403，已停止自动重试。请检查访问权限后补录 "
TRACKING_PENDING = "W&B 未核实，实验不受影响；记录进程会重试，也可事后补录："

VLLM_RPC_BASE_MAX_BYTES = 107 - len("/00000000-0000-0000-0000-000000000000")


def now():
    return datetime.now(timezone.utc).isoformat()


def _write_atomic(path, text):
    temporary = path.with_name(f"{path.name}.tmp")
    try:
        temporary.write_text(text)
        temporary.replace(path)
    except OSError:
        temporary.unlink(missing_ok=True)
        raise


def write_json(path, value):
    _write_atomic(path, json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def write_yaml(path, value):
    _write_atomic(path, yaml.safe_dump(value, allow_unicode=True, sort_keys=False))


def handoff_summary(delivery):
    return {
        key: delivery.get(key)
        for key in ("checkpoint", "checkpoint_remote", "selection", "global_step")
    }


def handoff_line(status):
    handoff = status.get("checkpoint_handoff")
    if not handoff:
        return ""
    location = handoff["checkpoint_remote"] or f"{handoff['checkpoint']}（未上传，仅本地）"
    return f"交付 checkpoint（{handoff['selection']}，step {handoff['global_step']}）：`{location}`。\n\n"


def storage_line(status):
    storage = status.get("storage")
    if not storage:
        return ""
    if storage.get("pending_checkpoint") and not (storage.get("problem") or storage.get("checkpoint_problems")):
        return f"最终 checkpoint 待 CPU 归档 `{storage['pending_checkpoint']}`。\n\n"
    problems = [storage["problem"]] if "problem" in storage else []
    problems += [p["problem"] for p in storage.get("checkpoint_problems", [])]
    if not problems:
        return f"对象存储：已同步到 `{storage['remote']}`。\n\n"
    causes = "；".join(f"{p['cause']}（{p['detail']}）" for p in problems)
    return f"对象存储：同步有问题：{causes}。\n\n"


def update_readme(path, status):
    start, end = "<!-- execution-status -->", "<!-- /execution-status -->"
    content = (
        path.read_text()
        if path.exists()
        else (
            "# 执行记录\n\n[生效配置](effective.yaml)、[状态](status.json)、[日志](logs/)、[产物](artifacts/)。\n"
        )
    )
    scope = "**仅供对照，禁止交付。**\n\n" if status.get("training_scope") == "control_only" else ""
    block = (
        f"{start}\n\n执行状态：{status['execution']}；质量状态：{status.get('quality', '未核实')}。\n\n"
        f"{scope}"
        f"开始：{status.get('started', '未知')}；结束：{status.get('ended', '未结束')}；"
        f"退出码：{status.get('exit_code', '未知')}。\n\n{handoff_line(status)}{storage_line(status)}{end}"
    )
    if start in content and end in content:
        left, rest = content.split(start, 1)
        content = left + block + rest.split(end, 1)[1]
    else:
        content = content.rstrip() + "\n\n" + block + "\n"
    path.write_text(content)


@contextmanager
def execution_lock(path):
    with path.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def attempt_lock(attempt):
    return execution_lock(attempt.parent / f".{attempt.name}.lock")


@contextmanager
def idle_task_lock(config_path, directory, selected):
    from .cluster import TERMINAL_JOB_STATES, job_status, pending_jobs

    previous = pending_jobs(directory, selected)
    for prior in previous:
        job = job_status(config_path, prior)
        if job["acp_state"] not in TERMINAL_JOB_STATES:
            raise ValueError(f"ACP job {job['job']} for {prior} is {job['acp_state']}. Wait for the job to finish")
    with execution_lock(directory / ".execution.lock"):
        if pending_jobs(directory, selected) != previous:
            raise ValueError("The pending ACP jobs changed during the check. Verify the latest attempt before retrying")
        yield


def latest_attempt(directory):
    return max((path for path in directory.glob("[0-9]*") if path.name.isdigit()),
               key=lambda path: int(path.name), default=None)


def next_attempt(directory):
    latest = latest_attempt(directory)
    return directory / f"{int(latest.name) + 1 if latest else 1:03d}"


def read_status(attempt):
    path = attempt / "status.json"
    return json.loads(path.read_text()) if path.exists() else {}


def allocate(config_path, resume=None, dry_run=False):
    raw = yaml.safe_load(config_path.read_text())
    recording = raw.get("recording", {})
    directory = Path(absolute(recording["attempts_dir"]["path"], config_path.parent))
    attempt = Path(resume).absolute() if resume else next_attempt(directory)
    if resume:
        if attempt.parent != directory or not (attempt / "effective.yaml").is_file():
            raise ValueError("--resume must select an existing attempt of this task")
        status = read_status(attempt)
        if status.get("execution") == "completed":
            raise ValueError("A completed attempt cannot be resumed")
        config = load_effective_config(attempt)
        verify_scope(config, status)
        check_credentials(config)
        if not config["task"].get("resume_supported"):
            raise ValueError(
                "This task does not support in-place resume; select --task for a new attempt"
            )
        check_control_export(config, frozen=True)
        check_training_inputs(config)
        config["recording"]["resuming"] = True
    else:
        config = load_config(config_path, attempt)
    if config.get("storage"):
        remote_path(attempt, config["storage"])
    if not dry_run:
        directory.mkdir(parents=True, exist_ok=True)
        if not resume:
            attempt.mkdir(exist_ok=False)
        (attempt / "logs").mkdir(exist_ok=True)
        (attempt / "artifacts").mkdir(exist_ok=True)
    return config, attempt


def sync_attempt(attempt, storage, status, *, checkpoints=()):
    """Mirror the whole execution record; a storage failure never changes the exit code."""
    remote = remote_path(attempt, storage)
    config = {}
    if (attempt / "effective.yaml").is_file():
        config = load_effective_config(attempt, allow_parameters_only=True)
    if checkpoints:
        from .scripts.sync_wandb import preserve_trainer_history

        for output in {checkpoint.parent for checkpoint in checkpoints}:
            preserve_trainer_history(output)
    handoff = status.get("checkpoint_handoff")
    delivery_path = None
    if checkpoints and not (handoff or {}).get("checkpoint_remote"):
        target = config.get("task", {}).get("arguments", {}).get("--checkpoint_handoff")
        if target and Path(target).is_file():
            path = Path(target)
            if not path.resolve().is_relative_to(attempt.resolve()) or path.is_symlink():
                raise ValueError("Checkpoint handoff must be a file within the attempt")
            delivery = json.loads(path.read_text())
            if handoff and delivery["checkpoint"] != handoff["checkpoint"]:
                raise ValueError("Checkpoint handoff does not match the attempt status")
            handoff = status["checkpoint_handoff"] = handoff_summary(delivery)
            delivery_path = path
        elif handoff:
            raise ValueError("Checkpoint handoff is missing from the attempt")
    previous = status.get("storage", {})
    status["storage"] = {"remote": remote}
    if previous.get("remote") == remote and not previous.get("pending_checkpoint"):
        failed = previous.get("checkpoint_problems", [])
    else:
        latest = {
            record["checkpoint"]: record
            for log in sorted(attempt.glob("artifacts/**/storage-uploads.json"))
            for record in json.loads(log.read_text())
        }
        failed = [
            {"checkpoint": checkpoint, "problem": record["problem"]}
            for checkpoint, record in latest.items()
            if "problem" in record
        ]
    try:
        # Records (status, logs, README) legitimately change, so the remote mirrors local.
        transfer = push(attempt, remote, storage, overwrite=True)
        failed = [item for item in failed if Path(item["checkpoint"]) not in checkpoints]
        if delivery_path and not handoff.get("checkpoint_remote"):
            for checkpoint in checkpoints:
                if str(checkpoint.resolve()) != handoff["checkpoint"]:
                    continue
                delivery["checkpoint_remote"] = remote_path(checkpoint, storage)
                write_json(delivery_path, delivery)
                handoff["checkpoint_remote"] = delivery["checkpoint_remote"]
                push(delivery_path, remote_path(delivery_path, storage), storage, overwrite=True)
                break
        status["storage"].update(synced=now(), uploaded=transfer["uploaded"], unchanged=transfer["unchanged"])
    except StorageError as exc:
        status["storage"]["problem"] = exc.problem
    if failed:
        status["storage"]["checkpoint_problems"] = failed
    if previous.get("pending_checkpoint") and (failed or "problem" in status["storage"]):
        status["storage"]["pending_checkpoint"] = previous["pending_checkpoint"]
    line = storage_line(status).strip()
    if "problem" in status["storage"] or failed:
        print(line, file=sys.stderr)
    finalizing = previous.get("pending_checkpoint") and "pending_checkpoint" not in status["storage"]
    with tempfile.TemporaryDirectory() if finalizing else nullcontext(attempt) as records:
        status_file = Path(records) / "status.json"
        write_json(status_file, status)
        update_readme(attempt / "README.md", status)
        if "problem" not in status["storage"]:
            for source in (status_file, attempt / "README.md"):
                try:
                    push(source, remote + "/", storage, overwrite=True)
                except StorageError as exc:
                    print(f"对象存储：{source.name} 同步失败：{exc}", file=sys.stderr)
                    status["storage"].pop("synced", None)
                    status["storage"]["problem"] = exc.problem
                    if previous.get("pending_checkpoint"):
                        status["storage"]["pending_checkpoint"] = previous["pending_checkpoint"]
                    write_json(attempt / "status.json", status)
                    update_readme(attempt / "README.md", status)
        if finalizing and "problem" not in status["storage"]:
            write_json(attempt / "status.json", status)
    return "problem" not in status["storage"] and not failed


def needs_local_vllm(config):
    task = config["task"]
    if task.get("backend") == "vllm" and (
        task["kind"] in {"serve", "rollout"} or not task.get("server_url")
    ):
        return True
    if (
        task["kind"] != "train"
        or task.get("module") != "open_audio_llm.integrations.ms_swift.train"
        or task.get("positional", [])[:1] != ["grpo"]
    ):
        return False
    arguments = task.get("arguments", {})
    if str(arguments.get("--use_vllm")).lower() in {"true", "1"} or "--use_vllm" in task.get("flags", []):
        return True
    data = config.get("data", {}).get("config") or arguments.get("--data_config")
    if not data:
        return False
    catalog = yaml.safe_load((Path(config["runtime"]["cwd"]) / data).read_text())
    rollout = catalog.get("rollout") if isinstance(catalog, dict) else None
    return isinstance(rollout, dict) and rollout.get("engine") == "vllm"


def vllm_ipc_environment(config, env, stack):
    """Keep vLLM's <base>/<uuid> within Linux's filesystem socket limit."""
    task = config["task"]
    if (
        task["kind"] == "train"
        and task.get("arguments", {}).get("--vllm_mode") == "server"
    ):
        return env
    if not needs_local_vllm(config):
        return env

    cwd = Path(config["runtime"]["cwd"])
    base = env.get("VLLM_RPC_BASE_PATH")
    if base is not None:
        size = len(os.fsencode(base))
        if size > VLLM_RPC_BASE_MAX_BYTES:
            raise ValueError(
                f"VLLM_RPC_BASE_PATH is too long ({size} bytes). Use at most "
                f"{VLLM_RPC_BASE_MAX_BYTES} bytes so /<uuid> fits the 107-byte IPC limit."
            )
        directory = cwd / base
        if not base or not directory.is_dir() or not os.access(
            directory, os.W_OK | os.X_OK
        ):
            raise ValueError("VLLM_RPC_BASE_PATH must be an existing writable directory")
        return env

    for name in ("TMPDIR", "TEMP", "TMP"):
        if not env.get(name):
            continue
        directory = os.path.abspath(cwd / env[name])
        if len(os.fsencode(directory)) > VLLM_RPC_BASE_MAX_BYTES:
            base = stack.enter_context(
                tempfile.TemporaryDirectory(prefix="oal-", dir="/tmp")
            )
            return {**env, "VLLM_RPC_BASE_PATH": base}
        if os.path.isdir(directory) and os.access(directory, os.W_OK | os.X_OK):
            break
    return env


def training_runtime(config, env):
    runtime = config["runtime"]
    try:
        process = subprocess.run(
            [runtime["python"], str(Path(__file__).with_name("training_runtime.py")), config["task"].get("script", "")],
            env=env, cwd=runtime["cwd"], capture_output=True, text=True, check=True, timeout=30,
        )
        description = json.loads(process.stdout)
        snapshot = config.get("recording", {}).get("code_snapshot")
        if snapshot and "source" in description:
            source = description["source"]
            for key in ("commit", "dirty"):
                source.pop(key, None)
                if key in snapshot:
                    source[key] = snapshot[key]
            source["snapshot_sha256"] = snapshot["sha256"]
        return description
    except (OSError, subprocess.SubprocessError, ValueError) as exc:
        return {"python": runtime["python"], "error": type(exc).__name__}


def backend_preflight(config, env):
    task = config["task"]
    if needs_local_vllm(config):
        process = subprocess.run(
            [
                config["runtime"]["python"],
                "-c",
                "import importlib.util; from importlib.metadata import version; "
                "assert importlib.util.find_spec('vllm'), 'vLLM is unavailable'; print(version('vllm'))",
            ],
            env=env,
            cwd=config["runtime"]["cwd"],
            stdout=subprocess.PIPE,
            text=True,
            check=True,
        )
        version = process.stdout.strip()
        require_vllm_version(version)
        return {"backend": "vllm", "version": version}
    if task.get("server_url"):
        import urllib.request

        with urllib.request.urlopen(
            task["server_url"].rstrip("/") + "/version", timeout=10
        ) as response:
            info = json.load(response)
        version = info.get("version")
        if not isinstance(version, str) or not version:
            raise ValueError("vLLM server did not return its runtime version")
        require_vllm_version(version)
        return {
            "backend": "vllm",
            "server": task["server_url"],
            "version": version,
        }
    return {"backend": task.get("backend", "not-applicable")}


def amphion_eval_check(config, attempt):
    """Refuse to train when AmphionEval would reject the evaluation or the handoff."""
    from packaging.version import Version

    evaluation = config["evaluation"]
    cmd = [evaluation["python"], "-m", "amphion_eval.cli", "open-audio-llm", "check",
           "--config", evaluation["config"]]
    cmd = with_credentials(cmd, config.get("tracking", {}).get("credentials_file"))
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    process = subprocess.run(cmd, capture_output=True, text=True, env=env,
                             cwd=config["runtime"]["cwd"], timeout=600)
    try:
        report = json.loads(process.stdout.strip().splitlines()[-1])
    except (IndexError, ValueError):
        raise RuntimeError(
            "AmphionEval check did not run (needs amphion-eval >= 0.3.0, see requirements-eval.txt): "
            + (process.stdout + process.stderr).strip()[-1000:]
        ) from None
    if not isinstance(report, dict) or not isinstance(report.get("ok"), bool):
        raise TypeError("AmphionEval check must return a JSON object with a boolean ok field")
    if report["ok"] and process.returncode:
        raise RuntimeError(f"AmphionEval check exited with code {process.returncode} despite reporting success")
    write_json(attempt / "amphion-eval-check.json", report)
    if not report["ok"] or report.get("problems"):
        raise ValueError("AmphionEval config check failed: " + "; ".join(report.get("problems", [])))
    version = report.get("amphion_eval_version")
    if not isinstance(version, str) or Version(version) < Version("0.3.0"):
        raise ValueError("AmphionEval check requires amphion_eval_version >= 0.3.0")
    if report.get("handoff_schema") != HANDOFF_SCHEMA_VERSION:
        raise ValueError(
            f"AmphionEval {report.get('amphion_eval_version')} reads handoff schema "
            f"{report.get('handoff_schema')}, training writes {HANDOFF_SCHEMA_VERSION}; "
            "install the amphion-eval pinned in requirements-eval.txt"
        )


def tracked_command(config, attempt):
    tracking = config["tracking"]
    python = tracking["python"]
    cmd = [python, "-m", "open_audio_llm.run_tracking", "--attempt", str(attempt)]
    return with_credentials(cmd, tracking.get("credentials_file"))


def execute(config, attempt):
    effective = attempt / "effective.yaml"
    env = child_environment(config, effective)
    log_to_stderr = (
        config["task"]["kind"] == "serve"
        and config["recording"].get("process_log") == "stderr"
    )
    process_log = attempt / "logs/process.log"
    write_yaml(effective, config)
    status = {
        "execution": "starting",
        **scope_status(config),
        "quality": "未核实",
        "started": now(),
        "config_file": config["config_file"],
        "attempt": str(attempt),
        "command": command(config, effective),
        "history": read_status(attempt).get("history", []),
    }
    if (attempt / "status.json").exists():
        previous = read_status(attempt)
        status["history"] = [
            *previous.get("history", []),
            {k: v for k, v in previous.items() if k != "history"},
        ]
    write_json(attempt / "status.json", status)
    update_readme(attempt / "README.md", status)
    if config["task"]["kind"] == "train":
        env["OPEN_AUDIO_LLM_TRAINING_SESSION"] = status["started"]
    print(
        json.dumps(
            {
                "attempt": str(attempt),
                "execution": "starting",
                "log": "stderr" if log_to_stderr else str(process_log),
            },
            ensure_ascii=False,
        ),
        flush=True,
    )
    children = []
    interrupted = None

    def forward(signum, frame):
        nonlocal interrupted
        interrupted = signum
        # Signal the complete process group, including torchrun workers.
        for child in children:
            if child.poll() is None:
                os.killpg(child.pid, signum)

    original = {s: signal.signal(s, forward) for s in (signal.SIGINT, signal.SIGTERM)}
    code = 1
    tracker = None
    backfill = None
    storage = config.get("storage")
    inputs = ExitStack()
    restored = []
    dog = None
    try:
        # Per-card memory cap of a shared host (gpu_guard): refuse before anything starts.
        gpus = config["runtime"].get("gpus", [])
        problems = gpu_preflight(gpus, config["runtime"].get("gpu_memory_mib"))
        if problems:
            raise ValueError("GPU memory budget: " + "; ".join(problems))
        if guarded_gpus(gpus, policy()):
            register(os.getpid(), gpus, config["runtime"]["gpu_memory_mib"])
            env[ROOT_ENV] = str(os.getpid())
        if config["task"]["kind"] == "train" and not config["task"].get("executable"):
            status["runtime"] = training_runtime(config, env)
            write_json(attempt / "status.json", status)
        if storage:
            # Fail before training rather than at the first checkpoint upload.
            problems = preflight_problems(storage, attempt)
            if problems:
                raise ValueError("Object storage is unusable: " + "; ".join(problems))
        for target in sorted(set((storage or {}).get("restore", []))):
            if inputs.enter_context(restored_input(target, storage)):
                restored.append(target)
        if restored:
            status["storage_restored"] = restored
        check_training_inputs(config, status.get("runtime"))
        if not config["recording"].get("resuming"):
            for source, destination in (
                config.get("experiment", {}).get("copies", {}).items()
            ):
                shutil.copy2(source, destination)
        data = config.get("data", {})
        if data.get("config") and not config["recording"].get("resuming"):
            source = Path(data["config"])
            raw = source.read_bytes()
            selected = yaml.safe_load(raw)
            resolve_data_paths(selected, source.resolve().parent)
            data.update(
                source_config=str(source), source_sha256=hashlib.sha256(raw).hexdigest()
            )
            frozen = attempt / "data-effective.yaml"
            write_yaml(frozen, selected)
            data["config"] = str(frozen)
            for step in config.get("preflight", []):
                if step.get("arguments", {}).get("--data_config") == str(source):
                    step["arguments"]["--data_config"] = str(frozen)
            write_yaml(effective, config)
            status["command"] = command(config, effective)
        if config["task"]["kind"] == "train" and (
            data.get("config") or any(stream.get("data_config") for stream in config.get("data_streams") or [])
        ):
            check = subprocess.run(
                [config["runtime"]["python"], str(Path(__file__).with_name("data_streams.py")), str(effective)],
                env={**env, "CUDA_VISIBLE_DEVICES": ""},
                cwd=config["runtime"]["cwd"],
                stderr=subprocess.PIPE,
                text=True,
                check=False,
            )
            if check.returncode:
                raise ValueError(f"Data stream gate: {check.stderr.strip() or check.returncode}")
        worker_env = vllm_ipc_environment(config, env, inputs)
        write_json(attempt / "backend.json", backend_preflight(config, env))
        if config.get("evaluation"):
            amphion_eval_check(config, attempt)
        if config.get("tracking", {}).get("enabled"):
            tracking_env = dict(env)
            tracking_env.pop("WANDB_DISABLED", None)
            tracking_env.pop("WANDB_MODE", None)
            tracking_env["CUDA_VISIBLE_DEVICES"] = ""
            if config["tracking"].get("pythonpath"):
                tracking_env["PYTHONPATH"] = os.pathsep.join(
                    config["tracking"]["pythonpath"]
                )
            for marker in (
                "wandb-start-verification.json",
                "wandb-verification.json",
                "tracking-stop.json",
            ):
                stale = attempt / marker
                if stale.exists():
                    stale.rename(attempt / f"{stale.stem}-{time.time_ns()}.json")

            def start_tracker():
                try:
                    with (attempt / "logs/wandb.log").open("a") as log:
                        started = subprocess.Popen(
                            tracked_command(config, attempt),
                            env=tracking_env,
                            stdout=log,
                            stderr=subprocess.STDOUT,
                            start_new_session=True,
                        )
                except OSError as exc:
                    status["tracking"] = TRACKING_PENDING + backfill
                    print(f"W&B recorder could not start ({exc}); the run goes on", file=sys.stderr)
                    return None, time.monotonic()
                children.append(started)
                return started, time.monotonic()

            backfill_env = ["env", "-u", "WANDB_DISABLED", "-u", "WANDB_MODE", "CUDA_VISIBLE_DEVICES="]
            if config["tracking"].get("pythonpath") or "pythonpath" in config["runtime"]:
                backfill_env.append(f"PYTHONPATH={tracking_env['PYTHONPATH']}")
            backfill = shlex.join([*backfill_env, *tracked_command(config, attempt), "--backfill"])
            tracker, tracker_started = start_tracker()
            deadline = tracker_started + config["tracking"].get("startup_timeout", 180)
        for preparation in config.get("preflight", []):
            if interrupted:
                raise KeyboardInterrupt()
            prepared = {**config, "task": preparation}
            prepared_env = {**env, "CUDA_VISIBLE_DEVICES": ""}
            with (attempt / "logs/preflight.log").open("a") as log:
                process = subprocess.Popen(
                    command(prepared, effective),
                    cwd=config["runtime"]["cwd"],
                    env=prepared_env,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                )
            children.append(process)
            code = process.wait()
            if code:
                raise subprocess.CalledProcessError(code, process.args)
        if interrupted:
            raise KeyboardInterrupt()
        with (nullcontext(sys.stderr) if log_to_stderr else process_log.open("a")) as log:
            process = subprocess.Popen(
                command(config, effective),
                env=worker_env,
                cwd=config["runtime"]["cwd"],
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            children.append(process)
            status.update(execution="running", pid=process.pid)
            write_json(attempt / "status.json", status)
            dog = Watchdog(os.getpid(), config["runtime"].get("gpus", []))
            while process.poll() is None:
                breach = dog.check()
                if breach:
                    status["gpu_guard"] = f"stopped: {breach}"
                    dog.terminate()
                    break
                if backfill is not None and not interrupted:
                    stopped = tracker is None or tracker.poll() is not None
                    if deadline is not None and (stopped or time.monotonic() >= deadline):
                        deadline = None
                        if tracker is not None and not (attempt / "wandb-start-verification.json").exists():
                            status["tracking"] = TRACKING_PENDING + backfill
                            write_json(attempt / "status.json", status)
                            print("W&B startup not verified (logs/wandb.log); the run goes on", file=sys.stderr)
                    if tracker is not None and tracker.returncode == TRACKER_FORBIDDEN:
                        if "tracking_error" not in status:
                            status["tracking_error"] = "http_403"
                            status["tracking"] = TRACKING_DENIED + backfill
                            write_json(attempt / "status.json", status)
                            print("W&B returned HTTP 403. Automatic retries paused. Check access before backfill.", file=sys.stderr)
                    elif stopped and time.monotonic() - tracker_started >= TRACKER_RESTART_SECONDS:
                        tracker, tracker_started = start_tracker()
                time.sleep(0.1)
            code = process.wait()
            status["process_exit_code"] = code
            if code < 0:
                code = 128 - code
            if status.get("gpu_guard"):
                code = EXIT_BREACH
            if dog.active:
                status["gpu_peak_mib"] = dog.peak
        result_path = config.get("recording", {}).get("result")
        if result_path and Path(result_path).exists():
            result = json.loads(Path(result_path).read_text())
            status["result"] = result
            quality_field = config["recording"].get("quality_field", "passed")
            if quality_field in result:
                status["quality"] = "通过" if result[quality_field] else "未达标"
        handoff = config["task"].get("arguments", {}).get("--checkpoint_handoff")
        if handoff and Path(handoff).is_file():
            status["checkpoint_handoff"] = handoff_summary(json.loads(Path(handoff).read_text()))
        if code == 0 and storage and storage.get("defer_final"):
            marker = attempt / "artifacts/training/deferred-checkpoint.json"
            if marker.is_file():
                pending = json.loads(marker.read_text())
                if pending["session"] == status["started"]:
                    status["storage"] = {"remote": remote_path(attempt, storage), "pending_checkpoint": pending["name"]}
        status["execution"] = "completed" if code == 0 else "failed"
    except (
        OSError,
        ValueError,
        RuntimeError,
        KeyError,
        yaml.YAMLError,
        subprocess.SubprocessError,
        KeyboardInterrupt,
    ) as exc:
        if code == 0:
            code = 1
        status.update(execution="failed", error=f"{type(exc).__name__}: {exc}")
        print(status["error"], file=sys.stderr)
    finally:
        if interrupted:
            code = 128 + interrupted
            status["execution"] = "interrupted"
        status.update(ended=now(), exit_code=code)
        write_json(attempt / "status.json", status)
        if backfill is not None:
            # also when the recorder is dead: a later backfill run stops at this marker
            write_json(attempt / "tracking-stop.json", {"exit_code": code})
            if tracker is not None and tracker.poll() is None:
                try:
                    tracker.wait(timeout=config["tracking"].get("finish_timeout", 90))
                except subprocess.TimeoutExpired:
                    os.killpg(tracker.pid, signal.SIGTERM)
            if tracker is not None and tracker.poll() == TRACKER_FORBIDDEN:
                status["tracking_error"] = "http_403"
                status["tracking"] = TRACKING_DENIED + backfill
            elif (
                tracker is None
                or tracker.poll() != 0
                or not (attempt / "wandb-verification.json").exists()
            ):
                status["tracking"] = TRACKING_PENDING + backfill
            else:
                status["tracking"] = json.loads(
                    (attempt / "wandb-verification.json").read_text()
                )
        for child in children:
            if child.poll() is None:
                os.killpg(child.pid, signal.SIGTERM)
                try:
                    child.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    os.killpg(child.pid, signal.SIGKILL)
                    child.wait()
        for sig, handler in original.items():
            signal.signal(sig, handler)
        unregister(os.getpid(), config["runtime"].get("gpus", []))
        inputs.close()
        write_json(attempt / "status.json", status)
        update_readme(attempt / "README.md", status)
        if storage and not status.get("storage", {}).get("pending_checkpoint"):
            sync_attempt(attempt, storage, status)
        print(
            json.dumps(
                {
                    "attempt": str(attempt),
                    "execution": status["execution"],
                    "exit_code": code,
                    **({"storage": status["storage"]} if "storage" in status else {}),
                },
                ensure_ascii=False,
            )
        )
    return code


def run_recipe(path, resume=None, dry_run=False):
    if dry_run:
        config, attempt = allocate(path, resume, dry_run)
        print(
            yaml.safe_dump(
                preview(config, attempt / "effective.yaml"),
                allow_unicode=True,
                sort_keys=False,
            )
        )
        return 0
    raw = yaml.safe_load(path.read_text())
    directory = Path(absolute(raw["recording"]["attempts_dir"]["path"], path.parent))
    directory.mkdir(parents=True, exist_ok=True)
    with idle_task_lock(path, directory, resume):
        config, attempt = allocate(path, resume, dry_run)
        with attempt_lock(attempt):
            if "cluster" in config:
                from .cluster import submit
                from .data_streams import data_risk_problems

                # The node runs the launcher of runtime.pythonpath, which may predate the data gates: check the data
                # risks here, where the catalogs are readable, before anything is submitted.
                problems = data_risk_problems(config, before_submission=True)
                if problems:
                    error = "Data stream gate: " + "; ".join(problems)
                    if resume:
                        raise ValueError(error)
                    write_json(attempt / "status.json", {"execution": "failed", "error": error, "ended": now(),
                                                         **scope_status(config)})
                    print(error, file=sys.stderr)
                    return 2
                return submit(config, attempt)
            return execute(config, attempt)


def experiment(options):
    path = Path(options.config).absolute()
    manifest = yaml.safe_load(path.read_text())
    tasks = manifest["tasks"]
    identifiers = {task["id"] for task in tasks}
    if options.task and options.task not in identifiers:
        raise ValueError(f"Unknown task: {options.task}")
    if options.resume and not options.task:
        raise ValueError(
            "Experiment resume requires --task and an explicit attempt path"
        )
    completed = set()
    pending_states = {"submitting", "submission_unknown", "submitted", "starting", "running"}
    for task in tasks:
        recipe = Path(absolute(task["config"], path.parent))
        raw = yaml.safe_load(recipe.read_text())
        directory = Path(
            absolute(raw["recording"]["attempts_dir"]["path"], recipe.parent)
        )
        last_attempt = latest_attempt(directory)
        latest = read_status(last_attempt) if last_attempt else {}
        finished = latest.get("execution") == "completed"
        if finished:
            completed.add(task["id"])
        if options.task and task["id"] != options.task:
            continue
        if finished and not options.resume:
            print(f"{task['id']}: 已完成，跳过")
            continue
        if not set(task.get("depends_on", [])) <= completed:
            raise ValueError(f"{task['id']}: dependencies have not completed")
        if not options.task and last_attempt and not options.dry_run:
            state = latest.get("execution")
            if state in pending_states:
                message = f"{task['id']}: 上次执行记录为 {state}，请先核实任务状态，完成后再运行实验"
                if raw.get("cluster", {}).get("kind") == "acp" and state != "submitting":
                    message += "\n" + shlex.join([
                        "open-audio-llm", "cluster", "status", "--config", str(recipe),
                        "--attempt", str(last_attempt),
                    ])
                raise ValueError(message)
            raise ValueError(
                f"{task['id']}: select --task for a new attempt or --task and --resume to resume"
            )
        code = run_recipe(recipe, options.resume, options.dry_run)
        if not options.dry_run:
            latest = read_status(
                Path(options.resume).absolute()
                if options.resume
                else latest_attempt(directory)
            )
            update_readme(directory.parent / "README.md", latest)
            states = []
            for item in tasks:
                source = Path(absolute(item["config"], path.parent))
                settings = yaml.safe_load(source.read_text())
                records = Path(
                    absolute(
                        settings["recording"]["attempts_dir"]["path"], source.parent
                    )
                )
                entry = latest_attempt(records)
                states.append(
                    read_status(entry).get("execution") if entry else "pending"
                )
            summary = {
                "execution": "completed"
                if all(s == "completed" for s in states)
                else "partial",
                "quality": "未核实",
                "last_task": task["id"],
            }
            update_readme(path.parent / "README.md", summary)
            state = latest.get("execution")
            if state in pending_states:
                print(f"{task['id']}: 执行记录为 {state}，完成后再运行后续任务")
                return code
            if state != "completed":
                return code or latest.get("exit_code") or 1
        if code:
            return code
        completed.add(task["id"])
    return 0


def storage_sync(config_path, attempt, *, pending_only=False):
    """Upload an existing attempt, then drop local checkpoints the upload confirmed."""
    config_path, attempt = config_path.absolute(), attempt.absolute()
    raw = yaml.safe_load(config_path.read_text())
    directory = Path(absolute(raw["recording"]["attempts_dir"]["path"], config_path.parent))
    if attempt.parent != directory or not (attempt / "status.json").is_file():
        raise ValueError("--attempt must select an existing attempt of this task")
    storage = load_record_config(config_path, attempt).get("storage")
    if not storage:
        raise ValueError("The config has no storage section")
    with idle_task_lock(config_path, directory, attempt), attempt_lock(attempt):
        status = read_status(attempt)
        pending = status.get("storage", {}).get("pending_checkpoint")
        if pending_only and not pending:
            return 0
        checkpoints = archive_checkpoints(attempt)
        if pending:
            training = attempt / "artifacts/training"
            marker = json.loads((training / "deferred-checkpoint.json").read_text())
            checkpoint = training / pending
            if (status["execution"] != "completed" or status["storage"]["remote"] != remote_path(attempt, storage)
                    or marker["session"] != status["started"] or marker["name"] != pending
                    or checkpoint not in checkpoints or marker["files"] != checkpoint_manifest(checkpoint)):
                raise ValueError("Deferred checkpoint or archive destination changed. Kept local files.")
        if not sync_attempt(attempt, storage, status, checkpoints=checkpoints):
            return 1
        for checkpoint, original in checkpoints.items():
            if checkpoint.exists() and os.path.samestat(original, checkpoint.lstat()):
                shutil.rmtree(checkpoint)
    print(json.dumps({"attempt": str(attempt), "storage": status["storage"]}, ensure_ascii=False))
    return 0


def finalize_pending(config_path):
    raw = yaml.safe_load(config_path.read_text())
    directory = Path(absolute(raw["recording"]["attempts_dir"]["path"], config_path.absolute().parent))
    code = 0
    for attempt in sorted(directory.glob("[0-9]*")):
        if attempt.name.isdigit() and read_status(attempt).get("storage", {}).get("pending_checkpoint"):
            if storage_sync(config_path, attempt, pending_only=True):
                code = 1
    return code


def gpu_guard_command(options):
    from . import gpu_guard

    if options.operation == "status":
        rule = gpu_guard.policy()
        state = gpu_guard.cards() if rule else {}
        print(json.dumps({"policy": rule, "cards": {g: {k: state[g][k] for k in ("used", "total")}
                                                    | {"guarded_claims_mib": gpu_guard._claims(g)}
                                                    for g in (rule or {}).get("gpus", []) if g in state}}, indent=1))
        return 0
    gpus = [int(g) for g in options.gpus.split(",") if g.strip()]
    if options.operation == "wait-free":
        busy = gpu_guard.wait_free(gpus, below_mib=options.below_mib, timeout=options.timeout)
        if busy:
            print(f"still held by this user after {options.timeout:.0f}s (MiB): {busy}", file=sys.stderr)
            return 3
        return 0
    command = options.command[1:] if options.command[:1] == ["--"] else options.command
    if not command:
        raise ValueError("gpu-guard run needs a command after --")
    return gpu_guard.run(command, gpus, options.need_mib, options.log)


def evidence_command(options):
    from . import evidence

    if options.operation == "check":
        problems = evidence.check_record(options.record)
        print("\n".join(problems) if problems else "evidence record passes")
        return 1 if problems else 0

    def load(spec):
        name, run = spec.split("=", 1)
        if run.startswith("scores:"):  # per-item scores of a white-box or custom analysis
            return name, evidence.load_scores(run[len("scores:"):])
        return name, evidence.load_run(run, options.select, options.cluster_key)

    if options.operation == "profile":
        (bname, base), (cname, cand) = load(options.base), load(options.cand)
        result = evidence.profile(base, cand)
        result.update(base=bname, cand=cname)
        options.out.mkdir(parents=True, exist_ok=True)
        write_json(options.out / "profile.json", result)
        spec, unresolved = evidence.listening_spec(result, options.roots, f"{cname} vs {bname}")
        if spec["items"]:
            write_json(options.out / "listening-spec.json", spec)
        lines = [f"# {cname} vs {bname}", "",
                 (f"样本 {result['samples']}，独立录音（n_eff）{result['n_eff']}，参考类型 {result['reference_kinds']}，"
                  f"变差 {result['worse']}、变好 {result['better']}"), ""]
        if result["needs_listening"]:
            lines += ["**需要人或音频模型听**：" + "；".join(result["needs_listening"])
                      + ("（听审题：listening-spec.json，`amphion-data review build`）" if spec["items"] else ""), ""]
        for c in result["cases"]:
            lines += [f"- `{c['id']}`（{c['cluster']}，错字 +{c['delta_errors']}）多出：{' / '.join(c['inserted_by_cand']) or '无'}",
                      f"  - 参考：{c['reference']}", f"  - {bname}：{c['base']}", f"  - {cname}：{c['cand']}"]
        if unresolved:
            lines += ["", f"未找到音频文件：{', '.join(unresolved[:10])}"]
        (options.out / "profile.md").write_text("\n".join(lines) + "\n")
        print(options.out / "profile.md")
        return 0
    if options.operation == "calibrate":
        contrasts = []
        for spec in options.contrast:
            name, rest = spec.split("=", 1)
            base_run, cand_run, expect = rest.split(",")
            contrasts.append((name, load(f"b={base_run}")[1], load(f"c={cand_run}")[1], expect))
        result = evidence.calibrate(contrasts, options.metric)
    else:
        (bname, base) = load(options.base)
        runs = dict([(bname, base)] + [load(spec) for spec in options.run])
        result = evidence.effect(runs, options.metric, bname)
    options.out.parent.mkdir(parents=True, exist_ok=True)
    write_json(options.out, result)
    print(json.dumps(result, ensure_ascii=False, indent=1))
    return 0 if result.get("pass", True) else 1


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    for action in (
        "train",
        "eval",
        "serve",
        "rollout",
        "prepare",
        "synthesize",
        "model",
        "deploy",
    ):
        command_parser = sub.add_parser(action)
        command_parser.add_argument("--config", type=Path, required=action != "train")
        command_parser.add_argument("--dry-run", action="store_true")
        command_parser.add_argument("--resume", type=Path)
        if action == "train":
            diagnosis = command_parser.add_subparsers(dest="operation").add_parser(
                "diagnose", help="inspect local training throughput and bottlenecks")
            diagnosis.add_argument("--attempt", type=Path, required=True)
            diagnosis.add_argument("--after-step", type=int, default=0)
            diagnosis.add_argument("--gpu-timezone", help="IANA time zone of the GPU logger, e.g. UTC or Asia/Shanghai")
    experiment_parser = sub.add_parser("experiment")
    run_parser = experiment_parser.add_subparsers(
        dest="operation", required=True
    ).add_parser("run")
    run_parser.add_argument("--config", type=Path, required=True)
    run_parser.add_argument("--task")
    run_parser.add_argument("--resume", type=Path)
    run_parser.add_argument("--dry-run", action="store_true")
    storage = sub.add_parser("storage").add_subparsers(dest="operation", required=True)
    sync_parser = storage.add_parser("sync")
    finalize = storage.add_parser("finalize", help="archive pending final checkpoints from a CPU host")
    finalize.add_argument("--config", type=Path, required=True)
    sync_parser.add_argument("--config", type=Path, required=True)
    sync_parser.add_argument("--attempt", type=Path, required=True)
    inspect_parser = storage.add_parser("inspect", help="report local disk usage and checkpoint state without writing")
    inspect_parser.add_argument("--path", type=Path, nargs="+", required=True)
    inspect_parser.add_argument("--duplicates", action="store_true", help="hash same-size files to identify duplicate content")
    cluster_parser = sub.add_parser("cluster").add_subparsers(
        dest="operation", required=True
    )
    cluster_run = cluster_parser.add_parser("run")
    cluster_run.add_argument("--attempt", type=Path, required=True)
    cluster_run.add_argument("--checked-package", type=Path)
    status_parser = cluster_parser.add_parser("status", help="show the recorded and live ACP states")
    status_parser.add_argument("--config", type=Path, required=True)
    status_parser.add_argument("--attempt", type=Path, nargs="+", required=True)
    detail = status_parser.add_mutually_exclusive_group()
    detail.add_argument("--inspect", action="store_true", help="include stale records and local recovery options")
    detail.add_argument("--brief", action="store_true", help="show job states and progress without scanning artifacts")
    guard = sub.add_parser("gpu-guard", help="per-card GPU memory cap of a shared host").add_subparsers(
        dest="operation", required=True
    )
    guard_run = guard.add_parser("run", help="run a command under the cap: refuse, or stop it on a breach")
    guard_run.add_argument("--gpus", required=True, help="physical GPU indices, comma-separated")
    guard_run.add_argument("--need-mib", type=int, help="measured per-card peak of the job")
    guard_run.add_argument("--log", help="append the peak / stop line here")
    guard_run.add_argument("command", nargs=argparse.REMAINDER)
    guard_wait = guard.add_parser("wait-free", help="wait until this user's earlier processes released the cards")
    guard_wait.add_argument("--gpus", required=True)
    guard_wait.add_argument("--below-mib", type=int, default=512)
    guard_wait.add_argument("--timeout", type=float, default=300)
    guard.add_parser("status", help="the host's cap and what this user holds per card")
    evidence = sub.add_parser("evidence", help="evidence gates for iterating on a regression").add_subparsers(
        dest="operation", required=True
    )

    def runs_option(p, name, **kw):
        p.add_argument(name, action="append", metavar="NAME=RUN_DIR", **kw)

    prof = evidence.add_parser("profile", help="sample-by-sample comparison of the failing set + listening spec")
    prof.add_argument("--base", required=True, metavar="NAME=RUN_DIR")
    prof.add_argument("--cand", required=True, metavar="NAME=RUN_DIR")
    prof.add_argument("--out", type=Path, required=True)
    calib = evidence.add_parser("calibrate", help="does a proxy set reproduce the problem's known contrasts?")
    calib.add_argument("--contrast", action="append", required=True,
                       metavar="NAME=BASE_RUN,CAND_RUN,increase|decrease (a run may be scores:FILE.jsonl)")
    calib.add_argument("--out", type=Path, required=True)
    eff = evidence.add_parser("effect", help="differences vs a base run with recording-clustered intervals")
    eff.add_argument("--base", required=True, metavar="NAME=RUN_DIR")
    runs_option(eff, "--run", required=True)
    eff.add_argument("--out", type=Path, required=True)
    for p in (prof, calib, eff):
        p.add_argument("--metric", default="error_rate", choices=["error_rate", "inserted_rate", "inserted", "nonempty", "value"])
        p.add_argument("--select", help="keep samples whose id or source contains this")
        p.add_argument("--cluster-key", help="record field naming the source recording, e.g. labels.scenario")
        p.add_argument("--roots", default="/workspace/data/registry/roots.json", help="roots.json for audio paths")
    check = evidence.add_parser("check", help="would a training launch with this evidence record pass?")
    check.add_argument("record", type=Path)
    audit = sub.add_parser("data-audit", help="listening audit of a training data stream's rendered samples").add_subparsers(
        dest="operation", required=True
    )
    render = audit.add_parser("render", help="render a fixed-seed sample as an amphion-data review spec")
    render.add_argument("--generator", required=True, metavar="FILE:FUNCTION")
    render.add_argument("--files", required=True, help="generator files whose hash the audit binds, comma-separated")
    render.add_argument("--n", type=int, default=124)  # 2 of 124 still bound the error rate below 5%
    render.add_argument("--seed", type=int, default=0)
    render.add_argument("--out", type=Path, required=True)
    audit_check = audit.add_parser("check", help="audit.json from the answers of a person and/or an audio model")
    audit_check.add_argument("--dir", type=Path, required=True)
    audit_check.add_argument("--answers", action="append", required=True)
    options = parser.parse_args(argv)
    try:
        if options.action == "train":
            if options.operation == "diagnose":
                from .training_diagnosis import diagnose

                report = diagnose(options.attempt, options.after_step, options.gpu_timezone)
                print(json.dumps(report, ensure_ascii=False, indent=2))
                return 0
            if not options.config:
                parser.error("train requires --config or diagnose --attempt")
        if options.action == "cluster":
            from .cluster import inspect_jobs, job_status, run

            if options.operation == "status":
                if options.inspect or options.brief or len(options.attempt) > 1:
                    results = inspect_jobs(options.config, options.attempt, brief=options.brief)
                    print(json.dumps(results, ensure_ascii=False))
                    return 2 if any("query_error" in row or "inspection_error" in row for row in results) else 0
                print(json.dumps(job_status(options.config, options.attempt[0]), ensure_ascii=False))
                return 0
            if options.checked_package and Path(__file__).resolve().parent != options.checked_package:
                raise ValueError(f"ACP worker did not load the checked package: {options.checked_package}")
            return run(options.attempt)
        if options.action == "storage":
            if options.operation == "finalize":
                return finalize_pending(options.config)
            if options.operation == "inspect":
                from .run_inspection import inspect_storage

                reports = [inspect_storage(path, duplicates=options.duplicates) for path in options.path]
                print(json.dumps(reports, ensure_ascii=False))
                return 0
            return storage_sync(options.config, options.attempt)
        if options.action == "gpu-guard":
            return gpu_guard_command(options)
        if options.action == "evidence":
            return evidence_command(options)
        if options.action == "data-audit":
            from . import data_streams

            if options.operation == "render":
                print(data_streams.render_audit(options.generator, options.files.split(","), options.n,
                                                options.seed, options.out))
                return 0
            result = data_streams.check_audit(options.dir, options.answers)
            print(json.dumps(result, ensure_ascii=False))
            return 0 if result["pass"] else 1
        if options.action == "experiment":
            return experiment(options)
        if options.action == "deploy":
            from .deployment import deploy

            return deploy(options.config, options.dry_run)
        raw = yaml.safe_load(options.config.read_text())
        if raw["task"]["kind"] != options.action:
            raise ValueError("Command does not match task.kind in config")
        return run_recipe(options.config.absolute(), options.resume, options.dry_run)
    except (
        ValueError,
        KeyError,
        OSError,
        yaml.YAMLError,
        subprocess.SubprocessError,
    ) as exc:
        print(str(exc), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
