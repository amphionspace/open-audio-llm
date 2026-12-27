"""Submit training attempts to the SenseCore ACP pool and run them inside the job."""

from __future__ import annotations

import json
import os
import re
import shlex
import subprocess
import sys
import time
import urllib.request
import uuid
from contextlib import ExitStack
from pathlib import Path

import yaml

from .code_snapshot import check_control_export, check_swift_trainer, launcher_environment, pin_source, verify_snapshot
from .data_streams import scope_status, verify_scope
from .run_config import child_environment, command, load_effective_config, resolve_values

# sco accepts the shared SenseCore key from AmphionKeys under its own names.
SCO_CREDENTIALS = {
    "SCO_ACCESS_KEY_ID": "AMPHION_BUCKET_SENSECORE_ACCESS_KEY",
    "SCO_ACCESS_KEY_SECRET": "AMPHION_BUCKET_SENSECORE_SECRET_KEY",
}
REQUIRED = ("sco_home", "credentials", "workspace", "aec2", "image", "worker_spec",
            "nodes", "mounts")
# The registry serves only its latest release; sco installed from an older one fails every acp call.
SCO_REGISTRY = "https://sco.sensecore.cn/registry"
SCO_INSTALL_TIMEOUT = 600
JOB_PREFIX = "AmphionASR-"
# Jobs submitted before 2026-10-25 carry the old prefix and still count as this project's.
LEGACY_JOB_PREFIX = "ASR-"
# Statuses after which the main launcher will never start torchrun for this attempt.
FINISHED = {"failed", "completed", "interrupted"}
TERMINAL_JOB_STATES = {"SUSPENDED", "FAILED", "SUCCEEDED", "DELETED"}
# Written by rank 0 after recording, W&B verification and storage sync have ended.
DONE_MARKER = "cluster-rank0-done.json"


def mount_points(cluster):
    # VOLUME_ID[/SUB_DIR]:MOUNT_PATH; the pool mounts the same AFS paths as this host.
    return [mount.rsplit(":", 1)[1] for mount in cluster["mounts"]]


def local_paths(value):
    if isinstance(value, dict):
        for item in value.values():
            yield from local_paths(item)
    elif isinstance(value, list):
        for item in value:
            yield from local_paths(item)
    elif isinstance(value, str) and value.startswith("/") and os.path.exists(value):
        yield value


def check(config, attempt=None):
    """Check the job layout and paths before submitting to ACP."""
    cluster = config["cluster"]
    missing = [key for key in REQUIRED if key not in cluster]
    if missing:
        raise ValueError(f"cluster is missing {', '.join(missing)}")
    if cluster.get("kind") != "acp":
        raise ValueError("cluster.kind must be acp")
    if config["task"]["kind"] != "train" or not config["runtime"].get("distributed"):
        raise ValueError("Cluster jobs run distributed training tasks")
    runtime = config["runtime"]
    if config["task"].get("module") and "gpus" in runtime:
        devices = len(runtime["gpus"])
        processes = runtime["distributed"]["processes"]
        if devices != processes:
            raise ValueError(f"ACP torchrun requires one process per GPU. runtime.gpus lists {devices} GPUs "
                             f"but runtime.distributed.processes is {processes}")
    for section in ("runtime", "tracking", "evaluation"):
        python = config.get(section, {}).get("python")
        if python and not os.path.isabs(python):
            # A bare name would resolve inside the image, not to the configured env.
            raise ValueError(f"{section}.python must be an absolute path for cluster jobs")
    if str(config.get("tracking", {}).get("name", "")).startswith(LEGACY_JOB_PREFIX):
        raise ValueError(f"tracking.name must not use the legacy {LEGACY_JOB_PREFIX} prefix; "
                         f"start it with {JOB_PREFIX} or leave the prefix to job_name")
    roots = mount_points(cluster)
    candidates = list(local_paths(config)) + ([str(attempt)] if attempt else [])
    hidden = sorted(
        {p for p in candidates
         if not any(p == root or p.startswith(root.rstrip("/") + "/") for root in roots)}
    )
    if hidden:
        raise ValueError("Paths outside cluster mounts: " + ", ".join(hidden))


def job_name(config, attempt):
    # Every ACP job of this project starts with AmphionASR- so the pool listing can be filtered by prefix (docs/guides/acp.md).
    name = f"{config.get('tracking', {}).get('name', 'open-audio-llm')}-{attempt.name}"
    return name if name.startswith(JOB_PREFIX) else f"{JOB_PREFIX}{name}"


def container_command(config, attempt, *, checked_package=None):
    """The job's startup script: load AmphionKeys, then run this attempt."""
    runtime, cluster = config["runtime"], config["cluster"]
    credentials = Path(cluster["credentials"])
    # sco's --env rejects more than one variable, so the startup script sets them.
    environment = [f"{name}={value}" for name, value in launcher_environment(config).items()]
    launcher = [
        str(credentials.parent / "load.sh"), credentials.stem, "--", "env", *environment,
        runtime["python"], "-m", "open_audio_llm.cli", "cluster", "run",
        "--attempt", str(attempt),
    ]
    if checked_package:
        launcher.extend(["--checked-package", str(checked_package)])
    return f"cd {shlex.quote(runtime['cwd'])} && exec {shlex.join(launcher)}"


def submit_command(config, attempt, *, display_name=None, dry_run=False):
    cluster = config["cluster"]
    if dry_run and cluster.get("snapshot_code"):
        checked_package = Path(config["recording"]["code_snapshot"]["root"]) / "open_audio_llm"
    else:
        checked_package = check_control_export(config, frozen=True, submitting=True)
        if checked_package is None:
            checked_package = check_swift_trainer(config, submitting=True)
    return [
        str(Path(cluster["sco_home"]) / "bin/sco"), "acp", "jobs", "create",
        f"--workspace-name={cluster['workspace']}",
        f"--aec2-name={cluster['aec2']}",
        f"--job-name={display_name or job_name(config, attempt)}",
        f"--container-image-url={cluster['image']}",
        "--training-framework=pytorch",
        f"--worker-spec={cluster['worker_spec']}",
        f"--worker-nodes={cluster['nodes']}",
        f"--priority={cluster.get('priority', 'NORMAL')}",
        f"--quota-type={cluster.get('quota_type', 'reserved')}",
        f"--storage-mount={','.join(cluster['mounts'])}",
        *(["--wait"] if cluster.get("wait", True) else []),
        f"--command={container_command(config, attempt, checked_package=checked_package)}",
    ]


def sco_environment(cluster):
    """Pass the AmphionKeys secret to sco without storing it in a profile."""
    values = {}
    # Same format load.sh reads: KEY=VALUE lines, comments and blanks skipped.
    for line in Path(cluster["credentials"]).read_text().splitlines():
        if line and not line.startswith("#") and "=" in line:
            key, value = line.split("=", 1)
            values[key] = value
    home = cluster["sco_home"]
    env = dict(os.environ, SCO_HOME=home, SCO_CONFIG=f"{home}/.config",
               SCO_DATA_HOME=f"{home}/.data")
    for target, source in SCO_CREDENTIALS.items():
        if source not in values:
            raise ValueError(f"{cluster['credentials']} does not define {source}")
        env[target] = values[source]
    return env


def fetch_text(url, timeout=60):
    with urllib.request.urlopen(url, timeout=timeout) as response:
        return response.read().decode()


def _installed_sco_version(home):
    lock = home / ".install.lock"
    deadline = time.monotonic() + SCO_INSTALL_TIMEOUT
    while lock.is_dir():
        if time.monotonic() >= deadline:
            raise TimeoutError(f"Timed out waiting for the SCO installer to release {lock}")
        time.sleep(1)
    try:
        return str(yaml.safe_load((home / ".data/product.yaml").read_text())["registry_version"])
    except (OSError, KeyError, TypeError, yaml.YAMLError):
        return None


def refresh_sco(cluster):
    """Reinstall sco when the registry has moved on from the installed release.

    The registry keeps only its latest version, so after a rotation every `sco acp` call fails with
    "Failed to prepare runtime for the selected region: 404 page not found" (2026-10-16, 20260830 -> 20260930).
    The official installer is transactional and keeps the profile. Returns whether this caller upgraded sco.
    """
    home = Path(cluster["sco_home"])
    try:
        latest = str(yaml.safe_load(fetch_text(f"{SCO_REGISTRY}/versions.yaml"))["versions"][0]["version"])
    except (OSError, KeyError, IndexError, TypeError, yaml.YAMLError):
        return False  # registry unreachable: sco reports its own error
    installed = _installed_sco_version(home)
    if installed is None or installed == latest:
        return False
    env = dict(os.environ, SCO_HOME=str(home), SCO_DATA_HOME=f"{home}/.data")
    process = subprocess.run(["sh", "-s"], input=fetch_text(f"{SCO_REGISTRY}/install.sh"), env=env,
                             capture_output=True, text=True, timeout=SCO_INSTALL_TIMEOUT, check=False)
    if process.returncode:
        output = process.stdout + process.stderr
        if "Another SCO installation is already in progress" in output and _installed_sco_version(home) == latest:
            return False
        raise RuntimeError(f"sco {installed} -> {latest} reinstall failed: {output[-500:]}")
    return True


def check_shared_vllm(runtime):
    """Check unambiguous shared installations without running worker code on the submit host."""
    from importlib.metadata import distributions

    from .integrations.vllm import require_vllm_version

    python = Path(runtime["python"])
    if not python.is_file():
        return
    prefix = python.parent.parent
    paths = [str(path) for path in prefix.glob("lib/python*/site-packages")]
    paths.extend(runtime.get("pythonpath", []))
    versions = {dist.version for dist in distributions(name="vllm", path=paths)}
    venv = prefix / "pyvenv.cfg"
    if not versions and venv.is_file():
        settings = {}
        for line in venv.read_text().splitlines():
            key, separator, value = line.partition("=")
            if separator:
                settings[key.strip().lower()] = value.strip()
        home = settings.get("home")
        if home and Path(home).is_absolute() and settings.get("include-system-site-packages", "").lower() == "true":
            inherited = [str(path) for path in Path(home).parent.glob("lib/python*/site-packages")]
            versions = {dist.version for dist in distributions(name="vllm", path=inherited)}
    versions.discard(None)
    if len(versions) == 1:
        require_vllm_version(versions.pop())


def submit(config, attempt):
    """Create the ACP job; the job's rank 0 launcher records the execution."""
    from .cli import needs_local_vllm, now, read_status, update_readme, write_json, write_yaml

    resuming = config["recording"].get("resuming")
    if resuming:
        verify_snapshot(config)
    previous = read_status(attempt)
    cluster = config["cluster"]
    display_name = f"{job_name(config, attempt)}-{uuid.uuid4().hex[:16]}"
    status = {
        "execution": "submitting",
        **scope_status(config),
        "quality": "未核实",
        "config_file": config["config_file"],
        "attempt": str(attempt),
        "cluster": {"kind": "acp", "workspace": cluster["workspace"],
                    "aec2": cluster["aec2"], "display_name": display_name},
        "history": [*previous.get("history", []),
                    *([{k: v for k, v in previous.items() if k != "history"}]
                      if previous else [])],
    }
    write_json(attempt / "status.json", status)
    try:
        check(config, attempt)
        if not resuming:
            config = pin_source(config)
        cmd = submit_command(config, attempt, display_name=display_name)
        write_yaml(attempt / "effective.yaml", config)
        if needs_local_vllm(config):
            check_shared_vllm(config["runtime"])
        refresh_sco(cluster)
        env = sco_environment(cluster)
        status["cluster"]["requested"] = now()
        write_json(attempt / "status.json", status)
        try:
            process = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=300, check=False)
        except subprocess.TimeoutExpired:
            status["execution"] = "submission_unknown"
            raise RuntimeError(f"ACP submission timed out. Check cluster status for {display_name}") from None
        output = (process.stdout + process.stderr).strip()
        status["cluster"].update(submitted=now(), output=output[-2000:])
        created = re.search(r"job (pt-[\w-]+) submitted successfully", output)
        if not created:
            if process.returncode and re.fullmatch(r"quota denied|permission denied|invalid argument", output, re.I):
                raise RuntimeError(f"ACP submission failed: {output[-1000:]}")
            status["execution"] = "submission_unknown"
            raise RuntimeError(f"ACP submission unconfirmed. Check cluster status for {display_name}")
        status.update(execution="submitted")
        status["cluster"]["job"] = created.group(1)
        code = 0
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
        code = 1
        if status["execution"] != "submission_unknown":
            status.update(execution="failed", ended=now(), exit_code=code)
        status["error"] = f"{type(exc).__name__}: {exc}"
        print(status["error"], file=sys.stderr)
    write_json(attempt / "status.json", status)
    update_readme(attempt / "README.md", status)
    print(json.dumps({"attempt": str(attempt), "execution": status["execution"],
                      "job": status["cluster"].get("job")}, ensure_ascii=False))
    return code


def _submission(status):
    submission = status.get("cluster")
    if submission is None and status.get("history"):
        previous = status["history"][-1]
        if previous.get("execution") in {"submitted", "submitting", "submission_unknown"}:
            submission = previous.get("cluster")
    return submission


def pending_jobs(directory, resume):
    """An older attempt may have been resumed after the latest attempt ended."""
    from .cli import read_status

    attempts = {path for path in directory.glob("[0-9]*") if path.name.isdigit() and path.is_dir()}
    if resume and Path(resume).absolute().parent == directory:
        attempts.add(Path(resume).absolute())
    jobs = {}
    for attempt in sorted(attempts):
        status = read_status(attempt)
        if status.get("execution") in {"submitting", "submission_unknown", "submitted", "starting", "running"}:
            submission = _submission(status)
            if submission and submission.get("kind") == "acp":
                identity = submission.get("job") or (submission.get("requested") and submission.get("display_name"))
                if not identity:
                    raise ValueError(f"No ACP job ID recorded for {attempt}. Verify the submission before retrying")
                jobs[attempt] = identity
    return jobs


def _find_submission(cluster, submission):
    display = submission["display_name"]
    process = subprocess.run(
        [str(Path(cluster["sco_home"]) / "bin/sco"), "acp", "jobs", "list",
         f"--workspace-name={submission['workspace']}", f"--aec2-name={submission['aec2']}",
         f"--display-name={display}", "--page-size=500", "--format=json"],
        env=sco_environment(cluster), capture_output=True, text=True, timeout=30, check=True,
    )
    rows = [] if process.stdout.strip() == "No jobs found" else json.loads(process.stdout)
    if not isinstance(rows, list) or len(rows) >= 500 or not all(isinstance(row, dict) for row in rows):
        raise ValueError(f"Incomplete ACP lookup for {display}")
    matches = [row.get("name") for row in rows if row.get("display_name") == display]
    if len(matches) != 1:
        raise ValueError(f"Cannot confirm a unique ACP job for {display}. Verify the submission before retrying")
    return matches[0]


def _batch_jobs(config_path, attempts):
    from .cli import read_status

    cluster = resolve_values(yaml.safe_load(config_path.read_text()).get("cluster") or {}, config_path.absolute().parent)
    if cluster.get("kind") != "acp":
        return {}
    jobs = set()
    for attempt in attempts:
        try:
            submission = _submission(read_status(attempt)) or {}
        except (OSError, ValueError):
            continue
        job = submission.get("job")
        if (submission.get("kind") == "acp" and submission.get("workspace") == cluster["workspace"]
                and isinstance(job, str) and re.fullmatch(r"pt-[a-zA-Z0-9-]+", job)):
            jobs.add(job)
    if len(jobs) < 2:
        return {}
    ordered = sorted(jobs)
    results = {}
    for start in range(0, len(ordered), 50):
        group = ordered[start:start + 50]
        process = subprocess.run(
            [str(Path(cluster["sco_home"]) / "bin/sco"), "acp", "jobs", "list",
             f"--workspace-name={cluster['workspace']}", "--page-size=500", "--format=json",
             "--filter=" + " OR ".join(f'name="{job}"' for job in group)],
            env=sco_environment(cluster), capture_output=True, text=True, timeout=30, check=True,
        )
        rows = json.loads(process.stdout)
        if isinstance(rows, list):
            for row in rows:
                if (isinstance(row, dict) and row.get("name") in group
                        and row.get("workspace_name") == cluster["workspace"] and row.get("state")):
                    results[row["name"]] = row
    return results


def job_status(config_path, attempt, *, known=None):
    from .cli import read_status

    status = read_status(attempt)
    submission = _submission(status)
    if not submission or submission.get("kind") != "acp" or not (submission.get("job") or submission.get("requested")):
        raise ValueError("No ACP job recorded for this attempt")
    job = submission.get("job")
    workspace = submission["workspace"]
    cluster = resolve_values(yaml.safe_load(config_path.read_text()).get("cluster") or {}, config_path.absolute().parent)
    if cluster.get("kind") != "acp" or cluster.get("workspace") != workspace:
        raise ValueError(f"Use a config matching the recorded ACP workspace to check job {job}")
    if not job:
        job = _find_submission(cluster, submission)
    if not isinstance(job, str) or not job.startswith("pt-"):
        raise ValueError("Invalid ACP training job ID")
    remote = (known or {}).get(job)
    try:
        if remote is None:
            process = subprocess.run(
                [str(Path(cluster["sco_home"]) / "bin/sco"), "acp", "jobs", "describe",
                 f"--workspace-name={workspace}", job, "--format=json"],
                env=sco_environment(cluster), capture_output=True, text=True, timeout=30, check=True,
            )
            remote = json.loads(process.stdout)
    except subprocess.CalledProcessError as exc:
        diagnostic = f"{exc.stdout}\n{exc.stderr}".lower()
        if "code=write_state_failed" in diagnostic and "no space left on device" in diagnostic:
            raise ValueError(
                "sco could not write its runtime state (No space left on device). "
                "Check free space and directory quota for sco_home. ACP job status is unknown."
            ) from None
        raise
    if not isinstance(remote, dict) or remote.get("name") != job or remote.get("workspace_name") != workspace:
        raise ValueError("ACP returned a different job or workspace")
    if not submission.get("job") and remote.get("display_name") != submission["display_name"]:
        raise ValueError("ACP returned a different submission")
    if not isinstance(remote.get("state"), str) or not remote["state"].strip():
        raise ValueError("ACP returned no job state")
    result = {
        "job": job, "workspace": workspace, "execution": status["execution"],
        "acp_state": remote["state"], "start_time": remote.get("start_time"),
        "suspend_time": remote.get("suspend_time"),
    }
    if "tracking" in status:
        from .run_tracking import backfill_eligible

        tracking = status["tracking"]
        result["wandb_verified"] = isinstance(tracking, dict) and "verified_unix" in tracking
        result["backfill_eligible"] = backfill_eligible(attempt, status)
        if status.get("tracking_error") == "http_403":
            result["tracking_error"] = "http_403"
    return result


def rank_world_size(row, path):
    size, rank = row.get("world_size"), row.get("rank")
    if (type(rank) is int and type(size) is int and 0 <= rank < size
            and path.stem.endswith(f"-rank{rank}")):
        return size


def training_progress(attempt, *, world_sizes=None):
    from .cli import read_status

    session = read_status(attempt).get("started")
    if not session:
        return None
    ranks = {}
    now = time.time()
    for path in (attempt / "logs").glob("progress-rank*.json"):
        row = json.loads(path.read_text())
        if row.get("session") == session:
            if world_sizes is not None:
                world_sizes.add(rank_world_size(row, path))
                if type(row.get("world_size")) is not int or type(row.get("rank")) is not int:
                    continue
            ranks[row["rank"]] = {"step": row["step"], "phase": row["phase"],
                                  "age_s": max(0, int(now - row["timestamp"]))}
            world_size = row["world_size"]
    if ranks:
        return {"ranks": ranks, "missing_ranks": sorted(set(range(world_size)) - ranks.keys()),
                "oldest_rank": max(ranks, key=lambda rank: ranks[rank]["age_s"])}


def inspect_jobs(config_path, attempts, *, brief=False):
    from .run_inspection import inspect_checkpoints

    try:
        known = _batch_jobs(config_path, attempts) if len(attempts) > 1 else {}
    except (OSError, ValueError, KeyError, subprocess.SubprocessError, yaml.YAMLError):
        known = {}
    results = []
    for attempt in attempts:
        result = {"attempt": str(attempt)}
        results.append(result)
        try:
            result.update(job_status(config_path, attempt, known=known) if known else job_status(config_path, attempt))
        except (OSError, ValueError, KeyError, subprocess.SubprocessError, yaml.YAMLError) as exc:
            result["query_error"] = type(exc).__name__
            continue
        terminal = result["acp_state"] in TERMINAL_JOB_STATES
        result["stale_record"] = terminal and result["execution"] in {
            "submitting", "submission_unknown", "submitted", "starting", "running"}
        if result["execution"] == "running":
            try:
                if progress := training_progress(attempt):
                    result["progress"] = progress
            except (OSError, ValueError, KeyError, TypeError) as error:
                result["progress_error"] = type(error).__name__
        if not brief and terminal and result["execution"] != "completed":
            try:
                task = load_effective_config(attempt)["task"]
                result["resume_supported"] = bool(task.get("resume_supported"))
            except (OSError, ValueError):
                result["resume_supported"] = None
            artifacts = attempt / "artifacts"
            try:
                result["checkpoints"] = inspect_checkpoints(artifacts) if artifacts.exists() else []
            except (OSError, ValueError) as exc:
                result["inspection_error"] = type(exc).__name__
    return results


def placement():
    """Node layout injected by ACP into every worker of a PyTorch job."""
    return {
        "nodes": int(os.environ["SENSECORE_PYTORCH_NNODES"]),
        "node_rank": int(os.environ["SENSECORE_PYTORCH_NODE_RANK"]),
        "devices": int(os.environ["SENSECORE_ACCELERATE_DEVICE_COUNT"]),
        "master_addr": os.environ["MASTER_ADDR"],
        "port": int(os.environ["MASTER_PORT"]),
    }


def run(attempt):
    """Job entry point: rank 0 records the attempt, other nodes join its torchrun."""
    from .cli import (
        attempt_lock,
        execute,
        execution_lock,
        now,
        read_status,
        update_readme,
        vllm_ipc_environment,
        write_json,
    )

    attempt = Path(attempt).absolute()
    effective = attempt / "effective.yaml"
    config = load_effective_config(attempt)
    layout = placement()
    distributed = config["runtime"]["distributed"]
    layout_error = None
    if layout["nodes"] != config["cluster"]["nodes"]:
        layout_error = f"ACP started {layout['nodes']} nodes, config asks for {config['cluster']['nodes']}"
    elif layout["devices"] != distributed["processes"]:
        layout_error = f"Worker has {layout['devices']} GPUs, runtime.distributed.processes is {distributed['processes']}"
    else:
        try:
            verify_scope(config, read_status(attempt))
            check_control_export(config, frozen=True)
            verify_snapshot(config, worker=True)
        except (OSError, ValueError, KeyError) as error:
            layout_error = str(error)
    del layout["devices"]
    done = attempt / DONE_MARKER
    if layout["node_rank"] == 0:
        with execution_lock(attempt.parent / ".execution.lock"), attempt_lock(attempt):
            if layout_error:
                status = read_status(attempt)
                if status.get("execution") == "submitted":
                    status.update(execution="failed", ended=now(), exit_code=2, error=layout_error)
                    write_json(attempt / "status.json", status)
                    update_readme(attempt / "README.md", status)
                    write_json(done, {"exit_code": status["exit_code"]})
                raise ValueError(layout_error)
            done.unlink(missing_ok=True)
            distributed.update(layout)
            code = 1
            try:
                code = execute(config, attempt)
            finally:
                write_json(done, {"exit_code": code})
        return code
    if layout_error:
        raise ValueError(layout_error)
    while (state := read_status(attempt).get("execution")) != "running":
        if state in FINISHED:
            print(f"Main launcher ended as {state} before training started", file=sys.stderr)
            code = 1
            break
        time.sleep(2)
    else:
        config = load_effective_config(attempt)
        config["runtime"]["distributed"].update(layout)
        env = child_environment(config, effective)
        if session := read_status(attempt).get("started"):
            env["OPEN_AUDIO_LLM_TRAINING_SESSION"] = session
        with ExitStack() as stack:
            worker_env = vllm_ipc_environment(config, env, stack)
            code = subprocess.run(command(config, effective), env=worker_env,
                                  cwd=config["runtime"]["cwd"], check=False).returncode
    # ACP deletes every pod once any worker exits with failure, which would cut off
    # rank 0's W&B verification and storage sync; stay up until rank 0 has finished.
    while not done.exists():
        time.sleep(2)
    return code
