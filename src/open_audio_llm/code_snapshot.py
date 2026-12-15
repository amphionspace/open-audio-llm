"""Pin the project package used by queued ACP jobs on shared storage."""

import errno
import hashlib
import json
import tempfile
from copy import deepcopy
from pathlib import Path

from .training_runtime import source_info


def package_files(package):
    files = {}
    for path in sorted(package.rglob("*")):
        if path.is_symlink():
            raise ValueError(f"ACP code snapshot cannot include symlinks: {path}")
        if path.suffix in {".py", ".jinja"} and path.is_file():
            files[path.relative_to(package).as_posix()] = path.read_bytes()
    if not {"__init__.py", "cli.py"}.issubset(files):
        raise ValueError(f"Missing open_audio_llm package for ACP code snapshot: {package}")
    return files


def digest(files):
    manifest = [(name, hashlib.sha256(data).hexdigest()) for name, data in files.items()]
    return hashlib.sha256(json.dumps(manifest).encode()).hexdigest()


def verify_snapshot(config, *, worker=False):
    if not config["cluster"].get("snapshot_code"):
        return
    snapshot = config["recording"].get("code_snapshot")
    if not snapshot:
        raise ValueError("Missing ACP code snapshot record in effective.yaml")
    package = Path(snapshot["root"]) / "open_audio_llm"
    if digest(package_files(package)) != snapshot["sha256"]:
        raise ValueError(f"ACP code snapshot checksum mismatch: {package}")
    if worker and Path(__file__).resolve().parent != package.resolve():
        raise ValueError(f"ACP worker did not load the recorded code snapshot: {package}")


def publish(files, target):
    if target.exists():
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as temporary:
        staged = Path(temporary) / "snapshot"
        for name, data in files.items():
            path = staged / "src" / "open_audio_llm" / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
        try:
            staged.rename(target)
        except OSError as error:
            if error.errno not in {errno.EEXIST, errno.ENOTEMPTY}:
                raise


def pin_source(config, *, dry_run=False):
    if not config["cluster"].get("snapshot_code"):
        return config
    if config["recording"].get("resuming"):
        verify_snapshot(config)
        return config
    config = deepcopy(config)
    runtime = config["runtime"]
    package = next((Path(root) / "open_audio_llm" for root in runtime.get("pythonpath", [])
                    if (Path(root) / "open_audio_llm/__init__.py").is_file()), None)
    if not package or not config["task"].get("module", "").startswith("open_audio_llm."):
        raise ValueError("cluster.snapshot_code requires an open_audio_llm module on runtime.pythonpath")
    files = package_files(package)
    checksum = digest(files)
    target = Path(runtime["cwd"]) / "runs" / ".acp-source" / checksum
    root = str(target / "src")
    snapshot = {"root": root, "sha256": checksum, "source": str(package)}
    config["recording"]["code_snapshot"] = snapshot

    def redirect(value):
        if isinstance(value, list):
            return [redirect(item) for item in value]
        if isinstance(value, dict):
            return {key: redirect(item) for key, item in value.items()}
        if isinstance(value, str) and value.startswith(f"{package}/"):
            relative = Path(value).relative_to(package).as_posix()
            if relative not in files:
                raise ValueError(f"Task references a file outside the ACP code snapshot: {value}")
            return str(target / "src" / "open_audio_llm" / relative)
        return value

    for section in (runtime, config.get("tracking", {})):
        if section.get("pythonpath"):
            section["pythonpath"] = [root, *(path for path in section["pythonpath"] if path != str(package.parent))]
    for key in ("task", "preflight"):
        if key in config:
            config[key] = redirect(config[key])
    if not dry_run:
        info = source_info(package / "__init__.py")
        snapshot.update({key: info[key] for key in ("commit", "dirty") if key in info})
        publish(files, target)
        verify_snapshot(config)
    return config
