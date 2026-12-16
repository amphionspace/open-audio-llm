"""Collect training provenance with the worker interpreter, without importing model code."""

import hashlib
import json
import platform
import subprocess
import sys
from importlib import metadata, util
from pathlib import Path


def source_info(path):
    path = path.resolve()
    result = {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    root = next((parent for parent in path.parents if (parent / ".git").exists()), None)
    if root:
        try:
            git = ["git", "--no-optional-locks", "-C", str(root)]
            result["commit"] = subprocess.check_output(
                [*git, "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL, timeout=5
            ).strip()
            result["dirty"] = bool(subprocess.check_output(
                [*git, "status", "--porcelain", "--", str(path.parent)], stderr=subprocess.DEVNULL, timeout=5
            ))
        except (OSError, subprocess.SubprocessError):
            pass
    return result


def describe(script):
    if not getattr(sys.flags, "safe_path", False):
        sys.path[0] = str(Path(script).resolve().parent if script else Path.cwd())
    result = {"python": sys.executable, "python_version": platform.python_version(), "packages": {}}
    for name in ("open-audio-llm", "torch", "transformers", "vllm", "ms-swift", "trl", "deepspeed", "audio-data-contract"):
        try:
            package = metadata.distribution(name)
        except metadata.PackageNotFoundError:
            continue
        result["packages"][name] = package.version
        if name == "open-audio-llm":
            record = package.read_text("RECORD")
            if record:
                result["distribution_sha256"] = hashlib.sha256(record.encode()).hexdigest()
    spec = util.find_spec("open_audio_llm")
    if spec and spec.origin:
        result["source"] = source_info(Path(spec.origin))
    if script and Path(script).is_file():
        result["script"] = source_info(Path(script))
    return result


if __name__ == "__main__":
    print(json.dumps(describe(sys.argv[1])))
