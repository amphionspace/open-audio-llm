"""Read-only inspection of local experiment records and Trainer checkpoints."""

from __future__ import annotations

import hashlib
import json
import os
import re
import stat
from collections import defaultdict
from pathlib import Path


def _present(path):
    return not path.is_symlink() and path.is_file() and path.stat().st_size > 0


def missing_trainer_state(checkpoint):
    required = ("trainer_state.json", "optimizer.pt", "scheduler.pt")
    missing = [name for name in required if not _present(checkpoint / name)]
    if "trainer_state.json" not in missing:
        try:
            state = json.loads((checkpoint / "trainer_state.json").read_text())
        except (UnicodeError, ValueError):
            state = None
        if not isinstance(state, dict) or type(state.get("global_step")) is not int:
            missing.append("trainer_state.json")
    return missing


def _weights(checkpoint):
    for name in ("trained.safetensors", "model.safetensors", "pytorch_model.bin", "adapter_model.safetensors", "adapter_model.bin"):
        if _present(checkpoint / name):
            return True
        index = checkpoint / f"{name}.index.json"
        if not _present(index):
            continue
        try:
            data = json.loads(index.read_text())
        except ValueError:
            continue
        mapping = data.get("weight_map") if isinstance(data, dict) else None
        if not isinstance(mapping, dict) or not mapping or not all(isinstance(name, str) for name in mapping.values()):
            continue
        if all(Path(shard).name == shard and _present(checkpoint / shard) for shard in set(mapping.values())):
            return True
    return False


def checkpoint_info(checkpoint):
    result = {"path": str(checkpoint)}
    try:
        if any(entry.name.startswith(("global_step", "pytorch_model_fsdp")) for entry in checkpoint.iterdir()):
            return {**result, "state": "distributed_unverified"}
        if not _weights(checkpoint):
            return {**result, "state": "incomplete", "missing": ["weights"]}
        missing = missing_trainer_state(checkpoint)
        if not any(_present(path) for path in checkpoint.glob("rng_state*.pth")):
            missing.append("rng_state")
        return {**result, "state": "weights_only" if missing else "resume_candidate", "missing": missing}
    except OSError as exc:
        return {**result, "state": "unreadable", "error": type(exc).__name__}


def inspect_checkpoints(root):
    if root.is_symlink() or not root.is_dir():
        raise ValueError(f"Expected a local directory: {root}")

    def fail(error):
        raise error

    checkpoints = []
    for directory, children, _ in os.walk(root.absolute(), onerror=fail):
        parent = Path(directory)
        if re.fullmatch(r"checkpoint-\d+", parent.name):
            checkpoints.append(checkpoint_info(parent))
            children.clear()
    return checkpoints


def _duplicates(groups):
    duplicates = []
    for size, paths in groups.items():
        if len(paths) < 2:
            continue
        digests = defaultdict(list)
        for path in paths:
            digest = hashlib.sha256()
            with path.open("rb") as stream:
                for block in iter(lambda: stream.read(1024 * 1024), b""):
                    digest.update(block)
            digests[digest.hexdigest()].append(str(path))
        for matches in digests.values():
            if len(matches) > 1:
                duplicates.append({"paths": sorted(matches), "extra_bytes": size * (len(matches) - 1)})
    return duplicates


def inspect_storage(root, *, duplicates=False):
    """Count logical bytes once per inode. Only hash when the caller requests content comparison."""
    root = root.absolute()
    if root.is_symlink() or not root.is_dir():
        raise ValueError(f"Expected a local directory: {root}")
    sizes = {"checkpoints": 0, "caches": 0, "other": 0}
    seen = set()
    groups = defaultdict(list)
    checkpoints = []

    def fail(error):
        raise error

    for directory, _, names in os.walk(root, onerror=fail):
        parent = Path(directory)
        parts = parent.relative_to(root.parent).parts
        if re.fullmatch(r"checkpoint-\d+", parent.name):
            checkpoints.append(checkpoint_info(parent))
        if any(re.fullmatch(r"checkpoint-\d+", part) for part in parts):
            category = "checkpoints"
        elif any(part in {"cache", ".cache", "__pycache__"} or part.endswith(("-cache", "_cache")) for part in parts):
            category = "caches"
        else:
            category = "other"
        for name in names:
            path = parent / name
            info = path.lstat()
            if not stat.S_ISREG(info.st_mode):
                continue
            if info.st_nlink > 1:
                inode = (info.st_dev, info.st_ino)
                if inode in seen:
                    continue
                seen.add(inode)
            sizes[category] += info.st_size
            if duplicates and info.st_size:
                groups[info.st_size].append(path)
    report = {"path": str(root), "bytes": sizes, "total_bytes": sum(sizes.values()), "checkpoints": checkpoints}
    if duplicates:
        report["duplicates"] = _duplicates(groups)
    return report
