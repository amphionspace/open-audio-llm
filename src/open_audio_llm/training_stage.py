"""Join the node-local model copy after framework imports and before loading weights."""

import os
import time
from pathlib import Path


def staged_model(source):
    directory = os.environ.get("OAL_STAGE_DIR")
    if not directory:
        return source
    if not source or Path(source).expanduser().resolve() != Path(os.environ["OAL_STAGE_SOURCE"]):
        raise ValueError("Staged checkpoint does not match the configured initial model")
    root = Path(directory)
    deadline = time.monotonic() + 300
    while not (root / "model").is_dir():
        if (root / "failed").exists():
            raise RuntimeError("Failed to stage or verify the initial model")
        if time.monotonic() >= deadline:
            raise TimeoutError("Timed out waiting for the staged initial model")
        time.sleep(0.05)
    return str(root / "model")
