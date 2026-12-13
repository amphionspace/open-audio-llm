"""Render concrete Compose files from a deployment YAML, without env interpolation."""

import posixpath
import re
import shlex
import subprocess
from pathlib import Path

import yaml

from .run_config import (
    check_argument_credentials,
    check_environment_credentials,
    resolve_values,
)


def _check_assignments(values):
    if isinstance(values, list):
        check_environment_credentials(item.split("=", 1)[0] for item in values if "=" in item)
    elif values:
        check_environment_credentials(name for name, value in values.items() if value is not None)


def _check_model_mount(mount):
    if isinstance(mount, str):
        parts = mount.rsplit(":", 2)
        target = parts[-1]
        read_only = False
        if len(parts) == 3 and not target.startswith("/"):
            target, options = parts[1:]
            for option in options.split(","):
                if option in {"ro", "rw"}:
                    read_only = option == "ro"
    else:
        target = mount.get("target", "")
        read_only = mount.get("read_only") is True
    if posixpath.normpath(target).lstrip("/").split("/", 1)[0] == "models" and not read_only:
        raise ValueError("Model mounts must remain read-only")


def render(path):
    path = Path(path).absolute()
    config = yaml.safe_load(path.read_text())
    if config.get("version") != 1:
        raise ValueError("Deployment config requires version: 1")
    config = resolve_values(config, path.parent)
    compose = config["compose"]
    for service in compose["services"].values():
        _check_assignments(service.get("environment"))
        if isinstance(service.get("build"), dict):
            _check_assignments(service["build"].get("args"))
        for field in ("entrypoint", "command"):
            tokens = service.get(field) or []
            check_argument_credentials(shlex.split(tokens) if isinstance(tokens, str) else tokens)
        for mount in service.get("volumes", []):
            _check_model_mount(mount)
        if not service.get("gpus"):
            raise ValueError("Serving deployment must specify GPUs")
    rendered = yaml.safe_dump(compose)
    if "${" in rendered or re.search(r"\$[A-Za-z_]", rendered.replace("$$", "")):
        raise ValueError("Business environment interpolation is not supported")
    return config, compose


def deploy(path, dry_run=False):
    config, compose = render(path)
    output = Path(config["output"])
    command = [
        "docker",
        "compose",
        "-f",
        str(output),
        *config.get("operation", ["config", "--quiet"]),
    ]
    if dry_run:
        print(
            yaml.safe_dump(
                {"output": str(output), "compose": compose, "command": command},
                sort_keys=False,
                allow_unicode=True,
            )
        )
        return 0
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(yaml.safe_dump(compose, sort_keys=False))
    return subprocess.run(command, check=False).returncode
