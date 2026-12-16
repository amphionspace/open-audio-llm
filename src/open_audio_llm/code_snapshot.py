"""Pin the project package used by queued ACP jobs on shared storage."""

import ast
import errno
import hashlib
import json
import os
import tempfile
from copy import deepcopy
from importlib.machinery import PathFinder
from pathlib import Path

from .training_runtime import source_info


def launcher_environment(config):
    environment = dict(config.get("cluster", {}).get("environment", {}))
    if config["runtime"].get("pythonpath"):
        environment["PYTHONPATH"] = os.pathsep.join(config["runtime"]["pythonpath"])
    return environment


def worker_module(config, name, *, launcher=False):
    runtime = config["runtime"]
    cwd = Path(runtime["cwd"]).resolve()
    environment = launcher_environment(config)
    if not launcher:
        environment.update(runtime.get("environment", {}))
        if "pythonpath" in runtime:
            environment["PYTHONPATH"] = os.pathsep.join(runtime["pythonpath"])
    safe_path = os.environ.get("PYTHONSAFEPATH", "") if "cluster" not in config else ""
    pythonpath = str(environment.get("PYTHONPATH", ""))
    paths = [os.path.abspath(cwd / root) for root in pythonpath.split(os.pathsep)] if pythonpath else []
    package = PathFinder.find_spec(name, [str(cwd), *paths])
    if str(environment.get("PYTHONSAFEPATH", safe_path)):
        safe = PathFinder.find_spec(name, paths)
        if getattr(package, "origin", None) != getattr(safe, "origin", None):
            raise ValueError(f"PYTHONSAFEPATH selects different {name} modules on Python 3.10 and newer workers")
    return package


def check_swift_trainer(config, worker=None, *, submitting=False):
    if config["task"].get("module") != "open_audio_llm.integrations.ms_swift.train":
        return
    if worker is None:
        package = worker_module(config, "open_audio_llm", launcher=submitting)
        if not package or not package.origin:
            if submitting:
                raise ValueError("Cannot verify the Swift weight source check before ACP submission; "
                                 "set runtime.pythonpath to the worker package's source root")
            return
        origin = package.origin
    else:
        origin = worker.get("source", {}).get("path")
        if not origin:
            raise ValueError("Cannot verify the Swift weight source check in the worker interpreter")
    trainer = Path(origin).parent / "integrations/ms_swift/train.py"
    if not trainer.is_file() or not any(
        isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "check_weight_sources"
        for node in ast.walk(ast.parse(trainer.read_bytes(), filename=str(trainer)))
    ):
        raise ValueError(f"Swift trainer lacks the weight source check; update the worker package: {trainer}")
    return Path(origin).parent.resolve()


def check_control_export(config, *, frozen=False, submitting=False):
    if config.get("training_scope") != "control_only":
        return
    task = config["task"]
    module = task.get("module")
    if (not module or not module.isidentifier() or not task.get("accepts_config")
            or task.get("script") or task.get("executable")):
        raise ValueError("control_only needs a module that accepts the frozen config and exports marked checkpoints")
    spec = worker_module(config, module)
    if not spec or not spec.origin or spec.submodule_search_locations is not None:
        raise ValueError(f"control_only cannot verify {module} on runtime.pythonpath")
    script = Path(spec.origin).resolve()
    source = script.read_bytes()
    try:
        tree = ast.parse(source, filename=str(script))
    except SyntaxError as exc:
        raise ValueError(f"Cannot check control_only exporter {script}: {exc}") from exc
    declarations = [node.value for node in tree.body if isinstance(node, ast.Assign)
                    and any(getattr(target, "id", None) == "CONTROL_ONLY_EXPORT" for target in node.targets)]
    if len(declarations) != 1 or not isinstance(declarations[0], ast.Constant) or declarations[0].value is not True:
        raise ValueError(f"{script} does not declare CONTROL_ONLY_EXPORT = True")
    export = {"path": str(script), "sha256": hashlib.sha256(source).hexdigest()}
    if frozen and config["recording"].get("control_export") != export:
        raise ValueError("control_only exporter changed since submission")
    config["recording"]["control_export"] = export
    if submitting:
        package = worker_module(config, "open_audio_llm", launcher=True)
        if not package or not package.origin:
            raise ValueError("control_only needs open_audio_llm on the worker's runtime.pythonpath")
        worker = Path(package.origin).parent
        for name in ("cli.py", "cluster.py", "code_snapshot.py", "data_streams.py", "run_config.py"):
            if not (worker / name).is_file() or (worker / name).read_bytes() != Path(__file__).with_name(name).read_bytes():
                raise ValueError(f"control_only requires matching launcher code on the worker: {worker / name}")
        return worker.resolve()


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
