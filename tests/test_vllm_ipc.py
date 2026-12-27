import os
import sys
import tempfile
from contextlib import ExitStack
from pathlib import Path

import pytest
import yaml

from open_audio_llm.cli import main, vllm_ipc_environment
from open_audio_llm.run_config import child_environment


@pytest.mark.parametrize("exit_code", [0, 37])
def test_serve_binds_private_socket_and_cleans_up(
    tmp_path, monkeypatch, capfd, exit_code
):
    long_dir = tmp_path / ("x" * 72)
    long_dir.mkdir()
    monkeypatch.setenv("TMPDIR", str(long_dir))
    monkeypatch.setenv("VLLM_RPC_BASE_PATH", "filtered-parent-value")
    package = tmp_path / "vllm"
    entrypoint = package / "entrypoints/cli/main.py"
    entrypoint.parent.mkdir(parents=True)
    (package / "__init__.py").touch()
    metadata = tmp_path / "vllm-0.32.0.dist-info"
    metadata.mkdir()
    (metadata / "METADATA").write_text("Name: vllm\nVersion: 0.32.0\n")
    entrypoint.write_text(
        """import os, socket, stat, sys, tempfile, uuid
from pathlib import Path

assert sys.argv[1] == 'serve'
assert tempfile.gettempdir() == os.environ['TMPDIR']
base = Path(os.environ['VLLM_RPC_BASE_PATH'])
assert stat.S_IMODE(base.stat().st_mode) == 0o700
with socket.socket(socket.AF_UNIX) as sock:
    sock.bind(f'{base}/{uuid.uuid4()}')
    Path('observed').write_text(str(base))
print('started')
raise SystemExit(int(sys.argv[2]))
"""
    )
    config = {
        "version": 1,
        "runtime": {"python": sys.executable, "cwd": {"path": "."}},
        "task": {"kind": "serve", "backend": "vllm", "model": str(exit_code)},
        "recording": {"attempts_dir": {"path": "attempts"}, "process_log": "stderr"},
    }
    recipe = tmp_path / "serve.yaml"
    recipe.write_text(yaml.safe_dump(config))

    assert main(["serve", "--config", str(recipe)]) == exit_code
    base = Path((tmp_path / "observed").read_text())
    assert base.parent == Path("/tmp")
    assert not base.exists()
    assert os.environ["TMPDIR"] == str(long_dir)
    assert os.environ["VLLM_RPC_BASE_PATH"] == "filtered-parent-value"
    output = capfd.readouterr()
    assert output.err == "started\n"
    assert str(base) not in output.out
    attempt = tmp_path / "attempts/001"
    assert not (attempt / "logs/process.log").exists()
    for name in ("effective.yaml", "status.json", "backend.json"):
        assert str(base) not in (attempt / name).read_text()


def test_explicit_rpc_base_uses_exact_byte_limit(tmp_path):
    with tempfile.TemporaryDirectory(dir="/tmp") as root:
        prefix = f"{root}/音频"
        base = prefix + "a" * (70 - len(os.fsencode(prefix)))
        Path(base).mkdir()
        config = {
            "runtime": {
                "cwd": tmp_path,
                "environment": {"VLLM_RPC_BASE_PATH": base, "TMPDIR": "x" * 100},
            },
            "task": {"kind": "serve", "backend": "vllm"},
        }
        env = child_environment(config)
        with ExitStack() as stack:
            worker = vllm_ipc_environment(config, env, stack)
            assert worker["VLLM_RPC_BASE_PATH"] == base
            env["VLLM_RPC_BASE_PATH"] = base + "/"
            with pytest.raises(
                ValueError, match="VLLM_RPC_BASE_PATH.*71 bytes.*70 bytes"
            ):
                vllm_ipc_environment(config, env, stack)
        assert Path(base).is_dir()


@pytest.mark.parametrize("base", ["", "missing", "file"])
def test_explicit_rpc_base_requires_a_directory(tmp_path, base):
    (tmp_path / "file").touch()
    config = {
        "runtime": {"cwd": tmp_path},
        "task": {"kind": "rollout", "backend": "vllm"},
    }
    with (
        ExitStack() as stack,
        pytest.raises(ValueError, match="VLLM_RPC_BASE_PATH.*directory"),
    ):
        vllm_ipc_environment(config, {"VLLM_RPC_BASE_PATH": base}, stack)


@pytest.mark.parametrize("kind", ["rollout", "eval", "train"])
def test_local_workers_use_the_child_temp_directory(tmp_path, kind):
    task = {"kind": kind, "backend": "vllm"}
    if kind == "train":
        task = {
            "kind": "train",
            "module": "open_audio_llm.integrations.ms_swift.train",
            "positional": ["grpo"],
            "arguments": {"--use_vllm": True, "--vllm_mode": "colocate"},
        }
    config = {"runtime": {"cwd": tmp_path}, "task": task}
    with ExitStack() as stack:
        short = {"TMPDIR": "/tmp"}
        assert vllm_ipc_environment(config, short, stack) == short
        long_dir = tmp_path / ("x" * 72)
        long_dir.mkdir()
        env = {"TMPDIR": str(long_dir)}
        worker = vllm_ipc_environment(config, env, stack)
        assert env == {"TMPDIR": str(long_dir)}
        assert worker["TMPDIR"] == env["TMPDIR"]
        base = Path(worker["VLLM_RPC_BASE_PATH"])
        assert base.is_dir()
    assert not base.exists()


@pytest.mark.parametrize(
    "task",
    [
        {"kind": "prepare"},
        {"kind": "eval", "backend": "vllm", "server_url": "http://localhost:8000"},
        {"kind": "train", "backend": "vllm", "arguments": {"--vllm_mode": "server"}},
    ],
)
def test_clients_and_unrelated_tasks_skip_ipc_validation(tmp_path, task):
    config = {"runtime": {"cwd": tmp_path}, "task": task}
    env = {"TMPDIR": "x" * 100, "VLLM_RPC_BASE_PATH": "y" * 100}
    with ExitStack() as stack:
        assert vllm_ipc_environment(config, env, stack) == env
