import errno
import json
import os
import shlex
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest
import yaml

from open_audio_llm.cli import main
from open_audio_llm.run_config import child_environment, command, load_config


def recipe(tmp_path, *, code=0):
    script = tmp_path / "worker.py"
    script.write_text(
        "import json, os, sys\n"
        "from pathlib import Path\n"
        'Path(sys.argv[1]).write_text(json.dumps({"args":sys.argv[2:], '
        '"gpus":os.environ.get("CUDA_VISIBLE_DEVICES"), '
        '"model_env":os.environ.get("MODEL")}))\n'
        f"raise SystemExit({code})\n"
    )
    config = {
        "version": 1,
        "runtime": {
            "python": sys.executable,
            "cwd": {"path": "."},
            "gpus": [],
            "threads": {"omp": 2},
        },
        "task": {
            "kind": "prepare",
            "script": {"path": "worker.py"},
            "positional": [
                {"path": "{attempt}/artifacts/observed.json"},
                "two words",
                "--literal",
            ],
        },
        "recording": {"attempts_dir": {"path": "tasks/prepare/attempts"}},
    }
    path = tmp_path / "recipe.yaml"
    path.write_text(yaml.safe_dump(config))
    return path, config


@pytest.mark.parametrize("code", [0, 37])
def test_execution_records_exact_arguments_environment_and_exit(
    tmp_path, monkeypatch, code
):
    path, _config = recipe(tmp_path, code=code)
    monkeypatch.setenv("MODEL", "ambient-must-not-win")
    monkeypatch.setenv("MAX_STEPS", "999999")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "7")
    assert main(["prepare", "--config", str(path)]) == code
    attempt = tmp_path / "tasks/prepare/attempts/001"
    observed = json.loads((attempt / "artifacts/observed.json").read_text())
    assert observed == {
        "args": ["two words", "--literal"],
        "gpus": "",
        "model_env": None,
    }
    status = json.loads((attempt / "status.json").read_text())
    assert status["exit_code"] == code
    assert status["execution"] == ("completed" if code == 0 else "failed")
    assert status["quality"] == "未核实"
    effective = yaml.safe_load((attempt / "effective.yaml").read_text())
    assert effective["runtime"]["cwd"] == str(tmp_path)
    assert effective["task"]["script"] == str(tmp_path / "worker.py")
    assert "退出码" in (attempt / "README.md").read_text()


def test_dry_run_does_not_create_records_or_start_processes(
    tmp_path, monkeypatch, capsys
):
    path, _ = recipe(tmp_path)
    monkeypatch.setattr(
        subprocess, "Popen", lambda *a, **k: pytest.fail("process started")
    )
    assert main(["prepare", "--config", str(path), "--dry-run"]) == 0
    preview = yaml.safe_load(capsys.readouterr().out)
    assert preview["command"][1] == str(tmp_path / "worker.py")
    assert not (tmp_path / "tasks").exists()


def test_config_paths_are_based_on_config_location_and_ids_stay_literal(tmp_path):
    path, config = recipe(tmp_path)
    config["task"]["arguments"] = {
        "--model": "Qwen/Qwen3-ASR-1.7B",
        "--input": {"path": "audio.wav"},
        "--bool": False,
        "--list": ["a", "b"],
        "--json": {"audio": 4},
    }
    path.write_text(yaml.safe_dump(config))
    loaded = load_config(path, tmp_path / "attempt")
    args = command(loaded)
    assert args[args.index("--model") + 1] == "Qwen/Qwen3-ASR-1.7B"
    assert args[args.index("--input") + 1] == str(tmp_path / "audio.wav")
    assert args[args.index("--bool") + 1] == "false"
    assert args[args.index("--json") + 1] == '{"audio":4}'
    assert args[args.index("--list") + 1 : args.index("--list") + 3] == ["a", "b"]


@pytest.mark.parametrize("contents", [None, "echo test-private-value >&2\nreturn 7\n"])
def test_credentials_load_failure_stops_worker_without_logging_contents(tmp_path, contents):
    path, config = recipe(tmp_path)
    credentials = tmp_path / "worker credentials.env"
    if contents:
        credentials.write_text(contents)
    config["runtime"]["credentials_file"] = {"path": credentials.name}
    path.write_text(yaml.safe_dump(config))
    assert main(["prepare", "--config", str(path)]) == 1
    attempt = tmp_path / "tasks/prepare/attempts/001"
    assert not (attempt / "artifacts/observed.json").exists()
    log = (attempt / "logs/process.log").read_text()
    assert "Failed to load credentials file" in log and "test-private-value" not in log


def test_credentials_load_preserves_worker_arguments_and_exit_code(tmp_path):
    path, config = recipe(tmp_path, code=37)
    credentials = tmp_path / "worker credentials.env"
    credentials.write_text("export MODEL=test-loaded\n")
    config["runtime"]["credentials_file"] = {"path": credentials.name}
    path.write_text(yaml.safe_dump(config))
    assert main(["prepare", "--config", str(path)]) == 37
    observed = json.loads((tmp_path / "tasks/prepare/attempts/001/artifacts/observed.json").read_text())
    assert observed["model_env"] == "test-loaded"
    assert observed["args"] == ["two words", "--literal"]


def test_credentials_remain_inherited_but_cannot_be_saved_in_config(
    tmp_path, monkeypatch
):
    path, config = recipe(tmp_path)
    monkeypatch.setenv("WANDB_API_KEY", "test-only-token")
    assert (
        child_environment(load_config(path, tmp_path / "attempt"))["WANDB_API_KEY"]
        == "test-only-token"
    )
    config["runtime"]["environment"] = {"WANDB_API_KEY": "forbidden"}
    path.write_text(yaml.safe_dump(config))
    assert main(["prepare", "--config", str(path), "--dry-run"]) == 2
    assert not (tmp_path / "tasks").exists()


@pytest.mark.parametrize("task_options", [
    {"arguments": {"--api-key": ["test-private-value", "second"]}},
    {"repeated_arguments": {"--hf_token": ["test-private-value"]}},
    {"flags": ["--api_key=test-private-value"]},
    {"positional": ["--hf-token", "test-private-value"]},
])
def test_vllm_credentials_never_reach_preview_or_attempt(tmp_path, capsys, task_options):
    path, config = recipe(tmp_path)
    config["task"] = {"kind": "serve", "backend": "vllm", "model": "test", **task_options}
    path.write_text(yaml.safe_dump(config))
    for extra in (["--dry-run"], []):
        assert main(["serve", "--config", str(path), *extra]) == 2
        output = capsys.readouterr()
        assert "VLLM_API_KEY" in output.err and "test-private-value" not in output.err
        assert not output.out
    assert not (tmp_path / "tasks/prepare/attempts/001").exists()


def test_resume_rechecks_credentials_in_saved_preflight(tmp_path, capsys):
    path, config = recipe(tmp_path)
    config["task"]["resume_supported"] = True
    config["preflight"] = [{"kind": "prepare", "executable": "test", "flags": ["--api-key=test-private-value"]}]
    attempt = tmp_path / "tasks/prepare/attempts/001"
    attempt.mkdir(parents=True)
    (attempt / "effective.yaml").write_text(yaml.safe_dump(config))
    assert main(["prepare", "--config", str(path), "--resume", str(attempt), "--dry-run"]) == 2
    output = capsys.readouterr()
    assert "VLLM_API_KEY" in output.err and "test-private-value" not in output.err
    assert not output.out


def test_vllm_allows_cached_login_and_token_limits(tmp_path):
    path, config = recipe(tmp_path)
    config["task"]["flags"] = ["--hf-token", "--trust-remote-code"]
    config["runtime"]["environment"] = {"VLLM_USE_FASTOKENS": True, "VLLM_MAX_BAD_WORDS_TOTAL_TOKENS": 256}
    path.write_text(yaml.safe_dump(config))
    loaded = load_config(path, tmp_path)
    assert command(loaded)[-2:] == ["--hf-token", "--trust-remote-code"]
    env = child_environment(loaded)
    assert env["VLLM_USE_FASTOKENS"] == "1"
    assert env["VLLM_MAX_BAD_WORDS_TOTAL_TOKENS"] == "256"


@pytest.mark.parametrize("kind", ["eval", "serve", "rollout"])
def test_inference_does_not_fall_back_to_transformers(tmp_path, kind):
    path, config = recipe(tmp_path)
    config["task"].update(kind=kind, backend="transformers")
    path.write_text(yaml.safe_dump(config))
    assert main([kind, "--config", str(path), "--dry-run"]) == 2


@pytest.mark.parametrize("profile", ["container", "qwen3-asr", "amphion-spec", "amphion-spec-compose", "vllm", "tsasr"])
def test_serve_logs_reach_container_stderr_or_local_file(tmp_path, monkeypatch, capfd, profile):
    source = Path(__file__).resolve().parents[1] / f"examples/configs/serve/{profile}.yaml"
    config = yaml.safe_load(source.read_text())
    config["runtime"].update(cwd={"path": "."}, gpus=[])
    config["recording"]["attempts_dir"] = {"path": "attempts"}
    path = tmp_path / "serve.yaml"
    path.write_text(yaml.safe_dump(config))
    worker = [sys.executable, "-c", "import sys; print('starting'); sys.exit('invalid port')"]
    monkeypatch.setattr("open_audio_llm.cli.command", lambda *args: worker)
    monkeypatch.setattr("open_audio_llm.cli.backend_preflight", lambda *args: {})

    assert main(["serve", "--config", str(path)]) == 1
    output = capfd.readouterr()
    start, end = map(json.loads, output.out.splitlines())
    assert end["exit_code"] == 1
    log = tmp_path / "attempts/001/logs/process.log"
    if profile in {"vllm", "tsasr"}:
        assert start["log"] == str(log)
        assert not output.err
        messages = log.read_text()
    else:
        assert start["log"] == "stderr"
        assert not log.exists()
        messages = output.err
    assert "starting" in messages and "invalid port" in messages


def test_sot_examples_use_the_previous_stage_artifacts(tmp_path):
    examples = Path(__file__).resolve().parents[1] / "examples/configs"

    def first_attempt(stage):
        path = examples / stage / "sot.yaml"
        directory = load_config(path, tmp_path)["recording"]["attempts_dir"]
        return load_config(path, Path(directory) / "001")

    synthesis = first_attempt("synthesize")
    preparation = first_attempt("prepare")["task"]["arguments"]
    training = first_attempt("train")
    assert preparation["--data-root"] == synthesis["task"]["arguments"]["--output"]
    assert Path(preparation["--metadata-cache"]) == examples.parents[1] / "runs/catalog-metadata-cache"
    prepared = str(Path(preparation["--output"]) / "train-data.yaml")
    assert training["data"]["config"] == training["preflight"][0]["arguments"]["--data_config"] == prepared


def test_audio_rollout_selects_multimodal_architecture(tmp_path, monkeypatch):
    root = Path(__file__).resolve().parents[1]
    flag = "OPEN_AUDIO_LLM_ENABLE_EXPERIMENTAL_VLLM_REGISTRY"
    monkeypatch.delenv(flag, raising=False)
    config = load_config(root / "examples/configs/rollout/vllm.yaml", tmp_path)
    assert child_environment(config)[flag] == "1"
    prepare = command({**config, "task": config["preflight"][0]})
    assert prepare[prepare.index("--architecture") + 1] == "AudioLLMForConditionalGeneration"
    train = load_config(root / "examples/configs/train/grpo.yaml", tmp_path)
    for recipe in (config, train):
        arguments = recipe["task"]["arguments"]
        assert arguments["--model_type"] == "audio_llm"
        assert arguments["--max_length"] == config["task"]["arguments"]["--vllm_max_model_len"]
        assert arguments["--truncation_strategy"] == "delete"


def test_boolean_model_switches_reach_vllm_and_training(tmp_path, monkeypatch):
    from open_audio_llm.integrations.vllm.plugin import register

    path, config = recipe(tmp_path)
    config["runtime"]["environment"] = {
        "OPEN_AUDIO_LLM_ENABLE_QWEN3_ASR_EMBEDS": True,
        "OPEN_AUDIO_LLM_ENABLE_MTP_DRAFT": True,
        "OPEN_AUDIO_LLM_TARGET_SOT_VLLM": False,
        "OPEN_AUDIO_LLM_TARGET_SOT": True,
        "VLLM_NO_USAGE_STATS": True,
        "VLLM_CONFIGURE_LOGGING": False,
        "VLLM_DEBUG_LOG_API_SERVER_RESPONSE": True,
        "TOKENIZERS_PARALLELISM": False,
    }
    path.write_text(yaml.safe_dump(config))
    env = child_environment(load_config(path, tmp_path))
    assert env["OPEN_AUDIO_LLM_TARGET_SOT_VLLM"] == "0"
    assert env["OPEN_AUDIO_LLM_TARGET_SOT"] == "1"
    assert env["VLLM_NO_USAGE_STATS"] == "1"
    assert env["VLLM_CONFIGURE_LOGGING"] == "0"
    assert env["VLLM_DEBUG_LOG_API_SERVER_RESPONSE"] == "true"
    assert env["TOKENIZERS_PARALLELISM"] == "false"
    for name in ("OPEN_AUDIO_LLM_ENABLE_QWEN3_ASR_EMBEDS", "OPEN_AUDIO_LLM_ENABLE_MTP_DRAFT"):
        monkeypatch.setenv(name, env[name])
    monkeypatch.delenv("AMPHION_TSASR_INSERT_SEP", raising=False)
    with pytest.raises(ValueError, match="enable one"):
        register()


def test_asr_settings_come_from_the_recipe_and_api_key_stays_inherited(tmp_path, monkeypatch):
    root = Path(__file__).resolve().parents[1]
    settings = {
        "OPEN_AUDIO_LLM_TARGET_SOT": "1",
        "OPEN_AUDIO_LLM_TARGET_SOT_VLLM": "1",
        "AMPHION_CONFIDENCE_THRESHOLD": "-0.831",
    }
    for name in settings:
        monkeypatch.setenv(name, "ambient")
    monkeypatch.setenv("VLLM_API_KEY", "test-only")
    config = load_config(root / "examples/configs/serve/qwen3-asr.yaml", tmp_path)
    env = child_environment(config)
    assert settings.keys().isdisjoint(env)
    assert env["VLLM_API_KEY"] == "test-only"
    config["runtime"]["environment"].update(settings)
    assert settings.items() <= child_environment(config).items()


@pytest.mark.parametrize("profile", ["vllm", "tsasr"])
def test_local_serve_examples_bind_to_loopback(profile, tmp_path):
    root = Path(__file__).resolve().parents[1]
    args = command(load_config(root / f"examples/configs/serve/{profile}.yaml", tmp_path))
    assert args[args.index("--host") + 1] == "127.0.0.1"


def test_tsasr_configuration_preserves_sep_and_global_attention_without_ambient_overrides(
    monkeypatch,
):
    from open_audio_llm.tsasr.global_audio_attn import GLOBAL_N_WINDOW_INFER

    root = Path(__file__).resolve().parents[1]
    monkeypatch.setenv("AMPHION_TSASR_INSERT_SEP", "1")
    monkeypatch.setenv("COT_AUDIO_CHUNKED_ATTN", "1")
    plain = load_config(
        root / "examples/configs/serve/vllm.yaml", root / "runs/preview"
    )
    assert "AMPHION_TSASR_INSERT_SEP" not in child_environment(plain)
    ts = load_config(root / "examples/configs/serve/tsasr.yaml", root / "runs/preview")
    env = child_environment(ts)
    assert env["AMPHION_TSASR_INSERT_SEP"] == "1"
    assert env["COT_AUDIO_CHUNKED_ATTN"] == "0"
    args = command(ts)
    assert "--trust-request-mm-kwargs" not in args
    overrides = json.loads(args[args.index("--hf-overrides") + 1])
    assert (
        overrides["thinker_config"]["audio_config"]["n_window_infer"]
        == GLOBAL_N_WINDOW_INFER
    )


@pytest.mark.parametrize("run_id, expected", [(None, "catalog-sft-003"), ("custom-id", "custom-id")])
def test_training_worker_uses_recorder_run_id(tmp_path, monkeypatch, run_id, expected):
    monkeypatch.setenv("WANDB_RUN_ID", "unrelated-run")
    config = {
        "runtime": {},
        "task": {"kind": "train"},
        "tracking": {"enabled": True, "name": "catalog-sft", "run_id": run_id},
    }
    env = child_environment(config, tmp_path / "003/effective.yaml")
    assert env["WANDB_RUN_ID"] == expected
    assert env["WANDB_MODE"] == "disabled" and env["WANDB_DISABLED"] == "true"


@pytest.mark.parametrize("name", ["sft", "grpo", "sft-acp"])
def test_swift_examples_write_logs_directly_to_the_recorded_output(tmp_path, name):
    relative = Path(f"examples/configs/train/{name}.yaml")
    recipe_path = Path(__file__).resolve().parents[1] / relative
    if name == "sft-acp":
        recipe = yaml.safe_load(recipe_path.read_text())
        recipe["cluster"]["mounts"].append(f"test-volume:{tmp_path}")
        recipe_path = tmp_path / relative
        recipe_path.parent.mkdir(parents=True)
        recipe_path.write_text(yaml.safe_dump(recipe))
    config = load_config(recipe_path, tmp_path)
    options = config["task"]["arguments"]
    assert options["--output_dir"] == str(tmp_path / "artifacts/training")
    assert options["--add_version"] is False
    cmd = command(config, tmp_path / "effective.yaml")
    assert cmd[cmd.index("--add_version") + 1] == "false"


def test_train_requires_tracking_and_generates_distributed_command(tmp_path):
    path, config = recipe(tmp_path)
    config["task"] = {
        "kind": "train",
        "module": "open_audio_llm.integrations.ms_swift.train",
        "positional": ["sft"],
        "arguments": {"--max_steps": 1000},
    }
    config["runtime"]["distributed"] = {"processes": 2, "port": 29781}
    config["runtime"]["gpus"] = [0, 1]
    path.write_text(yaml.safe_dump(config))
    assert main(["train", "--config", str(path), "--dry-run"]) == 2
    config["tracking"] = {"enabled": True}
    path.write_text(yaml.safe_dump(config))
    with pytest.raises(ValueError, match="Evidence gate"):
        load_config(path, tmp_path / "attempt")
    config["evidence"] = {"waiver": "unit test of the launch command only"}
    path.write_text(yaml.safe_dump(config))
    loaded = load_config(path, tmp_path / "attempt")
    assert command(loaded) == [
        sys.executable,
        "-m",
        "torch.distributed.run",
        "--nproc_per_node",
        "2",
        "--master_port",
        "29781",
        "--module",
        "open_audio_llm.integrations.ms_swift.train",
        "sft",
        "--max_steps",
        "1000",
    ]


def test_preflight_failure_prevents_main_process(tmp_path):
    path, config = recipe(tmp_path)
    preflight = tmp_path / "preflight.py"
    preflight.write_text("raise SystemExit(37)\n")
    config["preflight"] = [{"kind": "prepare", "script": {"path": "preflight.py"}}]
    path.write_text(yaml.safe_dump(config))
    assert main(["prepare", "--config", str(path)]) == 37
    assert not (
        tmp_path / "tasks/prepare/attempts/001/artifacts/observed.json"
    ).exists()


@pytest.mark.parametrize(
    "kind, server_url",
    [("serve", None), ("serve", "http://localhost:8000"), ("rollout", "http://localhost:8000")],
)
def test_local_vllm_preflight_checks_target_interpreter(tmp_path, monkeypatch, kind, server_url):
    import urllib.request

    from open_audio_llm.cli import backend_preflight

    config = {
        "task": {"kind": kind, "backend": "vllm", "server_url": server_url},
        "runtime": {"python": sys.executable, "cwd": tmp_path},
    }
    versions = iter(["0.32.0+cu129", "0.18.0"])

    def probe(command, **kwargs):
        assert command[0] == sys.executable
        return subprocess.CompletedProcess(command, 0, stdout=next(versions) + "\n")

    monkeypatch.setattr(subprocess, "run", probe)
    monkeypatch.setattr(urllib.request, "urlopen", lambda *args, **kwargs: pytest.fail("remote probe"))
    assert backend_preflight(config, {}) == {"backend": "vllm", "version": "0.32.0+cu129"}
    with pytest.raises(ValueError, match="0.18.0"):
        backend_preflight(config, {})


@pytest.mark.parametrize("engine", ["catalog", "swift", None])
def test_grpo_preflight_uses_actual_rollout_settings(tmp_path, monkeypatch, engine):
    from open_audio_llm.cli import backend_preflight

    data = tmp_path / "data-effective.yaml"
    data.write_text("rollout: {engine: vllm}\n" if engine == "catalog" else "train: []\n")
    config = {
        "runtime": {"python": sys.executable, "cwd": str(tmp_path)},
        "task": {
            "kind": "train", "module": "open_audio_llm.integrations.ms_swift.train",
            "positional": ["grpo"], "arguments": {"--use_vllm": engine == "swift"},
        },
        "data": {"config": str(data)},
    }
    if engine is None:
        monkeypatch.setattr(subprocess, "run", lambda *args, **kwargs: pytest.fail("unexpected probe"))
        assert backend_preflight(config, {}) == {"backend": "not-applicable"}
        return

    versions = iter(["0.18.0", "0.32.0+cu129"])

    def probe(command, **kwargs):
        assert command[0] == sys.executable
        return subprocess.CompletedProcess(command, 0, stdout=next(versions))

    monkeypatch.setattr(subprocess, "run", probe)
    with pytest.raises(ValueError, match="0.18.0"):
        backend_preflight(config, {})
    assert backend_preflight(config, {}) == {"backend": "vllm", "version": "0.32.0+cu129"}


def test_http_evaluation_checks_server_without_importing_local_model_runtime(
    tmp_path, monkeypatch
):
    import io
    import urllib.request

    from open_audio_llm.cli import backend_preflight

    path, config = recipe(tmp_path)
    config["task"].update(
        kind="eval", backend="vllm", server_url="http://localhost:8000"
    )
    config["tracking"] = {"enabled": True}
    path.write_text(yaml.safe_dump(config))
    loaded = load_config(path, tmp_path)
    monkeypatch.setattr(
        subprocess, "run", lambda *a, **k: pytest.fail("local model runtime imported")
    )
    versions = iter(["0.32.0+cu129", "0.18.0", None])

    def probe(url, timeout):
        assert url == "http://localhost:8000/version"
        return io.BytesIO(json.dumps({"version": next(versions)}).encode())

    monkeypatch.setattr(urllib.request, "urlopen", probe)
    assert backend_preflight(loaded, {}) == {
        "backend": "vllm", "server": "http://localhost:8000", "version": "0.32.0+cu129"
    }
    with pytest.raises(ValueError, match="0.18.0"):
        backend_preflight(loaded, {})
    with pytest.raises(ValueError, match="runtime version"):
        backend_preflight(loaded, {})


def test_training_checks_catalog_in_worker_environment(tmp_path, monkeypatch):
    path, config = recipe(tmp_path)
    config["task"]["kind"] = "train"
    config["runtime"]["pythonpath"] = [{"path": "runtime"}]
    config["tracking"] = {"enabled": True, "python": str(tmp_path / "missing-tracker")}
    config["evidence"] = {"waiver": "unit test of the catalog preflight"}
    config["data"] = {"config": {"path": "data.yaml"}}
    (tmp_path / "data.yaml").write_text("catalog: catalog\nroots: roots.json\ntrain: []\n")
    path.write_text(yaml.safe_dump(config))
    monkeypatch.setitem(sys.modules, "audio_data_contract", None)
    contract = tmp_path / "runtime/audio_data_contract.py"
    contract.parent.mkdir()
    contract.write_text("raise ImportError('training contract unavailable')\n")
    attempts = tmp_path / "tasks/prepare/attempts"
    assert main(["train", "--config", str(path)]) == 1
    status = json.loads((attempts / "001/status.json").read_text())
    assert status["execution"] == "failed" and "training contract unavailable" in status["error"]
    assert not (attempts / "001/artifacts/observed.json").exists()
    contract.write_text(
        "from pathlib import Path\n"
        "def load_roots(path):\n"
        "    return path.read_text()\n"
        "def load_catalog(path):\n"
        "    assert path == Path.cwd() / 'catalog'\n"
        "def provenance_of(): pass\n"
    )
    assert main(["train", "--config", str(path)]) == 1
    status = json.loads((attempts / "002/status.json").read_text())
    assert status["execution"] == "failed" and str(tmp_path / "roots.json") in status["error"]
    assert not (attempts / "002/artifacts/observed.json").exists()
    (tmp_path / "roots.json").write_text(json.dumps({"data": str(tmp_path)}))
    assert main(["train", "--config", str(path)]) == 0
    assert (attempts / "003/artifacts/observed.json").is_file()
    runtime = json.loads((attempts / "003/status.json").read_text())["runtime"]
    assert runtime["python"] == sys.executable
    assert runtime["script"]["path"] == str(tmp_path / "worker.py")


def test_training_runtime_reports_worker_import_path_and_versions(tmp_path):
    from open_audio_llm.cli import training_runtime

    source = tmp_path / "src/open_audio_llm/__init__.py"
    source.parent.mkdir(parents=True)
    source.write_text("raise AssertionError('do not import training code')")
    metadata = tmp_path / "src/vllm-0.32.0.dist-info"
    metadata.mkdir()
    (metadata / "METADATA").write_text("Name: vllm\nVersion: 0.32.0+cu129\n")
    config = {"runtime": {"python": sys.executable, "cwd": str(tmp_path)}, "task": {"kind": "train"}}
    runtime = training_runtime(config, dict(os.environ, PYTHONPATH=str(tmp_path / "src")))
    assert runtime["source"]["path"] == str(source)
    assert runtime["packages"]["vllm"] == "0.32.0+cu129"
    if hasattr(sys.flags, "safe_path"):
        (tmp_path / "open_audio_llm").mkdir()
        (tmp_path / "open_audio_llm/__init__.py").touch()
        safe = training_runtime(config, {"PYTHONPATH": str(tmp_path / "src"), "PYTHONSAFEPATH": "1"})
        assert safe["source"]["path"] == str(source)
    config["runtime"]["python"] = str(tmp_path / "missing")
    assert training_runtime(config, {})["error"] == "FileNotFoundError"


def test_preflight_and_worker_keep_paths_from_the_source_data_recipe(tmp_path):
    path, config = recipe(tmp_path)
    source = tmp_path / "inputs/data.yaml"
    source.parent.mkdir()
    selected = source.parent / "selected.txt"
    selected.write_text("sample-1\n")
    data = {
        "catalog": "catalog",
        "roots": "roots.json",
        "holdouts": {"catalog": "registry", "roots": "registry.json"},
        "think": {"files": ["thoughts.gz"]},
        "train": [{"dataset_id": "sample", "include_records": selected.name}],
        "validation": [{"exclude_records": "excluded.txt"}],
        "noise_sources": [{"exclude_media": "noise.txt"}],
        "interference_sources": [{"lookalike_table": "matches.json"}],
    }
    source.write_text(yaml.safe_dump(data))
    config["data"] = {"config": {"path": "inputs/data.yaml"}}
    config["preflight"] = [dict(config["task"], positional=[{"path": "preflight.json"}])]
    path.write_text(yaml.safe_dump(config))
    assert main(["prepare", "--config", str(path)]) == 0
    attempt = tmp_path / "tasks/prepare/attempts/001"
    snapshot = attempt / "data-effective.yaml"
    for record in (tmp_path / "preflight.json", attempt / "artifacts/observed.json"):
        args = json.loads(record.read_text())["args"]
        assert args[args.index("--data_config") + 1] == str(snapshot)
    frozen = yaml.safe_load(snapshot.read_text())
    assert Path(frozen["train"][0]["include_records"]).read_text() == "sample-1\n"
    assert frozen["train"][0]["dataset_id"] == "sample"
    assert frozen["holdouts"] == {key: str(source.parent / value) for key, value in data["holdouts"].items()}
    assert frozen["think"]["files"] == [str(source.parent / "thoughts.gz")]
    assert frozen["validation"][0]["exclude_records"] == str(source.parent / "excluded.txt")
    assert frozen["noise_sources"][0]["exclude_media"] == str(source.parent / "noise.txt")
    assert frozen["interference_sources"][0]["lookalike_table"] == str(source.parent / "matches.json")


def test_freezing_manifest_inputs_keeps_the_original_data_directory(tmp_path):
    path, config = recipe(tmp_path)
    source = tmp_path / "inputs/data.yaml"
    source.parent.mkdir()
    source.write_text("train: {manifests: [speech.jsonl], seconds: 30}\nvalidation: {manifests: [dev.jsonl]}\n")
    config["data"] = {"config": {"path": "inputs/data.yaml"}}
    path.write_text(yaml.safe_dump(config))
    assert main(["prepare", "--config", str(path)]) == 0
    snapshot = tmp_path / "tasks/prepare/attempts/001/data-effective.yaml"
    assert yaml.safe_load(snapshot.read_text()) == {
        "train": {"manifests": [str(source.parent / "speech.jsonl")], "seconds": 30},
        "validation": {"manifests": [str(source.parent / "dev.jsonl")]},
    }


def test_missing_data_input_is_recorded_as_failed_startup(tmp_path):
    path, config = recipe(tmp_path)
    config["data"] = {"config": {"path": "missing.yaml"}}
    path.write_text(yaml.safe_dump(config))
    assert main(["prepare", "--config", str(path)]) == 1
    status = json.loads(
        (tmp_path / "tasks/prepare/attempts/001/status.json").read_text()
    )
    assert status["execution"] == "failed"
    assert "FileNotFoundError" in status["error"]


@pytest.mark.parametrize("snapshot", ["", "cluster:\n  a", "version: 1\nparameters: {}\n"])
def test_invalid_saved_task_stops_resume_and_acp_execution(tmp_path, capsys, snapshot):
    path, _ = recipe(tmp_path)
    attempt = tmp_path / "tasks/prepare/attempts/001"
    attempt.mkdir(parents=True)
    (attempt / "effective.yaml").write_text(snapshot)
    status = attempt / "status.json"
    status.write_text('{"execution": "submitted"}')
    for args in (
        ["prepare", "--config", str(path), "--resume", str(attempt), "--dry-run"],
        ["cluster", "run", "--attempt", str(attempt)],
    ):
        assert main(args) == 2
        assert str(attempt / "effective.yaml") in capsys.readouterr().err
    assert json.loads(status.read_text()) == {"execution": "submitted"}
    assert (attempt / "effective.yaml").read_text() == snapshot


def test_resume_requires_explicit_failed_attempt_and_keeps_history(tmp_path):
    path, config = recipe(tmp_path, code=37)
    config["task"]["resume_supported"] = True
    path.write_text(yaml.safe_dump(config))
    assert main(["prepare", "--config", str(path)]) == 37
    attempt = tmp_path / "tasks/prepare/attempts/001"
    script = tmp_path / "worker.py"
    script.write_text(script.read_text().replace("SystemExit(37)", "SystemExit(0)"))
    assert main(["prepare", "--config", str(path), "--resume", str(attempt)]) == 0
    status = json.loads((attempt / "status.json").read_text())
    assert status["history"][0]["exit_code"] == 37
    assert (
        yaml.safe_load((attempt / "effective.yaml").read_text())["recording"][
            "resuming"
        ]
        is True
    )
    assert main(["prepare", "--config", str(path), "--resume", str(attempt)]) == 2
    assert not (attempt.parent / "002").exists()


def test_experiment_stops_at_failed_task_and_never_replays_completed_task(tmp_path):
    _first, config = recipe(tmp_path)
    second_config = dict(
        config, recording={"attempts_dir": {"path": "tasks/second/attempts"}}
    )
    second = tmp_path / "second.yaml"
    second_config["preflight"] = [{"kind": "prepare", "executable": "/bin/false"}]
    second.write_text(yaml.safe_dump(second_config))
    manifest = tmp_path / "experiment.yaml"
    manifest.write_text(
        yaml.safe_dump(
            {
                "version": 1,
                "tasks": [
                    {"id": "first", "config": "recipe.yaml"},
                    {"id": "second", "config": "second.yaml", "depends_on": ["first"]},
                ],
            }
        )
    )
    args = ["experiment", "run", "--config", str(manifest)]
    assert main(args) == 1
    assert "partial" in (tmp_path / "README.md").read_text()
    assert main(args) == 2
    second_config.pop("preflight")
    second.write_text(yaml.safe_dump(second_config))
    assert main([*args, "--task", "second"]) == 0
    assert (tmp_path / "tasks/second/attempts/002/status.json").exists()
    assert not (tmp_path / "tasks/prepare/attempts/002").exists()
    assert main(args) == 0


def test_experiment_uses_numeric_attempt_order_across_999(tmp_path):
    path, _ = recipe(tmp_path)
    manifest = tmp_path / "experiment.yaml"
    manifest.write_text(yaml.safe_dump({"tasks": [{"id": "first", "config": path.name}]}))
    attempts = tmp_path / "tasks/prepare/attempts"
    (attempts / "999").mkdir(parents=True)
    (attempts / "999/status.json").write_text('{"execution":"failed"}')
    args = ["experiment", "run", "--config", str(manifest)]
    assert main([*args, "--task", "first"]) == 0
    assert "completed" in (tmp_path / "README.md").read_text()
    assert main(args) == 0
    assert not (attempts / "1001").exists()


def test_sigterm_reaches_worker_and_is_recorded(tmp_path):
    path, _config = recipe(tmp_path)
    worker = tmp_path / "worker.py"
    worker.write_text(
        "import signal, time\nfrom pathlib import Path\n"
        f"root = Path({str(tmp_path)!r})\n"
        "def stop(sig, frame):\n"
        '    (root / "terminated").write_text(str(sig))\n'
        "    raise SystemExit(128 + sig)\n"
        "signal.signal(signal.SIGTERM, stop)\n"
        '(root / "ready").touch()\n'
        "while True: time.sleep(0.1)\n"
    )
    process = subprocess.Popen(
        [sys.executable, "-m", "open_audio_llm", "prepare", "--config", str(path)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    try:
        deadline = time.monotonic() + 10
        while not (tmp_path / "ready").exists():
            assert time.monotonic() < deadline
            assert process.poll() is None
            time.sleep(0.05)
        process.send_signal(signal.SIGTERM)
        process.communicate(timeout=10)
        assert process.returncode == 143
        assert (tmp_path / "terminated").read_text() == "15"
        status = json.loads(
            (tmp_path / "tasks/prepare/attempts/001/status.json").read_text()
        )
        assert status["execution"] == "interrupted"
        assert status["exit_code"] == 143
    finally:
        if process.poll() is None:
            process.kill()
            process.communicate()


@pytest.fixture
def wandb_client(tmp_path, monkeypatch):
    from unittest.mock import Mock

    client = Mock()
    remote = client.Api.return_value.run.return_value
    remote.scan_history.return_value = []
    remote.summary = client.init.return_value.summary = {}
    remote.state, remote.url = "finished", "local"
    monkeypatch.setitem(sys.modules, "wandb", client)
    monkeypatch.setattr(sys, "argv", ["recorder", "--attempt", str(tmp_path)])
    return client


def test_wandb_includes_events_written_during_the_last_upload(tmp_path, wandb_client):
    from open_audio_llm import run_tracking

    metrics = tmp_path / "events.jsonl"
    metrics.write_text('{"step": 1}\n')
    config = {
        "task": {"kind": "train"},
        "tracking": {
            "name": "training", "entity": "team", "project": "test",
            "metrics": [{"file": str(metrics), "format": "jsonl", "prefix": "train"}],
        },
    }
    (tmp_path / "effective.yaml").write_text(yaml.safe_dump(config))
    run = wandb_client.init.return_value
    uploaded = []

    def log(event):
        if "sync_event" in event:
            uploaded.append(event["train/step"])
            if len(uploaded) == 1:
                with metrics.open("a") as output:
                    output.write('{"step": 2}\n')
                (tmp_path / "tracking-stop.json").write_text('{"exit_code": 0}')

    run.log.side_effect = log
    run_tracking.main()
    assert uploaded == [1, 2]
    assert run.summary["launcher/metric_events"] == 2
    assert run.summary["train/step"] == 2


def test_recorder_recognizes_forbidden_without_logging_response(tmp_path, wandb_client, capsys):
    from open_audio_llm import cli, run_tracking

    wandb_client.errors.CommError = ConnectionError
    wandb_client.init.side_effect = ConnectionError("returned error 403: private response")
    config = {"task": {"kind": "train"}, "tracking": {"name": "train", "entity": "team", "project": "test"}}
    (tmp_path / "effective.yaml").write_text(yaml.safe_dump(config))
    with pytest.raises(SystemExit) as stopped:
        run_tracking.main()
    assert stopped.value.code == cli.TRACKER_FORBIDDEN
    assert "private response" not in capsys.readouterr().err
    assert not run_tracking.forbidden(ConnectionError("timeout uploading step 403"))


def test_wandb_late_log_does_not_move_live_summary_backwards(tmp_path, monkeypatch, wandb_client):
    from open_audio_llm import run_tracking

    training = tmp_path / "training"
    training.mkdir()
    log = training / "logging.jsonl"
    log.write_text('{"global_step/max_steps":"20/100","loss":0.5}\n')
    config = {
        "task": {"kind": "train", "arguments": {"--output_dir": str(training)}},
        "tracking": {"name": "training", "entity": "team", "project": "test"},
    }
    (tmp_path / "effective.yaml").write_text(yaml.safe_dump(config))
    run = wandb_client.init.return_value
    summaries = []

    def next_poll(interval):
        summaries.append((run.summary["global_step"], run.summary["train/loss"]))
        if len(summaries) == 1:
            with log.open("a") as stream:
                stream.write('{"global_step/max_steps":"10/100","loss":1}\n')
        else:
            (tmp_path / "tracking-stop.json").write_text('{"exit_code":0}')

    monkeypatch.setattr(run_tracking.time, "sleep", next_poll)
    run_tracking.main()
    assert summaries == [(20, 0.5), (20, 0.5)]
    assert run.summary["launcher/metric_events"] == 2
    assert run.summary["train/loss"] == 0.5


def test_wandb_backfill_keeps_latest_metrics_without_relogging_history(tmp_path, wandb_client):
    from open_audio_llm import run_tracking

    training = tmp_path / "training"
    training.mkdir()
    (training / "logging.jsonl").write_text(
        '{"global_step/max_steps":"2/12","loss":2}\n{"global_step/max_steps":"12/12","loss":1}\n'
    )
    metrics = tmp_path / "events.jsonl"
    metrics.write_text("".join(json.dumps({"step": step}) + "\n" for step in range(1, 13)))
    config = {
        "task": {"kind": "train", "arguments": {"--output_dir": str(training)}},
        "tracking": {
            "name": "training", "entity": "team", "project": "test",
            "metrics": [{"file": str(metrics), "format": "jsonl", "prefix": "extra"}],
        },
    }
    (tmp_path / "effective.yaml").write_text(yaml.safe_dump(config))
    (tmp_path / "tracking-stop.json").write_text('{"exit_code": 0}')
    run = wandb_client.init.return_value
    run_tracking.main()
    history = [call.args[0] for call in run.log.call_args_list if "sync_event" in call.args[0]]
    assert [row["extra/step"] for row in history if "extra/step" in row] == list(range(1, 13))
    remote = wandb_client.Api.return_value.run.return_value
    for missing in (2, None):
        remote.scan_history.return_value = [row for row in history if row.get("global_step", 0) != missing]
        run.log.reset_mock()
        run_tracking.main()
        uploaded = [call.args[0] for call in run.log.call_args_list if "sync_event" in call.args[0]]
        assert [row["global_step"] for row in uploaded] == ([2] if missing else [])
        verified = json.loads((tmp_path / "wandb-verification.json").read_text())["verified_metrics"]
        assert verified["global_step"] == verified["extra/step"] == 12
        assert verified["train/loss"] == 1


def test_wandb_preview_reads_local_steps_without_contacting_wandb_or_writing(tmp_path, monkeypatch, capsys, wandb_client):
    from open_audio_llm import run_tracking
    from open_audio_llm.cli import TRACKING_PENDING

    attempt = tmp_path / "001"
    training = attempt / "training"
    training.mkdir(parents=True)
    config = {"task": {"kind": "train", "arguments": {"--output_dir": str(training)}}, "tracking": {}}
    (attempt / "effective.yaml").write_text(yaml.safe_dump(config))
    status = {"execution": "running", "tracking": TRACKING_PENDING + "private-command"}
    (attempt / "status.json").write_text(json.dumps(status))
    monkeypatch.setattr(sys, "argv", ["recorder", "--attempt", str(attempt), "--backfill", "--dry-run"])
    run_tracking.main()
    assert json.loads(capsys.readouterr().out) == {
        "execution": "running", "backfill_eligible": False, "metric_events": 0,
        "training_events": 0, "first_train_step": None, "last_train_step": None,
    }
    checkpoint = training / "checkpoint-20"
    checkpoint.mkdir()
    (checkpoint / "trainer_state.json").write_text(json.dumps({"log_history": [
        {"step": 10, "loss": 1}, {"step": 20, "loss": 0.5}, {"step": 20, "eval_loss": 0.6},
    ]}))
    (attempt / "tracking-stop.json").write_text('{"exit_code": 0}')
    (attempt / "status.json").write_text(json.dumps({**status, "execution": "completed"}))
    before = {path: path.read_bytes() for path in tmp_path.rglob("*") if path.is_file()}
    run_tracking.main()
    assert json.loads(capsys.readouterr().out) == {
        "execution": "completed", "backfill_eligible": True, "metric_events": 3,
        "training_events": 2, "first_train_step": 10, "last_train_step": 20,
    }
    assert {path: path.read_bytes() for path in tmp_path.rglob("*") if path.is_file()} == before
    assert not wandb_client.mock_calls


def test_manual_wandb_backfill_updates_only_verified_tracking(tmp_path, monkeypatch, wandb_client):
    from open_audio_llm import run_tracking
    from open_audio_llm.cli import TRACKING_PENDING

    config = {
        "task": {"kind": "train"},
        "tracking": {"name": "training", "entity": "team", "project": "test", "finish_timeout": 0},
    }
    (tmp_path / "effective.yaml").write_text(yaml.safe_dump(config))
    status = {"execution": "failed", "exit_code": 37, "tracking": TRACKING_PENDING + "retry"}
    path = tmp_path / "status.json"
    path.write_text(json.dumps(status))
    monkeypatch.setattr(sys, "argv", ["recorder", "--attempt", str(tmp_path), "--backfill"])
    with pytest.raises(SystemExit):
        run_tracking.main()
    wandb_client.init.assert_not_called()
    (tmp_path / "tracking-stop.json").write_text('{"exit_code": 37}')
    with pytest.raises(RuntimeError, match="terminal state"):
        run_tracking.main()
    assert json.loads(path.read_text()) == status
    wandb_client.Api.return_value.run.return_value.state = "failed"
    run_tracking.main()
    verified = json.loads((tmp_path / "wandb-verification.json").read_text())
    assert json.loads(path.read_text()) == {**status, "tracking": verified}


def test_wandb_backfill_locks_only_its_own_attempt(tmp_path, monkeypatch):
    from open_audio_llm import run_tracking
    from open_audio_llm.cli import TRACKING_PENDING

    path, config = recipe(tmp_path)
    config["task"]["resume_supported"] = True
    path.write_text(yaml.safe_dump(config))
    attempt = tmp_path / "tasks/prepare/attempts/001"
    attempt.mkdir(parents=True)
    (attempt / "effective.yaml").write_text(yaml.safe_dump(load_config(path, attempt)))
    (attempt / "tracking-stop.json").write_text('{"exit_code": 1}')
    status = {"execution": "failed", "exit_code": 1, "tracking": TRACKING_PENDING + "retry"}
    (attempt / "status.json").write_text(json.dumps(status))

    def during_backfill(current):
        assert current == attempt
        with pytest.raises(BlockingIOError):
            run_tracking.main()
        assert main(["prepare", "--config", str(path), "--resume", str(attempt)]) == 2
        assert main(["prepare", "--config", str(path)]) == 0
        return {"state": "failed"}

    monkeypatch.setattr(sys, "argv", ["recorder", "--attempt", str(attempt), "--backfill"])
    monkeypatch.setattr(run_tracking, "record", during_backfill)
    run_tracking.main()
    assert (attempt.parent / "002/artifacts/observed.json").is_file()
    assert not (attempt / "artifacts/observed.json").exists()


def test_wandb_verification_checks_real_remote_values():
    from types import SimpleNamespace

    from open_audio_llm.run_tracking import verify

    remote = SimpleNamespace(
        summary={"uploaded": 3}, state="finished", url="https://example.test/run"
    )
    wandb = SimpleNamespace(Api=lambda: SimpleNamespace(run=lambda _: remote))
    run = SimpleNamespace(entity="entity", project="project", id="run")
    assert (
        verify(wandb, run, {"uploaded": 3}, 0, terminal="finished")["url"] == remote.url
    )
    with pytest.raises(RuntimeError, match="did not match"):
        verify(wandb, run, {"uploaded": 4}, 0, terminal="finished")


def test_wandb_verification_retries_busy_service_until_deadline():
    from types import SimpleNamespace

    from open_audio_llm.run_tracking import verify

    class CommError(Exception):
        pass

    remote = SimpleNamespace(summary={"uploaded": 3}, state="running", url="https://example.test/run")
    calls = []

    def lookup(_):
        calls.append(1)
        if len(calls) == 1:
            raise CommError("the service process is busy and did not respond in time")
        return remote

    wandb = SimpleNamespace(Api=lambda: SimpleNamespace(run=lookup),
                            errors=SimpleNamespace(CommError=CommError))
    run = SimpleNamespace(entity="entity", project="project", id="run")
    assert verify(wandb, run, {"uploaded": 3}, 5)["url"] == remote.url
    assert len(calls) == 2
    calls.clear()
    with pytest.raises(CommError):
        verify(wandb, run, {"uploaded": 3}, 0)


@pytest.mark.parametrize('actual,expected,passes', [
    (0.18294914013904137, 0.18294914013904134, True),
    (0.18295014013904134, 0.18294914013904134, False),
    (None, 0.18294914013904134, False),
    (3.0000000000000004, 3, False),
])
def test_wandb_verification_allows_only_float_round_trip_error(actual, expected, passes):
    from types import SimpleNamespace
    from open_audio_llm.run_tracking import verify

    remote = SimpleNamespace(summary={'metric': actual}, state='finished',
                             url='https://example.test/run')
    wandb = SimpleNamespace(Api=lambda: SimpleNamespace(run=lambda _: remote))
    run = SimpleNamespace(entity='entity', project='project', id='run')
    if passes:
        assert verify(wandb, run, {'metric': expected}, 0, terminal='finished')['url'] == remote.url
    else:
        with pytest.raises(RuntimeError, match='did not match'):
            verify(wandb, run, {'metric': expected}, 0, terminal='finished')


def test_quality_is_separate_from_successful_execution(tmp_path):
    path, config = recipe(tmp_path)
    worker = tmp_path / "worker.py"
    worker.write_text(
        "from pathlib import Path\nimport sys\n"
        "Path(sys.argv[1]).write_text('{\"passed\": false}')\n"
    )
    config["recording"]["result"] = {"path": "{attempt}/artifacts/observed.json"}
    path.write_text(yaml.safe_dump(config))
    assert main(["prepare", "--config", str(path)]) == 0
    status = json.loads(
        (tmp_path / "tasks/prepare/attempts/001/status.json").read_text()
    )
    assert status["execution"] == "completed"
    assert status["quality"] == "未达标"


def test_repeated_arguments_preserve_each_input_flag(tmp_path):
    path, config = recipe(tmp_path)
    config["task"]["repeated_arguments"] = {
        "--input": [{"path": "one"}, {"path": "two"}]
    }
    path.write_text(yaml.safe_dump(config))
    args = command(load_config(path, tmp_path))
    assert args[-4:] == [
        "--input",
        str(tmp_path / "one"),
        "--input",
        str(tmp_path / "two"),
    ]


@pytest.mark.parametrize("settings", [
    {"environment": {"VLLM_API_KEY": "test-private-value"}},
    {"environment": ["HF_TOKEN=test-private-value"]},
    {"build": {"args": {"HF_TOKEN": "test-private-value"}}},
    {"build": {"args": ["HF_TOKEN=test-private-value"]}},
    {"command": ["--api-key", "test-private-value"]},
    {"entrypoint": "vllm serve model --hf_token='test-private-value'"},
])
def test_deployment_rejects_credentials_before_rendering(tmp_path, capsys, monkeypatch, settings):
    path = tmp_path / "deploy.yaml"
    path.write_text(yaml.safe_dump({
        "version": 1,
        "output": {"path": "compose.yaml"},
        "compose": {"services": {"serving": {"gpus": "all", **settings}}},
    }))
    monkeypatch.setattr(subprocess, "run", lambda *args, **kwargs: pytest.fail("ran Docker"))
    for extra in (["--dry-run"], []):
        assert main(["deploy", "--config", str(path), *extra]) == 2
        output = capsys.readouterr()
        assert not output.out and "test-private-value" not in output.err
        assert not (tmp_path / "compose.yaml").exists()


@pytest.mark.parametrize("tag", ["$RUNTIME_TAG", "${RUNTIME_TAG}", "$$$RUNTIME_TAG"])
def test_deployment_rejects_interpolated_runtime_tags(tmp_path, capsys, monkeypatch, tag):
    path = tmp_path / "deploy.yaml"
    path.write_text(yaml.safe_dump({
        "version": 1,
        "output": {"path": "compose.yaml"},
        "compose": {"services": {"serving": {"gpus": "all", "image": f"runtime:{tag}"}}},
    }))
    monkeypatch.setattr(subprocess, "run", lambda *args, **kwargs: pytest.fail("unexpected Compose invocation"))
    for extra in (["--dry-run"], []):
        assert main(["deploy", "--config", str(path), *extra]) == 2
        assert "interpolation" in capsys.readouterr().err
        assert not (tmp_path / "compose.yaml").exists()


def test_deployment_preview_keeps_inherited_credentials_unresolved(tmp_path, monkeypatch, capsys):
    path = tmp_path / "deploy.yaml"
    monkeypatch.setenv("VLLM_API_KEY", "test-private-value")
    service = {"gpus": "all", "environment": ["VLLM_API_KEY", "VLLM_USE_FASTOKENS=1"],
               "command": ["sh", "-c", "echo $$HOSTNAME"]}
    path.write_text(yaml.safe_dump({
        "version": 1,
        "output": {"path": "compose.yaml"},
        "compose": {"services": {"serving": service}},
    }))
    assert main(["deploy", "--config", str(path), "--dry-run"]) == 0
    output = capsys.readouterr()
    assert "test-private-value" not in output.out + output.err
    preview = yaml.safe_load(output.out)
    assert preview["compose"]["services"]["serving"] == service
    assert preview["command"][-2:] == ["config", "--quiet"]


@pytest.mark.parametrize("volume, allowed", [
    ({"type": "bind", "source": "./weights", "target": "/models"}, False),
    ({"type": "bind", "source": "./weights", "target": "/models", "read_only": True}, True),
    ("./weights:/models/main:ro,z", True),
    ("./weights:/models/main:ro,rw", False),
    ("./weights:/models", False),
    ("./weights:/data/../models/main", False),
    ("./cache:/models-cache:rw", True),
])
def test_deployment_protects_model_mounts_in_both_compose_forms(tmp_path, capsys, volume, allowed):
    path = tmp_path / "deploy.yaml"
    path.write_text(yaml.safe_dump({
        "version": 1, "output": {"path": "compose.yaml"},
        "compose": {"services": {"serving": {"gpus": "all", "volumes": [volume]}}},
    }))
    result = main(["deploy", "--config", str(path), "--dry-run"])
    output = capsys.readouterr()
    if allowed:
        assert result == 0
        assert yaml.safe_load(output.out)["compose"]["services"]["serving"]["volumes"] == [volume]
    else:
        assert result == 2
        assert "Model mounts must remain read-only" in output.err


def test_deployment_renders_paths_readonly_models_and_no_environment_overrides(
    monkeypatch,
):
    from open_audio_llm.deployment import render

    root = Path(__file__).resolve().parents[1]
    monkeypatch.setenv("OPEN_AUDIO_LLM_MODEL", "/ambient/model")
    monkeypatch.setenv("VLLM_PORT", "1234")
    _, compose = render(root / "examples/configs/deploy/vllm.yaml")
    service = compose["services"]["vllm-serving"]
    assert service["ports"] == ["127.0.0.1:8009:8009"]
    assert service["volumes"][0]["source"] == str(root / "models/qwen3-asr-1.7b")
    assert service["volumes"][0]["read_only"]
    assert service["gpus"] == "all"
    assert "${" not in yaml.safe_dump(compose)


def cluster_recipe(tmp_path):
    from open_audio_llm import cli

    path, config = recipe(tmp_path)
    worker = tmp_path / "worker-src"
    worker.mkdir()
    (worker / "open_audio_llm").symlink_to(Path(cli.__file__).parent, target_is_directory=True)
    keys = tmp_path / "keys"
    keys.mkdir()
    (keys / "sensecore.env").write_text(
        "# test-only\nAMPHION_BUCKET_SENSECORE_ACCESS_KEY=ak-test\n"
        "AMPHION_BUCKET_SENSECORE_SECRET_KEY=sk-test\n"
    )
    (keys / "load.sh").write_text("")
    sco = tmp_path / "sco"
    (sco / "bin").mkdir(parents=True)
    (sco / "bin/sco").write_text(
        "#!/bin/sh\n"
        'printf "%s\\n" "$@" > "$SCO_HOME/args"\n'
        'echo "$SCO_ACCESS_KEY_ID $SCO_ACCESS_KEY_SECRET" > "$SCO_HOME/keys"\n'
        "echo 'job pt-test1234 submitted successfully, please wait for scheduling!'\n"
    )
    (sco / "bin/sco").chmod(0o755)
    config["task"] = {
        "kind": "train",
        "module": "open_audio_llm.integrations.ms_swift.train",
        "positional": ["sft"],
    }
    config["runtime"].update(
        gpus=[0, 1], distributed={"processes": 2, "port": 29781},
        pythonpath=[{"path": "worker-src"}],
    )
    config["tracking"] = {"enabled": True, "name": "acp-test"}
    config["evidence"] = {"waiver": "unit test of cluster submission only"}
    config["cluster"] = {
        "kind": "acp",
        "sco_home": {"path": "sco"},
        "credentials": {"path": "keys/sensecore.env"},
        "workspace": "workspace-test",
        "aec2": "cluster-test",
        "image": "registry.example/image:tag",
        "worker_spec": "N3lS.Ii.I60.94c944g",
        "nodes": 2,
        "mounts": [f"volume-id:{tmp_path}", f"env-volume:{Path(sys.executable).parent}"],
        "environment": {"NCCL_IB_TIMEOUT": 22},
    }
    path.write_text(yaml.safe_dump(config))
    return path, config


@pytest.mark.parametrize("section", ["runtime", "cluster"])
def test_cluster_rejects_credentials_before_preview_or_submission(tmp_path, capsys, section):
    path, config = cluster_recipe(tmp_path)
    config[section]["environment"] = {"SCO_ACCESS_KEY_SECRET": "test-private-value"}
    path.write_text(yaml.safe_dump(config))
    for extra in (["--dry-run"], []):
        assert main(["train", "--config", str(path), *extra]) == 2
        output = capsys.readouterr()
        assert "Credentials" in output.err and "test-private-value" not in output.err
        assert not output.out
    assert not (tmp_path / "sco/args").exists()
    assert not (tmp_path / "tasks/prepare/attempts/001").exists()


@pytest.mark.parametrize(
    "state, expected_code", [("submitted", 0), ("running", 0), ("failed", 7)]
)
def test_experiment_waits_for_cluster_completion(
    tmp_path, monkeypatch, capsys, state, expected_code
):
    from open_audio_llm import cluster

    upstream, _ = cluster_recipe(tmp_path)
    followup = tmp_path / "followup"
    followup.mkdir()
    downstream, _ = recipe(followup)
    manifest = tmp_path / "experiment.yaml"
    tasks = [
        {"id": "train", "config": upstream.name},
        {"id": "consume", "config": str(downstream), "depends_on": ["train"]},
    ]
    manifest.write_text(yaml.safe_dump({"tasks": tasks}))

    def submit(config, attempt):
        status = {"execution": state}
        if state == "failed":
            status["exit_code"] = 7
        (attempt / "status.json").write_text(json.dumps(status))
        return 0

    monkeypatch.setattr(cluster, "submit", submit)
    args = ["experiment", "run", "--config", str(manifest)]
    assert main(args) == expected_code
    assert not (followup / "tasks").exists()
    assert main(args) == 2
    error = capsys.readouterr().err
    if state == "failed":
        assert "--task" in error
        return
    assert state in error and "--task" not in error
    attempts = tmp_path / "tasks/prepare/attempts"
    assert shlex.split(error.splitlines()[-1]) == [
        "open-audio-llm", "cluster", "status", "--config", str(upstream),
        "--attempt", str(attempts / "001"),
    ]
    assert not (attempts / "002").exists()
    (attempts / "001/status.json").write_text(json.dumps({"execution": "completed"}))
    assert main(args) == 0
    assert (followup / "tasks/prepare/attempts/001/artifacts/observed.json").is_file()


@pytest.mark.parametrize("execution", ["submitted", "running"])
def test_cluster_status_compares_the_latest_submission_without_writing(tmp_path, capsys, execution):
    path, _ = cluster_recipe(tmp_path)
    attempt = tmp_path / "001"
    attempt.mkdir()
    submission = {"execution": "submitted", "cluster": {
        "kind": "acp", "workspace": "workspace-test", "job": "pt-test1234",
    }}
    status = submission if execution == "submitted" else {"execution": execution, "history": [submission]}
    record = attempt / "status.json"
    record.write_text(json.dumps(status))
    remote = {"name": "pt-test1234", "workspace_name": "workspace-test", "state": "SUSPENDED",
              "suspend_time": "2026-10-09T15:05:47Z", "roles": [{"startup_script": "private"}]}
    (tmp_path / "sco/bin/sco").write_text(
        '#!/bin/sh\nset -eu\n[ "$SCO_ACCESS_KEY_SECRET" = "sk-test" ]\n'
        'printf "%s\\n" "$@" > "$SCO_HOME/args"\n'
        f"echo '{json.dumps(remote)}'\n"
    )
    assert main(["cluster", "status", "--config", str(path), "--attempt", str(attempt)]) == 0
    assert json.loads(capsys.readouterr().out) == {
        "execution": execution, "acp_state": "SUSPENDED", "job": "pt-test1234",
        "workspace": "workspace-test", "start_time": None, "suspend_time": remote["suspend_time"],
    }
    assert (tmp_path / "sco/args").read_text().splitlines() == [
        "acp", "jobs", "describe", "--workspace-name=workspace-test", "pt-test1234", "--format=json",
    ]
    assert list(attempt.iterdir()) == [record]
    assert record.read_text() == json.dumps(status)


@pytest.mark.parametrize("execution, verified, eligible", [
    ("running", False, False), ("completed", False, True), ("completed", True, False),
])
def test_cluster_status_reports_tracking_without_exposing_the_backfill_command(
    tmp_path, capsys, execution, verified, eligible,
):
    from open_audio_llm.cli import TRACKING_PENDING

    path, _ = cluster_recipe(tmp_path)
    attempt = tmp_path / "001"
    attempt.mkdir()
    submission = {"execution": "submitted", "cluster": {
        "kind": "acp", "workspace": "workspace-test", "job": "pt-test1234",
    }}
    tracking = {"verified_unix": 123, "verified_metrics": {"private": 1}} if verified else TRACKING_PENDING + "private"
    status = {"execution": execution, "history": [submission], "tracking": tracking}
    (attempt / "status.json").write_text(json.dumps(status))
    if execution == "completed":
        (attempt / "tracking-stop.json").write_text('{"exit_code": 0}')
    remote = {"name": "pt-test1234", "workspace_name": "workspace-test",
              "state": "SUCCEEDED" if execution == "completed" else "RUNNING"}
    (tmp_path / "sco/bin/sco").write_text(f"#!/bin/sh\necho '{json.dumps(remote)}'\n")
    assert main(["cluster", "status", "--config", str(path), "--attempt", str(attempt)]) == 0
    output = capsys.readouterr().out
    assert "private" not in output
    result = json.loads(output)
    assert result["wandb_verified"] is verified
    assert result["backfill_eligible"] is eligible


def test_train_diagnose_uses_matching_windows_and_reports_evidence(tmp_path, capsys):
    training = tmp_path / "artifacts/training"
    (training / "checkpoint-10").mkdir(parents=True)
    (tmp_path / "status.json").write_text(json.dumps({"started": "new", "execution": "running"}))
    logs = tmp_path / "logs"
    logs.mkdir()
    (logs / "progress-rank0.json").write_text(json.dumps(dict(
        rank=0, world_size=2, session="new", step=20, phase="training", timestamp=1)))
    (training / "gpu.csv").write_text("timestamp,index,uuid,utilization\nnow, 0, uuid, 50\n")
    for rank in range(2):
        row = dict(session="new", world_size=2, updates=10, rank=rank, audio_seconds=10, tokens=5 + 5 * rank,
                   tokens_capacity=10, batch_fetch_fraction=0.3, interval_wall_s=1 + rank)
        rows = [dict(row, step=10), dict(row, step=20, interval_wall_s=4), dict(row, step=30, updates=rank + 1),
                dict(row, session="old", step=10, interval_wall_s=100)]
        (training / f"performance-rank{rank}.jsonl").write_text(
            "".join(json.dumps(item) + "\n" for item in rows) + '{"step":')
    args = ["train", "diagnose", "--attempt", str(tmp_path)]
    assert main(args) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["complete_windows"] == 2 and result["skipped_windows"] == 2
    assert result["audio_seconds_per_s"] == pytest.approx(40 / 6)
    assert result["tokens_padding_fraction"] == 0.25
    assert result["post_checkpoint_time_ratio"] == 2
    assert {"high_batch_fetch_time", "uneven_rank_tokens", "high_tokens_padding", "missing_heartbeats",
            "slow_windows_after_checkpoint", "low_device_utilization_check_cuda_trace"} <= set(result["findings"])
    assert main([*args, "--after-step", "20"]) == 0
    assert "no_complete_rank_window" in json.loads(capsys.readouterr().out)["findings"]


@pytest.fixture
def gpu_attempt(tmp_path):
    from datetime import datetime, timedelta

    training = tmp_path / "artifacts/training"
    training.mkdir(parents=True)
    status = {"started": "2026-12-16T00:00:00+00:00", "ended": "2026-12-16T01:00:00+00:00",
              "execution": "completed", "history": [{"started": "2026-12-15T23:00:00+00:00"}]}
    (tmp_path / "status.json").write_text(json.dumps(status))
    config = {"cluster": {"nodes": 2, "worker_spec": "requested-shape"},
              "runtime": {"gpus": [0], "distributed": {"processes": 1, "nodes": 2}}}
    (tmp_path / "effective.yaml").write_text(yaml.safe_dump(config))
    local_start = datetime(2026, 12, 16, 8)
    for device, name in enumerate(("gpu.csv", "gpu-rank1.csv")):
        with (training / name).open("w") as stream:
            for second in range(-3600, 3600):
                stamp = local_start + timedelta(seconds=second)
                value = 96 if second < 0 else 10 + 20 * device
                stream.write(f"{stamp:%Y/%m/%d %H:%M:%S}.123, 0, GPU-{device}, {value}, 0\n")
    return training


def test_train_diagnose_separates_gpu_sessions_without_writing(tmp_path, gpu_attempt, capsys):
    def snapshot():
        return {path: (path.stat().st_mtime_ns, path.read_bytes()) for path in tmp_path.rglob("*") if path.is_file()}

    before = snapshot()
    args = ["train", "diagnose", "--attempt", str(tmp_path)]
    assert main(args) == 0
    unknown = json.loads(capsys.readouterr().out)["gpu_session"]
    assert unknown["state"] == "unknown" and "timezone" in unknown["reason"]
    assert main([*args, "--gpu-timezone", "Asia/Shanghai"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert snapshot() == before
    assert report["gpu_csv_all_samples"] == {"samples": 14400, "mean_utilization_pct": 58}
    session = report["gpu_session"]
    assert session["requested"] == {"worker_spec": "requested-shape", "nodes": 2}
    assert session["processes_per_node"] == 1
    assert session["visible_per_node"] == 1 and session["sampled_devices"] == session["expected_devices"] == 2
    assert session["samples"] == 7200 and session["mean_utilization_pct"] == 20
    assert session["complete_minutes"] == 60 and session["minute_means_pct"] == [20] * 60
    assert session["state"] == "low" and "gpu_below_30_pct_for_60_minutes" in report["findings"]


@pytest.mark.parametrize("change", ["missing_node", "gap", "NaN", "duplicate", "short", "stale", "layout"])
def test_train_diagnose_incomplete_gpu_evidence_is_unknown(tmp_path, gpu_attempt, change, monkeypatch):
    from open_audio_llm.training_diagnosis import diagnose

    path = gpu_attempt / "gpu-rank1.csv"
    if change == "missing_node":
        path.unlink()
    elif change in ("gap", "NaN", "duplicate"):
        lines = path.read_text().splitlines(keepends=True)
        middle = lines[5400]
        lines[5400] = {"gap": "", "NaN": middle.replace(", 30,", ", NaN,"), "duplicate": middle * 2}[change]
        path.write_text("".join(lines))
    elif change == "layout":
        path = tmp_path / "effective.yaml"
        config = yaml.safe_load(path.read_text())
        config["runtime"]["gpus"] = [0, 1]
        path.write_text(yaml.safe_dump(config))
    else:
        path = tmp_path / "status.json"
        status = json.loads(path.read_text())
        if change == "short":
            status["started"] = "2026-12-16T00:00:01+00:00"
        else:
            status["execution"] = "running"
            monkeypatch.setattr(time, "time", lambda: 1797382860)
        path.write_text(json.dumps(status))
    report = diagnose(tmp_path, gpu_timezone="Asia/Shanghai")
    session = report["gpu_session"]
    assert session["state"] == "unknown" and session["reason"]
    if change in ("gap", "NaN"):
        assert session["complete_minutes"] == 59 and session["minute_means_pct"][30] is None
    assert "gpu_below_30_pct_for_60_minutes" not in report["findings"]


@pytest.mark.parametrize("utilization", [50, 90])
def test_train_diagnose_one_minute_at_or_above_threshold_breaks_streak(tmp_path, gpu_attempt, utilization):
    from open_audio_llm.training_diagnosis import diagnose

    path = gpu_attempt / "gpu-rank1.csv"
    lines = path.read_text().splitlines(keepends=True)
    for index in range(5400, 5460):
        lines[index] = lines[index].replace(", 30,", f", {utilization},")
    path.write_text("".join(lines))
    report = diagnose(tmp_path, gpu_timezone="Asia/Shanghai")
    assert report["gpu_session"]["minute_means_pct"][30] == (10 + utilization) / 2
    assert report["gpu_session"]["state"] == "not_low"
    assert "gpu_below_30_pct_for_60_minutes" not in report["findings"]


@pytest.mark.parametrize("change", ["wrong_index", "wrong_node", "swapped_uuid", "damaged_config"])
def test_train_diagnose_checks_device_ownership_and_preserves_legacy_stats(tmp_path, gpu_attempt, change):
    from open_audio_llm.training_diagnosis import diagnose

    path = gpu_attempt / "gpu-rank1.csv"
    if change == "wrong_index":
        path.write_text(path.read_text().replace(", 0, GPU-1", ", 2, GPU-1"))
    elif change == "wrong_node":
        with (gpu_attempt / "gpu.csv").open("a") as stream:
            stream.write(path.read_text().replace(", 0, GPU-1", ", 1, GPU-1"))
        path.unlink()
        config = tmp_path / "effective.yaml"
        settings = yaml.safe_load(config.read_text())
        del settings["runtime"]["gpus"]
        config.write_text(yaml.safe_dump(settings))
    elif change == "swapped_uuid":
        lines = path.read_text().splitlines(keepends=True)
        lines[5400] = lines[5400].replace("GPU-1", "GPU-2")
        path.write_text("".join(lines))
    else:
        (tmp_path / "effective.yaml").write_text("runtime: [")
    report = diagnose(tmp_path, gpu_timezone="Asia/Shanghai")
    assert report["gpu_csv_all_samples"] == {"samples": 14400, "mean_utilization_pct": 58}
    assert report["gpu_session"]["state"] == "unknown"
    assert "gpu_below_30_pct_for_60_minutes" not in report["findings"]


@pytest.mark.parametrize("change", ["no_nodes", "no_processes", "heartbeat", "performance", "old_session"])
def test_train_diagnose_requires_consistent_acp_layout(tmp_path, gpu_attempt, change):
    from open_audio_llm.training_diagnosis import diagnose

    path = tmp_path / "effective.yaml"
    config = yaml.safe_load(path.read_text())
    layout = config["runtime"]["distributed"]
    if change == "no_nodes":
        del config["cluster"]["nodes"], layout["nodes"]
    else:
        config["cluster"]["nodes"] = layout["nodes"] = 1
    if change == "no_processes":
        del layout["processes"]
    path.write_text(yaml.safe_dump(config))
    (gpu_attempt / "gpu-rank1.csv").unlink()
    session = "old" if change == "old_session" else json.loads((tmp_path / "status.json").read_text())["started"]
    row = dict(session=session, world_size=2, rank=0, step=10, updates=10, phase="training", timestamp=1)
    if change in ("heartbeat", "old_session"):
        (tmp_path / "logs").mkdir()
        (tmp_path / "logs/progress-rank0.json").write_text(json.dumps(row))
    if change in ("performance", "old_session"):
        (gpu_attempt / "performance-rank0.jsonl").write_text(json.dumps(row) + "\n")
    result = diagnose(tmp_path, after_step=100, gpu_timezone="Asia/Shanghai")["gpu_session"]
    if change == "old_session":
        assert result["state"] == "low"
    else:
        assert result["state"] == "unknown" and result["reason"] == "unknown_or_conflicting_device_layout"


@pytest.mark.parametrize("change", ["submission", "lost_submission", "command", "mismatch", "node_rank", "bad_rank",
                                    "no_world", "no_heartbeat_world", "heartbeat_filename", "performance_filename"])
def test_train_diagnose_does_not_infer_a_single_device_from_incomplete_records(tmp_path, gpu_attempt, change):
    from open_audio_llm.training_diagnosis import diagnose

    (gpu_attempt / "gpu-rank1.csv").unlink()
    effective = tmp_path / "effective.yaml"
    config = yaml.safe_load(effective.read_text())
    config["cluster"]["nodes"] = config["runtime"]["distributed"]["nodes"] = 1
    path = tmp_path / "status.json"
    status = json.loads(path.read_text())
    if change in ("submission", "lost_submission", "command"):
        del config["cluster"], config["runtime"]["distributed"]["nodes"]
    if change == "submission":
        status["history"].append({"execution": "submitted", "cluster": {"kind": "acp"}})
    elif change == "lost_submission":
        status["history"].append({"execution": "submitted"})
    elif change == "node_rank":
        config["runtime"]["distributed"]["node_rank"] = 1
        status["command"] = ["python", "-m", "torch.distributed.run", "--node_rank", "1"]
    elif change in ("command", "mismatch"):
        status["command"] = ["python", "-m", "torch.distributed.run", "--nnodes", "2"]
    else:
        row = dict(session=status["started"], rank=1, step=10, updates=10, phase="training", timestamp=1)
        if change.endswith("filename"):
            row.update(rank=0, world_size=1, interval_wall_s=1, audio_seconds=8, batch_fetch_fraction=0.05)
        if change in ("no_heartbeat_world", "heartbeat_filename"):
            (tmp_path / "logs").mkdir()
            (tmp_path / "logs/progress-rank1.json").write_text(json.dumps(row))
        else:
            if change == "bad_rank":
                row["world_size"] = 1
                valid = row | dict(rank=0, interval_wall_s=1, audio_seconds=8, batch_fetch_fraction=0.05)
                (gpu_attempt / "performance-rank0.jsonl").write_text(json.dumps(valid) + "\n")
            (gpu_attempt / "performance-rank1.jsonl").write_text(json.dumps(row) + "\n")
    effective.write_text(yaml.safe_dump(config))
    path.write_text(json.dumps(status))
    report = diagnose(tmp_path, gpu_timezone="Asia/Shanghai")
    if change == "bad_rank":
        assert report["complete_windows"] == 0 and report["skipped_windows"] == 1
        assert "audio_seconds_per_s" not in report
    assert report["gpu_session"]["state"] == "unknown"
    assert "gpu_below_30_pct_for_60_minutes" not in report["findings"]


def test_cluster_brief_batches_known_jobs_and_describes_missing_entries(tmp_path, monkeypatch, capsys):
    path, _ = cluster_recipe(tmp_path)
    attempts = [tmp_path / str(number) for number in range(3)]
    for attempt in attempts:
        (attempt / "artifacts").mkdir(parents=True)
        (attempt / "status.json").write_text(json.dumps({"execution": "submitted", "cluster": {
            "workspace": "workspace-test", "kind": "acp", "job": f"pt-{attempt.name}"}}))
    commands = []

    def respond(cmd, **kwargs):
        commands.append(cmd[3])
        remote = {"workspace_name": "workspace-test", "state": "FAILED"}
        if cmd[3] == "list":
            assert cmd[-1] == '--filter=name="pt-0" OR name="pt-1" OR name="pt-2"'
            result = [dict(remote, name="pt-2"), dict(remote, name="pt-0"),
                      dict(remote, name="pt-1", workspace_name="another")]
        else:
            assert "pt-1" in cmd
            result = dict(remote, name="pt-1")
        return subprocess.CompletedProcess(cmd, 0, json.dumps(result), "")

    monkeypatch.setattr(subprocess, "run", respond)
    monkeypatch.setattr("open_audio_llm.run_inspection.inspect_checkpoints", lambda root: pytest.fail("scan"))
    assert main(["cluster", "status", "--brief", "--config", str(path), "--attempt", *map(str, attempts)]) == 0
    results = json.loads(capsys.readouterr().out)
    assert commands == ["list", "describe"]
    assert [row["job"] for row in results] == ["pt-0", "pt-1", "pt-2"]
    assert all(row["stale_record"] and "checkpoints" not in row for row in results)


def test_cluster_batch_reports_stale_jobs_and_keeps_partial_results(tmp_path, monkeypatch, capsys):
    from open_audio_llm import cluster

    path, _ = cluster_recipe(tmp_path)
    failed, active, unknown = (tmp_path / name for name in ("001", "002", "003"))
    checkpoint = failed / "artifacts/training/checkpoint-7"
    checkpoint.mkdir(parents=True)
    (checkpoint / "model.safetensors").write_bytes(b"weights")
    (failed / "effective.yaml").write_text("task: {kind: train, resume_supported: true}\n")

    def query(config, attempt):
        if attempt == unknown:
            raise ValueError("private diagnostic")
        return {"execution": "running", "acp_state": "FAILED" if attempt == failed else "RUNNING"}

    monkeypatch.setattr(cluster, "job_status", query)
    monkeypatch.setattr("open_audio_llm.run_inspection.inspect_storage", lambda root: pytest.fail("full scan"))
    args = ["cluster", "status", "--config", str(path), "--attempt", str(failed)]
    assert main([*args, str(active), str(unknown)]) == 2
    stale, running, missing = json.loads(capsys.readouterr().out)
    assert stale["stale_record"] and stale["resume_supported"]
    assert stale["checkpoints"][0]["state"] == "weights_only"
    assert not running["stale_record"] and "checkpoints" not in running
    assert missing == {"attempt": str(unknown), "query_error": "ValueError"}
    assert main([*args, "--inspect"]) == 0
    assert json.loads(capsys.readouterr().out) == [stale]


def test_cluster_status_does_not_reuse_an_older_job_or_print_diagnostics(tmp_path, capsys):
    path, _ = cluster_recipe(tmp_path)
    previous = {"execution": "submitted", "cluster": {
        "kind": "acp", "workspace": "workspace-test", "job": "pt-old",
    }}
    status = {"execution": "failed", "cluster": {"kind": "acp"}, "history": [previous]}
    record = tmp_path / "status.json"
    record.write_text(json.dumps(status))
    args = ["cluster", "status", "--config", str(path), "--attempt", str(tmp_path)]
    assert main(args) == 2
    assert "No ACP job" in capsys.readouterr().err
    assert not (tmp_path / "sco/args").exists()

    record.write_text(json.dumps(previous))
    (tmp_path / "sco/bin/sco").write_text('#!/bin/sh\necho "$SCO_ACCESS_KEY_SECRET" >&2\nexit 1\n')
    assert main(args) == 2
    output = capsys.readouterr()
    assert not output.out and "sk-test" not in output.err

    (tmp_path / "sco/bin/sco").write_text(
        '#!/bin/sh\necho "code=write_state_failed $SCO_ACCESS_KEY_SECRET: no space left on device" >&2\nexit 1\n'
    )
    assert main(args) == 2
    output = capsys.readouterr()
    assert "sco_home" in output.err and "quota" in output.err
    assert not output.out and "sk-test" not in output.err
    assert json.loads(record.read_text()) == previous


def control_recipe(tmp_path):
    from open_audio_llm import cli

    path, config = cluster_recipe(tmp_path)
    (tmp_path / "open_audio_llm").symlink_to(Path(cli.__file__).parent, target_is_directory=True)
    (tmp_path / "marked_trainer.py").write_text("CONTROL_ONLY_EXPORT = True\n")
    config["task"] = {"kind": "train", "module": "marked_trainer", "accepts_config": True}
    config["training_scope"] = "control_only"
    config["data_streams"] = [{"name": "ce", "construction": ["real_recording", "simulated_mix"], "online": False,
                               "answer": "other", "text_source": "machine", "audit": {"waiver": "approved separately"},
                               "real_benefit": {"waiver": "compare balancing before adoption"}}]
    path.write_text(yaml.safe_dump(config))
    return path, config


def test_control_only_submission_and_execution_keep_marks(tmp_path, monkeypatch):
    from open_audio_llm import cli, cluster

    path, _ = control_recipe(tmp_path)
    assert main(["train", "--config", str(path)]) == 0
    attempt = tmp_path / "tasks/prepare/attempts/001"
    submitted = cli.read_status(attempt)
    assert submitted["training_scope"] == "control_only"
    assert submitted["real_benefit_waivers"] == {"ce": "compare balancing before adoption"}
    assert "禁止交付" in (attempt / "README.md").read_text()
    monkeypatch.setattr(cluster, "placement", lambda: {
        "nodes": 2, "devices": 2, "node_rank": 0, "master_addr": "10.0.0.1", "port": 23456,
    })
    monkeypatch.setattr(cli, "gpu_preflight", lambda *args: ["stop before starting training"])
    assert cluster.run(attempt) == 1
    failed = cli.read_status(attempt)
    assert "stop before starting training" in failed["error"]
    assert failed["training_scope"] == submitted["training_scope"]
    assert failed["real_benefit_waivers"] == submitted["real_benefit_waivers"]
    with pytest.raises(ValueError, match="does not support in-place resume"):
        cli.allocate(path, attempt, dry_run=True)
    fresh, next_attempt = cli.allocate(path, dry_run=True)
    assert next_attempt.name == "002" and fresh["training_scope"] == "control_only"
    del failed["training_scope"]
    cli.write_json(attempt / "status.json", failed)
    with pytest.raises(ValueError, match="control_only training scope"):
        cluster.run(attempt)


def test_control_only_resume_uses_frozen_marks_and_exporter(tmp_path):
    from open_audio_llm import cli

    path, config = control_recipe(tmp_path)
    config["task"]["resume_supported"] = True
    path.write_text(yaml.safe_dump(config))
    assert main(["train", "--config", str(path)]) == 0
    attempt = tmp_path / "tasks/prepare/attempts/001"
    status = {**cli.read_status(attempt), "execution": "failed"}
    cli.write_json(attempt / "status.json", status)
    del config["training_scope"]
    path.write_text(yaml.safe_dump(config))
    frozen, _ = cli.allocate(path, attempt, dry_run=True)
    assert frozen["training_scope"] == "control_only" and frozen["recording"]["resuming"]
    (tmp_path / "marked_trainer.py").write_text("CONTROL_ONLY_EXPORT = True\nchanged = True\n")
    with pytest.raises(ValueError, match="exporter changed"):
        cli.allocate(path, attempt, dry_run=True)
    status["real_benefit_waivers"] = {}
    cli.write_json(attempt / "status.json", status)
    with pytest.raises(ValueError, match="control_only training scope"):
        cli.allocate(path, attempt, dry_run=True)


def test_unmarked_trainer_and_old_acp_launcher_cannot_use_control_only(tmp_path):
    path, _ = control_recipe(tmp_path)
    trainer = tmp_path / "marked_trainer.py"
    trainer.write_text("CONTROL_ONLY_EXPORT = False\n")
    with pytest.raises(ValueError, match="CONTROL_ONLY_EXPORT"):
        load_config(path)
    trainer.write_text("CONTROL_ONLY_EXPORT = True\n")
    (tmp_path / "open_audio_llm").unlink()
    (tmp_path / "open_audio_llm").mkdir()
    (tmp_path / "open_audio_llm/__init__.py").touch()
    assert main(["train", "--config", str(path)]) == 1
    assert not (tmp_path / "sco/args").exists()
    status = json.loads((tmp_path / "tasks/prepare/attempts/001/status.json").read_text())
    assert "matching launcher" in status["error"]


def test_control_only_checks_exporter_on_the_training_process_path(tmp_path):
    path, config = control_recipe(tmp_path)
    config["runtime"]["environment"] = {"PYTHONSAFEPATH": "1"}
    (tmp_path / "worker-src/marked_trainer.py").write_text("CONTROL_ONLY_EXPORT = False\n")
    path.write_text(yaml.safe_dump(config))
    with pytest.raises(ValueError, match="PYTHONSAFEPATH|CONTROL_ONLY_EXPORT"):
        load_config(path)


def test_control_only_executes_the_checked_file_when_node_skips_cwd(tmp_path, monkeypatch):
    from open_audio_llm.code_snapshot import check_control_export

    path, _ = control_recipe(tmp_path)
    trainer = tmp_path / "marked_trainer.py"
    trainer.write_text("CONTROL_ONLY_EXPORT = True\nprint('checked')\n")
    (tmp_path / "worker-src/marked_trainer.py").write_text("raise SystemExit('unmarked')\n")
    config = load_config(path)
    monkeypatch.setenv("PYTHONSAFEPATH", "1")
    check_control_export(config, frozen=True)
    args = command(config)
    assert "--module" not in args
    assert args[args.index("--config") - 1] == str(trainer)
    process = subprocess.run([sys.executable, *args[args.index(str(trainer)):]], cwd=tmp_path,
                             env=child_environment(config), capture_output=True, text=True, check=True)
    assert process.stdout.strip() == "checked"


@pytest.mark.parametrize("extra", [
    {"flags": ["--config=/other/effective.yaml", "--output_dir=/other/artifacts/training"]},
    {"flags": ["--conf", "/other/effective.yaml"]},
    {"repeated_arguments": {"--config": ["/other/effective.yaml"]}},
    {"positional": ["--output_dir=/other/artifacts/training"]},
    {"flags": ["--checkpoint_handoff=/other/handoff.json"]},
])
def test_control_only_cannot_redirect_the_exporter(tmp_path, extra):
    path, config = control_recipe(tmp_path)
    config["task"].update(arguments={"--output_dir": "artifacts/training"}, **extra)
    path.write_text(yaml.safe_dump(config))
    with pytest.raises(ValueError, match="cannot override"):
        load_config(path)


@pytest.mark.parametrize("extra", [
    {"flags": ["--config=/other/effective.yaml", "--output_dir=/other/artifacts/training"]},
    {"repeated_arguments": {"--config": ["/other/effective.yaml"]}},
    {"positional": ["--conf", "/other/effective.yaml"]},
    {"flags": ["--output_dir=/other/artifacts/training"]},
    {"arguments": {"--output_dir": None}, "flags": ["--output_dir=/other/artifacts/training"]},
    {"accepts_config": False, "flags": ["--config=/other/effective.yaml"]},
])
def test_ordinary_training_cannot_redirect_the_checked_config(tmp_path, extra):
    path, config = cluster_recipe(tmp_path)
    config["task"] = {"kind": "train", "module": "trainer", "accepts_config": True,
                      "arguments": {"--output_dir": "artifacts/training"}, **extra}
    path.write_text(yaml.safe_dump(config))
    with pytest.raises(ValueError, match="cannot override"):
        load_config(path)


def test_control_only_waiver_must_be_literal_before_path_resolution(tmp_path):
    path, config = control_recipe(tmp_path)
    config["data_streams"][0]["real_benefit"]["waiver"] = {"path": "x"}
    path.write_text(yaml.safe_dump(config))
    with pytest.raises(ValueError, match="real_benefit.waiver must be a literal string"):
        load_config(path)


@pytest.mark.parametrize("field", [
    "init_model", "export_base", "--model", "--resume_from_checkpoint", "--resume_from_checkpoin",
    "--retention_teacher", "--ref_model", "--teacher_model", "--reward_model", "--adapters",
    "--draft_head_init", "--joint_mtp_init",
])
def test_control_checkpoint_cannot_initialize_ordinary_training(tmp_path, field):
    path, config = cluster_recipe(tmp_path)
    checkpoint = tmp_path / "checkpoint-7"
    checkpoint.mkdir()
    source = checkpoint / "SOURCE.json"
    source.write_text(json.dumps({"training_scope": "control_only"}))
    if field in {"init_model", "export_base"}:
        config["parameters"] = {field: str(checkpoint)}
    elif field in {"--draft_head_init", "--joint_mtp_init"}:
        directory = checkpoint / "mtp" if field == "--joint_mtp_init" else checkpoint
        directory.mkdir(exist_ok=True)
        weights = directory / "model.safetensors"
        weights.touch()
        config["task"]["arguments"] = {field: str(weights)}
    elif field in {"--reward_model", "--adapters"}:
        config["task"]["arguments"] = {field: ["Org/Model", str(checkpoint)]}
    else:
        config["task"]["arguments"] = {field: str(checkpoint)}
    path.write_text(yaml.safe_dump(config))
    with pytest.raises(ValueError, match="cannot initialize ordinary training"):
        load_config(path)
    source.write_text(json.dumps({"audit": {"waiver": "approved listening exception"}}))
    assert load_config(path)["task"]["kind"] == "train"


@pytest.mark.parametrize("alias", ["home", "runtime_home", "subfolder", "combined"])
def test_control_checkpoint_cannot_use_swift_path_aliases(tmp_path, monkeypatch, alias):
    path, config = cluster_recipe(tmp_path)
    checkpoint = tmp_path / "marked"
    checkpoint.mkdir()
    (checkpoint / "SOURCE.json").write_text(json.dumps({"training_scope": "control_only"}))
    if alias == "runtime_home":
        config["runtime"]["environment"] = {"HOME": str(tmp_path)}
    else:
        monkeypatch.setenv("HOME", str(tmp_path))
    value = f"{tmp_path}:marked" if alias == "subfolder" else "~/marked"
    if alias == "combined":
        value = "~/base:sub/../marked"
    config["parameters"] = {"init_model": value}
    path.write_text(yaml.safe_dump(config))
    with pytest.raises(ValueError, match="cannot initialize ordinary training"):
        load_config(path)


@pytest.mark.parametrize("make_recipe", [cluster_recipe, control_recipe])
def test_cuda_audio_sft_fails_before_submission(tmp_path, make_recipe, capsys):
    path, config = make_recipe(tmp_path)
    config["runtime"]["environment"] = {"AUDIO_FEATURE_DEVICE": "cuda"}
    config["task"]["arguments"] = {"--model_type": "amphion_asr_1.7b", "--dataloader_num_workers": 2}
    path.write_text(yaml.safe_dump(config))
    assert main(["train", "--config", str(path)]) == 2
    assert "--dataloader_num_workers" in capsys.readouterr().err
    assert not (tmp_path / "sco/args").exists()
    config["task"]["arguments"]["--dataloader_num_workers"] = 0
    path.write_text(yaml.safe_dump(config))
    assert child_environment(load_config(path))["AUDIO_FEATURE_DEVICE"] == "cuda"


def test_cuda_audio_workers_follow_effective_swift_mode(tmp_path, monkeypatch):
    path, config = cluster_recipe(tmp_path)
    monkeypatch.setenv("AUDIO_FEATURE_DEVICE", "cuda")
    config["task"]["arguments"] = {"--model_type": "amphion_asr_1.7b"}
    path.write_text(yaml.safe_dump(config))
    assert "AUDIO_FEATURE_DEVICE" not in child_environment(load_config(path))
    config["runtime"]["environment"] = {"AUDIO_FEATURE_DEVICE": "cuda:0"}
    path.write_text(yaml.safe_dump(config))
    with pytest.raises(ValueError, match="AUDIO_FEATURE_DEVICE=cuda:0"):
        load_config(path)
    config["task"]["arguments"]["--dataloader_num_workers"] = 0
    config["task"]["flags"] = ["--dataloader-num-workers=2"]
    path.write_text(yaml.safe_dump(config))
    with pytest.raises(ValueError, match="DataLoader workers"):
        load_config(path)
    config["task"]["positional"] = ["grpo"]
    path.write_text(yaml.safe_dump(config))
    assert child_environment(load_config(path))["AUDIO_FEATURE_DEVICE"] == "cuda:0"


def test_swift_cannot_replace_checked_arguments_from_environment(tmp_path, monkeypatch):
    path, config = cluster_recipe(tmp_path)
    override = json.dumps(["--model", "/other/checkpoint"])
    monkeypatch.setenv("RAY_SWIFT_ARGS", override)
    inherited = child_environment(load_config(path)).get("RAY_SWIFT_ARGS")
    assert inherited is None
    config["runtime"]["environment"] = {"RAY_SWIFT_ARGS": override}
    path.write_text(yaml.safe_dump(config))
    with pytest.raises(ValueError, match="RAY_SWIFT_ARGS"):
        load_config(path)


@pytest.mark.parametrize("cluster_path", [False, True])
def test_swift_training_rejects_old_worker_on_submit_and_resume(tmp_path, monkeypatch, cluster_path):
    from open_audio_llm import cli, run_config

    path, config = cluster_recipe(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path / "original"))
    config["task"].update(resume_supported=True, arguments={
        "--model": "~/checkpoint-7", "--model_kwargs": {"home": str(tmp_path / "experiment")},
    })
    checkpoint = tmp_path / "experiment/checkpoint-7"
    checkpoint.mkdir(parents=True)
    (checkpoint / "SOURCE.json").write_text(json.dumps({"training_scope": "control_only"}))
    if cluster_path:
        del config["runtime"]["pythonpath"]
        config["cluster"]["environment"]["PYTHONPATH"] = str(tmp_path / "src")
    else:
        config["runtime"]["pythonpath"] = [{"path": "src"}]
    package = tmp_path / "src/open_audio_llm"
    trainer = package / "integrations/ms_swift/train.py"
    trainer.parent.mkdir(parents=True)
    (package / "__init__.py").touch()
    trainer.write_bytes((Path(cli.__file__).parent / "integrations/ms_swift/train.py").read_bytes())
    path.write_text(yaml.safe_dump(config))
    attempt = tmp_path / "tasks/prepare/attempts/001"
    attempt.mkdir(parents=True)
    frozen = load_config(path, attempt)
    (attempt / "effective.yaml").write_text(yaml.safe_dump(frozen))
    (attempt / "status.json").write_text('{"execution":"failed"}')
    trainer.write_text("class CatalogArgumentsMixin:\n    pass\n")
    with pytest.raises(ValueError, match="weight source check"):
        load_config(path)
    with pytest.raises(ValueError, match="weight source check"):
        cli.allocate(path, attempt, False)
    run_config.check_training_inputs(frozen, {"source": {"path": cli.__file__}})
    with pytest.raises(ValueError, match="weight source check"):
        run_config.check_training_inputs(frozen, {"source": {"path": str(package / "__init__.py")}})


@pytest.mark.parametrize("path_mode", ["joined", "cluster_safe", "runtime_safe", "normalized", "legacy_python"])
def test_swift_checks_the_package_selected_by_the_worker_search_path(tmp_path, path_mode):
    path, config = cluster_recipe(tmp_path)
    package = tmp_path / "old/open_audio_llm"
    trainer = package / "integrations/ms_swift/train.py"
    trainer.parent.mkdir(parents=True)
    (package / "__init__.py").touch()
    trainer.write_text("class CatalogArgumentsMixin:\n    pass\n")
    if path_mode == "joined":
        config["runtime"]["pythonpath"].insert(0, os.pathsep.join(["old", "tools"]))
    elif path_mode == "normalized":
        config["runtime"]["pythonpath"].insert(0, "missing/../old")
    elif path_mode == "legacy_python":
        (tmp_path / "open_audio_llm").symlink_to(package)
        config["cluster"]["environment"]["PYTHONSAFEPATH"] = "1"
    else:
        (tmp_path / "open_audio_llm").symlink_to(tmp_path / "worker-src/open_audio_llm")
        config["runtime"]["pythonpath"] = ["old"]
        section = "cluster" if path_mode == "cluster_safe" else "runtime"
        config[section].setdefault("environment", {})["PYTHONSAFEPATH"] = "1"
    path.write_text(yaml.safe_dump(config))
    with pytest.raises(ValueError, match="weight source check|PYTHONSAFEPATH"):
        load_config(path)


def test_cluster_node_rejects_a_different_launcher_before_execution(tmp_path, monkeypatch, capsys):
    from open_audio_llm import cli, cluster

    path, _ = cluster_recipe(tmp_path)
    assert main(["train", "--config", str(path)]) == 0
    startup = next(line for line in (tmp_path / "sco/args").read_text().splitlines() if line.startswith("--command="))
    args = shlex.split(startup)
    node = args[args.index("open_audio_llm.cli") + 1:]
    assert Path(node[node.index("--checked-package") + 1]) == Path(cli.__file__).resolve().parent
    monkeypatch.setattr(cluster, "run", lambda attempt: 0)
    assert main(node) == 0
    monkeypatch.setattr(cli, "__file__", str(tmp_path / "other/open_audio_llm/cli.py"))
    assert main(node) == 2
    assert "checked package" in capsys.readouterr().err


@pytest.mark.parametrize("installed", ["old", "unknown"])
def test_cluster_verifies_swift_in_default_worker_interpreter(tmp_path, installed, monkeypatch):
    from open_audio_llm import cluster

    path, config = cluster_recipe(tmp_path)
    del config["runtime"]["pythonpath"]
    package = tmp_path / "default/open_audio_llm"
    trainer = package / "integrations/ms_swift/train.py"
    trainer.parent.mkdir(parents=True)
    (package / "__init__.py").touch()
    trainer.write_text("class CatalogArgumentsMixin:\n    pass\n")
    interpreter = tmp_path / "worker-python"
    interpreter.write_text(f'#!/bin/sh\nexport PYTHONPATH="{package.parent}"\nexec "{sys.executable}" "$@"\n')
    interpreter.chmod(0o755)
    config["runtime"]["python"] = str(interpreter if installed == "old" else tmp_path / "missing-python")
    path.write_text(yaml.safe_dump(config))
    monkeypatch.setattr(cluster, "refresh_sco", lambda settings: False)
    assert main(["train", "--config", str(path)]) == 1
    status = json.loads((tmp_path / "tasks/prepare/attempts/001/status.json").read_text())
    assert "weight source check" in status["error"]
    assert not (tmp_path / "sco/args").exists()


def test_cluster_train_submits_job_and_records_it(tmp_path):
    path, _ = cluster_recipe(tmp_path)
    assert main(["train", "--config", str(path)]) == 0
    attempt = tmp_path / "tasks/prepare/attempts/001"
    status = json.loads((attempt / "status.json").read_text())
    assert status["execution"] == "submitted"
    assert status["cluster"]["job"] == "pt-test1234"
    args = (tmp_path / "sco/args").read_text().splitlines()
    assert args[:3] == ["acp", "jobs", "create"]
    assert "--worker-nodes=2" in args and "--wait" in args
    assert f"--storage-mount=volume-id:{tmp_path},env-volume:" in "\n".join(args)
    startup = next(a for a in args if a.startswith("--command="))
    assert "sensecore -- env NCCL_IB_TIMEOUT=22 PYTHONPATH=" in startup
    assert f"--attempt {attempt}" in startup
    # The secret reaches sco through its environment, never its arguments.
    assert (tmp_path / "sco/keys").read_text().split() == ["ak-test", "sk-test"]
    assert "sk-test" not in "".join(args)


@pytest.fixture
def snapshot_recipe(tmp_path, monkeypatch):
    from open_audio_llm import cluster

    monkeypatch.setattr(cluster, "refresh_sco", lambda settings: False)
    path, config = cluster_recipe(tmp_path)
    package = tmp_path / "src/open_audio_llm"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text("")
    (package / "cli.py").write_text("")
    trainer = package / "integrations/ms_swift/train.py"
    trainer.parent.mkdir(parents=True)
    trainer.write_bytes((Path(cluster.__file__).parent / "integrations/ms_swift/train.py").read_bytes())
    (package / "plugin.py").write_text("version = 1")
    (package / "prompt.jinja").write_text("{{ text }}")
    (package / "model.bin").write_bytes(b"not source")
    config["cluster"]["snapshot_code"] = True
    config["runtime"]["pythonpath"] = [{"path": "src"}]
    config["tracking"]["pythonpath"] = [{"path": "src"}, {"path": "other"}]
    config["task"]["resume_supported"] = True
    config["task"]["arguments"] = {"--external_plugins": [{"path": "src/open_audio_llm/plugin.py"}]}
    config["preflight"] = [{"kind": "prepare", "script": {"path": "src/open_audio_llm/plugin.py"}}]
    path.write_text(yaml.safe_dump(config))
    return ["train", "--config", str(path)], tmp_path / "tasks/prepare/attempts/001", package


def test_cluster_snapshot_pins_package_plugins_and_recorder(snapshot_recipe, tmp_path, capsys):
    from open_audio_llm.code_snapshot import pin_source

    args, attempt, package = snapshot_recipe
    assert main([*args, "--dry-run"]) == 0
    preview = yaml.safe_load(capsys.readouterr().out)
    root = Path(preview["config"]["recording"]["code_snapshot"]["root"])
    assert f"PYTHONPATH={root}" in preview["cluster_submit_command"][-1]
    assert f"--checked-package {root}/open_audio_llm" in preview["cluster_submit_command"][-1]
    assert not (tmp_path / "runs").exists()
    assert main(args) == 0
    saved = yaml.safe_load((attempt / "effective.yaml").read_text())
    assert saved["runtime"]["pythonpath"] == [str(root)]
    assert saved["tracking"]["pythonpath"] == [str(root), str(tmp_path / "other")]
    assert f"PYTHONPATH={root}" in (tmp_path / "sco/args").read_text()
    frozen = root / "open_audio_llm/plugin.py"
    assert saved["task"]["arguments"]["--external_plugins"] == [str(frozen)]
    assert saved["preflight"][0]["script"] == str(frozen)
    assert frozen.with_name("prompt.jinja").is_file()
    assert not frozen.with_name("model.bin").exists()
    original = load_config(Path(args[-1]), attempt)
    inode = frozen.stat().st_ino
    assert pin_source(original)["runtime"]["pythonpath"] == [str(root)]
    assert frozen.stat().st_ino == inode
    (package / "plugin.py").write_text("version = 2")
    assert pin_source(original, dry_run=True)["runtime"]["pythonpath"] != [str(root)]
    (attempt / "status.json").write_text('{"execution": "failed"}')
    assert main([*args, "--resume", str(attempt)]) == 0
    assert frozen.read_text() == "version = 1"
    assert f"PYTHONPATH={root}" in (tmp_path / "sco/args").read_text()


@pytest.mark.parametrize("damage", ["missing", "modified"])
def test_cluster_snapshot_rejects_changes_before_launch_and_resume(snapshot_recipe, monkeypatch, capsys, damage):
    from open_audio_llm import cluster

    args, attempt, _ = snapshot_recipe
    assert main(args) == 0
    effective = attempt / "effective.yaml"
    saved = effective.read_bytes()
    root = Path(yaml.safe_load(saved)["runtime"]["pythonpath"][0])
    if damage == "missing":
        root.rename(root.with_name("unavailable"))
        message = "Missing open_audio_llm package"
    else:
        (root / "open_audio_llm/plugin.py").write_text("version = 3")
        message = "checksum mismatch"
    monkeypatch.setattr(cluster, "placement", lambda: {"nodes": 2, "devices": 2, "node_rank": 0})
    assert main(["cluster", "run", "--attempt", str(attempt)]) == 2
    failure = (attempt / "status.json").read_bytes()
    assert message in json.loads(failure)["error"]
    assert json.loads((attempt / cluster.DONE_MARKER).read_text()) == {"exit_code": 2}
    monkeypatch.setattr(cluster, "refresh_sco", lambda settings: pytest.fail("unexpected submission"))
    assert main([*args, "--resume", str(attempt)]) == 2
    assert message in capsys.readouterr().err
    assert (attempt / "status.json").read_bytes() == failure
    assert effective.read_bytes() == saved


@pytest.mark.parametrize("entry", ["train", "experiment", "resume"])
def test_cluster_rechecks_an_active_attempt_before_resubmitting(tmp_path, capsys, entry):
    path, config = cluster_recipe(tmp_path)
    config["task"]["resume_supported"] = True
    path.write_text(yaml.safe_dump(config))
    args = ["train", "--config", str(path)]
    assert main(args) == 0
    attempt = tmp_path / "tasks/prepare/attempts/001"
    record = attempt / "status.json"
    state = "QUEUEING"
    if entry == "experiment":
        manifest = tmp_path / "experiment.yaml"
        manifest.write_text(yaml.safe_dump({"tasks": [{"id": "train", "config": path.name}]}))
        args = ["experiment", "run", "--config", str(manifest), "--task", "train"]
        record.write_text(json.dumps({"execution": "running", "history": [json.loads(record.read_text())]}))
        state = "RUNNING"
    if entry == "resume":
        args += ["--resume", str(attempt)]
    saved = record.read_bytes()
    remote = {"name": "pt-test1234", "workspace_name": "workspace-test", "state": state}
    (tmp_path / "sco/bin/sco").write_text(
        '#!/bin/sh\n' 'printf "%s\\n" "$@" > "$SCO_HOME/args"\n'
        f"echo '{json.dumps(remote)}'\n"
    )
    assert main([*args, "--dry-run"]) == 0
    assert (tmp_path / "sco/args").read_text().splitlines()[2] == "create"
    assert main(args) == 2
    error = capsys.readouterr().err
    assert "pt-test1234" in error and state in error
    assert (tmp_path / "sco/args").read_text().splitlines()[2] == "describe"
    assert record.read_bytes() == saved
    assert not (attempt.parent / "002").exists()


def test_new_attempt_checks_an_older_resumed_acp_job(tmp_path, monkeypatch, capsys):
    from open_audio_llm import cluster

    path, config = cluster_recipe(tmp_path)
    config["task"]["resume_supported"] = True
    path.write_text(yaml.safe_dump(config))
    args = ["train", "--config", str(path)]
    attempts = tmp_path / "tasks/prepare/attempts"
    for number in ("001", "002"):
        assert main(args) == 0
        (attempts / number / "status.json").write_text(json.dumps({"execution": "failed"}))
    assert main([*args, "--resume", str(attempts / "001")]) == 0
    monkeypatch.setattr(cluster, "job_status", lambda path, attempt: {"job": "pt-test1234", "acp_state": "QUEUEING"})
    assert main(args) == 2
    assert "QUEUEING" in capsys.readouterr().err
    assert not (attempts / "003").exists()


def test_pending_acp_resume_needs_the_workspace_even_if_the_recipe_changed(tmp_path, capsys):
    path, config = cluster_recipe(tmp_path)
    config["task"]["resume_supported"] = True
    path.write_text(yaml.safe_dump(config))
    args = ["train", "--config", str(path)]
    assert main(args) == 0
    attempt = tmp_path / "tasks/prepare/attempts/001"
    saved = (attempt / "status.json").read_bytes()
    del config["cluster"]
    path.write_text(yaml.safe_dump(config))
    assert main([*args, "--resume", str(attempt)]) == 2
    assert "workspace" in capsys.readouterr().err
    assert (attempt / "status.json").read_bytes() == saved


def test_cluster_allows_new_attempt_after_suspension(tmp_path, monkeypatch):
    from open_audio_llm import cluster

    path, _ = cluster_recipe(tmp_path)
    args = ["train", "--config", str(path)]
    assert main(args) == 0
    attempts = tmp_path / "tasks/prepare/attempts"
    previous = (attempts / "001/status.json").read_bytes()
    monkeypatch.setattr(cluster, "job_status", lambda path, attempt: {"job": "pt-test1234", "acp_state": "SUSPENDED"})
    assert main(args) == 0
    assert json.loads((attempts / "002/status.json").read_text())["execution"] == "submitted"
    assert (attempts / "001/status.json").read_bytes() == previous


@pytest.mark.parametrize("changed", [False, True])
def test_cluster_stops_when_the_previous_job_cannot_be_confirmed(tmp_path, monkeypatch, changed):
    from open_audio_llm import cluster

    path, _ = cluster_recipe(tmp_path)
    args = ["train", "--config", str(path)]
    assert main(args) == 0

    def describe(config_path, attempt):
        if not changed:
            raise subprocess.TimeoutExpired("sco", 30)
        record = attempt / "status.json"
        status = json.loads(record.read_text())
        status["cluster"]["job"] = "pt-new-job"
        record.write_text(json.dumps(status))
        return {"job": "pt-test1234", "acp_state": "SUSPENDED"}

    monkeypatch.setattr(cluster, "job_status", describe)
    assert main(args) == 2
    assert not (tmp_path / "tasks/prepare/attempts/002").exists()


@pytest.mark.parametrize("extra", [["--dry-run"], []])
def test_cluster_rejects_an_attempt_outside_storage_before_submission(tmp_path, capsys, extra):
    path, config = cluster_recipe(tmp_path)
    config["storage"] = {
        "executable": {"path": "bin/ab"},
        "remote": "whai:open-audio-llm",
        "local_root": {"path": "other-worktree"},
    }
    path.write_text(yaml.safe_dump(config))
    assert main(["train", "--config", str(path), *extra]) == 2
    assert "outside storage.local_root" in capsys.readouterr().err
    assert not (tmp_path / "sco/args").exists()
    assert not (tmp_path / "tasks/prepare/attempts/001").exists()


@pytest.mark.parametrize("versions", [("0.18.0",), ("0.32.0+cu129",), (), ("0.18.0", "0.32.0")])
def test_cluster_checks_shared_grpo_runtime_without_executing_it(tmp_path, monkeypatch, versions):
    from open_audio_llm import cluster

    path, config = cluster_recipe(tmp_path)
    python = tmp_path / "training-env/bin/python"
    python.parent.mkdir(parents=True)
    python.write_text(f'#!/bin/sh\ntouch "{tmp_path}/executed"\nexit 1\n')
    python.chmod(0o755)
    for version in versions:
        metadata = tmp_path / f"training-env/lib/python3.11/site-packages/vllm-{version}.dist-info"
        metadata.mkdir(parents=True)
        (metadata / "METADATA").write_text(f"Name: vllm\nVersion: {version}\n")
    config["runtime"]["python"] = str(python)
    config["task"].update(positional=["grpo"], arguments={"--use_vllm": True})
    path.write_text(yaml.safe_dump(config))
    monkeypatch.setattr(cluster, "refresh_sco", lambda cluster: False)
    assert main(["train", "--config", str(path), "--dry-run"]) == 0
    rejected = versions == ("0.18.0",)
    assert main(["train", "--config", str(path)]) == (1 if rejected else 0)
    assert not (tmp_path / "executed").exists()
    assert (tmp_path / "sco/args").exists() == (not rejected)
    if rejected:
        status = json.loads((tmp_path / "tasks/prepare/attempts/001/status.json").read_text())
        assert status["execution"] == "failed" and "0.18.0" in status["error"]


def test_cluster_checks_only_visible_inherited_vllm_metadata(tmp_path):
    from open_audio_llm.cluster import check_shared_vllm

    python = tmp_path / "overlay/bin/python"
    python.parent.mkdir(parents=True)
    python.touch()
    runtime = {"python": str(python)}
    metadata = tmp_path / "base/lib/python3.11/site-packages/vllm-0.18.0.dist-info"
    metadata.mkdir(parents=True)
    (metadata / "METADATA").write_text("Name: vllm\nVersion: 0.18.0\n")
    venv = tmp_path / "overlay/pyvenv.cfg"
    venv.write_text(f"home = {tmp_path}/base/bin\ninclude-system-site-packages = false\n")
    check_shared_vllm(runtime)
    venv.write_text(f"home = {tmp_path}/base/bin\ninclude-system-site-packages = true\n")
    with pytest.raises(ValueError, match="0.18.0"):
        check_shared_vllm(runtime)
    local = tmp_path / "overlay/lib/python3.11/site-packages/vllm-0.32.0.dist-info"
    local.mkdir(parents=True)
    (local / "METADATA").write_text("Name: vllm\nVersion: 0.32.0+cu129\n")
    check_shared_vllm(runtime)


def test_cluster_train_checks_data_risks_before_submitting(tmp_path, monkeypatch):
    path, _ = cluster_recipe(tmp_path)
    import open_audio_llm.data_streams as ds

    monkeypatch.setattr(ds, "data_risk_problems", lambda config, **kwargs: ["data.config: data risk machine_text not accepted"])
    assert main(["train", "--config", str(path)]) == 2
    status = json.loads((tmp_path / "tasks/prepare/attempts/001/status.json").read_text())
    assert status["execution"] == "failed" and "machine_text" in status["error"]
    assert not (tmp_path / "sco/args").exists()


@pytest.mark.parametrize("data", [None, "", "train: ["])
def test_cluster_resume_preserves_the_attempt_when_data_inputs_are_unreadable(tmp_path, capsys, data):
    path, config = cluster_recipe(tmp_path)
    config["task"]["resume_supported"] = True
    config["data"] = {"config": {"path": "data.yaml"}}
    path.write_text(yaml.safe_dump(config))
    attempt = tmp_path / "tasks/prepare/attempts/001"
    attempt.mkdir(parents=True)
    (attempt / "effective.yaml").write_text(yaml.safe_dump(load_config(path, attempt)))
    submission = {"execution": "submitted", "cluster": {"kind": "acp", "job": "pt-old"}}
    saved = json.dumps({"execution": "failed", "exit_code": 37, "history": [submission]})
    (attempt / "status.json").write_text(saved)
    if data is not None:
        (tmp_path / "data.yaml").write_text(data)

    assert main(["train", "--config", str(path), "--resume", str(attempt)]) == 2
    error = capsys.readouterr().err
    assert "Data stream gate" in error and "data.yaml" in error
    assert (attempt / "status.json").read_text() == saved
    assert not (tmp_path / "sco/args").exists()


def test_cluster_checks_catalog_cache_inputs_before_submitting(tmp_path):
    from audio_data_contract import ArtifactRef, DatasetSpec, Split

    path, config = cluster_recipe(tmp_path)
    config["data"] = {"config": {"path": "data.yaml"}}
    config["preflight"] = [{
        "kind": "prepare", "module": "open_audio_llm.data.catalog_cache",
        "arguments": {"--preflight-report": {"path": "{attempt}/report.json"}},
    }]
    config["data_risks_accepted"] = {
        risk: "Only test submission with a fixture" for risk in
        ("undeclared", "unknown_audio", "unknown_text", "unknown_speaker", "not_for_training")
    }
    path.write_text(yaml.safe_dump(config))
    spec = DatasetSpec(
        dataset_id="speech", version="1", languages=("en",), tasks=("asr",),
        artifacts=tuple(ArtifactRef(name, "lhotse-cuts", "data", f"{name}.jsonl")
                        for name in ("train", "dev", "unused")),
        splits={"train": Split({"cuts": ("train",), "alternate": ("unused",)}),
                "dev": Split({"cuts": ("dev",)})},
    )
    (tmp_path / "catalog.jsonl").write_text(json.dumps(spec.to_dict()))
    (tmp_path / "roots.json").write_text(json.dumps({"data": str(tmp_path)}))
    source = {"dataset_id": "speech", "version": "1", "split": "train", "weight": 1}
    data = {
        "catalog": "catalog.jsonl", "roots": "roots.json", "metadata_cache": "cache",
        "train": [source, {**source, "weight": 99}], "validation": [{**source, "split": "dev"}],
        "replay": {"epoch_samples": 100, "window_samples": 10},
    }
    attempts = tmp_path / "tasks/prepare/attempts"
    for number, error in enumerate(("replay.window_samples", "train.jsonl", "dev.jsonl"), 1):
        (tmp_path / "data.yaml").write_text(yaml.safe_dump(data))
        assert main(["train", "--config", str(path)]) == 2
        status = json.loads((attempts / f"{number:03d}/status.json").read_text())
        assert status["execution"] == "failed" and error in status["error"]
        assert not (tmp_path / "sco/args").exists()
        if number == 1:
            data["replay"]["window_samples"] = 100
        else:
            (tmp_path / error).touch()
    assert main(["train", "--config", str(path)]) == 0
    assert (tmp_path / "sco/args").exists()
    assert not (tmp_path / "cache").exists()


@pytest.mark.parametrize("extra", [["--dry-run"], []])
def test_cluster_rejects_inconsistent_torchrun_gpu_count_before_submission(tmp_path, capsys, extra):
    path, config = cluster_recipe(tmp_path)
    config["runtime"]["gpus"] = list(range(8))
    config["runtime"]["distributed"]["processes"] = 1
    path.write_text(yaml.safe_dump(config))
    assert main(["train", "--config", str(path), *extra]) == 2
    error = capsys.readouterr().err
    assert "runtime.gpus" in error and "8" in error and "runtime.distributed.processes" in error
    assert not (tmp_path / "sco/args").exists()
    assert not (tmp_path / "tasks/prepare/attempts/001").exists()


def test_cluster_rejects_paths_the_container_cannot_see(tmp_path):
    path, config = cluster_recipe(tmp_path)
    mounts = config["cluster"]["mounts"]
    config["cluster"]["mounts"] = ["volume-id:/elsewhere", mounts[1]]
    path.write_text(yaml.safe_dump(config))
    with pytest.raises(ValueError, match="outside cluster mounts"):
        load_config(path)
    config["cluster"]["mounts"] = mounts
    config["runtime"]["python"] = "python"
    path.write_text(yaml.safe_dump(config))
    with pytest.raises(ValueError, match="absolute path"):
        load_config(path)


def test_cluster_rank_zero_preserves_submitted_config_on_short_write(tmp_path, monkeypatch):
    from open_audio_llm import cluster

    path, _ = cluster_recipe(tmp_path)
    attempt = tmp_path / "tasks/prepare/attempts/001"
    attempt.mkdir(parents=True)
    effective = attempt / "effective.yaml"
    submitted = yaml.safe_dump(load_config(path, attempt))
    effective.write_text(submitted)
    monkeypatch.setattr(cluster, "placement", lambda: {
        "nodes": 2, "devices": 2, "node_rank": 0, "master_addr": "10.0.0.1", "port": 23456,
    })
    write_text = Path.write_text

    def short_write(path, text, *args, **kwargs):
        if "master_addr" in text:
            write_text(path, text[:12])
            raise OSError(errno.ENOSPC, "No space left on device")
        return write_text(path, text, *args, **kwargs)

    monkeypatch.setattr(Path, "write_text", short_write)
    with pytest.raises(OSError, match="No space left on device"):
        cluster.run(attempt)
    assert effective.read_text() == submitted
    assert not list(attempt.glob("*.tmp"))


@pytest.mark.parametrize("nodes, devices, error", [(1, 2, "nodes"), (2, 4, "GPUs")])
def test_cluster_rank_zero_records_layout_failure(tmp_path, monkeypatch, nodes, devices, error):
    from open_audio_llm import cluster

    path, _ = cluster_recipe(tmp_path)
    attempt = tmp_path / "tasks/prepare/attempts/001"
    attempt.mkdir(parents=True)
    (attempt / "effective.yaml").write_text(yaml.safe_dump(load_config(path, attempt)))
    status = {"execution": "submitted", "cluster": {"job": "pt-test"}}
    (attempt / "status.json").write_text(json.dumps(status))
    monkeypatch.setenv("SENSECORE_PYTORCH_NNODES", str(nodes))
    monkeypatch.setenv("SENSECORE_PYTORCH_NODE_RANK", "0")
    monkeypatch.setenv("SENSECORE_ACCELERATE_DEVICE_COUNT", str(devices))
    monkeypatch.setenv("MASTER_ADDR", "10.0.0.1")
    monkeypatch.setenv("MASTER_PORT", "23456")
    assert main(["cluster", "run", "--attempt", str(attempt)]) == 2
    failed = json.loads((attempt / "status.json").read_text())
    assert failed["execution"] == "failed" and failed["ended"] and error in failed["error"]
    assert failed["cluster"] == status["cluster"]
    assert failed["exit_code"] == json.loads((attempt / cluster.DONE_MARKER).read_text())["exit_code"] == 2
    assert "failed" in (attempt / "README.md").read_text()

    completed = {"execution": "completed", "exit_code": 0}
    (attempt / "status.json").write_text(json.dumps(completed))
    (attempt / cluster.DONE_MARKER).write_text(json.dumps({"exit_code": 0}))
    assert main(["cluster", "run", "--attempt", str(attempt)]) == 2
    assert json.loads((attempt / "status.json").read_text()) == completed
    assert json.loads((attempt / cluster.DONE_MARKER).read_text()) == {"exit_code": 0}


@pytest.mark.parametrize("local_vllm", [False, True])
def test_cluster_nodes_join_torchrun_with_platform_layout(tmp_path, monkeypatch, local_vllm):
    from open_audio_llm import cluster, data_streams

    path, _ = cluster_recipe(tmp_path)
    attempt = tmp_path / "tasks/prepare/attempts/001"
    attempt.mkdir(parents=True)
    config = load_config(path, attempt)
    if local_vllm:
        config["task"].update(positional=["grpo"], arguments={"--use_vllm": True, "--vllm_mode": "colocate"})
        config["runtime"]["environment"] = {"TMPDIR": str(tmp_path / ("x" * 72))}
    (attempt / "effective.yaml").write_text(yaml.safe_dump(config))
    (attempt / "status.json").write_text(json.dumps({"execution": "running"}))
    # Workers stay up until rank 0 has finished recording.
    (attempt / cluster.DONE_MARKER).write_text("{}")
    monkeypatch.setenv("SENSECORE_PYTORCH_NNODES", "2")
    monkeypatch.setenv("SENSECORE_PYTORCH_NODE_RANK", "1")
    monkeypatch.setenv("SENSECORE_ACCELERATE_DEVICE_COUNT", "2")
    monkeypatch.setenv("MASTER_ADDR", "10.0.0.1")
    monkeypatch.setenv("MASTER_PORT", "23456")
    launched = []
    monkeypatch.setattr(
        subprocess, "run",
        lambda cmd, **kwargs: launched.append((cmd, kwargs["env"])) or subprocess.CompletedProcess(cmd, 0),
    )
    assert cluster.run(attempt) == 0
    cmd, environment = launched[0]
    assert environment[data_streams.ENV] == str(attempt / "effective.yaml")
    if local_vllm:
        base = Path(environment["VLLM_RPC_BASE_PATH"])
        assert base.parent == Path("/tmp") and not base.exists()
    else:
        assert "VLLM_RPC_BASE_PATH" not in environment
    assert cmd[cmd.index("--nnodes") + 1] == "2"
    assert cmd[cmd.index("--node_rank") + 1] == "1"
    assert cmd[cmd.index("--master_addr") + 1] == "10.0.0.1"
    assert cmd[cmd.index("--master_port") + 1] == "23456"
    (attempt / "status.json").write_text(json.dumps({"execution": "failed"}))
    launched.clear()
    assert cluster.run(attempt) == 1 and not launched
    monkeypatch.setenv("SENSECORE_ACCELERATE_DEVICE_COUNT", "8")
    with pytest.raises(ValueError, match="GPUs"):
        cluster.run(attempt)
    monkeypatch.setenv("SENSECORE_ACCELERATE_DEVICE_COUNT", "2")
    monkeypatch.setenv("SENSECORE_PYTORCH_NODE_RANK", "0")
    from open_audio_llm import cli

    monkeypatch.setattr(cli, "execute", lambda config, attempt: 3)
    assert cluster.run(attempt) == 3
    assert json.loads((attempt / cluster.DONE_MARKER).read_text()) == {"exit_code": 3}


def test_cluster_flight_recorder_is_scoped_and_respects_overrides(tmp_path, monkeypatch):
    for key in ("TORCH_FR_BUFFER_SIZE", "TORCH_FR_DUMP_TEMP_FILE", "TORCH_NCCL_TRACE_BUFFER_SIZE",
                "TORCH_NCCL_DEBUG_INFO_TEMP_FILE", "TORCH_NCCL_DUMP_ON_TIMEOUT"):
        monkeypatch.delenv(key, raising=False)
    path, _ = cluster_recipe(tmp_path)
    config = load_config(path, tmp_path)
    effective = tmp_path / "effective.yaml"
    env = child_environment(config, effective)
    assert int(env["TORCH_NCCL_TRACE_BUFFER_SIZE"]) > 0
    assert env["TORCH_NCCL_DUMP_ON_TIMEOUT"] == "1"
    assert env["TORCH_NCCL_DEBUG_INFO_TEMP_FILE"] == str(tmp_path / "logs/nccl-rank")
    config["runtime"]["environment"] = {"TORCH_NCCL_TRACE_BUFFER_SIZE": 0}
    assert child_environment(config, effective)["TORCH_NCCL_TRACE_BUFFER_SIZE"] == "0"
    config.pop("cluster")
    assert "TORCH_NCCL_DUMP_ON_TIMEOUT" not in child_environment(config, effective)


@pytest.mark.parametrize("reply", ["timeout", "unknown", "connection_lost"])
def test_cluster_unconfirmed_submission_blocks_retries_until_confirmed(tmp_path, monkeypatch, reply):
    from open_audio_llm import cluster

    path, _ = cluster_recipe(tmp_path)
    args = ["train", "--config", str(path)]
    attempt = tmp_path / "tasks/prepare/attempts/001"
    record = attempt / "status.json"
    names = []
    jobs = []
    remote = {"name": "pt-found", "workspace_name": "workspace-test", "state": "RUNNING"}
    run = subprocess.run

    def respond(cmd, **kwargs):
        if cmd[0] != str(tmp_path / "sco/bin/sco"):
            return run(cmd, **kwargs)
        if cmd[3] == "create":
            current = json.loads(record.read_text() if not names else (attempt.parent / "002/status.json").read_text())["cluster"]
            assert current["requested"] and f"--job-name={current['display_name']}" in cmd
            names.append(current["display_name"])
            if len(names) > 1:
                return subprocess.CompletedProcess(cmd, 0, "job pt-next submitted successfully", "")
            if reply == "timeout":
                raise subprocess.TimeoutExpired(cmd, 300)
            return subprocess.CompletedProcess(cmd, int(reply == "connection_lost"), reply, "")
        if cmd[3] == "list":
            assert f"--display-name={names[0]}" in cmd and "--aec2-name=cluster-test" in cmd
            return subprocess.CompletedProcess(cmd, 0, json.dumps(jobs), "")
        assert cmd[3] == "describe" and "pt-found" in cmd
        return subprocess.CompletedProcess(cmd, 0, json.dumps(remote), "")

    monkeypatch.setattr(cluster, "refresh_sco", lambda settings: False)
    monkeypatch.setattr(subprocess, "run", respond)
    assert main(args) == 1
    saved = record.read_bytes()
    assert json.loads(saved)["execution"] == "submission_unknown"
    assert main(args) == 2
    remote["display_name"] = names[0]
    jobs.extend([remote, dict(remote, name="pt-other")])
    assert main(args) == 2
    jobs[1]["display_name"] += "-other"
    assert main([*args, "--resume", str(attempt)]) == 2
    monkeypatch.setattr("open_audio_llm.cli.load_record_config", lambda *args: {"storage": {"enabled": True}})
    assert main(["storage", "sync", "--config", str(path), "--attempt", str(attempt)]) == 2
    assert record.read_bytes() == saved and len(names) == 1
    assert not (attempt.parent / "002").exists()
    remote["state"] = "FAILED"
    assert main(args) == 0
    assert len(set(names)) == 2 and record.read_bytes() == saved


def test_cluster_submission_failure_is_recorded(tmp_path):
    path, _ = cluster_recipe(tmp_path)
    (tmp_path / "sco/bin/sco").write_text("#!/bin/sh\necho 'quota denied' >&2\nexit 3\n")
    assert main(["train", "--config", str(path)]) == 1
    status = json.loads(
        (tmp_path / "tasks/prepare/attempts/001/status.json").read_text()
    )
    assert status["execution"] == "failed"
    assert "quota denied" in status["error"]


def test_missing_tracker_interpreter_preserves_worker_exit_and_backfill(tmp_path, monkeypatch):
    path, config = recipe(tmp_path, code=37)
    missing = str(tmp_path / "missing-tracker-python")
    config["tracking"] = {"enabled": True, "python": missing}
    path.write_text(yaml.safe_dump(config))
    monkeypatch.setattr("open_audio_llm.cli.TRACKER_RESTART_SECONDS", 0)
    assert main(["prepare", "--config", str(path)]) == 37
    attempt = tmp_path / "tasks/prepare/attempts/001"
    status = json.loads((attempt / "status.json").read_text())
    assert status["process_exit_code"] == status["exit_code"] == 37
    assert missing in status["tracking"] and "open_audio_llm.run_tracking" in status["tracking"]
    assert json.loads((attempt / "tracking-stop.json").read_text()) == {"exit_code": 37}


@pytest.mark.parametrize("section", ["tracking", "runtime"])
def test_backfill_uses_configured_pythonpath_in_a_fresh_shell(tmp_path, section, monkeypatch):
    from open_audio_llm.cli import TRACKING_PENDING

    path, config = recipe(tmp_path)
    module = tmp_path / "recorder source/open_audio_llm"
    module.mkdir(parents=True)
    (module / "__init__.py").touch()
    (module / "run_tracking.py").write_text(
        "import os, sys\n"
        "from pathlib import Path\n"
        "assert os.environ['CUDA_VISIBLE_DEVICES'] == ''\n"
        "assert 'WANDB_MODE' not in os.environ and 'WANDB_DISABLED' not in os.environ\n"
        "Path(sys.argv[sys.argv.index('--attempt') + 1], 'recorder-ran').touch()\n"
    )
    config["tracking"] = {"enabled": True, "python": sys.executable}
    config[section]["pythonpath"] = [{"path": module.parent.name}]
    path.write_text(yaml.safe_dump(config))
    monkeypatch.setenv("WANDB_API_KEY", "test-private-value")
    assert main(["prepare", "--config", str(path)]) == 0
    attempt = tmp_path / "tasks/prepare/attempts/001"
    status = json.loads((attempt / "status.json").read_text())
    assert "test-private-value" not in status["tracking"]
    marker = attempt / "recorder-ran"
    marker.unlink()
    args = shlex.split(status["tracking"].removeprefix(TRACKING_PENDING))
    assert "--backfill" in args
    subprocess.run(args, cwd=tmp_path, env={"WANDB_MODE": "disabled", "WANDB_DISABLED": "true"}, check=True)
    assert marker.exists()


def test_launcher_starts_work_before_waiting_for_wandb(tmp_path, monkeypatch):
    from unittest.mock import Mock

    path, config = recipe(tmp_path, code=37)
    config["tracking"] = {"enabled": True, "python": sys.executable}
    path.write_text(yaml.safe_dump(config))
    attempt = tmp_path / "tasks/prepare/attempts/001"
    popen = subprocess.Popen
    worker_started = False

    def recorder_status():
        assert worker_started
        if (attempt / "tracking-stop.json").exists():
            (attempt / "wandb-verification.json").write_text('{"state": "failed"}')
            return 0
        return None

    def launch(cmd, **kwargs):
        nonlocal worker_started
        if "open_audio_llm.run_tracking" in cmd:
            return Mock(poll=recorder_status)
        worker_started = True
        return popen(cmd, **kwargs)

    monkeypatch.setattr(subprocess, "Popen", launch)
    assert main(["prepare", "--config", str(path)]) == 37
    status = json.loads((attempt / "status.json").read_text())
    assert status["tracking"] == {"state": "failed"}
    assert status["exit_code"] == 37


def test_wandb_failure_never_stops_the_run(tmp_path, monkeypatch):
    """W&B is only a record: a recorder that cannot start or dies leaves the run, its exit code and status alone."""
    path, config = recipe(tmp_path)
    worker = tmp_path / "worker.py"
    worker.write_text(worker.read_text().replace("raise SystemExit", "import time; time.sleep(1); raise SystemExit"))
    config["tracking"] = {"enabled": True, "python": sys.executable, "startup_timeout": 1}
    path.write_text(yaml.safe_dump(config))
    started = []
    monkeypatch.setattr("open_audio_llm.cli.TRACKER_RESTART_SECONDS", 0)
    monkeypatch.setattr(
        "open_audio_llm.cli.tracked_command",
        lambda config, attempt: started.append(1) or [sys.executable, "-c", "raise SystemExit(3)"],
    )
    assert main(["prepare", "--config", str(path)]) == 0
    attempt = tmp_path / "tasks/prepare/attempts/001"
    status = json.loads((attempt / "status.json").read_text())
    assert status["execution"] == "completed" and status["exit_code"] == 0
    assert status["tracking"].startswith("W&B 未核实")
    assert (attempt / "tracking-stop.json").exists()
    assert len(started) > 2  # the backfill command, the first recorder and at least one restart


def test_wandb_forbidden_pauses_restarts_and_allows_backfill(tmp_path, monkeypatch):
    from open_audio_llm import cli, run_tracking

    path, config = recipe(tmp_path, code=37)
    worker = tmp_path / "worker.py"
    worker.write_text("import time\ntime.sleep(0.6)\nraise SystemExit(37)")
    config["tracking"] = {"enabled": True, "python": sys.executable}
    path.write_text(yaml.safe_dump(config))
    starts = []
    monkeypatch.setattr(cli, "TRACKER_RESTART_SECONDS", 0)
    monkeypatch.setattr(cli, "tracked_command", lambda config, attempt: starts.append(1) or [
        sys.executable, "-c", f"raise SystemExit({cli.TRACKER_FORBIDDEN})"])
    assert main(["prepare", "--config", str(path)]) == 37
    assert len(starts) == 2
    attempt = tmp_path / "tasks/prepare/attempts/001"
    status = cli.read_status(attempt)
    assert status["tracking_error"] == "http_403"
    assert run_tracking.backfill_eligible(attempt, status)
    monkeypatch.setattr(sys, "argv", ["recorder", "--attempt", str(attempt), "--backfill"])
    monkeypatch.setattr(run_tracking, "record", lambda path: {"verified_unix": 42})
    run_tracking.main()
    assert "tracking_error" not in cli.read_status(attempt)
