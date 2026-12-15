from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
CONSTRAINTS = ROOT / "constraints" / "vllm-serving.txt"


def _pins() -> dict[str, str]:
    pins: dict[str, str] = {}
    for raw_line in CONSTRAINTS.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        assert "[" not in line and "]" not in line
        assert "==" in line
        name, version = line.split("==", 1)
        assert name
        assert version
        assert not any(op in version for op in ("<", ">", "~=", "!="))
        pins[name.lower()] = version
    return pins


def test_vllm_serving_constraints_pin_verified_runtime():
    pins = _pins()

    assert pins["vllm"] == "0.32.0+cu129"
    assert pins["torch"] == "2.13.0+cu129"
    assert pins["torchaudio"] == "2.11.0+cu129"
    assert pins["torchvision"] == "0.28.0+cu129"
    assert pins["torchcodec"] == "0.17.0+cpu"
    assert pins["transformers"] == "5.19.0"
    assert pins["triton"] == "3.7.1"
    assert pins["tritonclient"] == "2.74.0"


def test_vllm_serving_constraints_do_not_contain_loose_runtime_inputs():
    pins = _pins()

    assert "ray" not in pins
    assert all(">" not in value and "<" not in value for value in pins.values())


def test_vllm_serving_dockerfile_documents_runtime_compiler_boundary():
    dockerfile = (ROOT / "docker" / "Dockerfile.vllm-serving").read_text(
        encoding="utf-8"
    )

    assert "build-essential" in dockerfile
    assert "constraints/vllm-serving.txt" in dockerfile
    assert "qwen3_asr.py" in dockerfile


def test_compose_builds_the_runtime_used_by_both_model_bundles():
    import yaml
    from open_audio_llm.deployment import render

    version = _pins()["vllm"].split("+", 1)[0]
    expected = f"open-audio-llm/vllm-serving:{version}"
    default = yaml.safe_load((ROOT / "compose.vllm.yaml").read_text())
    _, generated = render(ROOT / "examples/configs/deploy/vllm.yaml")
    for compose in (default, generated):
        assert compose["services"]["vllm-serving"]["image"] == expected
    for model in ("amphion-spec", "qwen3-asr"):
        dockerfile = ROOT / f"docker/Dockerfile.{model}-bundle"
        assert f"ARG SERVING_IMAGE={expected}" in dockerfile.read_text().splitlines()


def test_vllm_compose_profile_enables_embedding_bypass():
    import yaml
    from open_audio_llm.run_config import load_config

    compose = yaml.safe_load((ROOT / 'compose.vllm.yaml').read_text())
    assert compose['services']['vllm-serving']['command'] == ['--config', '/configs/serve.yaml']
    recipe = load_config(ROOT / 'examples/configs/serve/container.yaml', ROOT / 'runs/unused')
    assert '--enable-mm-embeds' in recipe['task']['flags']
    assert recipe['runtime']['environment']['OPEN_AUDIO_LLM_ENABLE_QWEN3_ASR_EMBEDS'] == '1'
