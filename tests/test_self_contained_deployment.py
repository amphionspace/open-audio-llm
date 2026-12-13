from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[1]


def test_local_services_are_not_published_to_external_interfaces() -> None:
    for filename in ("compose.asr-models.yaml", "compose.vllm.yaml"):
        compose = yaml.safe_load((ROOT / filename).read_text())
        for service in compose["services"].values():
            assert all(port.startswith("127.0.0.1:") for port in service["ports"])


def test_local_models_are_ignored_but_available_to_container_builds() -> None:
    gitignore = (ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()
    dockerignore = (ROOT / ".dockerignore").read_text(encoding="utf-8").splitlines()

    assert "models/" in gitignore
    assert "models" not in dockerignore
    assert "models/" not in dockerignore

    runtime_dockerignore = (
        ROOT / "docker" / "Dockerfile.vllm-serving.dockerignore"
    ).read_text(encoding="utf-8").splitlines()
    assert "models" in runtime_dockerignore
    for exclusions in (dockerignore, runtime_dockerignore):
        assert ".venv" in exclusions
        assert "third_party/amphionkeys" in exclusions


def test_serving_image_copies_only_runtime_inputs() -> None:
    dockerfile = (ROOT / "docker/Dockerfile.vllm-serving").read_text()
    sources = {
        source
        for line in dockerfile.splitlines()
        if line.startswith("COPY ")
        for source in line.split()[1:-1]
    }
    assert sources == {
        "constraints/vllm-serving.txt",
        "pyproject.toml",
        "README.md",
        "src/",
        "examples/configs/serve/",
    }


def test_amphion_spec_bundle_uses_repository_plugin_without_external_clone() -> None:
    dockerfile = (ROOT / "docker" / "Dockerfile.amphion-spec-bundle").read_text(
        encoding="utf-8"
    )

    assert "OPEN_AUDIO_LLM_ENABLE_LEGACY_AMPHION_ASR=1" in dockerfile
    assert "COPY models/amphion-spec /models/amphion-spec" in dockerfile
    assert "git clone" not in dockerfile


def test_kubernetes_profile_contains_only_required_model_services() -> None:
    documents = list(
        yaml.safe_load_all(
            (ROOT / "deploy" / "k8s" / "asr-models.yaml").read_text(encoding="utf-8")
        )
    )
    deployments = {
        document["metadata"]["name"]
        for document in documents
        if document["kind"] == "Deployment"
    }
    services = {
        document["metadata"]["name"]
        for document in documents
        if document["kind"] == "Service"
    }

    assert deployments == {"qwen3-asr", "amphion-spec"}
    assert services == deployments
