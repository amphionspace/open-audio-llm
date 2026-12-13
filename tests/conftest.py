import pytest


@pytest.fixture(autouse=True)
def no_host_gpu_policy(tmp_path_factory, monkeypatch):
    """Tests do not depend on the machine they run on: no host GPU budget unless a test sets one."""
    policy = tmp_path_factory.getbasetemp() / "gpu-policy-none.yaml"
    policy.write_text("hosts: []\n")
    monkeypatch.setenv("OPEN_AUDIO_LLM_GPU_POLICY", str(policy))
    monkeypatch.setenv("OPEN_AUDIO_LLM_GPU_LEDGER", str(tmp_path_factory.getbasetemp() / "gpu-ledger"))
