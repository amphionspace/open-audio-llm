"""vLLM integration package."""


def require_vllm_version(version: str) -> None:
    if version.split("+", 1)[0] != "0.32.0":
        raise ValueError(
            f"Expected vLLM 0.32.0, found {version}; install with constraints/vllm-serving.txt"
        )
