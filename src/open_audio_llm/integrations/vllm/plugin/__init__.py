"""vLLM general plugin entry point.

Custom architectures are registered only when selected by the runtime configuration.
"""


import os
from contextlib import contextmanager


@contextmanager
def target_sot_startup(*, in_process=False):
    """Keep engine settings after startup and restore them if initialization fails."""
    settings = {"OPEN_AUDIO_LLM_TARGET_SOT_VLLM": "1"}
    if in_process:
        settings["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    previous = {key: os.environ.get(key) for key in settings}
    try:
        os.environ.update(settings)
        register()
        yield
    except BaseException:
        for key, value in previous.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
        raise


def _tsasr_enabled() -> bool:
    return os.environ.get("AMPHION_TSASR_INSERT_SEP", "").strip().lower() in {
        "1", "true", "yes", "on",
    }


def _validate_tsasr_request_mm_kwargs(*, mm_processor_kwargs, media_io_kwargs, trust_request_mm_kwargs):
    """Allow only the TS-ASR split point through the vLLM 0.32 online request guard."""
    from vllm.entrypoints.generate.base.protocol import validate_request_mm_kwargs
    from vllm.exceptions import VLLMValidationError

    if mm_processor_kwargs and mm_processor_kwargs.keys() == {"enroll_seconds"} and _tsasr_enabled():
        from open_audio_llm.tsasr.concat_audio import transport_split_samples

        try:
            transport_split_samples(mm_processor_kwargs["enroll_seconds"])
        except ValueError as exc:
            raise VLLMValidationError(str(exc), parameter="mm_processor_kwargs") from exc
        mm_processor_kwargs = None
    validate_request_mm_kwargs(
        mm_processor_kwargs=mm_processor_kwargs,
        media_io_kwargs=media_io_kwargs,
        trust_request_mm_kwargs=trust_request_mm_kwargs,
    )


def register():
    enable_audio_llm = (
        os.environ.get("OPEN_AUDIO_LLM_ENABLE_EXPERIMENTAL_VLLM_REGISTRY") == "1"
    )
    enable_qwen3_asr_embeds = (
        os.environ.get("OPEN_AUDIO_LLM_ENABLE_QWEN3_ASR_EMBEDS") == "1"
    )
    enable_legacy_amphion_asr = (
        os.environ.get("OPEN_AUDIO_LLM_ENABLE_LEGACY_AMPHION_ASR") == "1"
    )
    enable_funasr = os.environ.get("OPEN_AUDIO_LLM_ENABLE_FUNASR_VLLM") == "1"
    enable_ts_sep = _tsasr_enabled()
    enable_target_sot = os.environ.get("OPEN_AUDIO_LLM_TARGET_SOT_VLLM") == "1"
    # A plain ASR server (AMPHION_TSASR_INSERT_SEP off) serving an MTP draft: the draft has to be registered, and the
    # target has to be the in-repo Qwen3-ASR class, which carries the EAGLE proposer's hooks. With the SEP off it
    # serves plain ASR, as the delivery package's runtime does for both routes.
    enable_mtp_draft = os.environ.get("OPEN_AUDIO_LLM_ENABLE_MTP_DRAFT") == "1"
    if enable_qwen3_asr_embeds and (enable_ts_sep or enable_mtp_draft):
        # Both register Qwen3ASRForConditionalGeneration; the later one would win silently.
        raise ValueError(
            "OPEN_AUDIO_LLM_ENABLE_QWEN3_ASR_EMBEDS and AMPHION_TSASR_INSERT_SEP / "
            "OPEN_AUDIO_LLM_ENABLE_MTP_DRAFT select different Qwen3-ASR vLLM classes; enable one"
        )
    if not (
        enable_audio_llm
        or enable_qwen3_asr_embeds
        or enable_legacy_amphion_asr
        or enable_funasr
        or enable_ts_sep
        or enable_target_sot
        or enable_mtp_draft
    ):
        return

    import vllm

    from open_audio_llm.integrations.vllm import require_vllm_version

    require_vllm_version(vllm.__version__)

    from vllm import ModelRegistry

    from open_audio_llm.tsasr import vllm_mtp

    # Speculative draft for checkpoints with a jointly trained MTP module (``<checkpoint>/mtp``).
    vllm_mtp.register()

    if enable_ts_sep:
        from vllm.renderers import online_renderer

        online_renderer.validate_request_mm_kwargs = _validate_tsasr_request_mm_kwargs

    if enable_target_sot:
        ModelRegistry.register_model(
            "Qwen3ASRTargetSOTForVLLM",
            "open_audio_llm.integrations.vllm.plugin.qwen3_asr_embeds:Qwen3ASRTargetSOTForVLLM",
        )

    if enable_audio_llm:
        ModelRegistry.register_model(
            "AudioLLMForConditionalGeneration",
            "open_audio_llm.integrations.vllm.plugin.model:AudioLLMForVLLM",
        )
    if enable_qwen3_asr_embeds:
        ModelRegistry.register_model(
            "Qwen3ASRForConditionalGeneration",
            "open_audio_llm.integrations.vllm.plugin.qwen3_asr_embeds:"
            "Qwen3ASRForVLLMWithEmbeds",
        )
    if enable_legacy_amphion_asr:
        ModelRegistry.register_model(
            "AmphionASRForConditionalGeneration",
            "open_audio_llm.integrations.vllm.plugin.legacy_amphion_asr.amphion_asr:"
            "AmphionASRForVLLM",
        )
    if enable_funasr:
        ModelRegistry.register_model(
            "FunASRForConditionalGeneration",
            "open_audio_llm.integrations.vllm.plugin.funasr.funasr_model:"
            "FunASRForVLLM",
        )
    if enable_ts_sep or enable_mtp_draft:
        # v3 TS-ASR: one concat waveform, independent Mel/conv, learned SEP.
        ModelRegistry.register_model(
            "Qwen3ASRForConditionalGeneration",
            "open_audio_llm.tsasr.vllm_backend:Qwen3ASRForConditionalGeneration",
        )
