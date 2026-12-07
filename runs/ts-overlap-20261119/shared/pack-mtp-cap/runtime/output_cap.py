"""Cap each request's output length by its audio duration (vLLM 0.18 frontend; ts-overlap tasks 29/31, 2026-11-28).

A runaway decode (code-switched speech tagged English, translated, then repeated) otherwise runs to the client's
max_tokens (512 in the evaluators): 1 utterance of 11.17's and 6 of task 29 step 30k's Chinese ASR set did that.
max_tokens = min(request max_tokens, BASE + PER_SEC * audio seconds), set on the engine request after the multimodal
processor ran, so every API route (chat, transcriptions) and every client gets it.

Sizing (task 29 report/output-rate-cap.txt, ~560k eval outputs of 11.17 and step 30k on zh/en ASR, v12, English TS
and scene-asr): the fastest normal output on clips >= 2 s ran at 15.7 tokens/s, and no normal output exceeds this cap;
it stops 21 of the 24 runaways before 512 tokens. The duration here is all audio of the request, i.e. for TS the
enrollment plus the mixture, so the cap is looser than the one sized on mixture durations.

Audio seconds come from the placeholder length (MultiModalFeatureSpec.data can be None on a processor-cache hit):
the encoder emits 13 tokens per second (vendor/qwen3_asr_vllm.py _get_feat_extract_output_lengths: 13 per 100 mel
frames), TS adds one [SEP]. AMPHION_OUTPUT_CAP=0 turns the cap off.
"""
from __future__ import annotations

import os

BASE_TOKENS = int(os.environ.get("AMPHION_OUTPUT_CAP_BASE", "48"))
TOKENS_PER_SEC = float(os.environ.get("AMPHION_OUTPUT_CAP_PER_SEC", "20"))
AUDIO_TOKENS_PER_SEC = 13.0


def cap_for(audio_tokens: int) -> int:
    return BASE_TOKENS + int(TOKENS_PER_SEC * audio_tokens / AUDIO_TOKENS_PER_SEC)


def install() -> None:
    if os.environ.get("AMPHION_OUTPUT_CAP", "1") == "0":
        print("[output-cap] off (AMPHION_OUTPUT_CAP=0)", flush=True)
        return
    from vllm.v1.engine import input_processor

    original = input_processor.InputProcessor.process_inputs

    def process_inputs(self, *args, **kwargs):
        request = original(self, *args, **kwargs)
        params = request.sampling_params
        if params is not None and request.mm_features:
            tokens = sum(f.mm_position.length for f in request.mm_features if f.modality == "audio")
            if tokens and params.max_tokens is not None:
                # never below min_tokens: the engine validated min <= max before this
                params.max_tokens = min(params.max_tokens, max(cap_for(tokens), params.min_tokens))
        return request

    input_processor.InputProcessor.process_inputs = process_inputs
    print(f"[output-cap] max_tokens <= {BASE_TOKENS} + {TOKENS_PER_SEC:g} x audio seconds", flush=True)
