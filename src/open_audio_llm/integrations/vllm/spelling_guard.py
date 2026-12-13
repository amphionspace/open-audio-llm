"""Retry an inconsistent Qwen3-ASR spelling explanation once without think prefill."""

import json
import re
from collections import defaultdict

from open_audio_llm.constants import NO_EXPLANATION

from .confidence_gate import (
    ASR_TEXT,
    _boolean,
    _call,
    _read_request,
    _replay,
    _respond,
    _with_length,
    has_audio,
    is_chat_request,
)

SPELLING = re.compile(r"「([^「」\n]+)」\s*[，,]\s*写作「([^「」\n]+)」")


def matches_transcript(content):
    explanation, closed, answer = content.partition("</think>")
    _, marker, transcript = answer.partition(ASR_TEXT)
    if not closed or not marker or "</think>" in answer:
        return False
    explanation = explanation.removeprefix("<think>").strip()
    if explanation == NO_EXPLANATION:
        return True
    pairs = SPELLING.findall(explanation)
    if not pairs or explanation.count("「") != 2 * len(pairs) or explanation.count("」") != 2 * len(pairs):
        return False
    return all(part.strip() and part.strip() in transcript for pair in pairs for part in pair)


def _needs_retry(payload):
    if payload.lstrip().startswith(b"data:"):
        if not payload.rstrip().endswith(b"[DONE]"):
            return False
        events = (line[5:].strip() for line in payload.splitlines() if line.startswith(b"data:"))
        responses = (json.loads(event) for event in events if event != b"[DONE]")
    else:
        responses = (json.loads(payload),)
    contents = defaultdict(list)
    explanations = defaultdict(list)
    for response in responses:
        if "error" in response or response.get("amphion_confidence", {}).get("rejected"):
            return False
        for choice in response.get("choices", []):
            if choice.get("finish_reason") in {"abort", "error"}:
                return False
            message = choice.get("message") or choice.get("delta") or {}
            index = choice["index"]
            contents[index].append(message.get("content") or "")
            if message.get("reasoning"):
                explanations[index].append(message["reasoning"])
    for index, parts in contents.items():
        content = "".join(parts)
        if index in explanations:
            content = "".join(explanations[index]) + "</think>" + content
        if not matches_transcript(content):
            return True
    return False


class SpellingGuard:
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if not is_chat_request(scope):
            return await self.app(scope, receive, send)
        body, request = await _read_request(receive)
        if body is None:
            return
        options = request.get("chat_template_kwargs") if isinstance(request, dict) else None
        if (
            not isinstance(options, dict)
            or options.get("enable_thinking") is not True
            or not _boolean(request.get("add_generation_prompt", True))
            or not has_audio(request.get("messages"))
        ):
            return await self.app(scope, _replay(body, receive), send)

        status, headers, payload = await _call(self.app, scope, _replay(body, receive))
        if status != 200 or not payload or not _needs_retry(payload):
            return await _respond(send, status, headers, payload)
        options["enable_thinking"] = False
        retry = json.dumps(request).encode()
        return await self.app(_with_length(scope, retry), _replay(retry, receive), send)
