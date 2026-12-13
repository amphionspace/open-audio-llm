"""Retry an inconsistent Qwen3-ASR spelling explanation once without think prefill."""

import json
import re
from collections import defaultdict

from open_audio_llm.constants import NO_EXPLANATION

from .confidence_gate import (
    ASR_TEXT,
    PATH,
    _call,
    _read_request,
    _replay,
    _respond,
    _with_length,
    has_audio,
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
        events = (line[5:].strip() for line in payload.splitlines() if line.startswith(b"data:"))
        responses = (json.loads(event) for event in events if event != b"[DONE]")
    else:
        responses = (json.loads(payload),)
    contents = defaultdict(list)
    for response in responses:
        if "error" in response or response.get("amphion_confidence", {}).get("rejected"):
            return False
        for choice in response.get("choices", []):
            if choice.get("finish_reason") in {"abort", "error"}:
                return False
            message = choice.get("message") or choice.get("delta") or {}
            contents[choice["index"]].append(message.get("content") or "")
    return any(not matches_transcript("".join(parts)) for parts in contents.values())


class SpellingGuard:
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope["method"] != "POST" or scope["path"] != PATH:
            return await self.app(scope, receive, send)
        body, request = await _read_request(receive)
        if body is None:
            return
        options = request.get("chat_template_kwargs") if isinstance(request, dict) else None
        if not isinstance(options, dict) or options.get("enable_thinking") is not True or not has_audio(request.get("messages")):
            return await self.app(scope, _replay(body, receive), send)

        status, headers, payload = await _call(self.app, scope, _replay(body, receive))
        if status != 200 or not payload or not _needs_retry(payload):
            return await _respond(send, status, headers, payload)
        options["enable_thinking"] = False
        retry = json.dumps(request).encode()
        return await self.app(_with_length(scope, retry), _replay(retry, receive), send)
