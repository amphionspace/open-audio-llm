import asyncio
import json

import pytest

from open_audio_llm.constants import NO_EXPLANATION
from open_audio_llm.integrations.vllm.confidence_gate import PATH, sse
from open_audio_llm.integrations.vllm.spelling_guard import (
    SpellingGuard,
    matches_transcript,
)

EXPLANATION = "zha 这个音，说话人说是「山楂的楂」，写作「楂」。"
END = "\n</think>\n\nlanguage Chinese<asr_text>"
CORRECT = EXPLANATION + END + "这是山楂的楂。"
MISMATCH = EXPLANATION + END + "这是山查的查。"
REQUEST = {
    "model": "tsasr",
    "messages": [{"role": "user", "content": [{"type": "input_audio", "input_audio": {"data": "UklGRg==", "format": "wav"}}]}],
    "chat_template_kwargs": {"enable_thinking": True, "other": 1},
    "mm_processor_kwargs": {"enroll_seconds": 5},
}


def test_explanations_require_every_quote_and_written_form_in_the_transcript():
    assert matches_transcript(CORRECT)
    assert matches_transcript(NO_EXPLANATION + "\n</think>\n\nlanguage None<asr_text>")
    second = "yu 这个音，说话人说是「年年有余」，写作「余」。"
    assert matches_transcript(second + CORRECT + "年年有余")
    assert not matches_transcript(second + CORRECT)
    assert not matches_transcript(EXPLANATION + END + "楂")
    assert not matches_transcript(EXPLANATION.replace("写作「楂」", "写作「查」") + END + "山楂的楂")
    assert not matches_transcript("说话人说是「楂」" + END + "楂")
    assert not matches_transcript(EXPLANATION)
    assert not matches_transcript(NO_EXPLANATION + "\n</think>")


def run_guard(request, responses, root_path=""):
    body = json.dumps(request).encode()
    scope = {"type": "http", "method": "POST", "root_path": root_path, "path": root_path + PATH,
             "headers": [(b"content-length", str(len(body)).encode())]}
    incoming = iter([{"type": "http.request", "body": body[:20], "more_body": True},
                     {"type": "http.request", "body": body[20:]}, {"type": "http.disconnect"}])
    calls, sent = [], []

    async def receive():
        return next(incoming)

    async def send(message):
        sent.append(message)

    async def upstream(scope, receive, send):
        assert not sent
        payload = (await receive())["body"]
        assert int(dict(scope["headers"])[b"content-length"]) == len(payload)
        status, response = responses[len(calls)]
        calls.append(json.loads(payload))
        await send({"type": "http.response.start", "status": status, "headers": [(b"x-id", b"served")]})
        await send({"type": "http.response.body", "body": response[:17], "more_body": True})
        await send({"type": "http.response.body", "body": response[17:]})

    asyncio.run(SpellingGuard(upstream)(scope, receive, send))
    assert dict(sent[0]["headers"])[b"x-id"] == b"served"
    return calls, sent[0]["status"], b"".join(message["body"] for message in sent[1:])


def response_body(text, stream):
    if stream:
        return sse([{"choices": [{"index": 0, "delta": {"content": part}}]} for part in (text[:8], text[8:])]
                   + [{"choices": [], "usage": {"total_tokens": 50}}])
    return json.dumps({"choices": [{"index": 0, "message": {"content": text}}]}).encode()


@pytest.mark.parametrize("stream", [True, False])
def test_retry_once_preserves_request_and_returns_only_the_replacement(stream):
    request = {**REQUEST, "stream": stream}
    first = response_body(MISMATCH, stream)
    fallback = response_body("language Chinese<asr_text>重试结果", stream)
    calls, status, body = run_guard(request, [(200, first), (200, fallback)], root_path="/speech")
    assert calls == [request, {**request, "chat_template_kwargs": {"enable_thinking": False, "other": 1}}]
    assert (status, body) == (200, fallback)


@pytest.mark.parametrize("stream", [True, False])
def test_assistant_continuation_has_no_think_prefill_to_retry(stream):
    messages = REQUEST["messages"] + [{"role": "assistant", "content": "language Chinese<asr_text>那可以"}]
    request = {**REQUEST, "messages": messages, "stream": stream,
               "continue_final_message": True, "add_generation_prompt": False}
    payload = response_body("报个志愿", stream)
    assert run_guard(request, [(200, payload)]) == ([request], 200, payload)
    valid = response_body(CORRECT, stream)
    assert run_guard(request, [(200, valid)]) == ([request], 200, valid)


@pytest.mark.parametrize("stream", [True, False])
@pytest.mark.parametrize("answer, retry", [(CORRECT, False), (MISMATCH, True)])
def test_separate_reasoning_is_matched_against_the_transcript(stream, answer, retry):
    request = {**REQUEST, "stream": stream}
    content = answer.split("</think>")[1]
    if stream:
        first = sse([{"choices": [{"index": 0, "delta": delta}]} for delta in (
            {"reasoning": EXPLANATION[:8]}, {"reasoning": EXPLANATION[8:]}, {"content": content},
        )])
    else:
        message = {"reasoning": EXPLANATION, "content": content}
        first = json.dumps({"choices": [{"index": 0, "message": message}]}).encode()
    fallback = response_body("language Chinese<asr_text>重试结果", stream)
    calls, status, body = run_guard(request, [(200, first), (200, fallback)])
    assert len(calls) == (2 if retry else 1)
    assert (status, body) == (200, fallback if retry else first)


def test_plain_requests_errors_and_confidence_rejections_do_not_retry():
    plain = {**REQUEST, "chat_template_kwargs": {"enable_thinking": False}}
    error = b'{"error":{"message":"unavailable"}}'
    rejected = json.loads(response_body("language None<asr_text>", False))
    rejected["amphion_confidence"] = {"rejected": True}
    for request, status, payload in [(plain, 200, response_body(MISMATCH, False)), (REQUEST, 503, error),
                                     (REQUEST, 200, json.dumps(rejected).encode())]:
        assert run_guard(request, [(status, payload)]) == ([request], status, payload)
    calls, status, body = run_guard(REQUEST, [(200, response_body(MISMATCH, False)), (503, error)])
    assert len(calls) == 2 and (status, body) == (503, error)


@pytest.mark.parametrize("tail", [b"", b'data: {"choices":'])
def test_incomplete_stream_is_forwarded_without_another_decode(tail):
    request = {**REQUEST, "stream": True}
    partial = response_body(MISMATCH, True).split(b"data: [DONE]")[0] + tail
    assert run_guard(request, [(200, partial)]) == ([request], 200, partial)


def test_interleaved_stream_checks_each_candidate_and_preserves_upstream_errors():
    request = {**REQUEST, "n": 2, "stream": True}
    chunks = [{"choices": [{"index": index, "delta": {"content": text}}]}
              for index, text in [(1, EXPLANATION), (0, CORRECT), (1, END + "查")]]
    replacement = sse([{"choices": [{"index": 0, "delta": {"content": "好"}},
                                    {"index": 1, "delta": {"content": "好的"}}]}])
    calls, status, body = run_guard(request, [(200, sse(chunks)), (200, replacement)])
    assert calls[1]["n"] == 2 and (status, body) == (200, replacement)
    failed = sse([*chunks, {"error": {"message": "cancelled"}}])
    assert run_guard(request, [(200, failed)]) == ([request], 200, failed)
