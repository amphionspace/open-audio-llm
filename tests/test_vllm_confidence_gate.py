import asyncio
import json

import pytest

from open_audio_llm.integrations.vllm import confidence_gate as gate

AUDIO = [{"role": "user", "content": [{"type": "input_audio", "input_audio": {"data": "UklGRg==", "format": "wav"}}]}]
HEADER = ["language", " Chinese", "<asr_text>"]


def completion(tokens, logprobs, finish="stop", prompt_logprobs=None):
    content = "".join(t for t in tokens if t not in gate.STOP_TOKENS)
    return {
        "id": "chatcmpl-1", "object": "chat.completion", "created": 1, "model": "asr",
        "choices": [{"index": 0, "message": {"role": "assistant", "content": content}, "finish_reason": finish,
                     "logprobs": {"content": [{"token": t, "logprob": lp, "bytes": None, "top_logprobs": []}
                                              for t, lp in zip(tokens, logprobs)]}}],
        "usage": {"prompt_tokens": 50, "completion_tokens": len(tokens), "total_tokens": 50 + len(tokens)},
        "prompt_logprobs": prompt_logprobs,
    }


class FakeVLLM:
    """Records the request body it receives and answers with a canned response."""

    def __init__(self, response, status=200):
        self.response, self.status, self.bodies = response, status, []

    async def __call__(self, scope, receive, send):
        message = await receive()
        self.bodies.append(message["body"])
        body = json.dumps(self.response).encode()
        await send({"type": "http.response.start", "status": self.status,
                    "headers": [(b"content-type", b"application/json"), (b"content-length", str(len(body)).encode())]})
        await send({"type": "http.response.body", "body": body})


def run(app, request, path=gate.PATH, method="POST", root_path=""):
    sent = []

    async def receive():
        return {"type": "http.request", "body": json.dumps(request).encode(), "more_body": False}

    async def send(message):
        sent.append(message)

    asyncio.run(app({"type": "http", "method": method, "path": path, "root_path": root_path}, receive, send))
    start = next(m for m in sent if m["type"] == "http.response.start")
    body = b"".join(m.get("body", b"") for m in sent if m["type"] == "http.response.body")
    return start["status"], dict(start["headers"]), body


def events(body):
    lines = [l[len("data: "):] for l in body.decode().split("\n\n") if l]
    assert lines[-1] == "[DONE]"
    return [json.loads(l) for l in lines[:-1]]


@pytest.fixture
def threshold(monkeypatch):
    monkeypatch.setenv(gate.THRESHOLD_ENV, "-0.8")


def test_threshold_is_required(monkeypatch):
    monkeypatch.delenv(gate.THRESHOLD_ENV, raising=False)
    with pytest.raises(RuntimeError, match=gate.THRESHOLD_ENV):
        gate.ConfidenceGate(FakeVLLM({}))


@pytest.mark.parametrize("value", ["nan", "inf", "-inf"])
def test_threshold_must_be_finite(monkeypatch, value):
    monkeypatch.setenv(gate.THRESHOLD_ENV, value)
    with pytest.raises(ValueError, match=gate.THRESHOLD_ENV):
        gate.ConfidenceGate(FakeVLLM({}))


def test_confident_answer_passes_unchanged_without_logprobs(threshold):
    fake = FakeVLLM(completion(HEADER + ["我", "叫", "张三", "<|im_end|>"], [0, 0, 0, -0.1, -0.05, -0.2, -0.3]))
    status, headers, body = run(gate.ConfidenceGate(fake), {"model": "asr", "messages": AUDIO, "temperature": 0})
    upstream = json.loads(fake.bodies[0])
    assert (upstream["stream"], upstream["logprobs"], upstream["top_logprobs"]) == (False, True, 0)
    assert "prompt_logprobs" not in upstream
    response = json.loads(body)
    assert response["choices"][0]["message"]["content"] == "language Chinese<asr_text>我叫张三"
    assert response["choices"][0]["logprobs"] is None and "prompt_logprobs" not in response
    assert response["amphion_confidence"]["rejected"] is False
    assert response["amphion_confidence"]["head_tokens"] == 3
    assert headers[b"content-length"] == str(len(body)).encode()


def test_unconfident_head_becomes_no_speech(threshold):
    fake = FakeVLLM(completion(HEADER + ["他", "现在", "主要", "<|im_end|>"], [0, 0, 0, -1.5, -1.2, -2.0, -0.1]))
    _, _, body = run(gate.ConfidenceGate(fake), {"model": "asr", "messages": AUDIO})
    response = json.loads(body)
    choice = response["choices"][0]
    assert (choice["message"]["content"], choice["finish_reason"]) == (gate.NO_SPEECH, "stop")
    assert response["amphion_confidence"]["rule"] == "head"
    assert response["amphion_confidence"]["score"] == pytest.approx(-1.5667, abs=1e-4)


@pytest.mark.parametrize("part", [
    {"type": "audio_embeds", "audio_embeds": "frames"},
    {"type": "audio_url", "audio_url": {"url": "file:///sample.wav"}},
    {"audio_url": "file:///sample.wav"},
    {"audio_embeds": None, "uuid": "cached"},
    {"input_audio": {"data": "UklGRg==", "format": "wav"}},
])
def test_vllm_audio_parts_share_confidence_gate(threshold, part):
    fake = FakeVLLM(completion(HEADER + ["字"], [0, 0, 0, -1.5]))
    messages = [{"role": "user", "content": [part]}]
    _, _, body = run(gate.ConfidenceGate(fake), {"messages": messages, "n": None, "stream": True})
    upstream = json.loads(fake.bodies[0])
    assert upstream["messages"] == messages
    assert upstream["logprobs"] and not upstream["stream"]
    chunks = events(body)
    assert chunks[-1]["amphion_confidence"]["rejected"]
    assert chunks[1]["choices"][0]["delta"]["content"] == gate.NO_SPEECH


def test_head_window_ignores_later_confident_loop(threshold):
    tokens = HEADER + ["那", "我", "就"] * 4 + ["对"] * 200
    logprobs = [0, 0, 0] + [-1.6] * 12 + [-0.01] * 200  # head mean (12 x -1.6 + 4 x -0.01) / 16 = -1.2
    _, _, body = run(gate.ConfidenceGate(FakeVLLM(completion(tokens, logprobs, finish="length"))), {"model": "asr", "messages": AUDIO})
    report = json.loads(body)["amphion_confidence"]
    assert report["rejected"] and report["rule"] == "head" and report["head_tokens"] == gate.HEAD_TOKENS


@pytest.mark.parametrize("finish", ["abort", "error"])
@pytest.mark.parametrize("stream", [False, True])
def test_interrupted_transcripts_do_not_become_successful_rejections(threshold, finish, stream):
    upstream = completion(HEADER + ["未完"], [0, 0, 0, -2.0], finish=finish)
    _, _, body = run(gate.ConfidenceGate(FakeVLLM(upstream)), {"messages": AUDIO, "stream": stream})
    responses = events(body) if stream else [json.loads(body)]
    choices = [response["choices"][0] for response in responses]
    assert choices[-1]["finish_reason"] == finish
    assert all(not choice.get("logprobs") for choice in choices)
    assert "".join((choice.get("message") or choice["delta"]).get("content", "") for choice in choices) == (
        "language Chinese<asr_text>未完"
    )
    report = responses[-1]["amphion_confidence"]
    assert not report["rejected"] and report["score"] is None and report["head_tokens"] == 0


def test_confident_loop_at_token_limit_is_rejected(threshold):
    tokens = HEADER + ["对"] * 120
    _, _, body = run(gate.ConfidenceGate(FakeVLLM(completion(tokens, [0, 0, 0] + [-0.05] * 120, finish="length"))),
                     {"model": "asr", "messages": AUDIO})
    response = json.loads(body)
    assert response["amphion_confidence"]["rule"] == "loop"
    assert response["choices"][0]["finish_reason"] == "stop"


def test_confident_repeat_that_stops_is_kept(threshold):
    tokens = HEADER + ["对"] * 10 + ["<|im_end|>"]
    _, _, body = run(gate.ConfidenceGate(FakeVLLM(completion(tokens, [0, 0, 0] + [-0.05] * 11))), {"model": "asr", "messages": AUDIO})
    assert json.loads(body)["amphion_confidence"]["rejected"] is False


def test_empty_answer_is_left_alone(threshold):
    tokens = ["language", " None", "<asr_text>", "<|im_end|>"]
    _, _, body = run(gate.ConfidenceGate(FakeVLLM(completion(tokens, [-0.3, -0.2, 0, -0.01]))), {"model": "asr", "messages": AUDIO})
    response = json.loads(body)
    assert response["choices"][0]["message"]["content"] == gate.NO_SPEECH
    assert response["amphion_confidence"] == {"threshold": -0.8, "head_tokens": 0, "prefix": False, "score": None,
                                              "rule": None, "rejected": False}


def test_streaming_client_gets_equivalent_chunks_and_usage(threshold):
    fake = FakeVLLM(completion(HEADER + ["他", "现在", "<|im_end|>"], [0, 0, 0, -2.0, -2.0, -0.1]))
    status, headers, body = run(gate.ConfidenceGate(fake), {"model": "asr", "messages": AUDIO, "stream": True,
                                                         "stream_options": {"include_usage": True}})
    upstream = json.loads(fake.bodies[0])
    assert upstream["stream"] is False and "stream_options" not in upstream
    assert headers[b"content-type"].startswith(b"text/event-stream")
    chunks = events(body)
    assert chunks[0]["choices"][0]["delta"]["role"] == "assistant"
    assert "".join(c["choices"][0]["delta"].get("content", "") for c in chunks if c["choices"]) == gate.NO_SPEECH
    assert [c["choices"][0]["finish_reason"] for c in chunks if c["choices"]][-1] == "stop"
    assert chunks[-1]["choices"] == [] and chunks[-1]["usage"]["completion_tokens"] == 6
    assert chunks[-2]["amphion_confidence"]["rejected"] is True


@pytest.mark.parametrize("add_generation_prompt, role", [(True, "transcriber"), (False, "user")])
def test_stream_preserves_the_upstream_role(threshold, add_generation_prompt, role):
    upstream = completion(HEADER + ["字"], [0, 0, 0, -0.1])
    upstream["choices"][0]["message"]["role"] = role
    request = {"messages": AUDIO, "stream": True, "add_generation_prompt": add_generation_prompt}
    _, _, body = run(gate.ConfidenceGate(FakeVLLM(upstream)), request)
    assert events(body)[0]["choices"][0]["delta"] == {"role": role, "content": ""}


def test_stream_preserves_separate_reasoning_before_transcript(threshold):
    upstream = completion(HEADER + ["字"], [0, 0, 0, -0.1])
    upstream["choices"][0]["message"]["reasoning"] = "说明"
    _, _, body = run(gate.ConfidenceGate(FakeVLLM(upstream)), {"messages": AUDIO, "stream": True})
    deltas = [chunk["choices"][0]["delta"] for chunk in events(body)]
    assert deltas[1:] == [{"reasoning": "说明"}, {"content": "language Chinese<asr_text>字"}, {}]


@pytest.mark.parametrize("stream", [False, True])
def test_rejection_discards_original_generation_metadata(threshold, stream):
    upstream = completion(HEADER + ["字"], [0, 0, 0, -2.0])
    upstream["choices"][0]["message"]["reasoning"] = "discarded explanation"
    upstream["prompt_token_ids"] = [1, 2]
    upstream["choices"][0].update(token_ids=[3, 4, 5, 6], stop_reason=7, routed_experts="AA==")
    request = {"model": "asr", "messages": AUDIO, "return_token_ids": True, "stream": stream}
    _, _, body = run(gate.ConfidenceGate(FakeVLLM(upstream)), request)
    responses = events(body) if stream else [json.loads(body)]
    assert responses[0]["prompt_token_ids"] == [1, 2]
    assert responses[-1]["amphion_confidence"]["rejected"]
    for response in responses:
        choice = response["choices"][0]
        assert choice.get("token_ids") is None
        assert choice.get("stop_reason") is None
        assert choice.get("routed_experts") is None
        assert "reasoning" not in (choice.get("message") or choice.get("delta") or {})


@pytest.mark.parametrize("tokens", [HEADER + ["字"], ["<|im_end|>"]])
def test_streaming_preserves_requested_token_ids_once(threshold, tokens):
    upstream = completion(tokens, [-0.1] * len(tokens))
    upstream["prompt_token_ids"] = [1, 2]
    generated = list(range(3, 3 + len(tokens)))
    upstream["choices"][0].update(token_ids=generated, stop_reason=7)
    request = {"model": "asr", "messages": AUDIO, "return_token_ids": True, "stream": True}
    _, _, body = run(gate.ConfidenceGate(FakeVLLM(upstream)), request)
    chunks = events(body)
    assert chunks[0]["prompt_token_ids"] == [1, 2]
    assert all("prompt_token_ids" not in chunk for chunk in chunks[1:])
    choices = [chunk["choices"][0] for chunk in chunks]
    assert [choice["token_ids"] for choice in choices if "token_ids" in choice] == [generated]
    assert choices[-1]["stop_reason"] == 7


@pytest.mark.parametrize("include_usage", [False, True])
def test_streaming_preserves_vllm_metadata_on_the_expected_chunks(threshold, include_usage):
    upstream = completion(HEADER + ["字"], [0, 0, 0, -0.1])
    upstream.update(prompt_text="<audio>", system_fingerprint="fp_asr", metrics={"queue_time_ms": 1.5})
    request = {"messages": AUDIO, "stream": True, "return_prompt_text": True,
               "stream_options": {"include_usage": include_usage}}
    _, _, body = run(gate.ConfidenceGate(FakeVLLM(upstream)), request)
    chunks = events(body)
    assert chunks[0]["prompt_text"] == upstream["prompt_text"]
    assert all("prompt_text" not in chunk for chunk in chunks[1:])
    assert all("system_fingerprint" not in chunk and "metrics" not in chunk for chunk in chunks[:-1])
    assert chunks[-1]["system_fingerprint"] == upstream["system_fingerprint"]
    if include_usage:
        assert chunks[-1]["choices"] == [] and chunks[-1]["metrics"] == upstream["metrics"]
    else:
        assert chunks[-1]["choices"][0]["finish_reason"] == "stop" and "metrics" not in chunks[-1]


def test_streaming_keeps_requested_logprobs_for_an_empty_completion(threshold):
    upstream = completion(["<|im_end|>"], [-0.1])
    request = {"messages": AUDIO, "stream": True, "logprobs": True}
    _, _, body = run(gate.ConfidenceGate(FakeVLLM(upstream)), request)
    choices = [chunk["choices"][0] for chunk in events(body)]
    assert [choice["logprobs"] for choice in choices if choice.get("logprobs")] == [upstream["choices"][0]["logprobs"]]


@pytest.mark.parametrize("content", [
    "language Chinese<asr_text>那可以",
    [{"type": "text", "text": "language Chinese<asr_text>那可以"}],
])
def test_prefix_continuation_scores_the_forced_prefix(threshold, content):
    request = {"model": "asr", "messages": AUDIO + [{"role": "assistant", "content": content}],
               "continue_final_message": True, "add_generation_prompt": False}
    prompt = [None, {"9": {"logprob": -0.5, "rank": 1, "decoded_token": "<|im_start|>"}},
              {"151704": {"logprob": -0.1, "rank": 1, "decoded_token": "<asr_text>"}},
              {"1": {"logprob": -2.0, "rank": 3, "decoded_token": "那"}},
              {"2": {"logprob": -1.8, "rank": 2, "decoded_token": "可以"}}]
    fake = FakeVLLM(completion(["报", "个", "志愿", "<|im_end|>"], [-0.9, -0.4, -0.6, -0.1], prompt_logprobs=prompt))
    _, _, body = run(gate.ConfidenceGate(fake), request)
    assert json.loads(fake.bodies[0])["prompt_logprobs"] == 0
    response = json.loads(body)
    report = response["amphion_confidence"]
    assert report["prefix"] and report["head_tokens"] == 5 and report["score"] == pytest.approx(-1.14)
    assert response["choices"][0]["message"]["content"] == "" and report["rejected"]
    assert "prompt_logprobs" not in response


def test_unmarked_prompt_never_scores_system_tokens(threshold):
    request = {"messages": AUDIO + [{"role": "assistant", "content": "language Chinese<asr_text>测试"}],
               "continue_final_message": True, "add_generation_prompt": False}
    prompt = [None, {"9": {"logprob": -6.0, "decoded_token": "<|im_start|>"}}]
    fake = FakeVLLM(completion(["中"], [-0.1], prompt_logprobs=prompt))
    _, _, body = run(gate.ConfidenceGate(fake), request)
    report = json.loads(body)["amphion_confidence"]
    assert report["head_tokens"] == 1 and report["score"] == -0.1
    assert not report["rejected"]


def test_echoed_header_is_not_transcribed_speech(threshold):
    header = "language Chinese<asr_text>"
    request = {"messages": AUDIO + [{"role": "assistant", "content": header}],
               "continue_final_message": True, "add_generation_prompt": False, "echo": True}
    response = completion(["。"], [-2.0])
    response["choices"][0]["message"]["content"] = header + "。"
    _, _, body = run(gate.ConfidenceGate(FakeVLLM(response)), request)
    result = json.loads(body)
    assert result["amphion_confidence"]["score"] is None
    assert result["choices"][0]["message"]["content"] == header + "。"


@pytest.mark.parametrize("token_logprob, rejected", [(-1.3, True), (-0.1, False)])
def test_numbered_tokens_use_decoded_bytes_for_asr_markers(threshold, token_logprob, rejected):
    upstream = completion(HEADER + ["字", "<|im_end|>"], [0, 0, 0, token_logprob, -0.01])
    logprobs = upstream["choices"][0]["logprobs"]
    for index, entry in enumerate(logprobs["content"]):
        entry["bytes"] = list(entry["token"].encode())
        entry["token"] = f"token_id:{index}"
    request = {"model": "asr", "messages": AUDIO, "logprobs": True, "return_tokens_as_token_ids": True}
    _, _, body = run(gate.ConfidenceGate(FakeVLLM(upstream)), request)
    response = json.loads(body)
    report = response["amphion_confidence"]
    assert report["head_tokens"] == 1
    assert report["rejected"] is rejected
    assert response["choices"][0]["logprobs"] == (None if rejected else logprobs)


def test_client_logprobs_are_kept_when_passed(threshold):
    tokens = HEADER + ["好", "<|im_end|>"]
    _, _, body = run(gate.ConfidenceGate(FakeVLLM(completion(tokens, [0, 0, 0, -0.1, -0.1]))),
                     {"model": "asr", "messages": AUDIO, "logprobs": True, "top_logprobs": 2})
    assert len(json.loads(body)["choices"][0]["logprobs"]["content"]) == 5


@pytest.mark.parametrize("prefix, expected", [("/speech", True), ("", True), ("/speech2", False)])
def test_mounted_chat_route_uses_only_the_configured_prefix(threshold, prefix, expected):
    fake = FakeVLLM(completion(HEADER + ["好"], [0, 0, 0, -2]))
    _, _, body = run(gate.ConfidenceGate(fake), {"messages": AUDIO}, path=prefix + gate.PATH, root_path="/speech")
    assert ("amphion_confidence" in json.loads(body)) == expected
    assert ("logprobs" in json.loads(fake.bodies[0])) == expected


def test_requests_without_audio_and_other_routes_pass_through(threshold):
    fake = FakeVLLM({"data": []})
    request = {"model": "asr", "messages": [{"role": "user", "content": "hi"}]}
    _, _, body = run(gate.ConfidenceGate(fake), request)
    assert json.loads(fake.bodies[0]) == request and json.loads(body) == {"data": []}
    run(gate.ConfidenceGate(fake), {}, path="/v1/models", method="GET")
    assert len(fake.bodies) == 2


@pytest.mark.parametrize("options", [
    {"stream": True, "stream_options": "invalid"},
    {"stream": True, "stream_options": {"include_usage": "invalid"}},
    {"stream_options": {"include_usage": True}},
    {"stream": True, "prompt_logprobs": 1},
    {"stream": "false", "prompt_logprobs": 1},
    {"stream": "0", "prompt_logprobs": -1},
    {"top_logprobs": 2},
    {"logprob_token_ids": [1]},
])
def test_invalid_options_reach_vllm_validation_unchanged(threshold, options):
    request = {"messages": AUDIO, **options}
    fake = FakeVLLM({"error": {"message": "bad options"}}, status=400)
    status, _, body = run(gate.ConfidenceGate(fake), request)
    assert fake.bodies == [json.dumps(request).encode()]
    assert status == 400 and json.loads(body) == fake.response


@pytest.mark.parametrize("include_usage", [True, "false"])
def test_continuous_usage_follows_stream_options(threshold, include_usage):
    fake = FakeVLLM(completion(HEADER + ["好"], [0, 0, 0, -0.2]))
    options = {"include_usage": include_usage, "continuous_usage_stats": True}
    _, _, body = run(gate.ConfidenceGate(fake), {"messages": AUDIO, "stream": True, "stream_options": options})
    chunks = events(body)
    if include_usage is True:
        assert chunks[0]["usage"] == {"prompt_tokens": 50, "completion_tokens": 0, "total_tokens": 50}
        assert all(chunk["usage"] == fake.response["usage"] for chunk in chunks[1:])
        assert chunks[-1]["choices"] == []
    else:
        assert all("usage" not in chunk for chunk in chunks)


@pytest.mark.parametrize("count", ["1", "1.0", "01", "0_1"])
def test_single_candidate_strings_still_apply_confidence_checks(threshold, count):
    fake = FakeVLLM(completion(HEADER + ["好"], [0, 0, 0, -2]))
    request = {"messages": AUDIO, "n": count}
    _, _, body = run(gate.ConfidenceGate(fake), request)
    assert json.loads(fake.bodies[0])["n"] == count
    assert json.loads(body)["amphion_confidence"]["rejected"]


@pytest.mark.parametrize("count", [2, "2", "bad"])
def test_multiple_or_invalid_candidates_pass_through(threshold, count):
    request = {"messages": AUDIO, "n": count}
    fake = FakeVLLM({"choices": []})
    _, _, body = run(gate.ConfidenceGate(fake), request)
    assert fake.bodies == [json.dumps(request).encode()]
    assert json.loads(body) == fake.response


@pytest.mark.parametrize("continuation", [True, False])
def test_string_false_preserves_transcript_boundaries(threshold, continuation):
    prefix = {"role": "assistant", "content": "language Chinese<asr_text>前缀"}
    request = {"messages": [*AUDIO, prefix], "continue_final_message": str(continuation).lower(),
               "add_generation_prompt": False, "echo": "false"}
    fake = FakeVLLM(completion(["好"], [-2]) if continuation else completion(HEADER + ["好"], [0, 0, 0, -2]))
    _, _, body = run(gate.ConfidenceGate(fake), request)
    assert ("prompt_logprobs" in json.loads(fake.bodies[0])) == continuation
    response = json.loads(body)
    assert response["amphion_confidence"]["rejected"]
    assert response["choices"][0]["message"]["content"] == ("" if continuation else gate.NO_SPEECH)


@pytest.mark.parametrize("flag", ["false", "0"])
@pytest.mark.parametrize("options", [
    {}, {"stream_options": {"include_usage": True}}, {"top_logprobs": 1}, {"logprob_token_ids": [2]},
])
def test_string_false_does_not_enable_stream_or_expose_logprobs(threshold, flag, options):
    fake = FakeVLLM(completion(HEADER + ["好"], [0, 0, 0, -0.2]))
    request = {"messages": AUDIO, "stream": flag, "logprobs": flag, **options}
    _, _, body = run(gate.ConfidenceGate(fake), request)
    response = json.loads(body)
    assert not response["amphion_confidence"]["rejected"]
    assert response["choices"][0]["logprobs"] is None


@pytest.mark.parametrize("complete", [True, False])
def test_fragmented_audio_upload_respects_disconnect_and_body_length(threshold, complete):
    body = json.dumps({"messages": AUDIO, "stream": True}).encode()
    headers = [(b"content-length", str(len(body)).encode()), (b"x-request-id", b"abc")]
    scope = {"type": "http", "method": "POST", "path": gate.PATH, "headers": headers}
    messages = [{"type": "http.request", "body": body[:12], "more_body": True}]
    if complete:
        messages.append({"type": "http.request", "body": body[12:]})
    messages.append({"type": "http.disconnect"})
    sent = []

    async def receive():
        return messages.pop(0)

    async def send(message):
        sent.append(message)

    async def upstream(upstream_scope, receive, send):
        assert complete
        message = await receive()
        assert not message["more_body"]
        assert json.loads(message["body"])["messages"] == AUDIO
        expected = [(b"content-length", str(len(message["body"])).encode()), (b"x-request-id", b"abc")]
        assert upstream_scope["headers"] == expected
        assert (await receive())["type"] == "http.disconnect"
        await send({"type": "http.response.start", "status": 499})
        await send({"type": "http.response.body", "body": b""})

    asyncio.run(gate.ConfidenceGate(upstream)(scope, receive, send))
    assert not messages
    assert dict(scope["headers"])[b"content-length"] == str(len(body)).encode()
    assert bool(sent) == complete


def test_upstream_errors_are_forwarded(threshold):
    _, _, body = run(gate.ConfidenceGate(FakeVLLM({"error": {"message": "bad audio"}}, status=400)),
                     {"model": "asr", "messages": AUDIO, "stream": True})
    assert json.loads(body) == {"error": {"message": "bad audio"}}
