"""Vetch against the real OpenAI and Anthropic SDKs, over a mock HTTP transport.

Mocked clients hide exactly the things that break users: how the SDK decorates
its methods, what its stream objects expose, and which helpers bypass ``create``.
Every test here runs the SDK's own code and only replaces the network.

Locally these are skipped when an SDK is not installed. CI sets
``VETCH_REQUIRE_PROVIDER_SDKS=1``, which turns a missing SDK into a failure.
"""

from __future__ import annotations

import asyncio
import gc
import importlib
import json
import os
import time
from collections.abc import Iterator
from typing import Any

import pytest

import vetch
import vetch.calculation
from vetch._streams import drain_abandoned_streams
from vetch.emitter import BufferedEmitter, set_test_emitter


def _sdk(name: str) -> Any:
    if os.environ.get("VETCH_REQUIRE_PROVIDER_SDKS") == "1":
        return importlib.import_module(name)
    return pytest.importorskip(name)


openai = _sdk("openai")
anthropic = _sdk("anthropic")


def _httpx_of(sdk: Any) -> Any:
    """The HTTP library this SDK version is built on: anthropic 2.x uses httpx2."""
    roots = [cls.__module__.partition(".")[0] for cls in sdk.DefaultHttpxClient.__mro__]
    return importlib.import_module(next(r for r in roots if r in ("httpx", "httpx2")))


def _httpx_behind(request: Any) -> Any:
    return importlib.import_module(type(request).__module__.partition(".")[0])


GPT = "gpt-4o"
CLAUDE = "claude-sonnet-4-5"
MESSAGES: list[Any] = [{"role": "user", "content": "hi"}]
SPECIAL = ["The token ", "<|endoftext|>", " ends a document. " + "x" * 120]


# --- fake servers ------------------------------------------------------------


def _sse(events: list[dict[str, Any]], *, named: bool) -> bytes:
    lines = []
    for event in events:
        if named:
            lines.append(f"event: {event['type']}\n")
        lines.append(f"data: {json.dumps(event)}\n\n")
    if not named:
        lines.append("data: [DONE]\n\n")
    return "".join(lines).encode()


class Server:
    """Answers like the provider would, and remembers what it was asked."""

    def __init__(
        self,
        text: list[str] | None = None,
        usage: dict[str, Any] | None = None,
        delay: float = 0,
    ) -> None:
        self.text = text or ["Hello", " world"]
        self.usage = usage or {}
        self.delay = delay
        self.requests: list[dict[str, Any]] = []
        self.closed = False

    def __call__(self, request: Any) -> Any:
        time.sleep(self.delay)
        body = json.loads(request.content)
        self.requests.append(body)
        answer = self._anthropic if "anthropic" in request.url.host else self._openai
        payload = answer(body)
        httpx = _httpx_behind(request)
        if isinstance(payload, dict):
            return httpx.Response(200, json=payload)
        server = self

        class Body(httpx.SyncByteStream, httpx.AsyncByteStream):  # type: ignore[misc, name-defined]
            def __iter__(self) -> Iterator[bytes]:
                yield payload

            async def __aiter__(self) -> Any:
                yield payload

            def close(self) -> None:
                server.closed = True

            async def aclose(self) -> None:
                server.closed = True

        return httpx.Response(
            200, stream=Body(), headers={"content-type": "text/event-stream"}
        )

    def _openai(self, body: dict[str, Any]) -> Any:
        usage = {"prompt_tokens": 1000, "completion_tokens": 500, "total_tokens": 1500}
        usage.update(self.usage)
        base = {"id": "x", "created": 1, "model": body["model"]}
        if not body.get("stream"):
            message = {"role": "assistant", "content": "".join(self.text)}
            return {
                **base,
                "object": "chat.completion",
                "choices": [{"index": 0, "finish_reason": "stop", "message": message}],
                "usage": usage,
            }
        chunk = {**base, "object": "chat.completion.chunk"}
        events = [
            {**chunk, "choices": [{"index": 0, "delta": {"content": t}, "finish_reason": None}]}
            for t in self.text
        ]
        # As the real API does: a final chunk with no choices, only if requested.
        if (body.get("stream_options") or {}).get("include_usage"):
            events.append({**chunk, "choices": [], "usage": usage})
        return _sse(events, named=False)

    def _anthropic(self, body: dict[str, Any]) -> Any:
        usage = {"input_tokens": 1000, "output_tokens": 500, **self.usage}
        message = {
            "id": "m",
            "type": "message",
            "role": "assistant",
            "model": body["model"],
            "content": [{"type": "text", "text": "".join(self.text)}],
            "stop_reason": "end_turn",
            "stop_sequence": None,
            "usage": usage,
        }
        if not body.get("stream"):
            return message
        start = {
            **message,
            "content": [],
            "stop_reason": None,
            "usage": {**usage, "output_tokens": 1},
        }
        block = {"type": "text", "text": ""}
        events: list[dict[str, Any]] = [
            {"type": "message_start", "message": start},
            {"type": "content_block_start", "index": 0, "content_block": block},
        ]
        for t in self.text:
            delta = {"type": "text_delta", "text": t}
            events.append({"type": "content_block_delta", "index": 0, "delta": delta})
        done = {"stop_reason": "end_turn", "stop_sequence": None}
        events += [
            {"type": "content_block_stop", "index": 0},
            # output_tokens is cumulative: two reports are not to be added up.
            {"type": "message_delta", "delta": done, "usage": {"output_tokens": 300}},
            {"type": "message_delta", "delta": done, "usage": {"output_tokens": 500}},
            {"type": "message_stop"},
        ]
        return _sse(events, named=True)


def _client(module: Any, name: str, server: Server) -> Any:
    httpx = _httpx_of(module)
    http = httpx.AsyncClient if name.startswith("Async") else httpx.Client
    return getattr(module, name)(
        api_key="test", max_retries=0, http_client=http(transport=httpx.MockTransport(server))
    )


def oai(server: Server) -> Any:
    return _client(openai, "OpenAI", server)


def aoai(server: Server) -> Any:
    return _client(openai, "AsyncOpenAI", server)


def ant(server: Server) -> Any:
    return _client(anthropic, "Anthropic", server)


def aant(server: Server) -> Any:
    return _client(anthropic, "AsyncAnthropic", server)


def chat(client: Any, **kwargs: Any) -> Any:
    return client.chat.completions.create(model=GPT, messages=MESSAGES, **kwargs)


def message(client: Any, **kwargs: Any) -> Any:
    return client.messages.create(model=CLAUDE, max_tokens=100, messages=MESSAGES, **kwargs)


@pytest.fixture
def emitter() -> Iterator[BufferedEmitter]:
    """instrument() mode, with events captured."""
    buffer = BufferedEmitter()
    set_test_emitter(buffer)
    vetch.instrument(region="DE")
    yield buffer
    vetch.uninstrument()
    set_test_emitter(None)


def tokens(event: Any) -> tuple[int, int]:
    text = event["usage"]["text"]
    return text["input_tokens"], text["output_tokens"]


def only(emitter: BufferedEmitter) -> Any:
    drain_abandoned_streams()
    assert len(emitter.events) == 1, [e["model"] for e in emitter.events]
    return emitter.events[0]


def assert_metered(event: Any, model: str) -> None:
    assert event["model"] == model
    assert tokens(event) == (1000, 500)
    assert event["estimated_cost_usd"] > 0
    assert event["complete"] is True


# --- every entry point is metered, and returns what the SDK returns ------------


def test_openai_create(emitter: BufferedEmitter) -> None:
    assert chat(oai(Server())).choices[0].message.content == "Hello world"
    assert_metered(only(emitter), GPT)


def test_openai_async_create(emitter: BufferedEmitter) -> None:
    async def run() -> Any:
        return await chat(aoai(Server()))

    assert asyncio.run(run()).choices[0].message.content == "Hello world"
    assert_metered(only(emitter), GPT)


def test_openai_stream_with_the_loop_from_the_docs(emitter: BufferedEmitter) -> None:
    # Every chunk the host sees has choices, as it would without Vetch.
    text = [c.choices[0].delta.content for c in chat(oai(Server()), stream=True)]
    assert text == ["Hello", " world"]
    assert_metered(only(emitter), GPT)


def test_openai_async_stream(emitter: BufferedEmitter) -> None:
    async def run() -> list[Any]:
        stream = await chat(aoai(Server()), stream=True)
        return [c.choices[0].delta.content async for c in stream]

    assert asyncio.run(run()) == ["Hello", " world"]
    assert_metered(only(emitter), GPT)


def test_openai_usage_chunk_is_delivered_when_the_caller_asked(
    emitter: BufferedEmitter,
) -> None:
    options = {"include_usage": True}
    chunks = list(chat(oai(Server()), stream=True, stream_options=options))
    assert chunks[-1].usage.total_tokens == 1500
    assert_metered(only(emitter), GPT)


def test_openai_stream_options_are_respected_and_not_mutated(
    emitter: BufferedEmitter,
) -> None:
    server = Server()
    options = {"include_usage": False}
    assert len(list(chat(oai(server), stream=True, stream_options=options))) == 2
    assert options == {"include_usage": False}
    assert server.requests[0]["stream_options"] == {"include_usage": False}

    shared: dict[str, Any] = {}
    list(chat(oai(server), stream=True, stream_options=shared))
    list(chat(oai(server), stream=True, stream_options=None))
    assert shared == {}
    assert len(emitter.events) == 3


def test_openai_stream_helper(emitter: BufferedEmitter) -> None:
    with oai(Server()).chat.completions.stream(model=GPT, messages=MESSAGES) as stream:
        final = stream.get_final_completion()
    assert final.choices[0].message.content == "Hello world"
    assert_metered(only(emitter), GPT)


def test_openai_parse(emitter: BufferedEmitter) -> None:
    result = oai(Server()).chat.completions.parse(model=GPT, messages=MESSAGES)
    assert result.choices[0].message.content == "Hello world"
    assert_metered(only(emitter), GPT)


def test_openai_async_parse(emitter: BufferedEmitter) -> None:
    async def run() -> Any:
        return await aoai(Server()).chat.completions.parse(model=GPT, messages=MESSAGES)

    asyncio.run(run())
    assert_metered(only(emitter), GPT)


def test_openai_raw_response(emitter: BufferedEmitter) -> None:
    raw = oai(Server()).chat.completions.with_raw_response.create(model=GPT, messages=MESSAGES)
    assert raw.headers["content-type"].startswith("application/json")
    assert raw.parse().usage.total_tokens == 1500
    assert raw.parse().usage.total_tokens == 1500
    assert_metered(only(emitter), GPT)


def test_openai_async_raw_response(emitter: BufferedEmitter) -> None:
    async def run() -> Any:
        completions = aoai(Server()).chat.completions
        raw = await completions.with_raw_response.create(model=GPT, messages=MESSAGES)
        return raw.parse()

    assert asyncio.run(run()).usage.total_tokens == 1500
    assert_metered(only(emitter), GPT)


def test_openai_raw_response_stream(emitter: BufferedEmitter) -> None:
    raw = oai(Server()).chat.completions.with_raw_response.create(
        model=GPT, messages=MESSAGES, stream=True
    )
    assert [c.choices[0].delta.content for c in raw.parse()] == ["Hello", " world"]
    assert_metered(only(emitter), GPT)


def test_openai_streaming_response(emitter: BufferedEmitter) -> None:
    completions = oai(Server()).chat.completions
    with completions.with_streaming_response.create(model=GPT, messages=MESSAGES) as raw:
        assert raw.parse().usage.total_tokens == 1500
    assert_metered(only(emitter), GPT)


def test_anthropic_create(emitter: BufferedEmitter) -> None:
    assert message(ant(Server())).content[0].text == "Hello world"
    assert_metered(only(emitter), CLAUDE)


def test_anthropic_async_create(emitter: BufferedEmitter) -> None:
    async def run() -> Any:
        return await message(aant(Server()))

    assert asyncio.run(run()).content[0].text == "Hello world"
    assert_metered(only(emitter), CLAUDE)


def test_anthropic_stream(emitter: BufferedEmitter) -> None:
    kinds = [event.type for event in message(ant(Server()), stream=True)]
    assert kinds[0] == "message_start"
    assert kinds[-1] == "message_stop"
    assert_metered(only(emitter), CLAUDE)


def test_anthropic_async_stream(emitter: BufferedEmitter) -> None:
    async def run() -> list[str]:
        return [event.type async for event in await message(aant(Server()), stream=True)]

    assert asyncio.run(run())[-1] == "message_stop"
    assert_metered(only(emitter), CLAUDE)


def test_anthropic_stream_helper(emitter: BufferedEmitter) -> None:
    client = ant(Server())
    with client.messages.stream(model=CLAUDE, max_tokens=100, messages=MESSAGES) as stream:
        assert "".join(stream.text_stream) == "Hello world"
        assert stream.get_final_message().usage.output_tokens == 500
    event = only(emitter)
    assert_metered(event, CLAUDE)
    assert event["is_stream"] is True


def test_anthropic_async_stream_helper(emitter: BufferedEmitter) -> None:
    async def run() -> str:
        client = aant(Server())
        async with client.messages.stream(
            model=CLAUDE, max_tokens=100, messages=MESSAGES
        ) as stream:
            return "".join([text async for text in stream.text_stream])

    assert asyncio.run(run()) == "Hello world"
    assert_metered(only(emitter), CLAUDE)


def test_anthropic_raw_response(emitter: BufferedEmitter) -> None:
    raw = ant(Server()).messages.with_raw_response.create(
        model=CLAUDE, max_tokens=100, messages=MESSAGES
    )
    assert raw.parse().usage.output_tokens == 500
    assert_metered(only(emitter), CLAUDE)


# --- fail-open ----------------------------------------------------------------


@pytest.mark.parametrize("make,call", [(oai, chat), (ant, message)])
def test_a_metering_error_never_reaches_the_host(
    make: Any, call: Any, emitter: BufferedEmitter, monkeypatch: pytest.MonkeyPatch
) -> None:
    def boom(*args: Any, **kwargs: Any) -> Any:
        raise TypeError("vetch bug")

    for provider in ("openai", "anthropic"):
        monkeypatch.setattr(f"vetch.providers.{provider}.extract_usage", boom)
        monkeypatch.setattr(f"vetch.providers.{provider}.StreamWrapper._process_chunk", boom)
    assert call(make(Server())).id
    assert len(list(call(make(Server()), stream=True))) >= 2


@pytest.mark.parametrize("make,call", [(oai, chat), (ant, message)])
def test_special_token_text_does_not_break_the_stream(
    make: Any, call: Any, emitter: BufferedEmitter
) -> None:
    pytest.importorskip("tiktoken")
    assert len(list(call(make(Server(text=SPECIAL)), stream=True))) >= 3
    assert only(emitter)["complete"] is True


@pytest.mark.parametrize("make,call", [(oai, chat), (ant, message)])
def test_unreachable_tokenizer_download_does_not_break_the_stream(
    make: Any, call: Any, emitter: BufferedEmitter, monkeypatch: pytest.MonkeyPatch
) -> None:
    tiktoken = pytest.importorskip("tiktoken")
    attempts = []

    def blocked(*args: Any, **kwargs: Any) -> Any:
        attempts.append(1)
        raise ConnectionError("network blocked")

    monkeypatch.setattr(tiktoken, "encoding_for_model", blocked)
    monkeypatch.setattr(tiktoken, "get_encoding", blocked)
    monkeypatch.setattr(vetch.calculation, "_TIKTOKEN_AVAILABLE", None)
    for _ in range(3):
        assert len(list(call(make(Server()), stream=True))) >= 2
    assert len(attempts) == 1, "a failed download must not be retried on every stream"
    assert len(emitter.events) == 3


@pytest.mark.parametrize("make,call", [(oai, chat), (ant, message)])
def test_provider_errors_pass_through_and_are_recorded(
    make: Any, call: Any, emitter: BufferedEmitter
) -> None:
    class Broken(Server):
        def __call__(self, request: Any) -> Any:
            return _httpx_behind(request).Response(400, json={"error": {"message": "no"}})

    with pytest.raises((openai.BadRequestError, anthropic.BadRequestError)):
        call(make(Broken()))
    assert only(emitter)["error_type"] == "BadRequestError"


@pytest.mark.parametrize("make,call", [(oai, chat), (ant, message)])
def test_clients_keep_working_after_uninstrument(make: Any, call: Any) -> None:
    vetch.instrument(region="DE")
    client = make(Server())
    vetch.uninstrument()
    assert call(client).id
    assert len(list(call(client, stream=True))) >= 2


@pytest.mark.parametrize(
    "module,name,make,call",
    [(openai, "OpenAI", oai, chat), (anthropic, "Anthropic", ant, message)],
)
def test_repeated_instrumentation_does_not_recurse(
    module: Any, name: str, make: Any, call: Any
) -> None:
    import inspect

    cls = getattr(module, name)
    original, signature = cls.__init__, inspect.signature(cls)
    provider = importlib.import_module(f"vetch.providers.{name.lower()}")
    instrument = getattr(provider, f"instrument_{name.lower()}_module")
    uninstrument = getattr(provider, f"uninstrument_{name.lower()}_module")
    for _ in range(3):
        assert instrument()
        # The flag is cleared without restoring __init__ if uninstrument() runs while
        # the SDK is out of sys.modules. The next instrument() finds its own patch.
        provider._module_instrumented = False
        assert instrument()
        assert call(make(Server())).id
        assert inspect.signature(cls) == signature
        assert uninstrument()
    assert cls.__init__ is original


# --- streams that end early -----------------------------------------------------


@pytest.mark.parametrize("make,call", [(oai, chat), (ant, message)])
def test_stream_exposes_the_sdk_stream(
    make: Any, call: Any, emitter: BufferedEmitter
) -> None:
    server = Server()
    stream = call(make(server), stream=True)
    assert stream.response.status_code == 200
    next(iter(stream))
    stream.close()
    assert server.closed
    assert only(emitter)["complete"] is False


@pytest.mark.parametrize("make,call", [(aoai, chat), (aant, message)])
def test_async_stream_is_closed_on_early_exit(
    make: Any, call: Any, emitter: BufferedEmitter
) -> None:
    server = Server()

    async def run() -> None:
        async with await call(make(server), stream=True) as stream:
            async for _ in stream:
                break

    asyncio.run(run())
    assert server.closed
    assert only(emitter)["complete"] is False


@pytest.mark.parametrize(
    "make,call,model", [(oai, chat, GPT), (ant, message, CLAUDE)]
)
def test_break_is_recorded_in_instrument_mode(
    make: Any, call: Any, model: str, emitter: BufferedEmitter
) -> None:
    def read_some() -> None:
        for i, _ in enumerate(call(make(Server(text=["word "] * 100)), stream=True)):
            if i == 50:
                break

    read_some()
    gc.collect()
    event = only(emitter)
    assert event["model"] == model
    assert event["complete"] is False
    assert event["usage_estimated"] is True
    assert tokens(event)[1] > 20
    assert any("before the provider finished" in w for w in event["vetch_warnings"])


@pytest.mark.parametrize("make,call", [(oai, chat), (ant, message)])
def test_break_is_recorded_when_its_wrap_closes(
    make: Any, call: Any, emitter: BufferedEmitter
) -> None:
    with vetch.wrap(tags={"team": "a"}) as ctx:
        stream = call(make(Server(text=["word "] * 100)), stream=True)
        for i, _ in enumerate(stream):
            if i == 50:
                break
    assert ctx.call_count == 1
    assert only(emitter)["tags"] == {"team": "a"}
    del stream
    gc.collect()
    only(emitter)  # Not recorded a second time.


def test_abandoned_streams_do_not_pile_up(emitter: BufferedEmitter) -> None:
    from vetch._streams import _abandoned

    client = oai(Server())
    for _ in range(20):
        for _chunk in chat(client, stream=True):
            break
    gc.collect()
    assert _abandoned.qsize() <= 1
    assert len(emitter.events) >= 19


def test_break_belongs_to_its_session(emitter: BufferedEmitter) -> None:
    with vetch.Session() as session:
        for _ in chat(oai(Server()), stream=True):
            break
        gc.collect()
    assert session.call_count == 1


def test_a_stream_handed_out_of_wrap_is_recorded_in_full(emitter: BufferedEmitter) -> None:
    with vetch.wrap():
        stream = chat(oai(Server()), stream=True)
    assert len(list(stream)) == 2
    assert_metered(only(emitter), GPT)


# --- what is recorded -------------------------------------------------------------


@pytest.mark.parametrize("make,call", [(oai, chat), (ant, message)])
def test_latency_covers_the_call(make: Any, call: Any, emitter: BufferedEmitter) -> None:
    call(make(Server(delay=0.2)))
    list(call(make(Server(delay=0.2)), stream=True))
    with vetch.wrap():
        call(make(Server(delay=0.2)))
        time.sleep(0.5)  # Host work, not latency.
    latencies = [event["latency_ms"] for event in emitter.events]
    assert len(latencies) == 3
    assert all(200 <= ms < 500 for ms in latencies), latencies


def test_each_call_in_a_wrap_gets_an_event(emitter: BufferedEmitter) -> None:
    client, claude = oai(Server()), ant(Server())
    with vetch.wrap(tags={"team": "a"}) as ctx:
        for _ in range(3):
            chat(client)
        message(claude)
    assert [e["model"] for e in emitter.events] == [GPT, GPT, GPT, CLAUDE]
    assert all(e["tags"] == {"team": "a"} for e in emitter.events)
    assert ctx.event == emitter.events[-1]
    assert ctx.call_count == 4
    assert ctx.total_cost_usd == pytest.approx(
        sum(e["estimated_cost_usd"] for e in emitter.events)
    )
    assert ctx.total_energy_wh == pytest.approx(
        sum(e["estimated_energy_wh"] for e in emitter.events)
    )


def test_concurrent_calls_in_a_wrap_each_get_an_event(emitter: BufferedEmitter) -> None:
    async def run() -> int:
        client = aoai(Server())
        async with vetch.awrap() as ctx:
            await asyncio.gather(*(chat(client) for _ in range(5)))
        return ctx.call_count

    assert asyncio.run(run()) == 5
    assert len(emitter.events) == 5


def test_openai_reasoning_is_split_out_of_streams_too(emitter: BufferedEmitter) -> None:
    usage = {"completion_tokens_details": {"reasoning_tokens": 400}}
    list(chat(oai(Server(usage=usage)), stream=True))
    event = only(emitter)
    assert event["usage"]["text"]["output_tokens"] == 100
    assert event["usage"]["reasoning"]["output_tokens"] == 400


def test_openai_cache_writes_are_priced_once(emitter: BufferedEmitter) -> None:
    usage = {
        "prompt_tokens": 100_000,
        "prompt_tokens_details": {"cached_tokens": 0, "cache_write_tokens": 90_000},
        "completion_tokens": 0,
    }
    oai(Server(usage=usage)).chat.completions.create(model="gpt-6-sol", messages=MESSAGES)
    # $2.00 input, $2.50 cache write, per million.
    assert only(emitter)["estimated_cost_usd"] == pytest.approx(0.01 * 2.0 + 0.09 * 2.5)


def test_anthropic_cache_writes_carry_energy(emitter: BufferedEmitter) -> None:
    client_fresh = ant(Server(usage={"input_tokens": 100_010}))
    client_write = ant(
        Server(usage={"input_tokens": 10, "cache_creation_input_tokens": 100_000})
    )
    message(client_fresh)
    message(client_write)
    fresh, write = emitter.events
    assert write["estimated_energy_wh"] == pytest.approx(fresh["estimated_energy_wh"])


def test_anthropic_cache_writes_count_towards_the_long_prompt_tier(
    emitter: BufferedEmitter,
) -> None:
    usage = {"input_tokens": 10_000, "cache_creation_input_tokens": 140_000, "output_tokens": 0}
    ant(Server(usage=usage)).messages.create(
        model="claude-haiku-5-5", max_tokens=10, messages=MESSAGES
    )
    # Over 100k prompt tokens: $0.50 input, $0.625 cache write, per million.
    assert only(emitter)["estimated_cost_usd"] == pytest.approx(0.01 * 0.5 + 0.14 * 0.625)


def test_reasoning_agent_is_not_a_stall(emitter: BufferedEmitter) -> None:
    usage = {"completion_tokens": 3005, "completion_tokens_details": {"reasoning_tokens": 3000}}
    client = oai(Server(usage=usage))
    with vetch.Session() as session:
        for _ in range(15):
            client.chat.completions.create(model="gpt-5", messages=MESSAGES)
    assert session.stall_triggered is False
