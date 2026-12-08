"""Stall handling today.

STALL-001 is decided in ``src/vetch/_stall.py``. Each provider wrapper copies
the call to ``apply_stall_action`` instead of sharing one. There are eleven
copies. ``providers/ollama.py`` has none, so ``set_stall_action("kill")`` does
not stop a native Ollama call.

A streaming flag on ``create`` or ``generate_content`` is the same call site
as the non-streaming method. ``parse`` shares the wrapper of ``create``.

- ``src/vetch/providers/openai.py:189`` sync ``chat.completions.create`` and
  ``chat.completions.parse``. ``stream=True`` is the same call.
- ``src/vetch/providers/openai.py:260`` async chat ``create`` and ``parse``.
  ``stream=True`` is the same call.
- ``src/vetch/providers/openai.py:418`` sync ``responses.create`` and
  ``responses.parse``. ``stream=True`` is the same call.
- ``src/vetch/providers/openai.py:478`` async responses ``create`` and
  ``parse``. ``stream=True`` is the same call.
- ``src/vetch/providers/anthropic.py:125`` sync ``messages.create`` and
  ``messages.parse``. ``stream=True`` is the same call.
- ``src/vetch/providers/anthropic.py:177`` async ``messages.create`` and
  ``messages.parse``. ``stream=True`` is the same call.
- ``src/vetch/providers/anthropic.py:696`` ``messages.stream``. One sync
  wrapper for both clients. An object with ``__aenter__`` is the async manager.
- ``src/vetch/providers/genai.py:227`` sync ``models.generate_content`` and
  ``models.generate_content_stream``.
- ``src/vetch/providers/genai.py:296`` async ``aio.models.generate_content``
  and ``aio.models.generate_content_stream``.
- ``src/vetch/providers/vertexai.py:110`` sync
  ``GenerativeModel.generate_content``. ``stream=True`` is the same call.
- ``src/vetch/providers/vertexai.py:170`` async
  ``GenerativeModel.generate_content_async``. ``stream=True`` is the same call.

The copies are the same idea and not the same code:

- Every copy except ``messages.stream`` retries the original model when a
  rerouted call fails ``looks_like_param_mismatch``. The retry is the
  ``except`` a few lines under each check (openai.py 209, 278, 429, 489;
  anthropic.py 135, 187; genai.py 238, 307; vertexai.py 128, 188).
  ``messages.stream`` calls the SDK immediately after the check and has no
  retry.
- GenAI runs the check only when the method name contains ``generate_content``,
  so ``embed_content`` is not guarded. The check sits inside the auto-context
  block. The other providers run it before opening a context, on whatever
  context is already active. GenAI's reroute warning goes through
  ``_record_reroute_fallback``. The others append the warning string inline.
- Vertex cannot reroute. The model name is bound to the ``GenerativeModel``
  instance and is not in ``kwargs``, so ``apply_stall_action`` leaves the call
  on the original model. ``kill``, ``log``, and ``warn`` still run.
- OpenAI chat, after the check and only when ``stream=True``, adds
  ``stream_options.include_usage`` before the SDK call. Responses does not.
- OpenAI embeddings (``_WeakEmbeddingsWrapper`` and
  ``_WeakAsyncEmbeddingsWrapper``) have no check.
- Azure OpenAI has no copy of its own. Its instrumentation calls the OpenAI
  patcher, so an Azure call is checked there.
- Native Ollama (``Client.chat``, ``Client.generate``, and the async client,
  with or without ``stream=True``) never calls ``apply_stall_action``. An
  Ollama server reached through the OpenAI SDK (``base_url`` on port 11434)
  uses the OpenAI wrappers, so that call is checked.

The tests below record that. ``log`` and ``warn`` let the next call through
with the requested model; ``warn`` also logs STALL-001. ``kill`` raises
``StallDetected`` before the SDK method runs. ``reroute`` records the model
the SDK method receives and whether the parameter-mismatch retry runs.
Native Ollama kill, OpenAI embeddings kill, and GenAI ``embed_content`` kill
are expected failures: the single intervention point is what stops them.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable
from types import SimpleNamespace
from typing import Any

import pytest

import vetch
import vetch.providers.genai as genai_provider
from tests.test_stall_circuit_breaker import _stall_a_session
from tests.test_vertexai import MockModel
from vetch.config import set_stall_action
from vetch.context import get_active_context
from vetch.exceptions import StallDetected
from vetch.providers.anthropic import patch_anthropic_client, unpatch_anthropic_client
from vetch.providers.genai import patch_client as patch_genai_client
from vetch.providers.genai import unpatch_client as unpatch_genai_client
from vetch.providers.ollama import hook_methods as hook_ollama_methods
from vetch.providers.openai import patch_openai_client, unpatch_openai_client
from vetch.providers.vertexai import patch_vertexai_model, unpatch_vertexai_model
from vetch.session import Session

MODEL = "gpt-4o"
OLLAMA_BASE_URL = "http://127.0.0.1:11434/v1"
FALLBACK = "fallback-model"


class BadRequestError(Exception):
    """The class name is what looks_like_param_mismatch treats as a 400."""


class _StallLog(logging.Handler):
    def __init__(self) -> None:
        super().__init__()
        self.messages: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.messages.append(record.getMessage())

# (invoke, cleanup) from a builder. invoke performs one SDK call.
Invoke = Callable[[], Any]
Cleanup = Callable[[], None]


class _Calls:
    def __init__(self) -> None:
        self.kwargs: list[dict[str, Any]] = []
        self.reject_first = False

    def note(self, kwargs: dict[str, Any]) -> Any:
        self.kwargs.append(dict(kwargs))
        if self.reject_first and len(self.kwargs) == 1:
            raise BadRequestError("parameter mismatch")
        if kwargs.get("stream"):
            return iter(())
        return SimpleNamespace(model=kwargs.get("model"), text="hi")


class _Resource:
    """SDK object. A plain namespace cannot sit in a WeakKeyDictionary."""

    def __init__(self) -> None:
        self.create: Any = None
        self.stream: Any = None
        self.generate_content: Any = None
        self.generate_content_stream: Any = None
        self.generate_content_async: Any = None


class _Chat:
    def __init__(self, create: Any) -> None:
        self.completions = _Resource()
        self.completions.create = create


class _OpenAI:
    def __init__(self, base_url: str, chat_create: Any, responses_create: Any) -> None:
        self.base_url = base_url
        self.chat = _Chat(chat_create)
        self.responses = _Resource()
        self.responses.create = responses_create


class _Messages:
    def __init__(self, create: Any, stream: Any) -> None:
        self.create = create
        self.stream = stream


class _Anthropic:
    def __init__(self, create: Any, stream: Any) -> None:
        self.messages = _Messages(create, stream)


class _Aio:
    def __init__(self) -> None:
        self.models = _Resource()


class _GenAI:
    def __init__(self) -> None:
        self.models = _Resource()
        self.aio = _Aio()


class _Manager:
    def __enter__(self) -> _Manager:
        return self

    def __exit__(self, *_args: Any) -> None:
        return None


class _AsyncManager:
    async def __aenter__(self) -> _AsyncManager:
        return self

    async def __aexit__(self, *_args: Any) -> None:
        return None


class _OllamaClient:
    def __init__(self) -> None:
        self.calls = _Calls()

    def chat(self, *_args: Any, **kwargs: Any) -> Any:
        # The method hook only meters while a context is active. This asserts
        # the kill cases below are on that path, not the unmetered bypass.
        assert get_active_context() is not None
        return self.calls.note(kwargs)

    def generate(self, *_args: Any, **kwargs: Any) -> Any:
        assert get_active_context() is not None
        return self.calls.note(kwargs)


class _OllamaAsyncClient:
    def __init__(self) -> None:
        self.calls = _Calls()

    async def chat(self, *_args: Any, **kwargs: Any) -> Any:
        assert get_active_context() is not None
        return self.calls.note(kwargs)

    async def generate(self, *_args: Any, **kwargs: Any) -> Any:
        assert get_active_context() is not None
        return self.calls.note(kwargs)


def _stall_then(invoke: Invoke) -> None:
    with Session(emit=False) as session:
        _stall_a_session(session)
        assert session.stall_triggered
        invoke()


def _check(
    action: str,
    sent: dict[str, Any],
    invoke: Invoke,
    calls: _Calls,
    *,
    warn_logs: bool = True,
) -> None:
    handler = _StallLog()
    stall_logger = logging.getLogger("vetch._stall")
    stall_logger.addHandler(handler)
    set_stall_action(action)
    try:
        if action == "kill":
            with pytest.raises(StallDetected):
                _stall_then(invoke)
            assert calls.kwargs == []
            return
        _stall_then(invoke)
        assert len(calls.kwargs) == 1
        got = calls.kwargs[0]
        for key, value in sent.items():
            assert got[key] == value
        warned = any("STALL-001" in message for message in handler.messages)
        if action == "warn":
            assert warned is warn_logs
        if action == "log":
            assert warned is False
    finally:
        stall_logger.removeHandler(handler)


def _sync_method(calls: _Calls) -> Callable[..., Any]:
    def method(_resource: Any, *_args: Any, **kwargs: Any) -> Any:
        return calls.note(kwargs)

    return method


def _async_method(calls: _Calls) -> Callable[..., Any]:
    async def method(_resource: Any, *_args: Any, **kwargs: Any) -> Any:
        return calls.note(kwargs)

    return method


class _Case:
    def __init__(
        self,
        name: str,
        sent: dict[str, Any],
        build: Callable[[], tuple[_Calls, Invoke, Cleanup]],
    ) -> None:
        self.name = name
        self.sent = sent
        self.build = build


def _openai_case(
    name: str,
    *,
    async_call: bool,
    stream: bool,
    responses: bool,
    base_url: str,
) -> _Case:
    sent: dict[str, Any] = {"model": MODEL}
    if responses:
        sent["input"] = "hi"
    else:
        sent["messages"] = [{"role": "user", "content": "hi"}]
    if stream:
        sent["stream"] = True

    def build() -> tuple[_Calls, Invoke, Cleanup]:
        calls = _Calls()
        method = _async_method(calls) if async_call else _sync_method(calls)
        idle = _sync_method(_Calls())
        client = _OpenAI(
            base_url,
            idle if responses else method,
            method if responses else idle,
        )
        assert patch_openai_client(client)
        target = client.responses if responses else client.chat.completions

        def invoke() -> None:
            if async_call:
                asyncio.run(target.create(**sent))
            else:
                target.create(**sent)

        return calls, invoke, lambda: unpatch_openai_client(client)

    return _Case(name, sent, build)


def _anthropic_case(name: str, *, async_call: bool, stream: bool, stream_method: bool) -> _Case:
    sent: dict[str, Any] = {
        "model": "claude-sonnet-4-5",
        "max_tokens": 16,
        "messages": [],
    }
    if stream and not stream_method:
        sent["stream"] = True

    def build() -> tuple[_Calls, Invoke, Cleanup]:
        calls = _Calls()
        create = _async_method(calls) if async_call else _sync_method(calls)

        def stream_call(_messages: Any, *_args: Any, **kwargs: Any) -> Any:
            calls.note(kwargs)
            return _AsyncManager() if async_call else _Manager()

        # create() is unused when the case calls messages.stream, and the
        # reverse. Both have to exist so the client patches.
        client = _Anthropic(create, stream_call if stream_method else _sync_method(_Calls()))
        assert patch_anthropic_client(client)

        def invoke() -> None:
            if stream_method:
                client.messages.stream(**sent)
            elif async_call:
                asyncio.run(client.messages.create(**sent))
            else:
                client.messages.create(**sent)

        return calls, invoke, lambda: unpatch_anthropic_client(client)

    return _Case(name, sent, build)


def _genai_case(name: str, *, async_call: bool, stream: bool) -> _Case:
    sent = {"model": "gemini-2.0-flash", "contents": "hi"}

    def build() -> tuple[_Calls, Invoke, Cleanup]:
        calls = _Calls()
        client = _GenAI()

        def sync_call(**kwargs: Any) -> Any:
            noted = calls.note(kwargs)
            return iter(()) if stream else noted

        async def async_call_fn(**kwargs: Any) -> Any:
            noted = calls.note(kwargs)
            return iter(()) if stream else noted

        method = async_call_fn if async_call else sync_call
        if async_call:
            if stream:
                client.aio.models.generate_content_stream = method
            else:
                client.aio.models.generate_content = method
        elif stream:
            client.models.generate_content_stream = method
        else:
            client.models.generate_content = method
        patch_genai_client(client)
        models = client.aio.models if async_call else client.models
        target = models.generate_content_stream if stream else models.generate_content

        def invoke() -> None:
            if async_call:
                asyncio.run(target(**sent))
            else:
                target(**sent)

        return calls, invoke, lambda: unpatch_genai_client(client)

    return _Case(name, sent, build)


def _vertex_case(name: str, *, async_call: bool, stream: bool) -> _Case:
    sent: dict[str, Any] = {"contents": "hi"}
    if stream:
        sent["stream"] = True

    def build() -> tuple[_Calls, Invoke, Cleanup]:
        calls = _Calls()
        model = MockModel("gemini-1.5-pro")

        def sync_call(_model: Any, *_args: Any, **kwargs: Any) -> Any:
            noted = calls.note(kwargs)
            return iter(()) if kwargs.get("stream") else noted

        async def async_call_fn(_model: Any, *_args: Any, **kwargs: Any) -> Any:
            noted = calls.note(kwargs)
            return iter(()) if kwargs.get("stream") else noted

        if async_call:
            model.generate_content_async = async_call_fn  # type: ignore[method-assign]
        else:
            model.generate_content = sync_call  # type: ignore[method-assign]
        assert patch_vertexai_model(model)

        def invoke() -> None:
            if async_call:
                asyncio.run(model.generate_content_async(**sent))
            else:
                model.generate_content(**sent)

        return calls, invoke, lambda: unpatch_vertexai_model(model)

    return _Case(name, sent, build)


def _cases() -> list[_Case]:
    openai = "https://api.openai.com/v1"
    specs: list[tuple[str, bool, bool, bool, str]] = [
        ("openai_chat_sync", False, False, False, openai),
        ("openai_chat_async", True, False, False, openai),
        ("openai_chat_stream_sync", False, True, False, openai),
        ("openai_chat_stream_async", True, True, False, openai),
        ("openai_responses_sync", False, False, True, openai),
        ("openai_responses_async", True, False, True, openai),
        ("openai_responses_stream_sync", False, True, True, openai),
        ("openai_responses_stream_async", True, True, True, openai),
        ("ollama_via_openai_sync", False, False, False, OLLAMA_BASE_URL),
        ("ollama_via_openai_async", True, False, False, OLLAMA_BASE_URL),
        ("ollama_via_openai_stream_sync", False, True, False, OLLAMA_BASE_URL),
        ("ollama_via_openai_stream_async", True, True, False, OLLAMA_BASE_URL),
    ]
    built = [
        _openai_case(name, async_call=async_call, stream=stream, responses=responses, base_url=url)
        for name, async_call, stream, responses, url in specs
    ]
    shapes: list[tuple[str, bool, bool, bool]] = [
        ("anthropic_sync", False, False, False),
        ("anthropic_async", True, False, False),
        ("anthropic_stream_sync", False, True, False),
        ("anthropic_stream_async", True, True, False),
        ("anthropic_messages_stream_sync", False, False, True),
        ("anthropic_messages_stream_async", True, False, True),
    ]
    built.extend(
        _anthropic_case(name, async_call=async_call, stream=stream, stream_method=method)
        for name, async_call, stream, method in shapes
    )
    built.extend(
        [
            _genai_case("genai_sync", async_call=False, stream=False),
            _genai_case("genai_async", async_call=True, stream=False),
            _genai_case("genai_stream_sync", async_call=False, stream=True),
            _genai_case("genai_stream_async", async_call=True, stream=True),
            _vertex_case("vertex_sync", async_call=False, stream=False),
            _vertex_case("vertex_async", async_call=True, stream=False),
            _vertex_case("vertex_stream_sync", async_call=False, stream=True),
            _vertex_case("vertex_stream_async", async_call=True, stream=True),
        ]
    )
    return built


CASES = _cases()


@pytest.fixture(scope="module", autouse=True)
def _hook_native_ollama() -> Any:
    hook_ollama_methods(
        "ollama",
        SimpleNamespace(Client=_OllamaClient, AsyncClient=_OllamaAsyncClient),
    )
    yield
    import vetch._instrumentation as instrumentation

    mine = {_OllamaClient, _OllamaAsyncClient}
    kept: list[Any] = []
    for item in instrumentation._method_hooks:
        cls, name, hook, own = item
        if cls in mine and cls.__dict__.get(name) is hook:
            if own is None:
                delattr(cls, name)
            else:
                setattr(cls, name, own)
        else:
            kept.append(item)
    instrumentation._method_hooks[:] = kept


def _run(case: _Case, action: str) -> None:
    calls, invoke, cleanup = case.build()
    try:
        _check(action, case.sent, invoke, calls)
    finally:
        cleanup()


@pytest.mark.parametrize("case", CASES, ids=lambda case: case.name)
def test_log_lets_the_next_call_through(case: _Case) -> None:
    _run(case, "log")


@pytest.mark.parametrize("case", CASES, ids=lambda case: case.name)
def test_kill_raises_before_the_sdk_method_runs(case: _Case) -> None:
    _run(case, "kill")


@pytest.mark.parametrize("case", CASES, ids=lambda case: case.name)
def test_warn_lets_the_next_call_through(case: _Case) -> None:
    _run(case, "warn")


def _reroute_today(name: str) -> str:
    """What a reroute does on this case, before the single intervention point.

    ``retry`` substitutes the fallback, then a parameter-mismatch error runs
    the call again on the original model. ``fallback_once`` is
    ``messages.stream``: the SDK receives the fallback and there is no retry.
    ``original`` is Vertex: the model is not in kwargs, so the call stays put.
    """
    if name.startswith("vertex_"):
        return "original"
    if "messages_stream" in name:
        return "fallback_once"
    return "retry"


def _assert_reroute(case: _Case, invoke: Invoke, calls: _Calls, fallbacks: list[str]) -> None:
    set_stall_action("reroute", fallback_model=FALLBACK)
    calls.reject_first = True
    kind = _reroute_today(case.name)
    if kind == "retry":
        _stall_then(invoke)
        received = [row.get("model") for row in calls.kwargs]
        assert received == [FALLBACK, case.sent["model"]]
        if case.name.startswith("genai_"):
            assert fallbacks == [case.sent["model"]]
        else:
            assert fallbacks == []
        return
    with pytest.raises(BadRequestError):
        _stall_then(invoke)
    assert fallbacks == []
    assert len(calls.kwargs) == 1
    got = calls.kwargs[0]
    if kind == "original":
        assert "model" not in got
        for key, value in case.sent.items():
            assert got[key] == value
        return
    assert got["model"] == FALLBACK


@pytest.mark.parametrize("case", CASES, ids=lambda case: case.name)
def test_reroute_records_the_model_and_whether_retry_runs(
    case: _Case, monkeypatch: pytest.MonkeyPatch
) -> None:
    fallbacks: list[str] = []
    real = genai_provider._record_reroute_fallback

    def spy(exc: Exception, original_model: str) -> None:
        fallbacks.append(original_model)
        real(exc, original_model)

    monkeypatch.setattr(genai_provider, "_record_reroute_fallback", spy)
    calls, invoke, cleanup = case.build()
    try:
        _assert_reroute(case, invoke, calls, fallbacks)
    finally:
        cleanup()


_OLLAMA_SHAPES = (
    "chat_sync",
    "chat_async",
    "chat_stream_sync",
    "chat_stream_async",
    "generate_sync",
    "generate_async",
    "generate_stream_sync",
    "generate_stream_async",
)


def _native_ollama(shape: str) -> tuple[dict[str, Any], Invoke, _Calls]:
    async_call = shape.endswith("async")
    stream = "stream" in shape
    generate = shape.startswith("generate")
    sent: dict[str, Any] = {"model": "llama-3.1-8b"}
    if stream:
        sent["stream"] = True
    if generate:
        sent["prompt"] = "hi"
    else:
        sent["messages"] = []
    client: Any = _OllamaAsyncClient() if async_call else _OllamaClient()

    def invoke() -> None:
        method = client.generate if generate else client.chat

        def call() -> None:
            if async_call:
                asyncio.run(method(**sent))
            else:
                method(**sent)

        # wrap() is what makes the method hook meter the call. The stall
        # check, on the providers that have one, runs on that metered path.
        with vetch.wrap():
            call()

    return sent, invoke, client.calls


@pytest.mark.parametrize("shape", _OLLAMA_SHAPES)
def test_native_ollama_log_lets_the_call_through(shape: str) -> None:
    sent, invoke, calls = _native_ollama(shape)
    _check("log", sent, invoke, calls)


@pytest.mark.parametrize("shape", _OLLAMA_SHAPES)
@pytest.mark.xfail(
    strict=True,
    reason="native Ollama has no stall check; the 0.14 single intervention point fixes it",
)
def test_native_ollama_kill_stops_the_call(shape: str) -> None:
    sent, invoke, calls = _native_ollama(shape)
    _check("kill", sent, invoke, calls)


@pytest.mark.parametrize("shape", _OLLAMA_SHAPES)
def test_native_ollama_warn_lets_the_call_through(shape: str) -> None:
    # No stall check, so warn does not log. The call still uses the model we sent.
    sent, invoke, calls = _native_ollama(shape)
    _check("warn", sent, invoke, calls, warn_logs=False)


@pytest.mark.parametrize("shape", _OLLAMA_SHAPES)
def test_native_ollama_reroute_leaves_the_original_model(shape: str) -> None:
    sent, invoke, calls = _native_ollama(shape)
    calls.reject_first = True
    set_stall_action("reroute", fallback_model=FALLBACK)
    with pytest.raises(BadRequestError):
        _stall_then(invoke)
    assert [row.get("model") for row in calls.kwargs] == [sent["model"]]


@pytest.mark.parametrize("async_call", [False, True], ids=["sync", "async"])
@pytest.mark.xfail(
    strict=True,
    reason=(
        "OpenAI embeddings have no stall check; the 0.14 single intervention point fixes it"
    ),
)
def test_openai_embeddings_kill_stops_the_call(async_call: bool) -> None:
    calls = _Calls()
    method = _async_method(calls) if async_call else _sync_method(calls)
    idle = _sync_method(_Calls())
    client = _OpenAI("https://api.openai.com/v1", idle, idle)
    client.embeddings = _Resource()
    client.embeddings.create = method
    assert patch_openai_client(client)
    sent = {"model": "text-embedding-3-small", "input": "hi"}

    def invoke() -> None:
        if async_call:
            asyncio.run(client.embeddings.create(**sent))
        else:
            client.embeddings.create(**sent)

    try:
        _check("kill", sent, invoke, calls)
    finally:
        unpatch_openai_client(client)


@pytest.mark.xfail(
    strict=True,
    reason=(
        "GenAI embed_content has no stall check; the 0.14 single intervention point fixes it"
    ),
)
def test_genai_embed_content_kill_stops_the_call() -> None:
    calls = _Calls()
    client = _GenAI()

    def embed(**kwargs: Any) -> Any:
        return calls.note(kwargs)

    client.models.embed_content = embed
    patch_genai_client(client)
    sent = {"model": "text-embedding-004", "contents": "hi"}

    def invoke() -> None:
        client.models.embed_content(**sent)

    try:
        _check("kill", sent, invoke, calls)
    finally:
        unpatch_genai_client(client)
