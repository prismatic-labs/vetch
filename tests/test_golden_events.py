"""Golden record of the inference events Vetch emits today.

A later refactor may move code between modules. These cases run the provider
hooks with the suite's existing response doubles and compare the emitted events
byte for byte, so a change a caller would see fails here.

Fields that cannot be stable are listed in ``VOLATILE_FIELDS`` and removed
before the comparison. ``vetch_version`` is checked against the installed
package and then removed, so a release bump does not rewrite the file. The
price clock is frozen, because a ``price_periods`` row depends on the date.
Set ``VETCH_UPDATE_GOLDEN=1`` to rewrite ``tests/golden/events.json`` from
the current run.
"""

from __future__ import annotations

import asyncio
import copy
import difflib
import json
import os
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import vetch
from tests.test_openai import MockChunk, MockResponse, MockUsage
from tests.test_vertexai import MockChunk as VertexChunk
from tests.test_vertexai import MockModel, MockUsageMetadata
from tests.test_vertexai import MockResponse as VertexResponse
from vetch.budget import clear_budgets
from vetch.calculation import _clear_calibration_cache
from vetch.context import get_active_context
from vetch.emitter import BufferedEmitter, set_test_emitter
from vetch.providers.anthropic import patch_anthropic_client, unpatch_anthropic_client
from vetch.providers.genai import patch_client as patch_genai_client
from vetch.providers.genai import unpatch_client as unpatch_genai_client
from vetch.providers.ollama import hook_methods as hook_ollama_methods
from vetch.providers.openai import patch_openai_client, unpatch_openai_client
from vetch.providers.vertexai import patch_vertexai_model, unpatch_vertexai_model
from vetch.sensing.grid import GridIntensity
from vetch.session import get_active_session

GOLDEN_PATH = Path(__file__).parent / "golden" / "events.json"

# Grid reading frozen for every case. Carbon then depends only on the registry
# and this intensity, not on the clock, the cache, or the network.
GRID_GCO2E_PER_KWH = 400.0
# Unix time 1700000000, so grid_intensity_timestamp is the same on every run.
GRID_READ_AT = 1_700_000_000.0
# effective_price and the cost path call datetime.now(timezone.utc). A
# price_periods row is chosen from that instant. 2026-12-07 sits inside the
# periods the bundled registry publishes, so the golden file does not move
# when the wall clock does.
PRICED_AT = datetime(2026, 12, 7, 12, 0, tzinfo=timezone.utc)
REGION = "us-east-1"


class _PricedAt(datetime):
    """datetime.now in the calculator, pinned to PRICED_AT."""

    @classmethod
    def now(cls, tz: timezone | None = None) -> datetime:
        if tz is None:
            return PRICED_AT.replace(tzinfo=None)
        return PRICED_AT.astimezone(tz)

# Removed before the file is written or compared. Each one changes between
# runs even when the call itself does not.
VOLATILE_FIELDS = (
    # uuid4, a new id on every event.
    "event_id",
    # Wall clock at the moment the event is built.
    "timestamp",
    # perf_counter around the live call. record_usage leaves this null.
    "latency_ms",
    # SHA-256 of the token counts plus the current minute.
    "request_fingerprint",
)

# Developer machines and other tests set these. Any one of them changes an
# event a caller sees (price, energy, provider, or region).
_CLEAR_ENV = (
    "VETCH_DEFAULT_PUE",
    "VETCH_REGISTRY_PATH",
    "VETCH_REGISTRY_REMOTE",
    "VETCH_SELF_HOSTED",
    "VETCH_SELF_HOSTED_PROVIDERS",
    "OLLAMA_HOST",
    "VETCH_CALIB_GPU",
    "VETCH_CALIB_SERVING_ENGINE",
    "VETCH_CALIB_PRECISION",
    "VETCH_CALIB_CONCURRENCY",
    "VETCH_CALIB_POWER_CAP_W",
    "VETCH_CALIB_HINTS_TRUSTED",
    "VETCH_CALIB_REFIT_ON_RESOLVE",
    "VETCH_BUDGET_COST_USD",
    "VETCH_BUDGET_ENERGY_WH",
    "VETCH_BUDGET_CARBON_G",
    "VETCH_BUDGET_SESSION_COST_USD",
    "VETCH_MIN_MATCH_CONFIDENCE",
    "AWS_REGION",
    "AWS_DEFAULT_REGION",
    "GOOGLE_CLOUD_REGION",
    "AZURE_REGION",
    "VETCH_OUTPUT",
    "VETCH_ENDPOINT",
    "ELECTRICITY_MAPS_API_KEY",
)

CASES = (
    "openai_chat_sync",
    "openai_chat_async",
    "openai_chat_stream_sync",
    "openai_chat_stream_async",
    "openai_responses_sync",
    "openai_responses_async",
    "openai_responses_stream_sync",
    "openai_responses_stream_async",
    "anthropic_sync",
    "anthropic_async",
    "anthropic_stream_sync",
    "anthropic_stream_async",
    "genai_sync",
    "genai_async",
    "genai_stream_sync",
    "genai_stream_async",
    "vertexai_sync",
    "vertexai_async",
    "vertexai_stream_sync",
    "vertexai_stream_async",
    "ollama_chat_sync",
    "ollama_chat_async",
    "ollama_chat_stream_sync",
    "ollama_chat_stream_async",
    "ollama_generate_sync",
    "azure_openai_sync",
    "azure_openai_async",
    "azure_openai_stream_sync",
    "azure_openai_stream_async",
    "record_usage_known_model",
    "record_usage_unknown_model",
    "record_usage_cache_read",
    "record_usage_batch",
    "record_usage_nan_grid",
    "record_usage_explicit_region",
)


class _MethodHost:
    """SDK resource object. A plain namespace cannot sit in a WeakKeyDictionary."""

    def __init__(self) -> None:
        self.create: Any = None
        self.parse: Any = None


class _Chat:
    def __init__(self, create: Any) -> None:
        self.completions = _MethodHost()
        self.completions.create = create


class _OpenAIClient:
    def __init__(self, base_url: str, chat_create: Any, responses_create: Any) -> None:
        self.base_url = base_url
        self.chat = _Chat(chat_create)
        self.responses = _MethodHost()
        self.responses.create = responses_create


class _Messages:
    def __init__(self, create: Any) -> None:
        self.create = create


class _AnthropicClient:
    def __init__(self, create: Any) -> None:
        self.messages = _Messages(create)


class _Models:
    def __init__(self) -> None:
        self.generate_content: Any = None
        self.generate_content_stream: Any = None


class _Aio:
    def __init__(self) -> None:
        self.models = _Models()


class _GenAIClient:
    def __init__(self) -> None:
        self.models = _Models()
        self.aio = _Aio()


class _Bucket:
    def __init__(self) -> None:
        self.response: Any = None
        self.stream: list[Any] = []


class _AsyncIter:
    """Matches the async stream double in tests/test_openai_responses.py."""

    def __init__(self, items: list[Any]) -> None:
        self._it = iter(items)

    def __aiter__(self) -> _AsyncIter:
        return self

    async def __anext__(self) -> Any:
        try:
            return next(self._it)
        except StopIteration:
            raise StopAsyncIteration from None


class _OllamaState:
    def __init__(self) -> None:
        self.response: Any = None
        self.stream: list[Any] = []


_OLLAMA = _OllamaState()


class _OllamaClient:
    def chat(self, *_args: Any, **kwargs: Any) -> Any:
        if kwargs.get("stream"):
            return iter(_OLLAMA.stream)
        return _OLLAMA.response

    def generate(self, *_args: Any, **_kwargs: Any) -> Any:
        return _OLLAMA.response


class _OllamaAsyncClient:
    async def chat(self, *_args: Any, **kwargs: Any) -> Any:
        if kwargs.get("stream"):
            return _AsyncIter(_OLLAMA.stream)
        return _OLLAMA.response

    async def generate(self, *_args: Any, **_kwargs: Any) -> Any:
        return _OLLAMA.response


def _sync_call(bucket: _Bucket) -> Callable[..., Any]:
    def create(_resource: Any, *_args: Any, **kwargs: Any) -> Any:
        if kwargs.get("stream"):
            return iter(bucket.stream)
        return bucket.response

    return create


def _async_call(bucket: _Bucket) -> Callable[..., Any]:
    async def create(_resource: Any, *_args: Any, **kwargs: Any) -> Any:
        if kwargs.get("stream"):
            return _AsyncIter(bucket.stream)
        return bucket.response

    return create


def _chat_response(model: str, prompt: int, completion: int) -> MockResponse:
    return MockResponse(
        model=model,
        usage=MockUsage(prompt, completion, prompt + completion),
        content="Hello",
        finish_reason="stop",
    )


def _chat_stream(model: str, prompt: int, completion: int) -> list[MockChunk]:
    usage = MockUsage(prompt, completion, prompt + completion)
    return [
        MockChunk(content="Hello", model=model),
        MockChunk(content="", model=model, usage=usage),
    ]


def _responses_response(model: str, prompt: int, completion: int) -> SimpleNamespace:
    """Same shape as ``_response`` in tests/test_openai_responses.py.

    That module imports the openai package at collection, which this record
    does not require. ``completion`` includes reasoning tokens, as the API does.
    """
    reasoning = 5
    usage = SimpleNamespace(
        input_tokens=prompt,
        output_tokens=completion,
        total_tokens=prompt + completion,
        input_tokens_details=SimpleNamespace(cached_tokens=0),
        output_tokens_details=SimpleNamespace(reasoning_tokens=reasoning),
    )
    return SimpleNamespace(
        model=model, usage=usage, status="completed", output_text="hello"
    )


def _responses_stream(response: Any) -> list[SimpleNamespace]:
    return [SimpleNamespace(delta="hello"), SimpleNamespace(response=response)]


def _anthropic_response(model: str, prompt: int, completion: int) -> SimpleNamespace:
    return SimpleNamespace(
        model=model,
        stop_reason="end_turn",
        content=[SimpleNamespace(type="text", text="Hello")],
        usage=SimpleNamespace(input_tokens=prompt, output_tokens=completion),
    )


def _anthropic_stream(model: str, prompt: int, completion: int) -> list[SimpleNamespace]:
    return [
        SimpleNamespace(
            type="message_start",
            message=SimpleNamespace(model=model, usage=SimpleNamespace(input_tokens=prompt)),
        ),
        SimpleNamespace(type="content_block_delta", delta=SimpleNamespace(text="Hello")),
        SimpleNamespace(
            type="message_delta",
            usage=SimpleNamespace(output_tokens=completion),
            delta=SimpleNamespace(stop_reason="end_turn"),
        ),
    ]


def _google_usage(prompt: int, completion: int) -> MockUsageMetadata:
    return MockUsageMetadata(prompt, completion, prompt + completion)


def _genai_response(prompt: int, completion: int) -> SimpleNamespace:
    return SimpleNamespace(
        model_version="models/gemini-2.0-flash-001",
        usage_metadata=_google_usage(prompt, completion),
        text="Hello",
    )


def _genai_stream(prompt: int, completion: int) -> list[SimpleNamespace]:
    return [
        SimpleNamespace(text="Hel", usage_metadata=None),
        SimpleNamespace(text="lo", usage_metadata=_google_usage(prompt, completion)),
    ]


def _vertex_response(prompt: int, completion: int) -> VertexResponse:
    return VertexResponse(usage=_google_usage(prompt, completion))


def _vertex_stream(prompt: int, completion: int) -> list[VertexChunk]:
    return [VertexChunk(text="Hello", usage_metadata=_google_usage(prompt, completion))]


def _ollama_response(prompt: int, completion: int) -> SimpleNamespace:
    return SimpleNamespace(
        prompt_eval_count=prompt,
        eval_count=completion,
        response="hello",
        done=True,
    )


def _ollama_stream(prompt: int, completion: int) -> list[SimpleNamespace]:
    return [
        SimpleNamespace(response="hel", done=False),
        SimpleNamespace(
            response="lo",
            done=True,
            prompt_eval_count=prompt,
            eval_count=completion,
        ),
    ]


def _stabilize(event: dict[str, Any]) -> dict[str, Any]:
    # Checked, then dropped. A 0.14.0 bump must not fail this file.
    version = event.get("vetch_version")
    if version != vetch.__version__:
        raise AssertionError(f"vetch_version is {version!r}, expected {vetch.__version__!r}")
    return {
        key: value
        for key, value in event.items()
        if key not in VOLATILE_FIELDS and key != "vetch_version"
    }


def _canonical(cases: list[dict[str, Any]]) -> bytes:
    text = json.dumps(cases, sort_keys=True, allow_nan=False, indent=2) + "\n"
    return text.encode("utf-8")


def _take(emitter: BufferedEmitter, case: str) -> dict[str, Any]:
    found = list(emitter.events)
    emitter.clear()
    if len(found) != 1:
        models = [event.get("model") for event in found]
        raise AssertionError(f"{case} emitted {len(found)} events {models}, expected 1")
    return {"case": case, "event": _stabilize(copy.deepcopy(found[0]))}


def _diff_event(expected: Any, actual: Any, name: str) -> str:
    before = json.dumps(expected, sort_keys=True, allow_nan=False, indent=2).splitlines()
    after = json.dumps(actual, sort_keys=True, allow_nan=False, indent=2).splitlines()
    return "\n".join(
        difflib.unified_diff(
            before,
            after,
            fromfile=f"golden:{name}",
            tofile=f"actual:{name}",
            lineterm="",
        )
    )


# The file is the bundled registry. A pricing or energy edit changes events
# on purpose; the hint says how to accept that, and that the diff is the review.
_REGISTRY_HINT = (
    "If the bundled registry changed on purpose, rerun with "
    "VETCH_UPDATE_GOLDEN=1 and review the diff."
)


def _assert_golden(cases: list[dict[str, Any]]) -> None:
    names = [case["case"] for case in cases]
    if names != list(CASES):
        raise AssertionError(f"case list is {names}, expected {list(CASES)}")
    actual = _canonical(cases)
    if os.environ.get("VETCH_UPDATE_GOLDEN") == "1":
        GOLDEN_PATH.parent.mkdir(parents=True, exist_ok=True)
        GOLDEN_PATH.write_bytes(actual)
        return
    if not GOLDEN_PATH.is_file():
        raise AssertionError(
            f"missing {GOLDEN_PATH}; set VETCH_UPDATE_GOLDEN=1 to write it"
        )
    expected_bytes = GOLDEN_PATH.read_bytes()
    if actual == expected_bytes:
        return
    expected = json.loads(expected_bytes)
    got = json.loads(actual)
    limit = min(len(expected), len(got))
    for index in range(limit):
        if expected[index] != got[index]:
            name = str(got[index].get("case") or expected[index].get("case"))
            diff = _diff_event(expected[index], got[index], name)
            raise AssertionError(
                f"{name} does not match the golden record.\n{_REGISTRY_HINT}\n{diff}"
            )
    if len(expected) != len(got):
        raise AssertionError(
            f"golden has {len(expected)} events, this run has {len(got)}.\n{_REGISTRY_HINT}"
        )
    raise AssertionError(
        f"golden bytes differ but the parsed events match.\n{_REGISTRY_HINT}"
    )


def _isolate(monkeypatch: Any, tmp_path: Path) -> None:
    if get_active_context() is not None or get_active_session() is not None:
        raise AssertionError("a tracking context or session was left open")
    # calculation.py uses datetime.now for the price, and price_periods make
    # that price depend on the date. The bundled registry stays in place.
    monkeypatch.setattr("vetch.calculation.datetime", _PricedAt)
    for name in _CLEAR_ENV:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("VETCH_REGION", REGION)
    for name in (
        "_default_region",
        "_default_tags",
        "_default_provider_hint",
        "_default_energy_override",
        "_default_wue_override",
    ):
        monkeypatch.setattr(vetch, name, None)
    # Other tests write calibrations into the shared test home. An empty
    # directory is what a clean process resolves: the registry, not a file
    # left behind by an earlier test.
    empty = tmp_path / "calibrations"
    empty.mkdir()
    import vetch.calibrate as calibrate

    monkeypatch.setattr(calibrate, "CALIBRATION_DIR", empty)
    _clear_calibration_cache()
    clear_budgets()


def _fixed_grid(nan: dict[str, bool]) -> Callable[..., GridIntensity]:
    def get_carbon_intensity(*_args: Any, **_kwargs: Any) -> GridIntensity:
        value = float("nan") if nan["on"] else GRID_GCO2E_PER_KWH
        return GridIntensity(
            intensity_gco2e_kwh=value,
            signal_quality="live",
            timestamp=GRID_READ_AT,
        )

    return get_carbon_intensity


def _run_sync(fn: Callable[[], Any]) -> None:
    with vetch.wrap(region=REGION):
        fn()


def _run_async(fn: Callable[[], Any]) -> None:
    async def _call() -> None:
        with vetch.wrap(region=REGION):
            await fn()

    asyncio.run(_call())


def _collect(emitter: BufferedEmitter, nan: dict[str, bool]) -> list[dict[str, Any]]:
    cases: list[dict[str, Any]] = []

    def record(name: str) -> None:
        cases.append(_take(emitter, name))

    chat = _Bucket()
    responses = _Bucket()
    sync_client = _OpenAIClient(
        "https://api.openai.com/v1",
        _sync_call(chat),
        _sync_call(responses),
    )
    async_chat = _Bucket()
    async_responses = _Bucket()
    async_client = _OpenAIClient(
        "https://api.openai.com/v1",
        _async_call(async_chat),
        _async_call(async_responses),
    )
    assert patch_openai_client(sync_client)
    assert patch_openai_client(async_client)

    azure_chat = _Bucket()
    azure_async_chat = _Bucket()
    azure = _OpenAIClient(
        "https://my-eastus-resource.openai.azure.com/openai",
        _sync_call(azure_chat),
        _sync_call(_Bucket()),
    )
    azure_async = _OpenAIClient(
        "https://my-eastus-resource.openai.azure.com/openai",
        _async_call(azure_async_chat),
        _async_call(_Bucket()),
    )
    assert patch_openai_client(azure)
    assert patch_openai_client(azure_async)

    anth_sync = _Bucket()
    anth_async = _Bucket()
    anth = _AnthropicClient(_sync_call(anth_sync))
    anth_a = _AnthropicClient(_async_call(anth_async))
    assert patch_anthropic_client(anth)
    assert patch_anthropic_client(anth_a)

    genai = _GenAIClient()
    genai_bucket = _Bucket()
    genai_async_bucket = _Bucket()

    def genai_call(**_kwargs: Any) -> Any:
        return genai_bucket.response

    def genai_stream_call(**_kwargs: Any) -> Any:
        return iter(genai_bucket.stream)

    async def genai_call_async(**_kwargs: Any) -> Any:
        return genai_async_bucket.response

    async def genai_stream_async(**_kwargs: Any) -> Any:
        return _AsyncIter(genai_async_bucket.stream)

    genai.models.generate_content = genai_call
    genai.models.generate_content_stream = genai_stream_call
    genai.aio.models.generate_content = genai_call_async
    genai.aio.models.generate_content_stream = genai_stream_async
    patch_genai_client(genai)

    vertex_bucket = _Bucket()
    model = MockModel("gemini-1.5-pro")
    model.location = "us-central1"  # type: ignore[attr-defined]

    def vertex_call(_model: Any, *_args: Any, **kwargs: Any) -> Any:
        if kwargs.get("stream"):
            return iter(vertex_bucket.stream)
        return vertex_bucket.response

    async def vertex_call_async(_model: Any, *_args: Any, **kwargs: Any) -> Any:
        if kwargs.get("stream"):
            return _AsyncIter(vertex_bucket.stream)
        return vertex_bucket.response

    model.generate_content = vertex_call  # type: ignore[method-assign]
    model.generate_content_async = vertex_call_async  # type: ignore[method-assign]
    assert patch_vertexai_model(model)

    import vetch._instrumentation as instrumentation

    hook_ollama_methods(
        "ollama",
        SimpleNamespace(Client=_OllamaClient, AsyncClient=_OllamaAsyncClient),
    )
    ollama = _OllamaClient()
    ollama_async = _OllamaAsyncClient()

    try:
        chat.response = _chat_response("gpt-4o", 110, 11)
        _run_sync(
            lambda: sync_client.chat.completions.create(
                model="gpt-4o", messages=[{"role": "user", "content": "hi"}]
            )
        )
        record("openai_chat_sync")

        async_chat.response = _chat_response("gpt-4o", 120, 12)

        async def chat_async() -> None:
            await async_client.chat.completions.create(
                model="gpt-4o", messages=[{"role": "user", "content": "hi"}]
            )

        _run_async(chat_async)
        record("openai_chat_async")

        chat.stream = _chat_stream("gpt-4o", 130, 13)

        def chat_stream() -> None:
            stream = sync_client.chat.completions.create(
                model="gpt-4o",
                messages=[{"role": "user", "content": "hi"}],
                stream=True,
            )
            list(stream)

        _run_sync(chat_stream)
        record("openai_chat_stream_sync")

        async_chat.stream = _chat_stream("gpt-4o", 140, 14)

        async def chat_stream_async() -> None:
            stream = await async_client.chat.completions.create(
                model="gpt-4o",
                messages=[{"role": "user", "content": "hi"}],
                stream=True,
            )
            async for _chunk in stream:
                pass

        _run_async(chat_stream_async)
        record("openai_chat_stream_async")

        responses.response = _responses_response("gpt-4o", 150, 15)
        _run_sync(
            lambda: sync_client.responses.create(model="gpt-4o", input="hi")
        )
        record("openai_responses_sync")

        async_responses.response = _responses_response("gpt-4o", 160, 16)

        async def responses_async() -> None:
            await async_client.responses.create(model="gpt-4o", input="hi")

        _run_async(responses_async)
        record("openai_responses_async")

        responses.stream = _responses_stream(_responses_response("gpt-4o", 170, 17))

        def responses_stream() -> None:
            stream = sync_client.responses.create(
                model="gpt-4o", input="hi", stream=True
            )
            list(stream)

        _run_sync(responses_stream)
        record("openai_responses_stream_sync")

        async_responses.stream = _responses_stream(
            _responses_response("gpt-4o", 180, 18)
        )

        async def responses_stream_async() -> None:
            stream = await async_client.responses.create(
                model="gpt-4o", input="hi", stream=True
            )
            async for _chunk in stream:
                pass

        _run_async(responses_stream_async)
        record("openai_responses_stream_async")

        anth_sync.response = _anthropic_response("claude-sonnet-4-5", 210, 21)
        _run_sync(
            lambda: anth.messages.create(
                model="claude-sonnet-4-5",
                max_tokens=32,
                messages=[{"role": "user", "content": "hi"}],
            )
        )
        record("anthropic_sync")

        anth_async.response = _anthropic_response("claude-sonnet-4-5", 220, 22)

        async def anth_call() -> None:
            await anth_a.messages.create(
                model="claude-sonnet-4-5",
                max_tokens=32,
                messages=[{"role": "user", "content": "hi"}],
            )

        _run_async(anth_call)
        record("anthropic_async")

        anth_sync.stream = _anthropic_stream("claude-sonnet-4-5", 230, 23)

        def anth_stream() -> None:
            stream = anth.messages.create(
                model="claude-sonnet-4-5",
                max_tokens=32,
                messages=[{"role": "user", "content": "hi"}],
                stream=True,
            )
            list(stream)

        _run_sync(anth_stream)
        record("anthropic_stream_sync")

        anth_async.stream = _anthropic_stream("claude-sonnet-4-5", 240, 24)

        async def anth_stream_async() -> None:
            stream = await anth_a.messages.create(
                model="claude-sonnet-4-5",
                max_tokens=32,
                messages=[{"role": "user", "content": "hi"}],
                stream=True,
            )
            async for _chunk in stream:
                pass

        _run_async(anth_stream_async)
        record("anthropic_stream_async")

        genai_bucket.response = _genai_response(310, 31)
        _run_sync(
            lambda: genai.models.generate_content(
                model="models/gemini-2.0-flash-001", contents="hi"
            )
        )
        record("genai_sync")

        genai_async_bucket.response = _genai_response(320, 32)

        async def genai_async_call() -> None:
            await genai.aio.models.generate_content(
                model="models/gemini-2.0-flash-001", contents="hi"
            )

        _run_async(genai_async_call)
        record("genai_async")

        genai_bucket.stream = _genai_stream(330, 33)

        def genai_stream() -> None:
            stream = genai.models.generate_content_stream(
                model="models/gemini-2.0-flash-001", contents="hi"
            )
            list(stream)

        _run_sync(genai_stream)
        record("genai_stream_sync")

        genai_async_bucket.stream = _genai_stream(340, 34)

        async def genai_stream_call_async() -> None:
            stream = await genai.aio.models.generate_content_stream(
                model="models/gemini-2.0-flash-001", contents="hi"
            )
            async for _chunk in stream:
                pass

        _run_async(genai_stream_call_async)
        record("genai_stream_async")

        # No wrap(): the model location is the region on the event.
        vertex_bucket.response = _vertex_response(410, 41)
        model.generate_content()
        record("vertexai_sync")

        vertex_bucket.response = _vertex_response(420, 42)

        async def vertex_async() -> None:
            await model.generate_content_async()

        asyncio.run(vertex_async())
        record("vertexai_async")

        vertex_bucket.stream = _vertex_stream(430, 43)
        list(model.generate_content(stream=True))
        record("vertexai_stream_sync")

        vertex_bucket.stream = _vertex_stream(440, 44)

        async def vertex_stream_async() -> None:
            stream = await model.generate_content_async(stream=True)
            async for _chunk in stream:
                pass

        asyncio.run(vertex_stream_async())
        record("vertexai_stream_async")

        _OLLAMA.response = _ollama_response(510, 51)
        _run_sync(lambda: ollama.chat(model="llama-3.1-8b", messages=[]))
        record("ollama_chat_sync")

        _OLLAMA.response = _ollama_response(520, 52)

        async def ollama_async_call() -> None:
            await ollama_async.chat(model="llama-3.1-8b", messages=[])

        _run_async(ollama_async_call)
        record("ollama_chat_async")

        _OLLAMA.stream = _ollama_stream(530, 53)

        def ollama_stream() -> None:
            stream = ollama.chat(model="llama-3.1-8b", messages=[], stream=True)
            list(stream)

        _run_sync(ollama_stream)
        record("ollama_chat_stream_sync")

        _OLLAMA.stream = _ollama_stream(540, 54)

        async def ollama_stream_async() -> None:
            stream = await ollama_async.chat(
                model="llama-3.1-8b", messages=[], stream=True
            )
            async for _chunk in stream:
                pass

        _run_async(ollama_stream_async)
        record("ollama_chat_stream_async")

        _OLLAMA.response = _ollama_response(550, 55)
        _run_sync(lambda: ollama.generate(model="llama-3.1-8b", prompt="hi"))
        record("ollama_generate_sync")

        azure_chat.response = _chat_response("gpt-4o", 610, 61)
        _run_sync(
            lambda: azure.chat.completions.create(
                model="gpt-4o", messages=[{"role": "user", "content": "hi"}]
            )
        )
        record("azure_openai_sync")

        azure_async_chat.response = _chat_response("gpt-4o", 620, 62)

        async def azure_async_call() -> None:
            await azure_async.chat.completions.create(
                model="gpt-4o", messages=[{"role": "user", "content": "hi"}]
            )

        _run_async(azure_async_call)
        record("azure_openai_async")

        azure_chat.stream = _chat_stream("gpt-4o", 630, 63)

        def azure_stream() -> None:
            stream = azure.chat.completions.create(
                model="gpt-4o",
                messages=[{"role": "user", "content": "hi"}],
                stream=True,
            )
            list(stream)

        _run_sync(azure_stream)
        record("azure_openai_stream_sync")

        azure_async_chat.stream = _chat_stream("gpt-4o", 640, 64)

        async def azure_stream_async() -> None:
            stream = await azure_async.chat.completions.create(
                model="gpt-4o",
                messages=[{"role": "user", "content": "hi"}],
                stream=True,
            )
            async for _chunk in stream:
                pass

        _run_async(azure_stream_async)
        record("azure_openai_stream_async")

        # Region comes from VETCH_REGION, not from an argument.
        vetch.record_usage("gpt-4o", 1000, 200)
        record("record_usage_known_model")

        vetch.record_usage("not-a-published-model", 320, 32, region=REGION)
        record("record_usage_unknown_model")

        vetch.record_usage(
            "gpt-4o", 1000, 100, region=REGION, cache_read_tokens=900
        )
        record("record_usage_cache_read")

        # "batch" in the model name is the batch tier record_usage can reach.
        vetch.record_usage("gpt-4o-batch", 800, 80, region=REGION)
        record("record_usage_batch")

        nan["on"] = True
        try:
            vetch.record_usage("gpt-4o", 240, 24, region=REGION)
        finally:
            nan["on"] = False
        record("record_usage_nan_grid")

        vetch.record_usage("gpt-4o", 160, 16, region="eu-central-1")
        record("record_usage_explicit_region")
    finally:
        unpatch_openai_client(sync_client)
        unpatch_openai_client(async_client)
        unpatch_openai_client(azure)
        unpatch_openai_client(azure_async)
        unpatch_anthropic_client(anth)
        unpatch_anthropic_client(anth_a)
        unpatch_genai_client(genai)
        unpatch_vertexai_model(model)
        _drop_ollama_hooks(instrumentation._method_hooks)

    return cases


def _drop_ollama_hooks(hooks: list[Any]) -> None:
    mine = {_OllamaClient, _OllamaAsyncClient}
    kept: list[Any] = []
    for item in hooks:
        cls, name, hook, own = item
        if cls in mine and cls.__dict__.get(name) is hook:
            if own is None:
                delattr(cls, name)
            else:
                setattr(cls, name, own)
        else:
            kept.append(item)
    hooks[:] = kept


def test_emitted_events_match_golden(monkeypatch: Any, tmp_path: Path) -> None:
    _isolate(monkeypatch, tmp_path)
    import vetch.storage as storage

    storage_was_on = storage._STORAGE_ENABLED
    storage_path = storage.DB_PATH
    storage.configure_storage(enabled=False)
    emitter = BufferedEmitter()
    set_test_emitter(emitter)
    nan = {"on": False}
    try:
        with patch("vetch.sensing.grid.get_carbon_intensity", _fixed_grid(nan)):
            cases = _collect(emitter, nan)
    finally:
        set_test_emitter(None)
        if storage_was_on:
            storage.configure_storage(enabled=True, path=storage_path)
    _assert_golden(cases)
