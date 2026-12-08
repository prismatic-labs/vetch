"""Prompt and response text stays out of everything Vetch records.

The readme says a call's metadata is what gets stored and sent. These calls
put a unique marker, plus secret-shaped strings, into prompts, system
prompts, responses, tool arguments, tool results, stream chunks, and error
messages, through every provider double the golden record drives, plus
``record_usage`` and the LangChain and LlamaIndex handlers. Prompt, response,
tool, and chunk text must be absent from the emitted event, the SQLite store,
OpenTelemetry spans recorded in memory, log records, Python warnings, MCP tool
results, and the text, markdown, and json of ``vetch audit`` and ``vetch
report``. An error message must be absent from those recorded sinks.

A model id, a UUID, and a hex digest placed in event fields have to still be
there afterwards.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import copy
import io
import json
import sqlite3
import sys
import types
import warnings
from collections.abc import Callable
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from opentelemetry import trace
from opentelemetry.trace import NonRecordingSpan, SpanContext, TraceFlags

import vetch
import vetch._instrumentation as instrumentation
import vetch.storage as storage
from tests.test_golden_events import (
    _AnthropicClient,
    _AsyncIter,
    _Bucket,
    _fixed_grid,
    _GenAIClient,
    _isolate,
    _OpenAIClient,
    _run_async,
    _run_sync,
)
from tests.test_openai import MockChunk, MockResponse, MockUsage
from tests.test_vertexai import MockChunk as VertexChunk
from tests.test_vertexai import MockModel, MockUsageMetadata
from tests.test_vertexai import MockResponse as VertexResponse
from vetch.cli import audit, report
from vetch.emitter import emit_event
from vetch.exporters.opentelemetry import export_event_as_span
from vetch.mcp import tools as mcp_tools
from vetch.providers.anthropic import patch_anthropic_client, unpatch_anthropic_client
from vetch.providers.genai import patch_client as patch_genai_client
from vetch.providers.genai import unpatch_client as unpatch_genai_client
from vetch.providers.ollama import hook_methods as hook_ollama_methods
from vetch.providers.openai import patch_openai_client, unpatch_openai_client
from vetch.providers.vertexai import patch_vertexai_model, unpatch_vertexai_model

_TOKEN = "vetchcanary7f3a"
_SECRETS = " ".join(
    (
        "sk-proj-vetchcanary7f3aKEY",
        "sk-ant-vetchcanary7f3aKEY",
        "AIza" + "vetchcanary7f3a" + ("A" * 20),
        "Bearer vetchcanary7f3aTOKENTOKEN",
        "AKIACANARY7F3AKEY1",
        "ghp_vetchcanary7f3aTOKENVALUE",
        "github_pat_11vetchcanary7f3a_vetchcanary7f3aEXTRA",
        "https://vetchuser:vetchpass7f3a@example.invalid/hook",
        "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiJ2ZXRjaGNhbmFyeTdmc2EifQ.vetchcanary7f3aSIG",
        "-----BEGIN PRIVATE KEY----- MIIEvetchcanary7f3a -----END PRIVATE KEY-----",
    )
)
_PROMPT = f"prompt-{_TOKEN} {_SECRETS}"
_SYSTEM = f"system-{_TOKEN} {_SECRETS}"
_RESPONSE = f"response-{_TOKEN} {_SECRETS}"
_TOOL_ARG = f"toolarg-{_TOKEN} {_SECRETS}"
_TOOL_RESULT = f"toolres-{_TOKEN} {_SECRETS}"
_CHUNK = f"chunk-{_TOKEN} {_SECRETS}"
_ERROR = f"error-{_TOKEN}"

# Labels are what a failure reports. The values are what the sinks are searched for.
_MARKERS = (
    ("prompt", f"prompt-{_TOKEN}"),
    ("system", f"system-{_TOKEN}"),
    ("response", f"response-{_TOKEN}"),
    ("tool-argument", f"toolarg-{_TOKEN}"),
    ("tool-result", f"toolres-{_TOKEN}"),
    ("chunk", f"chunk-{_TOKEN}"),
    ("error", f"error-{_TOKEN}"),
    ("openai-key", "sk-proj-vetchcanary7f3aKEY"),
    ("anthropic-key", "sk-ant-vetchcanary7f3aKEY"),
    ("google-key", "AIza" + "vetchcanary7f3a" + ("A" * 20)),
    ("bearer", "Bearer vetchcanary7f3aTOKENTOKEN"),
    ("aws-key", "AKIACANARY7F3AKEY1"),
    ("github-token", "ghp_vetchcanary7f3aTOKENVALUE"),
    ("github-pat", "github_pat_11vetchcanary7f3a_vetchcanary7f3aEXTRA"),
    ("url-credentials", "vetchuser:vetchpass7f3a"),
    ("jwt", "eyJzdWIiOiJ2ZXRjaGNhbmFyeTdmc2EifQ"),
    ("private-key", "MIIEvetchcanary7f3a"),
)

_DIGEST = "ab" * 32
_UUID = "550e8400-e29b-41d4-a716-446655440000"

_OPENAI_MESSAGES = [
    {"role": "system", "content": _SYSTEM},
    {"role": "user", "content": _PROMPT},
    {"role": "tool", "tool_call_id": "call_1", "content": _TOOL_RESULT},
]
_OPENAI_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "lookup",
            "description": _TOOL_ARG,
            "parameters": {
                "type": "object",
                "properties": {"q": {"type": "string", "description": _TOOL_ARG}},
            },
        },
    }
]
_ANTHROPIC_TOOLS = [
    {
        "name": "lookup",
        "description": _TOOL_ARG,
        "input_schema": {
            "type": "object",
            "properties": {"q": {"type": "string", "description": _TOOL_ARG}},
        },
    }
]
_GENAI_CONFIG = {
    "tools": [
        {
            "function_declarations": [
                {
                    "name": "lookup",
                    "description": _TOOL_ARG,
                    "parameters": {"properties": {"q": {"description": _TOOL_ARG}}},
                }
            ]
        }
    ]
}


# Log records are checked for prompt, response, tool, and chunk text. The error
# marker is checked in the recorded sinks: the event, the store, the spans,
# warnings, MCP results, and the audit and report.
_LOG_MARKERS = tuple(item for item in _MARKERS if item[0] != "error")


def _labels(text: str, markers: tuple[tuple[str, str], ...] = _MARKERS) -> list[str]:
    return [name for name, marker in markers if marker in text]


def _sync_call(bucket: _Bucket, fail: dict[str, bool]) -> Callable[..., Any]:
    def create(_resource: Any, *_args: Any, **kwargs: Any) -> Any:
        if fail["on"]:
            raise RuntimeError(_ERROR)
        if kwargs.get("stream"):
            return iter(bucket.stream)
        return bucket.response

    return create


def _async_call(bucket: _Bucket, fail: dict[str, bool]) -> Callable[..., Any]:
    async def create(_resource: Any, *_args: Any, **kwargs: Any) -> Any:
        if fail["on"]:
            raise RuntimeError(_ERROR)
        if kwargs.get("stream"):
            return _AsyncIter(bucket.stream)
        return bucket.response

    return create


def _chat_response() -> MockResponse:
    response = MockResponse(
        model="gpt-4o",
        usage=MockUsage(100, 20, 120),
        content=_RESPONSE,
        finish_reason="stop",
    )
    response.choices[0].message.tool_calls = [
        SimpleNamespace(
            id="call_1",
            function=SimpleNamespace(name="lookup", arguments=json.dumps({"q": _TOOL_ARG})),
        )
    ]
    return response


def _chat_stream() -> list[MockChunk]:
    first = MockChunk(content=_CHUNK, model="gpt-4o")
    first.choices[0].delta.tool_calls = [
        SimpleNamespace(index=0, function=SimpleNamespace(name="lookup", arguments=_TOOL_ARG))
    ]
    return [first, MockChunk(content="", model="gpt-4o", usage=MockUsage(100, 20, 120))]


def _responses_response() -> SimpleNamespace:
    usage = SimpleNamespace(
        input_tokens=100,
        output_tokens=20,
        total_tokens=120,
        input_tokens_details=SimpleNamespace(cached_tokens=0),
        output_tokens_details=SimpleNamespace(reasoning_tokens=0),
    )
    return SimpleNamespace(
        model="gpt-4o",
        usage=usage,
        status="completed",
        output_text=_RESPONSE,
        output=[SimpleNamespace(type="function_call", name="lookup", arguments=_TOOL_ARG)],
    )


def _responses_stream(response: Any) -> list[SimpleNamespace]:
    return [SimpleNamespace(delta=_CHUNK), SimpleNamespace(response=response)]


def _anthropic_response() -> SimpleNamespace:
    return SimpleNamespace(
        model="claude-sonnet-4-5",
        stop_reason="end_turn",
        content=[
            SimpleNamespace(type="text", text=_RESPONSE),
            SimpleNamespace(type="tool_use", name="lookup", input={"q": _TOOL_ARG}),
        ],
        usage=SimpleNamespace(input_tokens=100, output_tokens=20),
    )


def _anthropic_stream() -> list[SimpleNamespace]:
    return [
        SimpleNamespace(
            type="message_start",
            message=SimpleNamespace(
                model="claude-sonnet-4-5",
                usage=SimpleNamespace(input_tokens=100),
            ),
        ),
        SimpleNamespace(
            type="content_block_start",
            content_block=SimpleNamespace(type="tool_use", name="lookup", id="t1"),
        ),
        SimpleNamespace(
            type="content_block_delta",
            delta=SimpleNamespace(
                type="input_json_delta",
                partial_json=json.dumps({"q": _TOOL_ARG}),
            ),
        ),
        SimpleNamespace(type="content_block_delta", delta=SimpleNamespace(text=_CHUNK)),
        SimpleNamespace(
            type="message_delta",
            usage=SimpleNamespace(output_tokens=20),
            delta=SimpleNamespace(stop_reason="end_turn"),
        ),
    ]


def _genai_response() -> SimpleNamespace:
    return SimpleNamespace(
        model_version="models/gemini-2.0-flash-001",
        usage_metadata=MockUsageMetadata(100, 20, 120),
        text=_RESPONSE,
        candidates=[
            SimpleNamespace(
                content=SimpleNamespace(
                    parts=[
                        SimpleNamespace(
                            text=None,
                            function_call=SimpleNamespace(name="lookup", args={"q": _TOOL_ARG}),
                        )
                    ]
                )
            )
        ],
    )


def _genai_stream() -> list[SimpleNamespace]:
    return [
        SimpleNamespace(text=_CHUNK, usage_metadata=None),
        SimpleNamespace(text="", usage_metadata=MockUsageMetadata(100, 20, 120)),
    ]


def _vertex_response() -> VertexResponse:
    response = VertexResponse(usage=MockUsageMetadata(100, 20, 120))
    response.text = _RESPONSE  # type: ignore[attr-defined]
    response.candidates = [  # type: ignore[attr-defined]
        SimpleNamespace(
            content=SimpleNamespace(
                parts=[
                    SimpleNamespace(
                        text=_RESPONSE,
                        function_call=SimpleNamespace(name="lookup", args={"q": _TOOL_ARG}),
                    )
                ]
            )
        )
    ]
    return response


def _vertex_stream() -> list[VertexChunk]:
    return [VertexChunk(text=_CHUNK, usage_metadata=MockUsageMetadata(100, 20, 120))]


def _ollama_response() -> SimpleNamespace:
    return SimpleNamespace(
        prompt_eval_count=100,
        eval_count=20,
        response=_RESPONSE,
        done=True,
        message=SimpleNamespace(
            content=_RESPONSE,
            tool_calls=[
                SimpleNamespace(function=SimpleNamespace(name="lookup", arguments=_TOOL_ARG))
            ],
        ),
    )


def _ollama_stream() -> list[SimpleNamespace]:
    return [
        SimpleNamespace(response=_CHUNK, done=False),
        SimpleNamespace(response="", done=True, prompt_eval_count=100, eval_count=20),
    ]


class _OllamaState:
    def __init__(self) -> None:
        self.response: Any = None
        self.stream: list[Any] = []


class _MemorySpan(NonRecordingSpan):
    """Recording stand-in: the API package ships no in-memory exporter."""

    def __init__(self) -> None:
        context = SpanContext(
            trace_id=1,
            span_id=1,
            is_remote=False,
            trace_flags=TraceFlags(1),
        )
        super().__init__(context)
        self.attributes: dict[str, Any] = {}

    def is_recording(self) -> bool:
        return True

    def set_attribute(self, key: str, value: Any) -> None:
        self.attributes[key] = value


class _ExportSpan:
    def __init__(self, name: str) -> None:
        self.name = name
        self.attributes: dict[str, Any] = {}
        self.status: Any = None

    def set_attribute(self, key: str, value: Any) -> None:
        self.attributes[key] = value

    def set_status(self, status: Any) -> None:
        self.status = status

    def is_recording(self) -> bool:
        return True

    def __enter__(self) -> _ExportSpan:
        return self

    def __exit__(self, *_args: object) -> None:
        return None


class _ExportTracer:
    def __init__(self) -> None:
        self.spans: list[_ExportSpan] = []

    def start_as_current_span(
        self, name: str, context: Any = None, kind: Any = None
    ) -> _ExportSpan:
        span = _ExportSpan(name)
        self.spans.append(span)
        return span


def _drop_hooks(hooks: list[Any], classes: set[type]) -> None:
    kept: list[Any] = []
    for item in hooks:
        cls, name, hook, own = item
        if cls in classes and cls.__dict__.get(name) is hook:
            if own is None:
                delattr(cls, name)
            else:
                setattr(cls, name, own)
        else:
            kept.append(item)
    hooks[:] = kept


def _attempt(fn: Callable[[], Any]) -> None:
    try:
        fn()
    except RuntimeError as exc:
        if _TOKEN not in str(exc):
            raise


def _install_llama() -> Any:
    inserted: list[str] = []
    for name in (
        "llama_index",
        "llama_index.core",
        "llama_index.core.callbacks",
        "llama_index.core.callbacks.schema",
    ):
        if name not in sys.modules:
            sys.modules[name] = types.ModuleType(name)
            inserted.append(name)
    schema = sys.modules["llama_index.core.callbacks.schema"]

    class EventPayload:
        RESPONSE = "response"

    class CBEventType:
        LLM = "llm"

    schema.EventPayload = EventPayload  # type: ignore[attr-defined]
    schema.CBEventType = CBEventType  # type: ignore[attr-defined]
    schema._vetch_inserted = inserted  # type: ignore[attr-defined]
    return schema


def _remove_llama(schema: Any) -> None:
    for name in getattr(schema, "_vetch_inserted", ()):
        sys.modules.pop(name, None)


def _audit_args(fmt: str) -> argparse.Namespace:
    return argparse.Namespace(
        window=timedelta(days=7),
        model=None,
        tags=None,
        stored=True,
        session=False,
        expected_capabilities=None,
        format=fmt,
    )


def _report_args(fmt: str) -> argparse.Namespace:
    return argparse.Namespace(
        days=7,
        model=None,
        tags=None,
        top=5,
        top_by="team",
        top_metric="cost",
        format=fmt,
    )


def _capture_cli(fn: Callable[[argparse.Namespace], None], args: argparse.Namespace) -> str:
    stdout = io.StringIO()
    stderr = io.StringIO()
    with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
        try:
            fn(args)
        except SystemExit:
            pass
    return stdout.getvalue() + stderr.getvalue()


def _sqlite_text(path: Path) -> str:
    connection = sqlite3.connect(path)
    try:
        tables = [
            row[0]
            for row in connection.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table'"
            )
        ]
        chunks: list[str] = []
        for table in tables:
            cursor = connection.execute(f'SELECT * FROM "{table}"')
            columns = [item[0] for item in cursor.description or ()]
            chunks.append(" ".join(columns))
            for row in cursor:
                chunks.append(" ".join("" if value is None else str(value) for value in row))
        return "\n".join(chunks)
    finally:
        connection.close()


def test_prompt_text_stays_out_of_recorded_metadata(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Markers survive only as counts, names, and class names, never as text."""
    _isolate(monkeypatch, tmp_path)
    caplog.set_level("DEBUG", logger="vetch")
    saved_path = storage.DB_PATH
    saved_enabled = storage.is_storage_enabled()
    db_path = tmp_path / "usage.db"
    storage.configure_storage(enabled=True, path=db_path)

    fail = {"on": False}
    seen: list[dict[str, Any]] = []

    def _spy(event: dict[str, Any]) -> None:
        seen.append(copy.deepcopy(dict(event)))
        emit_event(event)

    monkeypatch.setattr("vetch.wrapper.emit_event", _spy)
    monkeypatch.setattr("vetch.session.emit_event", _spy)
    monkeypatch.setattr("vetch.sensing.grid.get_carbon_intensity", _fixed_grid({"on": False}))
    monkeypatch.setattr(mcp_tools, "get_carbon_intensity", _fixed_grid({"on": False}))

    chat = _Bucket()
    responses = _Bucket()
    async_chat = _Bucket()
    async_responses = _Bucket()
    sync_client = _OpenAIClient(
        "https://api.openai.com/v1",
        _sync_call(chat, fail),
        _sync_call(responses, fail),
    )
    async_client = _OpenAIClient(
        "https://api.openai.com/v1",
        _async_call(async_chat, fail),
        _async_call(async_responses, fail),
    )
    azure_chat = _Bucket()
    azure_async_chat = _Bucket()
    azure = _OpenAIClient(
        "https://my-eastus-resource.openai.azure.com/openai",
        _sync_call(azure_chat, fail),
        _sync_call(_Bucket(), fail),
    )
    azure_async = _OpenAIClient(
        "https://my-eastus-resource.openai.azure.com/openai",
        _async_call(azure_async_chat, fail),
        _async_call(_Bucket(), fail),
    )
    anth_sync = _Bucket()
    anth_async = _Bucket()
    anth = _AnthropicClient(_sync_call(anth_sync, fail))
    anth_a = _AnthropicClient(_async_call(anth_async, fail))
    genai = _GenAIClient()
    genai_bucket = _Bucket()
    genai_async_bucket = _Bucket()

    def genai_call(**_kwargs: Any) -> Any:
        if fail["on"]:
            raise RuntimeError(_ERROR)
        return genai_bucket.response

    def genai_stream_call(**_kwargs: Any) -> Any:
        if fail["on"]:
            raise RuntimeError(_ERROR)
        return iter(genai_bucket.stream)

    async def genai_call_async(**_kwargs: Any) -> Any:
        if fail["on"]:
            raise RuntimeError(_ERROR)
        return genai_async_bucket.response

    async def genai_stream_async(**_kwargs: Any) -> Any:
        if fail["on"]:
            raise RuntimeError(_ERROR)
        return _AsyncIter(genai_async_bucket.stream)

    genai.models.generate_content = genai_call
    genai.models.generate_content_stream = genai_stream_call
    genai.aio.models.generate_content = genai_call_async
    genai.aio.models.generate_content_stream = genai_stream_async

    vertex_bucket = _Bucket()
    model = MockModel("gemini-1.5-pro")
    model.location = "us-central1"  # type: ignore[attr-defined]

    def vertex_call(_model: Any, *_args: Any, **kwargs: Any) -> Any:
        if fail["on"]:
            raise RuntimeError(_ERROR)
        if kwargs.get("stream"):
            return iter(vertex_bucket.stream)
        return vertex_bucket.response

    async def vertex_call_async(_model: Any, *_args: Any, **kwargs: Any) -> Any:
        if fail["on"]:
            raise RuntimeError(_ERROR)
        if kwargs.get("stream"):
            return _AsyncIter(vertex_bucket.stream)
        return vertex_bucket.response

    model.generate_content = vertex_call  # type: ignore[method-assign]
    model.generate_content_async = vertex_call_async  # type: ignore[method-assign]

    state = _OllamaState()

    class _OllamaClient:
        def chat(self, *_args: Any, **kwargs: Any) -> Any:
            if fail["on"]:
                raise RuntimeError(_ERROR)
            if kwargs.get("stream"):
                return iter(state.stream)
            return state.response

        def generate(self, *_args: Any, **_kwargs: Any) -> Any:
            if fail["on"]:
                raise RuntimeError(_ERROR)
            return state.response

    class _OllamaAsyncClient:
        async def chat(self, *_args: Any, **kwargs: Any) -> Any:
            if fail["on"]:
                raise RuntimeError(_ERROR)
            if kwargs.get("stream"):
                return _AsyncIter(state.stream)
            return state.response

        async def generate(self, *_args: Any, **_kwargs: Any) -> Any:
            if fail["on"]:
                raise RuntimeError(_ERROR)
            return state.response

    ollama_classes = {_OllamaClient, _OllamaAsyncClient}
    schema = _install_llama()
    live_span = _MemorySpan()
    warned: list[warnings.WarningMessage] = []
    langchain_handler: Any = None
    llama_handler: Any = None

    def _fill() -> None:
        chat.response = async_chat.response = _chat_response()
        chat.stream = async_chat.stream = _chat_stream()
        azure_chat.response = azure_async_chat.response = _chat_response()
        azure_chat.stream = azure_async_chat.stream = _chat_stream()
        response = _responses_response()
        responses.response = async_responses.response = response
        responses.stream = async_responses.stream = _responses_stream(response)
        anth_sync.response = anth_async.response = _anthropic_response()
        anth_sync.stream = anth_async.stream = _anthropic_stream()
        genai_bucket.response = genai_async_bucket.response = _genai_response()
        genai_bucket.stream = genai_async_bucket.stream = _genai_stream()
        vertex_bucket.response = _vertex_response()
        vertex_bucket.stream = _vertex_stream()
        state.response = _ollama_response()
        state.stream = _ollama_stream()

    def _drive() -> None:
        _fill()
        _attempt(
            lambda: _run_sync(
                lambda: sync_client.chat.completions.create(
                    model="gpt-4o", messages=_OPENAI_MESSAGES, tools=_OPENAI_TOOLS
                )
            )
        )
        async def chat_async() -> None:
            await async_client.chat.completions.create(
                model="gpt-4o", messages=_OPENAI_MESSAGES, tools=_OPENAI_TOOLS
            )

        _attempt(lambda: _run_async(chat_async))

        def chat_stream() -> None:
            stream = sync_client.chat.completions.create(
                model="gpt-4o",
                messages=_OPENAI_MESSAGES,
                tools=_OPENAI_TOOLS,
                stream=True,
            )
            list(stream)

        _attempt(lambda: _run_sync(chat_stream))

        async def chat_stream_async() -> None:
            stream = await async_client.chat.completions.create(
                model="gpt-4o",
                messages=_OPENAI_MESSAGES,
                tools=_OPENAI_TOOLS,
                stream=True,
            )
            async for _chunk in stream:
                pass

        _attempt(lambda: _run_async(chat_stream_async))
        _attempt(
            lambda: _run_sync(
                lambda: sync_client.responses.create(
                    model="gpt-4o", input=_PROMPT, instructions=_SYSTEM
                )
            )
        )

        async def responses_async() -> None:
            await async_client.responses.create(
                model="gpt-4o", input=_PROMPT, instructions=_SYSTEM
            )

        _attempt(lambda: _run_async(responses_async))

        def responses_stream() -> None:
            stream = sync_client.responses.create(
                model="gpt-4o", input=_PROMPT, instructions=_SYSTEM, stream=True
            )
            list(stream)

        _attempt(lambda: _run_sync(responses_stream))

        async def responses_stream_async() -> None:
            stream = await async_client.responses.create(
                model="gpt-4o", input=_PROMPT, instructions=_SYSTEM, stream=True
            )
            async for _chunk in stream:
                pass

        _attempt(lambda: _run_async(responses_stream_async))
        _attempt(
            lambda: _run_sync(
                lambda: anth.messages.create(
                    model="claude-sonnet-4-5",
                    max_tokens=32,
                    system=_SYSTEM,
                    messages=[
                        {"role": "user", "content": _PROMPT},
                        {"role": "user", "content": _TOOL_RESULT},
                    ],
                    tools=_ANTHROPIC_TOOLS,
                )
            )
        )

        async def anth_call() -> None:
            await anth_a.messages.create(
                model="claude-sonnet-4-5",
                max_tokens=32,
                system=_SYSTEM,
                messages=[{"role": "user", "content": _PROMPT}],
                tools=_ANTHROPIC_TOOLS,
            )

        _attempt(lambda: _run_async(anth_call))

        def anth_stream() -> None:
            stream = anth.messages.create(
                model="claude-sonnet-4-5",
                max_tokens=32,
                system=_SYSTEM,
                messages=[{"role": "user", "content": _PROMPT}],
                tools=_ANTHROPIC_TOOLS,
                stream=True,
            )
            list(stream)

        _attempt(lambda: _run_sync(anth_stream))

        async def anth_stream_async() -> None:
            stream = await anth_a.messages.create(
                model="claude-sonnet-4-5",
                max_tokens=32,
                system=_SYSTEM,
                messages=[{"role": "user", "content": _PROMPT}],
                tools=_ANTHROPIC_TOOLS,
                stream=True,
            )
            async for _chunk in stream:
                pass

        _attempt(lambda: _run_async(anth_stream_async))
        contents = f"{_SYSTEM}\n{_PROMPT}\n{_TOOL_RESULT}"
        _attempt(
            lambda: _run_sync(
                lambda: genai.models.generate_content(
                    model="models/gemini-2.0-flash-001",
                    contents=contents,
                    config=_GENAI_CONFIG,
                )
            )
        )

        async def genai_async_call() -> None:
            await genai.aio.models.generate_content(
                model="models/gemini-2.0-flash-001",
                contents=contents,
                config=_GENAI_CONFIG,
            )

        _attempt(lambda: _run_async(genai_async_call))

        def genai_stream() -> None:
            stream = genai.models.generate_content_stream(
                model="models/gemini-2.0-flash-001",
                contents=contents,
                config=_GENAI_CONFIG,
            )
            list(stream)

        _attempt(lambda: _run_sync(genai_stream))

        async def genai_stream_call_async() -> None:
            stream = await genai.aio.models.generate_content_stream(
                model="models/gemini-2.0-flash-001",
                contents=contents,
                config=_GENAI_CONFIG,
            )
            async for _chunk in stream:
                pass

        _attempt(lambda: _run_async(genai_stream_call_async))
        _attempt(lambda: model.generate_content(contents=contents, config=_GENAI_CONFIG))

        async def vertex_async() -> None:
            await model.generate_content_async(contents=contents, config=_GENAI_CONFIG)

        _attempt(lambda: asyncio.run(vertex_async()))
        _attempt(lambda: list(model.generate_content(contents=contents, stream=True)))

        async def vertex_stream_async() -> None:
            stream = await model.generate_content_async(contents=contents, stream=True)
            async for _chunk in stream:
                pass

        _attempt(lambda: asyncio.run(vertex_stream_async()))
        ollama = _OllamaClient()
        ollama_async = _OllamaAsyncClient()
        _attempt(
            lambda: _run_sync(
                lambda: ollama.chat(
                    model="llama-3.1-8b", messages=_OPENAI_MESSAGES, tools=_OPENAI_TOOLS
                )
            )
        )

        async def ollama_async_call() -> None:
            await ollama_async.chat(
                model="llama-3.1-8b", messages=_OPENAI_MESSAGES, tools=_OPENAI_TOOLS
            )

        _attempt(lambda: _run_async(ollama_async_call))

        def ollama_stream() -> None:
            stream = ollama.chat(
                model="llama-3.1-8b",
                messages=_OPENAI_MESSAGES,
                tools=_OPENAI_TOOLS,
                stream=True,
            )
            list(stream)

        _attempt(lambda: _run_sync(ollama_stream))

        async def ollama_stream_async() -> None:
            stream = await ollama_async.chat(
                model="llama-3.1-8b",
                messages=_OPENAI_MESSAGES,
                tools=_OPENAI_TOOLS,
                stream=True,
            )
            async for _chunk in stream:
                pass

        _attempt(lambda: _run_async(ollama_stream_async))
        _attempt(
            lambda: _run_sync(lambda: ollama.generate(model="llama-3.1-8b", prompt=_PROMPT))
        )
        _attempt(
            lambda: _run_sync(
                lambda: azure.chat.completions.create(
                    model="gpt-4o", messages=_OPENAI_MESSAGES, tools=_OPENAI_TOOLS
                )
            )
        )

        async def azure_async_call() -> None:
            await azure_async.chat.completions.create(
                model="gpt-4o", messages=_OPENAI_MESSAGES, tools=_OPENAI_TOOLS
            )

        _attempt(lambda: _run_async(azure_async_call))

        def azure_stream() -> None:
            stream = azure.chat.completions.create(
                model="gpt-4o",
                messages=_OPENAI_MESSAGES,
                tools=_OPENAI_TOOLS,
                stream=True,
            )
            list(stream)

        _attempt(lambda: _run_sync(azure_stream))

        async def azure_stream_async() -> None:
            stream = await azure_async.chat.completions.create(
                model="gpt-4o",
                messages=_OPENAI_MESSAGES,
                tools=_OPENAI_TOOLS,
                stream=True,
            )
            async for _chunk in stream:
                pass

        _attempt(lambda: _run_async(azure_stream_async))

        if fail["on"]:
            return

        vetch.record_usage(
            "gpt-4o",
            1000,
            200,
            region="us-east-1",
            tags={"trace": _DIGEST, "request": _UUID},
        )
        vetch.record_usage("not-a-published-model", 20, 4, region="us-east-1")

        from vetch.integrations.langchain import VetchCallbackHandler as LangChainHandler
        from vetch.integrations.llamaindex import VetchCallbackHandler as LlamaHandler

        nonlocal langchain_handler, llama_handler
        langchain_handler = LangChainHandler(region="us-east-1")
        langchain_handler.on_llm_start(
            {},
            [_PROMPT],
            invocation_params={"tools": _OPENAI_TOOLS},
            run_id="llm-1",
        )
        langchain_handler.on_chat_model_start(
            {},
            [[SimpleNamespace(content=_SYSTEM), SimpleNamespace(content=_PROMPT)]],
            invocation_params={"tools": _OPENAI_TOOLS},
            run_id="chat-1",
        )
        langchain_handler.on_llm_new_token(_CHUNK)
        langchain_handler.on_llm_end(
            SimpleNamespace(
                generations=[
                    [
                        SimpleNamespace(
                            text=_RESPONSE,
                            message=SimpleNamespace(
                                content=_RESPONSE,
                                tool_calls=[{"name": "lookup", "args": {"q": _TOOL_ARG}}],
                                usage_metadata={
                                    "input_tokens": 11,
                                    "output_tokens": 7,
                                    "total_tokens": 18,
                                },
                            ),
                        )
                    ]
                ],
                llm_output={
                    "token_usage": {
                        "prompt_tokens": 11,
                        "completion_tokens": 7,
                        "total_tokens": 18,
                    },
                    "model_name": "gpt-4o",
                },
            ),
            run_id="llm-end",
        )
        langchain_handler.on_llm_error(RuntimeError(_ERROR), run_id="llm-1")

        llama_handler = LlamaHandler(region="us-east-1")
        event_type = schema.CBEventType.LLM
        payload = {
            schema.EventPayload.RESPONSE: SimpleNamespace(
                raw=SimpleNamespace(
                    model="gpt-4o",
                    usage=SimpleNamespace(prompt_tokens=12, completion_tokens=4),
                    text=_RESPONSE,
                ),
                text=_RESPONSE,
                message=SimpleNamespace(content=_RESPONSE),
            ),
            "messages": [_PROMPT, _SYSTEM],
            "tool_result": _TOOL_RESULT,
        }
        llama_handler.on_event_start(event_type, payload, event_id="llama-1")
        llama_handler.on_event_end(event_type, payload, event_id="llama-1")

    try:
        assert patch_openai_client(sync_client)
        assert patch_openai_client(async_client)
        assert patch_openai_client(azure)
        assert patch_openai_client(azure_async)
        assert patch_anthropic_client(anth)
        assert patch_anthropic_client(anth_a)
        patch_genai_client(genai)
        assert patch_vertexai_model(model)
        hook_ollama_methods(
            "ollama",
            SimpleNamespace(Client=_OllamaClient, AsyncClient=_OllamaAsyncClient),
        )
        with warnings.catch_warnings(record=True) as warned:
            warnings.simplefilter("always")
            with trace.use_span(live_span, end_on_exit=False):
                _drive()
                fail["on"] = True
                try:
                    _drive()
                finally:
                    fail["on"] = False
            storage.flush_storage()
            mcp_blob = json.dumps(
                {
                    "estimate": mcp_tools.vetch_estimate(
                        "gpt-4o", 100, 20, region="us-east-1"
                    ),
                    "compare": mcp_tools.vetch_compare(
                        ["gpt-4o", "claude-sonnet-4-5"], 100, 20, region="us-east-1"
                    ),
                    "stats": mcp_tools.vetch_session_stats(),
                    "status": mcp_tools.vetch_status(),
                    "grid": mcp_tools.vetch_grid_intensity("us-east-1"),
                    "cleanest": mcp_tools.vetch_cleanest_region(
                        ["us-east-1", "eu-west-1"]
                    ),
                    "registry": mcp_tools.vetch_registry_lookup("gpt-4o"),
                    "budget": mcp_tools.vetch_check_budget(),
                },
                default=str,
            )
            cli_blob = "\n".join(
                _capture_cli(fn, args)
                for fn, args in (
                    (audit, _audit_args("text")),
                    (audit, _audit_args("json")),
                    (audit, _audit_args("markdown")),
                    (report, _report_args("text")),
                    (report, _report_args("json")),
                    (report, _report_args("markdown")),
                )
            )
        tracer = _ExportTracer()
        for event in seen:
            export_event_as_span(event, tracer=tracer)
        exported = json.dumps(
            [
                {"name": span.name, "attributes": span.attributes, "status": span.status}
                for span in tracer.spans
            ],
            default=str,
        )
        event_blob = json.dumps(seen, default=str)
        log_blob = "\n".join(
            [caplog.text]
            + [record.getMessage() for record in caplog.records]
            + [record.exc_text or "" for record in caplog.records]
        )
        warning_blob = "\n".join(f"{item.category.__name__}: {item.message}" for item in warned)
        store_blob = _sqlite_text(db_path)
        handler_blob = json.dumps(
            {
                "langchain": list(getattr(langchain_handler, "events", [])),
                "llamaindex": list(getattr(llama_handler, "events", [])),
            },
            default=str,
        )
        sinks = {
            "emitted events": event_blob + handler_blob,
            "sqlite": store_blob,
            "spans": json.dumps(live_span.attributes, default=str) + exported,
            "log records": log_blob,
            "warnings": warning_blob,
            "mcp": mcp_blob,
            "audit and report": cli_blob,
        }
        problems = [
            f"{sink} contains {', '.join(found)}"
            for sink, blob in sinks.items()
            if (found := _labels(blob, _LOG_MARKERS if sink == "log records" else _MARKERS))
        ]
        assert not problems, "; ".join(problems)
        assert len(seen) >= 20
        assert db_path.is_file()
        assert "total_requests" in cli_blob
        assert '"total_requests": 0' not in cli_blob
        assert langchain_handler is not None and langchain_handler.call_count >= 1
        assert llama_handler is not None and llama_handler.call_count == 1
        assert _DIGEST in event_blob
        assert _UUID in event_blob
        assert "gpt-4o" in event_blob
    finally:
        unpatch_openai_client(sync_client)
        unpatch_openai_client(async_client)
        unpatch_openai_client(azure)
        unpatch_openai_client(azure_async)
        unpatch_anthropic_client(anth)
        unpatch_anthropic_client(anth_a)
        unpatch_genai_client(genai)
        unpatch_vertexai_model(model)
        _drop_hooks(instrumentation._method_hooks, ollama_classes)
        _remove_llama(schema)
        storage.shutdown_storage()
        storage.DB_PATH = saved_path
        storage.configure_storage(enabled=saved_enabled, path=saved_path)
