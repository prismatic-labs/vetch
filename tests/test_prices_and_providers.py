"""What a call costs in the mode it was served, and providers that were half seen.

Price modes come from the providers' pricing pages (see registry/PROVENANCE.md).
The provider tests run the real SDKs over a mock transport where one is installed.
"""

from __future__ import annotations

import asyncio
import importlib
import json
import os
import sys
import types
from collections.abc import Iterator
from types import SimpleNamespace as NS
from typing import Any
from unittest.mock import Mock

import pytest

import vetch
from vetch.calculation import calculate_energy, price_mode_adjustment
from vetch.emitter import BufferedEmitter, set_test_emitter


def _sdk(name: str) -> Any:
    if os.environ.get("VETCH_REQUIRE_PROVIDER_SDKS") == "1":
        return importlib.import_module(name)
    return pytest.importorskip(name)


@pytest.fixture
def events() -> Iterator[list[dict[str, Any]]]:
    buffer = BufferedEmitter()
    set_test_emitter(buffer)
    vetch.instrument(region="DE")
    yield buffer.events
    vetch.uninstrument()
    vetch._default_region = None  # instrument() keeps it across uninstrument()
    set_test_emitter(None)


# --- price modes -------------------------------------------------------------


@pytest.mark.parametrize(
    "model,mode,factor",
    [
        ("gpt-5.5", {"service_tier": "default"}, 1.0),
        ("gpt-5.5", {"service_tier": "flex"}, 0.5),
        ("gpt-5.5", {"service_tier": "priority"}, 2.5),
        ("gpt-6.2-sol", {"service_tier": "fast"}, 2.0),
        ("gpt-6.2-sol", {"service_tier": "flex"}, None),  # not offered
        ("gpt-4o", {"service_tier": "flex"}, None),  # no published price here
        ("claude-opus-5", {"speed": "fast"}, 2.0),
        ("claude-opus-5", {"speed": "fast", "inference_geo": "us"}, 2.2),
        ("claude-sonnet-4-5", {"service_tier": "batch"}, 0.5),
        ("claude-sonnet-4-5", {"inference_geo": "us"}, None),  # only 4.6 and later
    ],
)
def test_price_modes(model: str, mode: dict[str, Any], factor: float | None) -> None:
    got, _labels, warnings, _fees = price_mode_adjustment(model, "x", mode)
    if factor is None:
        assert got is None and warnings
    else:
        assert got == pytest.approx(factor)


def test_web_searches_are_charged() -> None:
    _, _, _, fees = price_mode_adjustment(
        "claude-opus-5", "anthropic", {"web_search_requests": 3}
    )
    assert fees == pytest.approx(0.03)


def _transport(sdk: Any, payload: dict[str, Any]) -> Any:
    roots = [cls.__module__.partition(".")[0] for cls in sdk.DefaultHttpxClient.__mro__]
    httpx = importlib.import_module(next(r for r in roots if r in ("httpx", "httpx2")))
    return httpx.Client(transport=httpx.MockTransport(lambda _: httpx.Response(200, json=payload)))


def test_openai_flex_is_half_price(events: list[dict[str, Any]]) -> None:
    openai = _sdk("openai")
    usage = {"prompt_tokens": 1000, "completion_tokens": 500, "total_tokens": 1500}
    message = {"role": "assistant", "content": "hi"}
    answer = {
        "id": "x",
        "object": "chat.completion",
        "created": 1,
        "model": "gpt-5.5",
        "service_tier": "flex",
        "choices": [{"index": 0, "finish_reason": "stop", "message": message}],
        "usage": usage,
    }
    client = openai.OpenAI(api_key="k", http_client=_transport(openai, answer))
    client.chat.completions.create(model="gpt-5.5", messages=[])
    (event,) = events
    assert event["service_tier"] == "flex"
    assert event["estimated_cost_usd"] == pytest.approx(0.01)  # $5/$30 per M, halved


def test_anthropic_fast_mode_and_web_search(events: list[dict[str, Any]]) -> None:
    anthropic = _sdk("anthropic")
    usage = {
        "input_tokens": 1000,
        "output_tokens": 500,
        "speed": "fast",
        "server_tool_use": {"web_search_requests": 2, "web_fetch_requests": 0},
    }
    answer = {
        "id": "m",
        "type": "message",
        "role": "assistant",
        "model": "claude-opus-5",
        "content": [{"type": "text", "text": "hi"}],
        "stop_reason": "end_turn",
        "stop_sequence": None,
        "usage": usage,
    }
    client = anthropic.Anthropic(api_key="k", http_client=_transport(anthropic, answer))
    client.messages.create(model="claude-opus-5", max_tokens=9, messages=[])
    (event,) = events
    # $5/$25 per M doubled, plus two searches at $10 per 1,000.
    assert event["estimated_cost_usd"] == pytest.approx(0.035 + 0.02)
    assert event["estimated_cost_tools_usd"] == pytest.approx(0.02)


def test_cached_tokens_without_a_published_price_are_an_upper_bound() -> None:
    vetch_record = vetch.record_usage("gemini-2.5-pro", 10_000, 100, cache_read_tokens=9000)
    assert vetch_record["estimated_cost_usd"] == pytest.approx(10_000 * 1.25e-6 + 100 * 1e-5)
    assert any("upper bound" in w for w in vetch_record.get("vetch_warnings") or [])


# --- Gemini --------------------------------------------------------------------


def test_gemini_reports_its_model_and_cached_tokens() -> None:
    from vetch.providers.genai import extract_model, extract_usage

    usage = NS(
        prompt_token_count=10_000,
        candidates_token_count=100,
        total_token_count=10_100,
        cached_content_token_count=9000,
    )
    response = Mock(spec=["model_version", "usage_metadata"])
    response.model_version = "gemini-2.5-pro"
    response.usage_metadata = usage
    assert extract_model(response) == "gemini-2.5-pro"
    assert extract_usage(response)[1] == 9000


# --- Ollama --------------------------------------------------------------------


@pytest.fixture
def fake_ollama(monkeypatch: pytest.MonkeyPatch) -> Any:
    """Enough of the ollama package to see what Vetch hooks."""
    final = NS(done=True, prompt_eval_count=100, eval_count=50, message=NS(content="!"))
    chunks = [NS(done=False, message=NS(content="Hi")), final]

    class Client:
        def chat(self, model: str = "", messages: Any = None, stream: bool = False) -> Any:
            return iter(chunks) if stream else final

        def generate(self, model: str = "", prompt: str = "", stream: bool = False) -> Any:
            return final

    class AsyncClient:
        async def chat(self, model: str = "", messages: Any = None, stream: bool = False) -> Any:
            if not stream:
                return final

            async def gen() -> Any:
                for chunk in chunks:
                    yield chunk

            return gen()

        async def generate(self, model: str = "", prompt: str = "", stream: bool = False) -> Any:
            return final

    module = types.ModuleType("ollama")
    module.Client = Client  # type: ignore[attr-defined]
    module.AsyncClient = AsyncClient  # type: ignore[attr-defined]
    module._client = Client()  # type: ignore[attr-defined]
    module.chat = module._client.chat  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "ollama", module)
    return module


def test_ollama_streams_async_and_module_functions(
    fake_ollama: Any, events: list[dict[str, Any]]
) -> None:
    list(fake_ollama.Client().chat(model="m", stream=True))

    async def run() -> None:
        await fake_ollama.AsyncClient().chat(model="m")
        async for _ in await fake_ollama.AsyncClient().chat(model="m", stream=True):
            pass

    asyncio.run(run())
    fake_ollama.chat(model="m")
    assert [e["usage"]["text"]["input_tokens"] for e in events] == [100, 100, 100, 100]


# --- MCP -----------------------------------------------------------------------


def _mcp_1() -> None:
    """The server is written for mcp 1.x, which the ``mcp`` extra requires."""
    pytest.importorskip("mcp")
    from importlib.metadata import version

    if not version("mcp").startswith("1."):
        pytest.skip("vetch[mcp] requires mcp<2")


def test_mcp_resources_accept_the_sdks_url_type() -> None:
    _mcp_1()
    from pydantic import AnyUrl

    from vetch.mcp.server import handle_read_resource

    assert json.loads(asyncio.run(handle_read_resource(AnyUrl("vetch://config"))))["output"]


def test_mcp_session_stats_read_the_applications_stored_calls(tmp_path: Any) -> None:
    from vetch import storage
    from vetch.mcp.tools import vetch_session_stats

    default_path = storage.DB_PATH
    storage.configure_storage(True, tmp_path / "usage.db")
    try:
        assert vetch_session_stats()["source"] == "this server only"  # nothing stored yet
        for _ in range(3):
            vetch.record_usage("gpt-4o", 1000, 500)
        storage.flush_storage()
        stats = vetch_session_stats()
        assert (stats["source"], stats["total_requests"]) == ("local storage", 3)
    finally:
        storage.configure_storage(False, default_path)


def test_no_greenest_across_measured_and_guessed_energy() -> None:
    from vetch.mcp.tools import vetch_compare

    mixed = vetch_compare(
        models=["gpt-4o-mini", "claude-haiku-5-5"], input_tokens=10, output_tokens=10
    )
    assert not any(row["is_greenest"] for row in mixed["comparisons"])
    assert "no model is marked greenest" in mixed["comparison_warning"]
    measured = vetch_compare(models=["gpt-4o-mini", "gpt-4.1"], input_tokens=10, output_tokens=10)
    assert sum(row["is_greenest"] for row in measured["comparisons"]) == 1


# --- LlamaIndex ----------------------------------------------------------------


def test_llamaindex_handler_works_with_its_callback_manager() -> None:
    pytest.importorskip("llama_index.core")
    from llama_index.core.callbacks import CallbackManager
    from llama_index.core.llms import MockLLM

    from vetch.integrations.llamaindex import VetchCallbackHandler

    handler = VetchCallbackHandler(region="DE")
    llm = MockLLM(max_tokens=3, callback_manager=CallbackManager([handler]))
    assert llm.complete("a b c").text  # used to raise AttributeError


# --- energy --------------------------------------------------------------------


@pytest.mark.parametrize(
    "model,published_medium_wh",
    [("claude-3.5-sonnet", 3.638), ("claude-3.5-haiku", 4.464), ("llama-3-70b", 2.871)],
)
def test_measured_energy_matches_the_paper(model: str, published_medium_wh: float) -> None:
    # Jegham et al. v6, Table 4: per query, 1k in and 1k out, including AWS PUE 1.14.
    wh, tier, *_ = calculate_energy(1000, 1000, model)
    assert tier == 1
    assert wh == pytest.approx(published_medium_wh / 1.14, rel=0.01)
