"""What a call costs in the mode it was served, and providers that were half seen.

Price modes come from the providers' pricing pages (see registry/PROVENANCE.md).
The provider tests run the real SDKs over a mock transport where one is installed.
"""

from __future__ import annotations

import asyncio
import importlib
import importlib.util
import json
import os
import sys
import types
from collections.abc import Iterator
from datetime import datetime, timedelta, timezone
from pathlib import Path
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
    # gpt-5.4-pro publishes no cached-input price: $30 in and $180 out per M.
    vetch_record = vetch.record_usage("gpt-5.4-pro", 10_000, 100, cache_read_tokens=9000)
    assert vetch_record["estimated_cost_usd"] == pytest.approx(10_000 * 3e-5 + 100 * 1.8e-4)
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
    assert "Not enough evidence to name a greenest model" in mixed["comparison_warning"]
    assert "claude-haiku-5-5" in mixed["comparison_warning"]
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


# --- 0.13.1: batch once, dated prices, no greenest without evidence ------------


def test_a_reported_batch_call_is_discounted_once(events: list[dict[str, Any]]) -> None:
    anthropic = _sdk("anthropic")
    usage = {"input_tokens": 1000, "output_tokens": 500, "service_tier": "batch"}
    answer = {
        "id": "m",
        "type": "message",
        "role": "assistant",
        # A "-batch" name used to take 50% off, then the reported tier another 50%.
        "model": "claude-sonnet-4-6-batch",
        "content": [{"type": "text", "text": "hi"}],
        "stop_reason": "end_turn",
        "stop_sequence": None,
        "usage": usage,
    }
    client = anthropic.Anthropic(api_key="k", http_client=_transport(anthropic, answer))
    client.messages.create(model="claude-sonnet-4-6-batch", max_tokens=9, messages=[])
    (event,) = events
    assert event["estimated_cost_usd"] == pytest.approx((0.003 + 0.0075) / 2)  # $3/$15 per M
    assert event["is_batch"] is True


def _utc(*args: int) -> datetime:
    return datetime(*args, tzinfo=timezone.utc)


@pytest.mark.parametrize("model", ["gemini-3.6-flash", "gemini-3.8-flash"])
def test_gemini_flash_introductory_price_ends_with_2026(model: str) -> None:
    from vetch.calculation import calculate_cost

    last_day = calculate_cost(1000, 1000, model, at=_utc(2026, 12, 31, 23, 59))
    first_day = calculate_cost(1000, 1000, model, at=_utc(2027, 1, 1))
    assert last_day[1:3] == pytest.approx((0.00075, 0.00375))
    assert first_day[1:3] == pytest.approx((0.0015, 0.0075))
    # 00:30 in Berlin on New Year's Day is still 2026 in UTC.
    berlin = timezone(timedelta(hours=1))
    assert calculate_cost(1000, 1000, model, at=datetime(2027, 1, 1, 0, 30, tzinfo=berlin))[
        1
    ] == pytest.approx(0.00075)
    # Cached input stays a tenth of input in both periods.
    cached = calculate_cost(1000, 0, model, cache_read_tokens=1000, at=_utc(2026, 12, 1))
    assert cached[4] == pytest.approx(0.000075)


def test_gemini_api_price_on_vertex_carries_a_warning() -> None:
    event = vetch.record_usage("gemini-3.8-flash", 100, 100, provider_hint="vertexai", emit=False)
    assert any("Vertex AI may bill" in w for w in event["vetch_warnings"])
    plain = vetch.record_usage("gemini-3.8-flash", 100, 100, provider_hint="google", emit=False)
    assert not any("Vertex AI may bill" in w for w in plain.get("vetch_warnings") or [])


def test_effective_price_picks_the_period_that_contains_the_day() -> None:
    from vetch.calculation import effective_price

    row = {
        "usd_per_1k_input": 1.0,
        "usd_per_1k_output": 2.0,
        "price_periods": [
            {"effective_until": "2026-01-01", "usd_per_1k_input": 0.5},
            {
                "effective_from": "2026-06-01",
                "effective_until": "2026-07-01",
                "usd_per_1k_output": 9.0,
            },
        ],
    }
    assert effective_price(row, _utc(2025, 12, 31))["usd_per_1k_input"] == 0.5
    assert effective_price(row, _utc(2026, 3, 1))["usd_per_1k_input"] == 1.0
    june = effective_price(row, _utc(2026, 6, 15))
    assert (june["usd_per_1k_input"], june["usd_per_1k_output"]) == (1.0, 9.0)
    assert effective_price(row, _utc(2026, 7, 1))["usd_per_1k_output"] == 2.0


def test_registry_check_rejects_bad_price_periods(monkeypatch: pytest.MonkeyPatch) -> None:
    spec = importlib.util.spec_from_file_location(
        "check_registry_freshness",
        Path(__file__).resolve().parent.parent / "scripts" / "check_registry_freshness.py",
    )
    assert spec is not None and spec.loader is not None
    check = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(check)
    assert check.check_price_periods() == [], "the shipped registry is clean"

    bad = {
        "m": {
            "usd_per_1k_input": 1.0,
            "price_periods": [
                {
                    "effective_from": "2026-05-01",
                    "effective_until": "2026-04-01",
                    "as_of": "2026-01-01",
                    "usd_per_1k_input": 0.5,
                },
                {"effective_until": "2026-06-01", "usd_per_1k_input": -1},
                {"effective_from": "not a date", "as_of": "2026-01-01"},
            ],
        }
    }
    monkeypatch.setattr(check, "_load", lambda name: bad)
    errors = "\n".join(check.check_price_periods())
    for expected in (
        "starts on or after it ends",
        "has no as_of",
        "must be a number of zero or more",
        "unparseable effective_from",
        "overrides no price",
        "overlaps an earlier period",
    ):
        assert expected in errors, expected


def test_compare_names_no_greenest_among_estimates() -> None:
    from vetch.mcp.tools import vetch_compare

    guesses = vetch_compare(
        models=["claude-sonnet-5-5", "claude-opus-5", "claude-haiku-5-5"],
        input_tokens=10,
        output_tokens=10,
    )
    assert not any(row["is_greenest"] for row in guesses["comparisons"])
    assert "Not enough evidence" in guesses["comparison_warning"]


def test_compare_names_no_greenest_on_a_tie() -> None:
    from vetch.mcp.tools import _greenest

    rows = [
        {"model": "a", "energy_tier": 1, "carbon_g": 1.0},
        {"model": "b", "energy_tier": 0, "carbon_g": 1.0},
        {"model": "c", "energy_tier": 2, "carbon_g": 2.0},
    ]
    greenest, reason = _greenest(rows)
    assert greenest is None and reason is not None and "a, b have the same figure" in reason
    rows[1]["carbon_g"] = 0.5
    assert _greenest(rows) == (rows[1], None), "tier 0 is a measurement, not a guess"


# --- 0.13.1: every price dated, long context, open weights ------------------------


@pytest.mark.parametrize(
    "model,short,long_",
    [
        # OpenAI pricing page, 2026-12-06: above 272K input tokens, 2x input, 1.5x output.
        ("gpt-5.4", (2.50, 15.00), (5.00, 22.50)),
        ("gpt-5.4-pro", (30.00, 180.00), (60.00, 270.00)),
    ],
)
def test_gpt_5_4_long_context_price(
    model: str, short: tuple[float, float], long_: tuple[float, float]
) -> None:
    from vetch.calculation import calculate_cost

    _, cost_in, cost_out, *_ = calculate_cost(272_000, 1_000_000, model)
    assert (cost_in / 0.272, cost_out) == pytest.approx(short)
    _, cost_in, cost_out, *_ = calculate_cost(1_000_000, 1_000_000, model)
    assert (cost_in, cost_out) == pytest.approx(long_)


def test_a_price_no_longer_published_says_so() -> None:
    # gemini-1.5-pro left the pricing page with no shutdown date on the deprecations page.
    event = vetch.record_usage("gemini-1.5-pro", 100, 100, emit=False)
    assert event["estimated_cost_usd"] is not None, "the last published price is kept"
    assert any("no longer on its provider's pricing page" in w for w in event["vetch_warnings"])
    current = vetch.record_usage("gpt-4o", 100, 100, emit=False)
    assert not any("no longer" in w for w in current.get("vetch_warnings") or [])


@pytest.mark.parametrize("model", ["llama-3.1-70b", "mixtral-8x7b", "gemma-4-31b-it"])
def test_open_weights_have_no_list_price(model: str) -> None:
    from vetch.calculation import calculate_cost

    assert calculate_cost(1000, 1000, model)[-1] == "none"
    hosted = vetch.record_usage(model, 1000, 1000, emit=False)
    assert hosted["estimated_cost_usd"] is None, "a host charges for it; $0 would say free"
    own = vetch.record_usage(model, 1000, 1000, provider_hint="self-hosted", emit=False)
    assert own["estimated_cost_usd"] == 0


def test_registry_check_wants_every_price_dated(monkeypatch: pytest.MonkeyPatch) -> None:
    spec = importlib.util.spec_from_file_location(
        "check_registry_freshness",
        Path(__file__).resolve().parent.parent / "scripts" / "check_registry_freshness.py",
    )
    assert spec is not None and spec.loader is not None
    check = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(check)
    assert check.check_price_dates() == [], "the shipped registry is clean"
    src = "https://example.org/pricing"
    rows = {
        "undated": {"usd_per_1k_input": 1.0, "source": src},
        "checked": {"usd_per_1k_input": 1.0, "as_of": "2026-12-06", "source": src},
        "gone": {"usd_per_1k_input": 1.0, "unlisted_since": "2026-12-6", "source": src},
        "unsourced": {"usd_per_1k_input": 1.0, "as_of": "2026-12-06"},
        "gemini-x": {"usd_per_1k_input": 1.0, "as_of": "2026-12-06", "source": src},
        "open": {"usd_per_1k_input": 0.0, "cost_scope": "model_license_only"},
    }
    monkeypatch.setattr(check, "_load", lambda name: rows)
    errors = check.check_price_dates()
    assert len(errors) == 4, errors
    assert any("'undated' has neither as_of" in e for e in errors)
    assert any("'gone'" in e and "unlisted_since" in e for e in errors)  # not YYYY-MM-DD
    assert any("'unsourced' needs a source" in e for e in errors)
    assert any("'gemini-x' needs a billing_route" in e for e in errors)
