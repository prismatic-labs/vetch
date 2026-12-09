"""Blank prices, and the limits that have to notice them: budgets and the kill switch."""

from __future__ import annotations

import logging
import os
from typing import Any

import pytest

import vetch
from vetch import record_usage
from vetch._stall import apply_stall_action
from vetch.budget import (
    check_budgets,
    clear_budgets,
    get_budget_detail,
    on_budget_alert,
    set_budget,
)
from vetch.calculation import calculate_cost, price_applies, resolve_model_match
from vetch.mcp.tools import vetch_compare, vetch_estimate
from vetch.storage import DB_PATH as DEFAULT_DB_PATH
from vetch.storage import configure_storage, query_usage


def record(model: str, **kwargs: Any) -> Any:
    return record_usage(model, 1000, 1000, region="DE", emit=False, **kwargs)


# --- a price is never borrowed from another model ---------------------------------


@pytest.mark.parametrize(
    "model",
    [
        "claude-sonnet-4-5-20250929",
        "claude-sonnet-4-5-20250929-thinking",
        "claude-opus-4-5-20251101",
        "o3-2025-04-16",
        "gemini-2.5-pro-preview-06-05",
        "gemini-2.0-flash-001",
        "gpt-5.6-sol-2026-07-01",
    ],
)
def test_snapshots_keep_their_models_price(model: str) -> None:
    match = resolve_model_match(model)
    assert price_applies(model, match)
    event = record(model)
    assert event["estimated_cost_usd"] == pytest.approx(record(match.name)["estimated_cost_usd"])


@pytest.mark.parametrize(
    "model", ["gpt-5.9", "gpt-5.5-ultra", "gpt-7-nova", "claude-opus-9", "gemini-9-pro", "nope"]
)
def test_other_versions_and_variants_have_no_price(model: str) -> None:
    event = record(model)
    assert event["estimated_cost_usd"] is None
    assert event["estimated_cost_input_usd"] is None
    assert event["billing_tier"] == "none"
    assert event["estimated_energy_wh"] > 0, "energy is still estimated, at low confidence"
    assert any("No list price" in w for w in event["vetch_warnings"])
    assert calculate_cost(1000, 1000, model)[-1] == "none"


def test_self_hosted_is_free_not_unpriced() -> None:
    with vetch.Session() as session:
        event = record("some-local-model", provider_hint="self-hosted")
    assert event["estimated_cost_usd"] == 0
    assert session.unpriced_calls == 0


def test_totals_say_what_they_leave_out() -> None:
    with vetch.Session() as session:
        record("gpt-4o")
        record("gpt-7-nova")
        record("gpt-7-nova")
    assert session.call_count == 3
    assert session.unpriced_calls == 2
    assert session.total_cost_usd == pytest.approx(0.0125)
    assert session.to_dict()["unpriced_calls"] == 2
    assert session.stats.summary()["unpriced_calls"] == 2


def test_stored_usage_counts_unpriced_requests(
    tmp_path: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    from datetime import datetime, timedelta, timezone

    # configure_storage replaces the module's DB_PATH; have monkeypatch put it back.
    monkeypatch.setattr("vetch.storage.DB_PATH", DEFAULT_DB_PATH)
    configure_storage(True, tmp_path / "usage.db")
    try:
        record("gpt-4o")
        record("gpt-7-nova")
        now = datetime.now(timezone.utc)
        summary = query_usage(now - timedelta(hours=1), now + timedelta(hours=1))
    finally:
        configure_storage(False)
    assert summary.total_requests == 2
    assert summary.unpriced_requests == 1
    assert summary.to_dict()["totals"]["unpriced_requests"] == 1


def test_mcp_tools_do_not_call_an_unknown_price_cheapest() -> None:
    assert vetch_estimate("gpt-7-nova", 1000, 1000)["cost_usd"] is None
    result = vetch_compare(["gpt-7-nova", "gpt-4o", "gpt-4o-mini"], 1000, 1000)
    assert [r["model"] for r in result["comparisons"] if r["is_cheapest"]] == ["gpt-4o-mini"]
    assert result["comparisons"][-1]["model"] == "gpt-7-nova"


def test_otlp_counts_an_unpriced_request_without_inventing_a_cost(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("opentelemetry.trace")
    from unittest.mock import MagicMock

    from vetch import otel

    # The SDK's histogram raises on None, which used to skip the request counter.
    costs: list[float] = []
    cost_histogram = MagicMock()
    cost_histogram.record.side_effect = lambda value, _attrs: costs.append(value + 0.0)
    counter = MagicMock()
    monkeypatch.setattr(otel, "_otlp_configured", True)
    monkeypatch.setattr(otel, "_tracer", MagicMock())
    monkeypatch.setattr(otel, "_cost_histogram", cost_histogram)
    monkeypatch.setattr(otel, "_request_counter", counter)

    event: Any = {"model": "some-new-model", "provider": "openai"}
    assert otel._export_event_sync({**event, "estimated_cost_usd": 0.5})
    assert otel._export_event_sync({**event, "estimated_cost_usd": None})
    assert counter.add.call_count == 2
    assert costs == [0.5]


def test_batch_discount_applies_to_every_component() -> None:
    kwargs = {"cache_read_tokens": 100, "provider_hint": "openai"}
    full, batch = record("gpt-4o", **kwargs), record("gpt-4o-batch", **kwargs)
    for field in ("estimated_cost_usd", "estimated_cost_cache_read_usd"):
        assert batch[field] == pytest.approx(full[field] / 2), field


def test_video_counts_as_multimodal() -> None:
    event = record("gemini-2.5-pro", visual_input_tokens=5000, visual_modality="video")
    assert event["multimodal"] is True


# --- budgets ------------------------------------------------------------------------


@pytest.fixture
def alerts(monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.setattr("vetch.budget._alert_callbacks", [])
    clear_budgets()
    seen: list[Any] = []
    on_budget_alert(seen.append)
    yield seen
    clear_budgets()


def test_exceeding_a_budget_alerts_at_once(alerts: list[Any]) -> None:
    set_budget("b", cost_usd=10, window="session")
    for _ in range(30):
        check_budgets(1.0, None, None)
    # The early warning, then the breach: not a flood, and not only the warning.
    assert [(a.current_value, a.exceeded) for a in alerts] == [(8, False), (10, True)]


def test_cost_budget_reports_calls_it_cannot_see(
    alerts: list[Any], caplog: pytest.LogCaptureFixture
) -> None:
    set_budget("spend", cost_usd=1.0, window="session")
    with caplog.at_level(logging.WARNING, logger="vetch.budget"):
        for _ in range(5):
            record("gpt-7-nova")
    assert get_budget_detail()["spend"]["unpriced_calls"] == 5
    assert caplog.text.count("no known price") == 1


# --- kill switch ----------------------------------------------------------------------


def stalled_session() -> vetch.Session:
    session = vetch.Session()
    with session:
        for _ in range(12):
            record_usage("gpt-4o", 4000, 1, region="DE", emit=False)
    assert session.stall_triggered
    return session


def test_a_loop_that_swallows_the_kill_is_reported_once_per_decade(
    caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    exported: list[Any] = []
    monkeypatch.setattr("vetch.otel.is_otlp_configured", lambda: True)
    monkeypatch.setattr("vetch.otel.export_advisory_otlp", lambda **kw: exported.append(kw))
    vetch.set_stall_action("kill")
    session = stalled_session()
    counts = []
    with session, caplog.at_level(logging.ERROR, logger="vetch._stall"):
        for _ in range(150):
            try:
                apply_stall_action({"model": "gpt-4o"}, None)
            except Exception as e:  # The mistake the README warns about.
                counts.append(e.blocked_calls)  # type: ignore[attr-defined]
    assert counts == list(range(1, 151))
    assert session.stall_blocked_calls == 150
    assert caplog.text.count("calls refused since") == 2  # at 10 and at 100
    assert len(exported) == 1

    session.clear_stall()
    assert session.stall_blocked_calls == 0


def test_the_documented_retry_loop_lets_the_kill_out() -> None:
    vetch.set_stall_action("kill")
    attempts = 0
    with stalled_session(), pytest.raises(vetch.StallDetected):
        while attempts < 100:
            attempts += 1
            try:
                apply_stall_action({"model": "gpt-4o"}, None)
            except vetch.VetchInterrupt:
                raise
            except Exception:
                continue
    assert attempts == 1


def test_low_visible_output_with_reasoning_is_not_a_stall_or_rag_pattern() -> None:
    from vetch.advisory import generate_advisories

    with vetch.Session() as session:
        for _ in range(15):
            record_usage("gpt-5", 4000, 5, reasoning_tokens=3000, region="DE", emit=False)
    codes = {advisory.code for advisory in generate_advisories(session.stats)}
    assert not codes & {"STALL-001", "RAG-001"}
    assert session.stall_triggered is False


def test_the_suite_does_not_use_the_real_home_folder() -> None:
    assert "vetch-tests-" in os.environ["HOME"]
    assert "vetch-tests-" in os.environ.get("VETCH_HOME", "")
    assert "vetch-tests-" in str(DEFAULT_DB_PATH)
