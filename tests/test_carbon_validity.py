"""A broken grid signal gives unknown carbon, and every total says what it leaves out.

An invalid grid intensity is no evidence of clean electricity, so it must not
become zero carbon, and a call without a carbon figure must not turn into a zero
somewhere along the way to a report.
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timedelta, timezone
from typing import Any
from unittest import mock

import pytest

import vetch
from vetch import record_usage
from vetch.calculation import (
    MAX_GRID_INTENSITY_GCO2E_KWH,
    calculate_carbon,
    grid_intensity_problem,
)
from vetch.sensing import grid as grid_module
from vetch.sensing.cache import CachedIntensity, FileCache
from vetch.sensing.grid import GridIntensity, usable_intensity
from vetch.storage import DB_PATH as DEFAULT_DB_PATH
from vetch.storage import configure_storage, query_daily_usage, query_usage


@pytest.mark.parametrize(
    "value,problem",
    [
        (436, None),
        (0, None),
        (2000.0, None),
        (2000.5, "capped"),
        (float("nan"), "invalid"),
        (float("inf"), "invalid"),
        (float("-inf"), "invalid"),
        (-1.0, "invalid"),
        ("436", "invalid"),
        (None, "invalid"),
        (True, "invalid"),
    ],
)
def test_grid_intensity_problem(value: Any, problem: str | None) -> None:
    assert grid_intensity_problem(value) == problem


def test_capped_intensity_uses_the_ceiling() -> None:
    capped, *_ = calculate_carbon(1.0, 5000.0, pue_override=1.0)
    at_ceiling, *_ = calculate_carbon(1.0, MAX_GRID_INTENSITY_GCO2E_KWH, pue_override=1.0)
    assert capped == pytest.approx(at_ceiling) == pytest.approx(2.0)
    assert calculate_carbon(1.0, -5.0)[0] is None


def _grid(value: float, quality: str = "live") -> GridIntensity:
    return GridIntensity(intensity_gco2e_kwh=value, signal_quality=quality, timestamp=None)  # type: ignore[arg-type]


def record_with_grid(value: float, model: str = "gpt-4o", **kwargs: Any) -> Any:
    with mock.patch.object(grid_module, "get_carbon_intensity", return_value=_grid(value)):
        return record_usage(model, 1000, 1000, region="DE", emit=False, **kwargs)


def test_an_invalid_grid_reading_gives_unknown_carbon_on_the_event() -> None:
    event = record_with_grid(float("nan"), cache_read_tokens=500)
    assert event["estimated_carbon_g"] is None
    assert event["grid_intensity_gco2e_kwh"] is None
    assert event["signal_quality"] == "unknown"
    assert event["cache_carbon_saving_g"] is None
    assert event["carbon_p5_g"] is None and event["carbon_p95_g"] is None
    assert event["estimated_energy_wh"] > 0, "energy does not depend on the grid"
    assert any("not a usable number" in w for w in event["vetch_warnings"])
    json.dumps(event, allow_nan=False)  # no NaN reaches an exporter


def test_a_reading_above_the_ceiling_is_capped_and_flagged() -> None:
    event = record_with_grid(9000.0)
    assert event["grid_intensity_gco2e_kwh"] == MAX_GRID_INTENSITY_GCO2E_KWH
    expected, *_ = calculate_carbon(
        event["estimated_energy_wh"], MAX_GRID_INTENSITY_GCO2E_KWH, model="gpt-4o"
    )
    assert event["estimated_carbon_g"] == pytest.approx(expected)
    assert any("ceiling" in w for w in event["vetch_warnings"])


# --- where grid values enter ------------------------------------------------------


@pytest.mark.parametrize(
    "raw,expected",
    [(436, 436.0), ("12.5", 12.5), (0, 0.0), ("NaN", None), (float("inf"), None),
     (-3, None), ("abc", None), (None, None), (False, None)],
)
def test_usable_intensity(raw: Any, expected: float | None) -> None:
    assert usable_intensity(raw) == expected


def test_a_nan_from_electricity_maps_falls_back_to_the_annual_average(
    caplog: pytest.LogCaptureFixture,
) -> None:
    response = mock.MagicMock()
    response.read.return_value = b'{"carbonIntensity": NaN}'
    response.__enter__.return_value = response
    with mock.patch("urllib.request.urlopen", return_value=response), caplog.at_level(
        logging.WARNING, logger="vetch.sensing.grid"
    ):
        assert grid_module._fetch_from_api("DE", "key") is None
    assert "not a usable number" in caplog.text


def test_a_corrupt_cache_entry_is_ignored(tmp_path: Any) -> None:
    cache = FileCache(tmp_path / "grid.json")
    entry = CachedIntensity(intensity_gco2e_kwh=300.0, timestamp=1.0, signal_quality="live")
    cache.set("DE", entry)
    data = json.loads((tmp_path / "grid.json").read_text())
    data["DE"]["intensity_gco2e_kwh"] = float("nan")
    (tmp_path / "grid.json").write_text(json.dumps(data))
    assert cache.get("DE") is None


# --- totals count what they leave out ------------------------------------------------


def test_session_and_context_totals_count_calls_without_carbon() -> None:
    with vetch.Session() as session:
        good = record_with_grid(400.0)
        record_with_grid(float("nan"))
    assert session.call_count == 2
    assert session.carbon_unknown_calls == 1
    assert session.total_carbon_g == pytest.approx(good["estimated_carbon_g"])
    assert session.to_dict()["carbon_unknown_calls"] == 1
    assert session.stats.carbon_unknown_calls == 1
    assert session.stats.summary()["carbon_unknown_calls"] == 1


def test_wrap_context_counts_calls_without_carbon() -> None:
    from vetch.schema import InferenceEvent
    from vetch.wrapper import VetchContext

    ctx = VetchContext()
    usage = {"text": {"input_tokens": 10, "output_tokens": 5}}
    ctx._add_to_totals(InferenceEvent(estimated_carbon_g=None, usage=usage))  # type: ignore[typeddict-item]
    ctx._add_to_totals(InferenceEvent(estimated_carbon_g=1.5, usage=usage))  # type: ignore[typeddict-item]
    assert (ctx.carbon_unknown_calls, ctx.total_carbon_g) == (1, 1.5)


def test_ci_summary_says_how_many_calls_have_no_carbon(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    from vetch import ci

    monkeypatch.setenv("VETCH_CI_SUMMARY", "1")
    monkeypatch.setattr(ci, "_SUMMARY_REGISTERED", True)  # no exit handler from a test
    monkeypatch.setattr(ci, "_EXPERIMENTAL_WARNING_ISSUED", False)  # once per process
    with pytest.warns(FutureWarning):
        ci.track_ci_event({"estimated_carbon_g": None, "usage": {"text": {"input_tokens": 1}}})
    ci._print_ci_summary()
    assert "No carbon figure: 1 calls" in capsys.readouterr().out


def test_stored_totals_and_the_audit_count_calls_without_carbon(
    tmp_path: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    from vetch.audit_report import build_audit_report

    monkeypatch.setattr("vetch.storage.DB_PATH", DEFAULT_DB_PATH)
    configure_storage(True, tmp_path / "usage.db")
    try:
        good = record_with_grid(400.0)
        record_with_grid(float("nan"))
        now = datetime.now(timezone.utc)
        start, end = now - timedelta(hours=1), now + timedelta(hours=1)
        raw = query_usage(start, end)
        daily = query_daily_usage(start, end)
        report = build_audit_report(start, end)
    finally:
        configure_storage(False)
    assert raw.carbon_unknown_requests == daily.carbon_unknown_requests == 1
    assert raw.total_carbon_g == pytest.approx(good["estimated_carbon_g"])
    assert daily.total_carbon_g == pytest.approx(good["estimated_carbon_g"])
    assert raw.to_dict()["totals"]["carbon_unknown_requests"] == 1
    assert report.data_quality.carbon_unknown_events == 1
    assert any("no carbon figure" in w for w in report.data_quality.warnings)


def test_otlp_leaves_unknown_carbon_off_instead_of_exporting_zero(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("opentelemetry.trace")
    from vetch import otel

    carbon: list[float] = []
    histogram = mock.MagicMock()
    histogram.record.side_effect = lambda value, _attrs: carbon.append(value + 0.0)
    counter = mock.MagicMock()
    tracer = mock.MagicMock()
    span = tracer.start_as_current_span.return_value.__enter__.return_value
    monkeypatch.setattr(otel, "_otlp_configured", True)
    monkeypatch.setattr(otel, "_tracer", tracer)
    monkeypatch.setattr(otel, "_carbon_histogram", histogram)
    monkeypatch.setattr(otel, "_energy_histogram", None)
    monkeypatch.setattr(otel, "_request_counter", counter)

    event: Any = {"model": "gpt-4o", "provider": "openai", "estimated_energy_wh": 1.0}
    assert otel._export_event_sync({**event, "estimated_carbon_g": 0.4})
    assert otel._export_event_sync({**event, "estimated_carbon_g": None})
    assert counter.add.call_count == 2
    assert carbon == [0.4]
    names = [c.args[0] for c in span.set_attribute.call_args_list]
    assert names.count("vetch.carbon_g") == 1


def test_langchain_handler_counts_what_its_totals_leave_out() -> None:
    from vetch.integrations.langchain import VetchCallbackHandler

    handler = VetchCallbackHandler(region="DE")

    def end(model: str, grid_value: float) -> None:
        response = mock.MagicMock()
        response.generations = [[mock.MagicMock()]]
        response.llm_output = {
            "model_name": model,
            "token_usage": {"prompt_tokens": 10, "completion_tokens": 20, "total_tokens": 30},
        }
        with mock.patch.object(
            grid_module, "get_carbon_intensity", return_value=_grid(grid_value)
        ):
            handler.on_llm_end(response)

    end("gpt-4o", 400.0)
    end("gpt-4o", float("nan"))
    end("gpt-7-nova", 400.0)  # no known price
    summary = handler.get_summary()
    assert summary["call_count"] == 3
    assert (summary["carbon_unknown_calls"], summary["unpriced_calls"]) == (1, 1)
    assert summary["avg_cost_per_call"] == pytest.approx(handler.total_cost / 2)


def test_facility_energy_is_it_energy_times_pue() -> None:
    event = record_with_grid(400.0)
    assert event["estimated_facility_energy_wh"] == pytest.approx(
        event["estimated_energy_wh"] * event["pue"]
    )
    assert event["estimated_facility_energy_wh"] > event["estimated_energy_wh"]
