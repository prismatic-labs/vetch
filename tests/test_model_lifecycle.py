"""Models whose provider has announced a shutdown, or has shut them down.

A row's ``shutdown_on`` date (with the page that announces it) turns into a
warning on every event. After that date a row with ``routes_to`` is estimated
as the model the provider answers with, because that model's price and energy
are what the call costs. A row without one keeps its last published price.
"""

from __future__ import annotations

import importlib.util
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pytest

import vetch
from vetch.calculation import (
    calculate_cost,
    calculate_energy,
    lifecycle_warning,
    resolve_model_match,
)

BEFORE = datetime(2026, 11, 30, tzinfo=timezone.utc)
AFTER = datetime(2027, 1, 15, tzinfo=timezone.utc)


def test_a_rerouted_model_resolves_to_the_model_that_answers() -> None:
    assert resolve_model_match("gemini-2.5-pro", BEFORE).name == "gemini-2.5-pro"
    after = resolve_model_match("gemini-2.5-pro", AFTER)
    assert after.name == "gemini-3.8-flash"
    assert after.precision == "exact"  # the precision of the name the caller gave


def test_a_rerouted_call_costs_and_uses_what_the_answering_model_does() -> None:
    assert calculate_cost(1000, 500, "gemini-2.5-pro", at=AFTER) == calculate_cost(
        1000, 500, "gemini-3.8-flash", at=AFTER
    )
    # gemini-2.5-pro has been rerouted since 2026-12-01, so this holds from now on.
    assert calculate_energy(1000, 500, "gemini-2.5-pro") == calculate_energy(
        1000, 500, "gemini-3.8-flash"
    )


def test_a_model_answered_at_unpublished_rates_keeps_its_own_price() -> None:
    assert resolve_model_match("gemini-3.5-flash", AFTER).name == "gemini-3.5-flash"
    event = vetch.record_usage("gemini-3.5-flash", 1000, 500)
    warnings = event.get("vetch_warnings") or []
    assert any("with 'gemini-3.6-flash' and does not publish the rates" in w for w in warnings)
    assert not any("no longer on its provider's pricing page" in w for w in warnings)


def test_a_shut_down_model_without_a_route_keeps_its_last_price() -> None:
    assert resolve_model_match("gpt-5", AFTER).name == "gpt-5"
    assert calculate_cost(1000, 500, "gpt-5", at=AFTER) == calculate_cost(
        1000, 500, "gpt-5", at=BEFORE
    )


@pytest.mark.parametrize(
    ("model", "at", "expected"),
    [
        ("gpt-5", BEFORE, "'gpt-5' shuts down on 2026-12-11, according to its provider."),
        (
            "gpt-5",
            AFTER,
            "'gpt-5' was shut down on 2026-12-11, so its cost uses the last published price.",
        ),
        (
            "gemini-2.5-pro",
            BEFORE,
            "'gemini-2.5-pro' shuts down on 2026-12-01. From then its provider answers "
            "its requests with 'gemini-3.8-flash' and bills that model's rates.",
        ),
        (
            "gemini-2.5-pro",
            AFTER,
            "Since 2026-12-01 its provider answers 'gemini-2.5-pro' requests with "
            "'gemini-3.8-flash' and bills that model's rates, so this call is estimated "
            "as 'gemini-3.8-flash'.",
        ),
        (
            "o3-2025-04-16",
            AFTER,
            "'o3' was shut down on 2026-12-11, so its cost uses the last published price.",
        ),
        (
            "claude-sonnet-4-5-20250929",
            AFTER,
            "'claude-sonnet-4-5' was shut down on 2026-11-30, so its cost uses the last "
            "published price.",
        ),
        (
            "claude-opus-4-5",
            BEFORE,
            "'claude-opus-4-5' shuts down on 2027-01-22, according to its provider.",
        ),
        (
            "gpt-4",
            AFTER,
            "'gpt-4' was shut down on 2026-10-23, so its cost uses the last published price.",
        ),
        (
            "gemini-3.5-flash",
            AFTER,
            "Its provider answers 'gemini-3.5-flash' requests with 'gemini-3.6-flash' and "
            "does not publish the rates for them, so the cost uses the last published price "
            "of 'gemini-3.5-flash'.",
        ),
        ("gpt-4o", AFTER, None),
        ("not-a-published-model", AFTER, None),
    ],
)
def test_lifecycle_warning(model: str, at: datetime, expected: str | None) -> None:
    assert lifecycle_warning(model, at) == expected


def test_the_event_keeps_the_requested_name_and_says_what_answered() -> None:
    event = vetch.record_usage("gemini-2.5-pro", 1000, 500)
    warnings = event.get("vetch_warnings") or []
    assert event["model"] == "gemini-2.5-pro"
    assert any("answers 'gemini-2.5-pro' requests with 'gemini-3.8-flash'" in w for w in warnings)
    # The rerouted price is a listed one, so the "no longer listed" warning would mislead.
    assert not any("no longer on its provider's pricing page" in w for w in warnings)


def _registry_check() -> Any:
    spec = importlib.util.spec_from_file_location(
        "check_registry_freshness",
        Path(__file__).resolve().parent.parent / "scripts" / "check_registry_freshness.py",
    )
    assert spec is not None and spec.loader is not None
    check = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(check)
    return check


def test_registry_check_rejects_bad_lifecycle_rows(monkeypatch: pytest.MonkeyPatch) -> None:
    check = _registry_check()
    assert check.check_lifecycle() == [], "the shipped registry is clean"
    src = "https://example.org/deprecations"
    pricing = {
        "fine": {"shutdown_on": "2026-12-11", "lifecycle_source": src, "routes_to": "next"},
        "next": {},
        "loose": {"routes_to": "next"},
        "late": {"shutdown_on": "2026-12-1", "lifecycle_source": src},
        "quiet": {"shutdown_on": "2026-12-11"},
        "nowhere": {"shutdown_on": "2026-12-11", "lifecycle_source": src, "routes_to": "gone"},
        "chain": {"shutdown_on": "2026-12-11", "lifecycle_source": src, "routes_to": "fine"},
        "answered": {"answered_by": "next", "lifecycle_source": src},
        "both": {"answered_by": "next", "shutdown_on": "2026-12-11", "lifecycle_source": src},
        "unsourced": {"answered_by": "next"},
        "by-nobody": {"answered_by": "gone", "lifecycle_source": src},
    }
    energy = {"fine": {}, "next": {}}
    monkeypatch.setattr(check, "_load", lambda name: pricing if name == "pricing.json" else energy)
    errors = check.check_lifecycle()
    assert len(errors) == 8, errors
    text = "\n".join(errors)
    assert "'loose' has routes_to or lifecycle_source but no shutdown_on" in text
    assert "'late'" in text and "shutdown_on" in text
    assert "'quiet' needs a lifecycle_source" in text
    assert "'nowhere' routes_to 'gone'" in text
    assert "'chain' routes_to 'fine', which is rerouted itself" in text
    assert "'answered'" not in text
    assert "'both' has answered_by with shutdown_on or routes_to" in text
    assert "'unsourced' needs a lifecycle_source" in text
    assert "'by-nobody' answered_by 'gone'" in text
