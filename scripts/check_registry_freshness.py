#!/usr/bin/env python3
"""Registry freshness and parity checks.

Two guards against silent registry drift:

1. **Parity** — every model in energy.json must have a pricing.json row and
   vice versa. Catches the "added energy, forgot pricing" mistake that leaves a
   current model with an estimate but no cost.
2. **Staleness** — any pricing row carrying an ``as_of`` date older than
   ``MAX_PRICING_AGE_DAYS`` is reported. Pricing decays; a FinOps tool shipping
   silently-stale prices is a credibility liability. Staleness is a warning by
   default (exit 0) and a hard failure with ``--strict``.
3. **Every price is dated and sourced**: each priced row says when its price
   was checked (``as_of``) or since when the provider no longer lists it
   (``unlisted_since``), and the https page it comes from (``source``), unless
   it is open weights with no list price (``cost_scope: model_license_only``).
   Gemini rows also say which billing surface the price is for
   (``billing_route``), because Vertex AI may bill differently.
4. **Dated prices**: every ``price_periods`` entry has valid ISO dates, at
   least one bound, ``effective_from`` before ``effective_until``, non-negative
   prices, its own ``as_of``, and no overlap with another period of the row.
5. **Shutdowns**: a ``shutdown_on`` date is written YYYY-MM-DD and comes with the
   https page that announces it (``lifecycle_source``). A ``routes_to`` model,
   which the provider answers with after that date, needs a ``shutdown_on``,
   has its own pricing and energy rows, and is not rerouted itself. A row the
   provider answers with another model at unpublished rates says so with
   ``answered_by`` (and a ``lifecycle_source``) instead, and keeps its price.

Run in CI; mirror of scripts/sync_ai_sdk_registries.py style.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from pathlib import Path

REGISTRY = Path(__file__).resolve().parent.parent / "src" / "vetch" / "registry"
MAX_PRICING_AGE_DAYS = 365
GEMINI_BILLING_ROUTES = frozenset({"gemini-developer-api", "vertex-ai"})


def _load(name: str) -> dict[str, object]:
    data = json.loads((REGISTRY / name).read_text())
    return {k: v for k, v in data.items() if not k.startswith("_")}


def check_parity() -> list[str]:
    energy = _load("energy.json")
    pricing = _load("pricing.json")
    errors = []
    for k in sorted(set(energy) - set(pricing)):
        errors.append(f"energy.json has '{k}' but pricing.json does not")
    for k in sorted(set(pricing) - set(energy)):
        errors.append(f"pricing.json has '{k}' but energy.json does not")
    return errors


def check_alias_targets() -> list[str]:
    energy = _load("energy.json")
    aliases = _load("aliases.json")
    missing = sorted({v for v in aliases.values() if v not in energy})
    return [f"aliases.json target '{t}' is not an energy.json key" for t in missing]


def check_staleness() -> list[str]:
    pricing = _load("pricing.json")
    today = dt.date.today()
    warnings = []
    for k, v in sorted(pricing.items()):
        if not isinstance(v, dict):
            continue
        as_of = v.get("as_of")
        if not as_of:
            continue
        try:
            age = (today - dt.date.fromisoformat(str(as_of))).days
        except ValueError:
            warnings.append(f"pricing.json '{k}' has unparseable as_of '{as_of}'")
            continue
        if age > MAX_PRICING_AGE_DAYS:
            warnings.append(
                f"pricing.json '{k}' as_of {as_of} is {age} days old "
                f"(> {MAX_PRICING_AGE_DAYS}); re-verify against the provider page"
            )
    return warnings


_PERIOD_PRICE_FIELDS = ("usd_per_1k_input", "usd_per_1k_output", "cache_read_discount")


def check_price_dates() -> list[str]:
    pricing = _load("pricing.json")
    errors: list[str] = []
    for k, v in sorted(pricing.items()):
        if not isinstance(v, dict) or v.get("cost_scope") == "model_license_only":
            continue
        dated = [f for f in ("as_of", "unlisted_since") if f in v]
        if not dated:
            errors.append(
                f"pricing.json '{k}' has neither as_of (when its price was checked) "
                "nor unlisted_since (since when the provider no longer lists it)"
            )
        if not str(v.get("source", "")).startswith("https://"):
            errors.append(f"pricing.json '{k}' needs a source: the https URL its price is from")
        if k.startswith("gemini") and v.get("billing_route") not in GEMINI_BILLING_ROUTES:
            errors.append(
                f"pricing.json '{k}' needs a billing_route, one of {sorted(GEMINI_BILLING_ROUTES)}"
            )
        for field in dated:
            try:
                day = dt.date.fromisoformat(str(v[field]))
            except ValueError:
                errors.append(f"pricing.json '{k}' has unparseable {field} {v[field]!r}")
                continue
            if str(v[field]) != day.isoformat():
                errors.append(f"pricing.json '{k}' {field} must be written YYYY-MM-DD")
    return errors


def check_lifecycle() -> list[str]:
    pricing = _load("pricing.json")
    energy = _load("energy.json")
    errors: list[str] = []
    for k, v in sorted(pricing.items()):
        if not isinstance(v, dict):
            continue
        since, target = v.get("shutdown_on"), v.get("routes_to")
        other = v.get("answered_by")
        if other is not None:
            if since is not None or target is not None:
                errors.append(
                    f"pricing.json '{k}' has answered_by with shutdown_on or routes_to; "
                    "a shut-down row says what answers it with routes_to"
                )
            elif other == k or other not in pricing or other not in energy:
                errors.append(
                    f"pricing.json '{k}' answered_by '{other}', which needs its own "
                    "pricing and energy rows"
                )
            if not str(v.get("lifecycle_source", "")).startswith("https://"):
                errors.append(
                    f"pricing.json '{k}' needs a lifecycle_source: the https page "
                    "that says what answers it"
                )
            continue
        if since is None:
            if target is not None or "lifecycle_source" in v:
                errors.append(
                    f"pricing.json '{k}' has routes_to or lifecycle_source but no shutdown_on"
                )
            continue
        try:
            day = dt.date.fromisoformat(str(since))
        except ValueError:
            errors.append(f"pricing.json '{k}' has unparseable shutdown_on {since!r}")
        else:
            if str(since) != day.isoformat():
                errors.append(f"pricing.json '{k}' shutdown_on must be written YYYY-MM-DD")
        if not str(v.get("lifecycle_source", "")).startswith("https://"):
            errors.append(
                f"pricing.json '{k}' needs a lifecycle_source: the https page "
                "that announces its shutdown"
            )
        if target is None:
            continue
        if target == k or target not in pricing or target not in energy:
            errors.append(
                f"pricing.json '{k}' routes_to '{target}', which needs its own "
                "pricing and energy rows"
            )
        elif isinstance(pricing[target], dict) and "routes_to" in pricing[target]:
            errors.append(
                f"pricing.json '{k}' routes_to '{target}', which is rerouted itself"
            )
    return errors


def check_price_periods() -> list[str]:
    pricing = _load("pricing.json")
    errors: list[str] = []
    for k, v in sorted(pricing.items()):
        if not isinstance(v, dict) or "price_periods" not in v:
            continue
        periods = v["price_periods"]
        if not isinstance(periods, list) or not periods:
            errors.append(f"pricing.json '{k}' price_periods must be a non-empty list")
            continue
        spans: list[tuple[dt.date, dt.date]] = []
        for i, period in enumerate(periods):
            where = f"pricing.json '{k}' price_periods[{i}]"
            if not isinstance(period, dict):
                errors.append(f"{where} must be an object")
                continue
            bounds: dict[str, dt.date] = {}
            for field in ("effective_from", "effective_until", "as_of"):
                if field in period:
                    try:
                        bounds[field] = dt.date.fromisoformat(str(period[field]))
                    except ValueError:
                        errors.append(f"{where} has unparseable {field} {period[field]!r}")
                        continue
                    # Dates are compared as text at lookup time, so the form matters.
                    if str(period[field]) != bounds[field].isoformat():
                        errors.append(f"{where} {field} must be written YYYY-MM-DD")
            if "as_of" not in period:
                errors.append(f"{where} has no as_of (when its price was checked)")
            if "effective_from" not in period and "effective_until" not in period:
                errors.append(f"{where} needs effective_from or effective_until")
            start = bounds.get("effective_from", dt.date.min)
            end = bounds.get("effective_until", dt.date.max)
            if start >= end:
                errors.append(f"{where} starts on or after it ends")
            prices = [f for f in _PERIOD_PRICE_FIELDS if f in period]
            if not prices:
                errors.append(f"{where} overrides no price")
            for field in prices:
                value = period[field]
                if isinstance(value, bool) or not isinstance(value, (int, float)) or value < 0:
                    errors.append(f"{where} {field} must be a number of zero or more")
            for other_start, other_end in spans:
                if start < other_end and other_start < end:
                    errors.append(f"{where} overlaps an earlier period")
            spans.append((start, end))
    return errors


def check_model_capabilities() -> list[str]:
    path = REGISTRY / "model_capabilities.json"
    if not path.exists():
        return ["model_capabilities.json is missing"]
    try:
        data = json.loads(path.read_text())
    except json.JSONDecodeError as exc:
        return [f"model_capabilities.json is invalid JSON: {exc}"]
    errors = []
    for key, value in data.items():
        if str(key).startswith("_"):
            continue
        if not isinstance(value, str) or not value:
            errors.append(f"model_capabilities.json '{key}' must be a non-empty string")
    return errors


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--strict",
        action="store_true",
        help="treat staleness warnings as failures",
    )
    args = parser.parse_args()

    errors = (
        check_parity()
        + check_alias_targets()
        + check_model_capabilities()
        + check_price_dates()
        + check_price_periods()
        + check_lifecycle()
    )
    warnings = check_staleness()

    for w in warnings:
        print(f"WARNING: {w}")
    for e in errors:
        print(f"ERROR: {e}")

    if errors or (args.strict and warnings):
        print(f"\nFAILED: {len(errors)} parity error(s), {len(warnings)} staleness warning(s)")
        return 1
    print(f"OK: registry parity clean ({len(warnings)} staleness warning(s))")
    return 0


if __name__ == "__main__":
    sys.exit(main())
