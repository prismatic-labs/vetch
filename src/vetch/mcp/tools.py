"""MCP tool handlers for Vetch.

All tools are fail-open: errors return an error dict, never crash the server.
Privacy-first: no tool accepts or returns prompt/completion content.
"""

from __future__ import annotations

import functools
import json
import os
import re
from collections.abc import Callable
from typing import Any, TypeVar

import vetch.calculation as _calc
from vetch._security import describe_error
from vetch.advisory import generate_advisories
from vetch.calculation import (
    calculate_carbon,
    calculate_cost,
    calculate_energy,
    calculate_water_with_provenance,
)
from vetch.health import get_health_status
from vetch.sensing.grid import get_carbon_intensity, get_cleanest_region
from vetch.stats import get_session_stats
from vetch.training import contextualize_footprint

F = TypeVar("F", bound=Callable[..., dict[str, Any]])

_MAX_MODEL_CHARS = 256
_MAX_MODELS = 32
_MAX_TOKENS = 100_000_000
_MAX_RESULT_BYTES = 256 * 1024
# A region code is letters, digits, and hyphens. It is only a query value on the
# fixed grid host, so it cannot name a host or a path.
_REGION_RE = re.compile(r"^[A-Za-z0-9](?:[A-Za-z0-9-]{0,62}[A-Za-z0-9])?$")


def _model_name(value: object) -> str:
    if not isinstance(value, str) or value == "" or "\x00" in value:
        raise ValueError("model name is not usable")
    if len(value) > _MAX_MODEL_CHARS:
        raise ValueError("model name is too long")
    return value


def _model_list(values: object) -> list[str]:
    if not isinstance(values, list) or len(values) > _MAX_MODELS:
        raise ValueError("model list is out of range")
    return [_model_name(value) for value in values]


def _token_count(value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError("token count must be a whole number")
    if value < 0 or value > _MAX_TOKENS:
        raise ValueError("token count is out of range")
    return value


def _region_code(value: object) -> str:
    if not isinstance(value, str) or _REGION_RE.fullmatch(value) is None:
        raise ValueError("region is not a region code")
    return value


def _optional_region(value: object) -> str | None:
    if value is None or value == "":
        value = os.environ.get("VETCH_REGION")
    if value is None or value == "":
        return None
    return _region_code(value)


def _region_list(values: object) -> list[str]:
    if not isinstance(values, list) or not values or len(values) > _MAX_MODELS:
        raise ValueError("region list is out of range")
    return [_region_code(value) for value in values]


def _estimate_shape(
    model: object,
    input_tokens: object,
    output_tokens: object,
    region: object,
) -> tuple[str, int, int, str | None]:
    return (
        _model_name(model),
        _token_count(input_tokens),
        _token_count(output_tokens),
        _optional_region(region),
    )


def _fit_result(result: dict[str, Any], tool: str) -> dict[str, Any]:
    """Return ``result`` when it is finite JSON under the size cap."""
    try:
        encoded = json.dumps(result, allow_nan=False).encode()
    except (TypeError, ValueError):
        return {"error": "result is not a finite measurement", "tool": tool}
    if len(encoded) <= _MAX_RESULT_BYTES:
        return result
    return {"error": "result is too large", "tool": tool}


def _safe(fn: F) -> F:
    """Wrap a tool handler so exceptions become error dicts."""
    @functools.wraps(fn)
    def wrapper(*args: Any, **kwargs: Any) -> dict[str, Any]:
        try:
            result = fn(*args, **kwargs)
        except Exception as exc:
            result = {"error": describe_error(exc), "tool": fn.__name__}
        return _fit_result(result, fn.__name__)
    return wrapper  # type: ignore[return-value]


@_safe
def vetch_estimate(
    model: str,
    input_tokens: int,
    output_tokens: int,
    region: str | None = None,
    provider_hint: str | None = None,
    wue_override: float | None = None,
    wue_boundary: str | None = None,
    water_accounting_kind: str | None = None,
    wue_uncertainty_pct: float | None = None,
) -> dict[str, Any]:
    """Estimate energy, carbon, water, and cost for a single LLM inference call."""
    model, input_tokens, output_tokens, region = _estimate_shape(
        model, input_tokens, output_tokens, region,
    )

    # Energy
    energy_wh, tier, uncertainty_pct, source, basis, model_known = calculate_energy(
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        model=model,
    )

    # Confidence from energy tier
    confidence_map = {1: "high", 2: "medium", 3: "low"}
    confidence = confidence_map.get(tier, "low")

    # Grid intensity
    grid = get_carbon_intensity(region)

    # Carbon
    carbon_g, pue, pue_tier, pue_source = calculate_carbon(
        energy_wh=energy_wh,
        grid_intensity_gco2e_kwh=grid.intensity_gco2e_kwh,
        model=model,
        provider_hint=provider_hint,
    )

    # Water. The core calculator returns liters; MCP exposes milliliters for
    # readable per-call values while retaining liters for unit clarity.
    water = calculate_water_with_provenance(
        energy_wh=energy_wh,
        model=model,
        provider_hint=provider_hint,
        region=region,
        wue_override=wue_override,
        wue_boundary=wue_boundary,
        water_accounting_kind=water_accounting_kind,
        wue_uncertainty_pct=wue_uncertainty_pct,
    )
    water_l = water.water_l
    water_ml = None if water_l is None else water_l * 1000

    # Cost
    total_cost, input_cost, output_cost, cache_write, cache_read, billing_tier = (
        calculate_cost(
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            model=model,
        )
    )

    priced = billing_tier != "none"

    # Training context
    training_context = contextualize_footprint(carbon_g) if carbon_g is not None else []

    return {
        "model": model,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "energy_wh": round(energy_wh, 6),
        "carbon_g": None if carbon_g is None else round(carbon_g, 6),
        "water_l": None if water_l is None else round(water_l, 8),
        "water_ml": None if water_ml is None else round(water_ml, 4),
        "water_tier": water.tier,
        "water_basis": water.basis,
        "water_boundary": water.boundary,
        "water_accounting_kind": water.accounting,
        "water_uncertainty_pct": water.uncertainty_pct,
        "water_warnings": list(water.warnings),
        "cost_usd": round(total_cost, 6) if priced else None,
        "cost_breakdown": {
            "input_usd": round(input_cost, 6) if priced else None,
            "output_usd": round(output_cost, 6) if priced else None,
            "billing_tier": billing_tier,
        },
        "confidence": confidence,
        "energy_tier": tier,
        "energy_uncertainty_pct": uncertainty_pct,
        "energy_source": source,
        "grid_intensity_gco2e_kwh": grid.intensity_gco2e_kwh,
        "signal_quality": grid.signal_quality,
        "pue": pue,
        "region": region,
        "provider_hint": provider_hint,
        "training_context": training_context,
    }


@_safe
def vetch_compare(
    models: list[str],
    input_tokens: int,
    output_tokens: int,
    region: str | None = None,
    sort_by: str = "cost_usd",
    provider_hints: dict[str, str] | None = None,
    wue_override: float | None = None,
    wue_boundary: str | None = None,
    water_accounting_kind: str | None = None,
    wue_uncertainty_pct: float | None = None,
) -> dict[str, Any]:
    """Compare energy, carbon, water, and cost across multiple models."""
    models = _model_list(models)
    input_tokens = _token_count(input_tokens)
    output_tokens = _token_count(output_tokens)
    region = _optional_region(region)
    results = []
    for m in models:
        est = vetch_estimate(
            model=m,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            region=region,
            provider_hint=(provider_hints or {}).get(m),
            wue_override=wue_override,
            wue_boundary=wue_boundary,
            water_accounting_kind=water_accounting_kind,
            wue_uncertainty_pct=wue_uncertainty_pct,
        )
        results.append(est)

    # Filter out errors
    valid = [r for r in results if "error" not in r]
    errors = [r for r in results if "error" in r]

    water_definitions = {
        (
            str(r["water_boundary"]),
            str(r["water_accounting_kind"]),
        )
        for r in valid
        if r.get("water_l") is not None
        and r.get("water_boundary") is not None
        and r.get("water_accounting_kind") is not None
    }
    water_unclassified = any(
        r.get("water_l") is not None
        and (
            r.get("water_boundary") is None
            or r.get("water_accounting_kind") is None
        )
        for r in valid
    )
    water_comparable = not water_unclassified and len(water_definitions) <= 1
    comparison_warning = None
    if not water_comparable:
        comparison_warning = (
            "Water values use incompatible accounting definitions and were not ranked."
        )

    effective_sort_by: str | None = sort_by
    if sort_by in {"water_l", "water_ml"} and not water_comparable:
        effective_sort_by = None
    if valid:
        if effective_sort_by is not None:
            valid.sort(
                key=lambda r: (
                    float("inf")
                    if r.get(effective_sort_by) is None
                    else r.get(effective_sort_by, float("inf"))
                )
            )

        priced = [r for r in valid if r.get("cost_usd") is not None]
        cheapest = min(priced, key=lambda r: r["cost_usd"]) if priced else None
        greenest, abstain_reason = _greenest(valid)
        if abstain_reason is not None:
            comparison_warning = (
                (comparison_warning + " ") if comparison_warning else ""
            ) + abstain_reason

        for r in valid:
            r["is_cheapest"] = cheapest is not None and r["model"] == cheapest["model"]
            r["is_greenest"] = greenest is not None and r["model"] == greenest["model"]

    return {
        "comparisons": valid,
        "errors": errors,
        "sort_by": effective_sort_by,
        "requested_sort_by": sort_by,
        "water_comparable": water_comparable,
        "water_definitions": [
            {"boundary": boundary, "accounting_kind": accounting}
            for boundary, accounting in sorted(water_definitions)
        ],
        "comparison_warning": comparison_warning,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
    }


def _greenest(rows: list[dict[str, Any]]) -> tuple[dict[str, Any] | None, str | None]:
    """The lowest-carbon row, or None and the reason the evidence can't name one.

    A model is named greenest only when every row's energy comes from local
    measurement or published benchmarks (tiers 0-2), every row has a carbon
    figure, and the lowest figure is not shared. An order-of-magnitude estimate
    (tier 3) would win whenever it happened to guess low, and two estimates
    anchored on the same measured sibling say nothing about each other.
    """
    if len(rows) < 2:
        return None, None
    estimated = sorted(
        str(r["model"])
        for r in rows
        if r.get("energy_tier") is None or int(r["energy_tier"]) >= 3
    )
    if estimated:
        return None, (
            "Not enough evidence to name a greenest model: "
            f"{', '.join(estimated)} only "
            f"{'has' if len(estimated) == 1 else 'have'} order-of-magnitude energy "
            "estimates (tier 3)."
        )
    if any(r.get("carbon_g") is None for r in rows):
        return None, (
            "Not enough evidence to name a greenest model: "
            "some models have no carbon figure."
        )
    lowest = min(float(r["carbon_g"]) for r in rows)
    tied = [r for r in rows if float(r["carbon_g"]) == lowest]
    if len(tied) > 1:
        return None, (
            "Not enough evidence to name a greenest model: "
            f"{', '.join(sorted(str(r['model']) for r in tied))} have the same figure."
        )
    return tied[0], None


# This server runs in its own process, so it cannot see the application's calls
# directly. It reads what the application keeps in local storage.
_STORED_WINDOW_HOURS = 24
_NO_STORAGE_NOTE = (
    "This server runs in its own process and cannot see your application's calls. "
    "Call vetch.configure_storage() in the application so this tool can read them."
)


def _storage_available() -> bool:
    from vetch.storage import get_db_path

    return get_db_path().exists()


@_safe
def vetch_session_stats() -> dict[str, Any]:
    """Return recent statistics with advisories and training context.

    Reads the application's calls from local storage, over the last 24 hours.
    """
    from datetime import datetime, timedelta, timezone

    from vetch.stats import SessionStats

    source: dict[str, Any]
    if _storage_available():
        from vetch.storage import query_events

        end = datetime.now(timezone.utc)
        stats = SessionStats()
        for event in query_events(end - timedelta(hours=_STORED_WINDOW_HOURS), end):
            stats.update(event)
        source = {"source": "local storage", "window_hours": _STORED_WINDOW_HOURS}
    else:
        stats = get_session_stats()
        source = {"source": "this server only", "note": _NO_STORAGE_NOTE}
    summary = stats.summary()
    advisories = generate_advisories(stats)

    # Training context for session carbon
    training_context = contextualize_footprint(stats.total_carbon_g)

    return {
        **source,
        **summary,
        "total_energy_wh": stats.total_energy_wh,
        "total_carbon_g": stats.total_carbon_g,
        "carbon_unknown_calls": stats.carbon_unknown_calls,
        "total_water_ml": summary.get("total_water_ml"),
        "water_attributed_calls": summary.get("water_attributed_calls"),
        "water_unattributed_calls": summary.get("water_unattributed_calls"),
        "total_cost_usd": stats.total_cost_usd,
        "models_used": sorted(stats.models_used),
        "advisories": [
            {
                "code": a.code,
                "severity": a.severity,
                "title": a.title,
                "description": a.description,
            }
            for a in advisories
        ],
        "training_context": training_context,
    }


@_safe
def vetch_status() -> dict[str, Any]:
    """Return Vetch health status and budget info."""
    from vetch import __version__
    from vetch.budget import get_budget_status

    health = get_health_status()
    budget = get_budget_status()

    return {
        "version": __version__,
        "health": health,
        "budget": budget,
    }


@_safe
def vetch_grid_intensity(region: str) -> dict[str, Any]:
    """Return grid carbon intensity for a region."""
    region = _region_code(region)
    grid = get_carbon_intensity(region)
    return {
        "region": region,
        "intensity_gco2e_kwh": grid.intensity_gco2e_kwh,
        "signal_quality": grid.signal_quality,
    }


@_safe
def vetch_cleanest_region(regions: list[str]) -> dict[str, Any]:
    """Find the cleanest (lowest carbon) region from a list of candidates."""
    regions = _region_list(regions)
    cleanest, intensity = get_cleanest_region(regions)
    return {
        "cleanest_region": cleanest,
        "intensity_gco2e_kwh": intensity,
        "candidates": regions,
    }


@_safe
def vetch_registry_lookup(model: str) -> dict[str, Any]:
    """Look up energy coefficients and pricing for a model."""
    model = _model_name(model)
    _calc._load_registry()

    energy_data = (_calc._ENERGY or {}).get(model)
    pricing_data = (_calc._PRICING or {}).get(model)

    if energy_data is None and pricing_data is None:
        return {"error": f"Model '{model}' not found in registry", "model": model}

    result: dict[str, Any] = {"model": model}
    if energy_data is not None:
        result["energy"] = energy_data
    if pricing_data is not None:
        result["pricing"] = pricing_data

    return result


@_safe
def vetch_check_budget() -> dict[str, Any]:
    """Check budgets set in this server's environment against stored spend.

    Budgets set inside the application live in its process; this server sees the
    ``VETCH_BUDGET_*`` variables in its own configuration, and measures them
    against what the application keeps in local storage.
    """
    from datetime import datetime, timedelta, timezone

    from vetch.budget import get_budget_detail

    budgets = get_budget_detail()
    if not budgets:
        return {
            "budgets": {},
            "message": (
                "No budgets configured. Set VETCH_BUDGET_COST_USD (per call) or "
                "VETCH_BUDGET_SESSION_COST_USD (last 24 hours) in this server's env."
            ),
        }
    if not _storage_available():
        return {"budgets": budgets, "note": _NO_STORAGE_NOTE}

    from vetch.storage import query_usage

    now = datetime.now(timezone.utc)
    starts = {
        "hour": now - timedelta(hours=1),
        "day": now.replace(hour=0, minute=0, second=0, microsecond=0),
        "session": now - timedelta(hours=_STORED_WINDOW_HOURS),
    }
    for detail in budgets.values():
        start = starts.get(detail["window"])
        if start is None:
            detail["note"] = "Applies to each call; there is nothing to add up."
            continue
        usage = query_usage(start, now)
        spent = {
            "cost_usd": usage.total_cost_usd,
            "energy_wh": usage.total_energy_wh,
            "carbon_g": usage.total_carbon_g,
        }
        detail["unpriced_calls"] = usage.unpriced_requests
        detail["carbon_unknown_calls"] = usage.carbon_unknown_requests
        if usage.lost_events:
            detail["unsaved_calls"] = sum(usage.lost_events.values())
        detail["measured_since"] = start.isoformat()
        for metric, accumulated in spent.items():
            limit = detail.get(metric)
            if limit is None:
                continue
            threshold = limit["threshold"]
            limit["accumulated"] = round(accumulated, 6)
            limit["remaining"] = round(max(0.0, threshold - accumulated), 6)
            limit["percentage_used"] = (
                round(min(100.0, accumulated / threshold * 100), 1) if threshold > 0 else 0.0
            )
    return {"budgets": budgets, "source": "local storage"}
