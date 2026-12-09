"""Shape of an energy, price, or alias document.

Use a document only when it matches this shape. Anything else is left unused.
"""

from __future__ import annotations

import math
from typing import Any

_MAX_NAME = 128
_MAX_TEXT = 2000

_ENERGY_FIELDS = frozenset(
    {
        "tier",
        "basis",
        "source",
        "version",
        "architecture",
        "quantization",
        "total_params_b",
        "active_params_b",
        "prompt_length",
        "wh_per_1k_input",
        "wh_per_1k_output",
        "wh_per_visual_unit",
        "visual_tokens_per_unit",
        "embodied_factor",
    }
)
_ENERGY_TEXT = frozenset({"basis", "source", "version", "architecture", "quantization"})
_ENERGY_NUMBERS = frozenset(
    {
        "total_params_b",
        "active_params_b",
        "wh_per_1k_input",
        "wh_per_1k_output",
        "wh_per_visual_unit",
        "embodied_factor",
    }
)
_PROMPT_BANDS = frozenset({"short", "medium", "long"})

_PRICE_FIELDS = frozenset(
    {
        "usd_per_1k_input",
        "usd_per_1k_output",
        "cache_read_discount",
        "cache_creation_premium",
        "cache_creation_premium_1h",
        "tier_multiplier",
        "tier_multiplier_input",
        "tier_multiplier_output",
        "tier_threshold",
        "price_modes",
        "price_periods",
        "as_of",
        "source",
        "notes",
        "unlisted_since",
        "shutdown_on",
        "lifecycle_source",
        "routes_to",
        "answered_by",
        "billing_route",
        "cost_scope",
        "version",
    }
)
_PRICE_NUMBERS = frozenset(
    {
        "usd_per_1k_input",
        "usd_per_1k_output",
        "cache_read_discount",
        "cache_creation_premium",
        "cache_creation_premium_1h",
        "tier_multiplier",
        "tier_multiplier_input",
        "tier_multiplier_output",
    }
)
_PRICE_TEXT = _PRICE_FIELDS - _PRICE_NUMBERS - {
    "tier_threshold",
    "price_modes",
    "price_periods",
}
_PRICE_MODES = frozenset({"batch", "fast", "flex", "us_inference"})
_PERIOD_FIELDS = frozenset(
    {
        "usd_per_1k_input",
        "usd_per_1k_output",
        "cache_read_discount",
        "effective_from",
        "effective_until",
        "as_of",
        "notes",
    }
)
_PERIOD_NUMBERS = frozenset({"usd_per_1k_input", "usd_per_1k_output", "cache_read_discount"})
_PERIOD_TEXT = _PERIOD_FIELDS - _PERIOD_NUMBERS
_FEE_FIELDS = frozenset({"web_search_per_1k", "as_of"})


def document_ok(filename: str, data: Any) -> bool:
    """True when this file may be used.

    Energy and price numbers have to be finite and zero or positive.
    A key the package does not already read is refused.
    """
    if filename == "energy.json":
        return _rows(data, _energy_entry, meta=False)
    if filename == "pricing.json":
        return _pricing(data)
    if filename == "aliases.json":
        return _aliases(data)
    return False


def _text(value: Any) -> bool:
    return isinstance(value, str) and len(value) <= _MAX_TEXT and "\x00" not in value


def _name(value: Any) -> bool:
    return isinstance(value, str) and 1 <= len(value) <= _MAX_NAME and "\x00" not in value


def _number(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
        and value >= 0
    )


def _whole(value: Any, *, minimum: int) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= minimum


def _fields(
    entry: Any, allowed: frozenset[str], numbers: frozenset[str], text: frozenset[str]
) -> bool:
    if not isinstance(entry, dict) or not set(entry).issubset(allowed):
        return False
    numbers_ok = all(_number(entry[key]) for key in numbers if key in entry)
    text_ok = all(_text(entry[key]) for key in text if key in entry)
    return numbers_ok and text_ok


def _prompt_length(value: Any) -> bool:
    if not isinstance(value, dict) or not value or not set(value).issubset(_PROMPT_BANDS):
        return False
    for band in value.values():
        if not _fields(
            band,
            frozenset({"wh_per_1k_input", "wh_per_1k_output"}),
            frozenset({"wh_per_1k_input", "wh_per_1k_output"}),
            frozenset(),
        ):
            return False
        if "wh_per_1k_input" not in band or "wh_per_1k_output" not in band:
            return False
    return True


def _energy_entry(entry: Any) -> bool:
    if not _fields(entry, _ENERGY_FIELDS, _ENERGY_NUMBERS, _ENERGY_TEXT):
        return False
    if not _whole(entry.get("tier"), minimum=0) or not _text(entry.get("basis")):
        return False
    tokens = entry.get("visual_tokens_per_unit")
    if tokens is not None and not _whole(tokens, minimum=1):
        return False
    has_flat = "wh_per_1k_input" in entry and "wh_per_1k_output" in entry
    has_bands = "prompt_length" in entry
    if not has_flat and not has_bands:
        return False
    return not has_bands or _prompt_length(entry["prompt_length"])


def _price_entry(entry: Any) -> bool:
    if not _fields(entry, _PRICE_FIELDS, _PRICE_NUMBERS, _PRICE_TEXT):
        return False
    if "usd_per_1k_input" not in entry or "usd_per_1k_output" not in entry:
        return False
    if "tier_threshold" in entry and not _whole(entry["tier_threshold"], minimum=0):
        return False
    modes_ok = "price_modes" not in entry or _modes(entry["price_modes"])
    periods_ok = "price_periods" not in entry or _periods(entry["price_periods"])
    return modes_ok and periods_ok


def _modes(value: Any) -> bool:
    if not isinstance(value, dict) or not set(value).issubset(_PRICE_MODES):
        return False
    return all(_number(item) for item in value.values())


def _periods(value: Any) -> bool:
    if not isinstance(value, list):
        return False
    return all(
        _fields(period, _PERIOD_FIELDS, _PERIOD_NUMBERS, _PERIOD_TEXT) for period in value
    )


def _tool_fees(value: Any) -> bool:
    if not isinstance(value, dict):
        return False
    for provider, fees in value.items():
        if not _name(provider) or not isinstance(fees, dict):
            return False
        if not set(fees).issubset(_FEE_FIELDS):
            return False
        if "web_search_per_1k" in fees and not _number(fees["web_search_per_1k"]):
            return False
        if "as_of" in fees and not _text(fees["as_of"]):
            return False
    return True


def _rows(data: Any, check: Any, *, meta: bool) -> bool:
    if not isinstance(data, dict) or not data:
        return False
    saw = False
    for key, entry in data.items():
        if key.startswith("_"):
            if meta and key == "_comment" and _text(entry):
                continue
            return False
        if not _name(key) or not check(entry):
            return False
        saw = True
    return saw


def _pricing(data: Any) -> bool:
    if not isinstance(data, dict) or not data:
        return False
    saw = False
    for key, entry in data.items():
        if key == "_tool_fees":
            if not _tool_fees(entry):
                return False
            continue
        if key.startswith("_"):
            if key == "_comment" and _text(entry):
                continue
            return False
        if not _name(key) or not _price_entry(entry):
            return False
        saw = True
    return saw


def _aliases(data: Any) -> bool:
    if not isinstance(data, dict) or not data:
        return False
    for key, value in data.items():
        if key == "_comment":
            if not _text(value):
                return False
            continue
        if not _name(key) or not _name(value):
            return False
    return True
