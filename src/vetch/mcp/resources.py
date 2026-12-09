"""MCP resource handlers for Vetch."""

from __future__ import annotations

import os
from typing import Any

import vetch.calculation as _calc
from vetch import __version__


def list_models() -> list[str]:
    """Return all model names from the energy registry."""
    _calc._load_registry()
    return sorted((_calc._ENERGY or {}).keys())


def get_energy_data(model: str) -> dict[str, Any]:
    """Return energy coefficients for a model."""
    _calc._load_registry()
    data = (_calc._ENERGY or {}).get(model)
    if data is None:
        return {"error": f"Model '{model}' not found in energy registry"}
    return {"model": model, **data}


def get_pricing_data(model: str) -> dict[str, Any]:
    """Return pricing data for a model."""
    _calc._load_registry()
    data = (_calc._PRICING or {}).get(model)
    if data is None:
        return {"error": f"Model '{model}' not found in pricing registry"}
    return {"model": model, **data}


def _output_kind(value: str) -> str:
    """A label for where events go, without a path or a URL."""
    if value in {"none", "stderr", "logging"}:
        return value
    if value.startswith("https://") or value.startswith("http://"):
        return "remote"
    return "file"


def _config_region(value: str) -> str:
    from vetch.mcp.tools import _region_code

    try:
        return _region_code(value)
    except ValueError:
        return "(not set)"


def _config_pue(value: str) -> float:
    try:
        pue = float(value)
    except (TypeError, ValueError):
        return 1.2
    if pue != pue or pue in {float("inf"), float("-inf")}:
        return 1.2
    return pue


def get_config() -> dict[str, Any]:
    """Return current Vetch configuration."""
    cache_mode = os.environ.get("VETCH_CACHE_MODE", "file")
    if cache_mode != "memory-only":
        cache_mode = "file"
    return {
        "region": _config_region(os.environ.get("VETCH_REGION", "")),
        "output": _output_kind(os.environ.get("VETCH_OUTPUT", "none")),
        "default_pue": _config_pue(os.environ.get("VETCH_DEFAULT_PUE", "1.2")),
        "cache_mode": cache_mode,
    }


def get_version() -> str:
    """Return Vetch version string."""
    return __version__
