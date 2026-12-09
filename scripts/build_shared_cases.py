#!/usr/bin/env python3
"""Generate tests/shared/calculation_cases.json from the Python SDK.

Python (src/vetch/calculation.py + wrapper.py) is the reference implementation.
This script runs a fixed set of inputs with a frozen clock and fixed grid
intensity, writing canonical JSON that both the Python suite and the TypeScript
vitest suite check against.

    python scripts/build_shared_cases.py
"""

from __future__ import annotations

import json
import math
import os
import tempfile
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from unittest.mock import patch

import vetch
from vetch.budget import clear_budgets
from vetch.calculation import (
    _clear_calibration_cache,
    _infer_provider_from_model,
    _reset_registries,
    infer_provider_for_model,
    resolve_model_match,
)
from vetch.sensing.grid import GridIntensity
from vetch.wrapper import VetchContext, get_active_context

REPO_ROOT = Path(__file__).resolve().parent.parent
PRICING_PATH = REPO_ROOT / "src/vetch/registry/pricing.json"
OUTPUT_PATH = REPO_ROOT / "tests/shared/calculation_cases.json"

DEFAULT_AT = "2026-12-07T12:00:00Z"
DEFAULT_GRID_GCO2E_KWH = 400.0
DEFAULT_REGION = "us-east-1"
GRID_READ_AT = 1_700_000_000.0

# Environment variables that can alter pricing, PUE, region, or calibrations.
_CLEAR_ENV = (
    "VETCH_DEFAULT_PUE",
    "VETCH_REGISTRY_PATH",
    "VETCH_REGISTRY_REMOTE",
    "VETCH_SELF_HOSTED",
    "VETCH_SELF_HOSTED_PROVIDERS",
    "OLLAMA_HOST",
    "VETCH_CALIB_GPU",
    "VETCH_CALIB_SERVING_ENGINE",
    "VETCH_CALIB_PRECISION",
    "VETCH_CALIB_CONCURRENCY",
    "VETCH_CALIB_POWER_CAP_W",
    "VETCH_CALIB_HINTS_TRUSTED",
    "VETCH_CALIB_REFIT_ON_RESOLVE",
    "VETCH_BUDGET_COST_USD",
    "VETCH_BUDGET_ENERGY_WH",
    "VETCH_BUDGET_CARBON_G",
    "VETCH_BUDGET_SESSION_COST_USD",
    "VETCH_MIN_MATCH_CONFIDENCE",
    "VETCH_REGION",
    "AWS_REGION",
    "AWS_DEFAULT_REGION",
    "GOOGLE_CLOUD_REGION",
    "AZURE_REGION",
    "VETCH_OUTPUT",
    "VETCH_ENDPOINT",
    "ELECTRICITY_MAPS_API_KEY",
)

# Prompt sizes for the full-registry sweep:
# - short (< 1000 tokens): short energy bucket
# - medium (1000..4999 tokens): medium energy bucket
# - long (>= 5000 tokens and > 272000): long energy bucket and above every
#   model's long-context tier_threshold (100k, 128k, 200k, 272k)
SWEEP_PROMPTS: tuple[tuple[str, int, int], ...] = (
    ("short", 500, 100),
    ("medium", 2000, 500),
    ("long", 300000, 1000),
)


@dataclass(frozen=True)
class CaseSpec:
    case_id: str
    model: str
    provider: str | None
    input_tokens: int
    output_tokens: int
    cache_read_tokens: int = 0
    cache_creation_tokens: int = 0
    batch: bool = False
    grid_intensity_gco2e_kwh: float | str = DEFAULT_GRID_GCO2E_KWH
    at: str = DEFAULT_AT
    region: str = DEFAULT_REGION


def _frozen_datetime_cls(moment: datetime) -> type[datetime]:
    """Return a datetime subclass whose now() is pinned to moment."""

    class _FrozenDatetime(datetime):
        @classmethod
        def now(cls, tz: Any = None) -> datetime:
            if tz is None:
                return moment.replace(tzinfo=None)
            return moment.astimezone(tz)

    return _FrozenDatetime


def _fixed_grid(value: float) -> Callable[..., GridIntensity]:
    def get_carbon_intensity(*_args: Any, **_kwargs: Any) -> GridIntensity:
        return GridIntensity(
            intensity_gco2e_kwh=value,
            signal_quality="live",
            timestamp=GRID_READ_AT,
        )

    return get_carbon_intensity


def _parse_moment(iso_utc: str) -> datetime:
    return datetime.fromisoformat(iso_utc.replace("Z", "+00:00")).astimezone(timezone.utc)


def _parse_grid(raw: float | str) -> float:
    if isinstance(raw, str):
        if raw == "NaN":
            return math.nan
        raise ValueError(f"unsupported grid intensity sentinel: {raw!r}")
    return float(raw)


def _sweep_provider(model: str, row: dict[str, Any]) -> str | None:
    # Open-weight checkpoints have no canonical cloud operator.
    if row.get("cost_scope") == "model_license_only":
        return None
    return infer_provider_for_model(model)


def build_case_specs() -> list[CaseSpec]:
    pricing = json.loads(PRICING_PATH.read_text(encoding="utf-8"))
    models = sorted(k for k in pricing if not k.startswith("_"))

    specs: list[CaseSpec] = []

    # 1. Every model in pricing.json at short, medium, and long prompts.
    for model in models:
        provider = _sweep_provider(model, pricing[model])
        for bucket, in_tok, out_tok in SWEEP_PROMPTS:
            specs.append(
                CaseSpec(
                    case_id=f"model/{model}/{bucket}",
                    model=model,
                    provider=provider,
                    input_tokens=in_tok,
                    output_tokens=out_tok,
                )
            )

    # 2. Dated price on both sides of its boundary (gemini-3.8-flash intro ends 2027-01-01).
    specs.extend(
        [
            CaseSpec(
                case_id="dated/gemini-3.8-flash/before-2027-01-01",
                model="gemini-3.8-flash",
                provider="google",
                input_tokens=1000,
                output_tokens=500,
                at="2026-12-31T23:59:59Z",
            ),
            CaseSpec(
                case_id="dated/gemini-3.8-flash/on-2027-01-01",
                model="gemini-3.8-flash",
                provider="google",
                input_tokens=1000,
                output_tokens=500,
                at="2027-01-01T00:00:00Z",
            ),
        ]
    )

    # 3. Every lifecycle state:
    # - before and after shutdown_on without a successor (gpt-5 shuts down 2026-12-11)
    # - before and after shutdown_on with routes_to (gemini-2.5-pro -> gemini-3.8-flash)
    # - answered_by row without shutdown_on (gemini-3.5-flash -> answered_by gemini-3.6-flash)
    specs.extend(
        [
            CaseSpec(
                case_id="lifecycle/gpt-5/before-shutdown",
                model="gpt-5",
                provider="openai",
                input_tokens=1000,
                output_tokens=500,
                at="2026-12-10T12:00:00Z",
            ),
            CaseSpec(
                case_id="lifecycle/gpt-5/after-shutdown",
                model="gpt-5",
                provider="openai",
                input_tokens=1000,
                output_tokens=500,
                at="2026-12-12T12:00:00Z",
            ),
            CaseSpec(
                case_id="lifecycle/gemini-2.5-pro/before-shutdown",
                model="gemini-2.5-pro",
                provider="google",
                input_tokens=1000,
                output_tokens=500,
                at="2026-11-30T12:00:00Z",
            ),
            CaseSpec(
                case_id="lifecycle/gemini-2.5-pro/after-shutdown-intro-rate",
                model="gemini-2.5-pro",
                provider="google",
                input_tokens=1000,
                output_tokens=500,
                at="2026-12-02T12:00:00Z",
            ),
            CaseSpec(
                case_id="lifecycle/gemini-2.5-pro/after-shutdown-standard-rate",
                model="gemini-2.5-pro",
                provider="google",
                input_tokens=1000,
                output_tokens=500,
                at="2027-01-02T12:00:00Z",
            ),
            CaseSpec(
                case_id="lifecycle/gemini-3.5-flash/answered-by",
                model="gemini-3.5-flash",
                provider="google",
                input_tokens=1000,
                output_tokens=500,
                at=DEFAULT_AT,
            ),
        ]
    )

    # 4. Cache reads with and without a published cached price, plus cache writes.
    specs.extend(
        [
            CaseSpec(
                case_id="cache/gpt-4o/read-published",
                model="gpt-4o",
                provider="openai",
                input_tokens=1000,
                output_tokens=500,
                cache_read_tokens=800,
                cache_creation_tokens=0,
            ),
            CaseSpec(
                case_id="cache/gpt-5.6-sol/read-and-write",
                model="gpt-5.6-sol",
                provider="openai",
                input_tokens=1000,
                output_tokens=500,
                cache_read_tokens=600,
                cache_creation_tokens=200,
            ),
            CaseSpec(
                case_id="cache/claude-sonnet-4-6/read-and-write",
                model="claude-sonnet-4-6",
                provider="anthropic",
                input_tokens=1000,
                output_tokens=500,
                cache_read_tokens=800,
                cache_creation_tokens=100,
            ),
            CaseSpec(
                case_id="cache/gpt-5.4-pro/read-unpublished",
                model="gpt-5.4-pro",
                provider="openai",
                input_tokens=1000,
                output_tokens=500,
                cache_read_tokens=800,
                cache_creation_tokens=0,
            ),
        ]
    )

    # 5. Batch: name-detected batch (OpenAI) and service_tier batch (Anthropic).
    specs.extend(
        [
            CaseSpec(
                case_id="batch/gpt-4o-batch/name",
                model="gpt-4o-batch",
                provider="openai",
                input_tokens=1000,
                output_tokens=500,
                batch=True,
            ),
            CaseSpec(
                case_id="batch/claude-sonnet-4-6/service-tier",
                model="claude-sonnet-4-6",
                provider="anthropic",
                input_tokens=1000,
                output_tokens=500,
                batch=True,
            ),
        ]
    )

    # 6. Unknown model, proxy matches, NaN grid intensity, and open-weights cases.
    specs.extend(
        [
            CaseSpec(
                case_id="edge/unknown-model",
                model="totally-unknown-model-xyz",
                provider=None,
                input_tokens=1000,
                output_tokens=500,
            ),
            CaseSpec(
                case_id="edge/alias-match",
                model="gpt-4o-2024-05-13",
                provider="openai",
                input_tokens=1000,
                output_tokens=500,
            ),
            CaseSpec(
                case_id="edge/prefix-snapshot",
                model="o3-2025-04-16",
                provider="openai",
                input_tokens=1000,
                output_tokens=500,
            ),
            CaseSpec(
                case_id="edge/family-proxy",
                model="gemini-9-ultra",
                provider="google",
                input_tokens=1000,
                output_tokens=500,
            ),
            CaseSpec(
                case_id="edge/nan-grid-intensity",
                model="gpt-4o",
                provider="openai",
                input_tokens=1000,
                output_tokens=500,
                grid_intensity_gco2e_kwh="NaN",
            ),
            CaseSpec(
                case_id="edge/open-weights/no-list-price",
                model="llama-3.1-70b",
                provider=None,
                input_tokens=1000,
                output_tokens=500,
            ),
            CaseSpec(
                case_id="edge/open-weights/self-hosted",
                model="llama-3.1-70b",
                provider="self-hosted",
                input_tokens=1000,
                output_tokens=500,
            ),
            CaseSpec(
                case_id="edge/open-weights/aws-us-east-1",
                model="llama-3.1-70b",
                provider="aws",
                input_tokens=1000,
                output_tokens=500,
                region="us-east-1",
            ),
        ]
    )

    return specs


def _run_case(spec: CaseSpec) -> dict[str, Any]:
    moment = _parse_moment(spec.at)
    grid_val = _parse_grid(spec.grid_intensity_gco2e_kwh)
    frozen_dt = _frozen_datetime_cls(moment)

    with (
        patch("vetch.calculation.datetime", frozen_dt),
        patch("vetch.sensing.grid.get_carbon_intensity", _fixed_grid(grid_val)),
    ):
        match = resolve_model_match(spec.model)
        provider = spec.provider or _infer_provider_from_model(spec.model) or "unknown"
        in_tok = max(0, spec.input_tokens)
        out_tok = max(0, spec.output_tokens)
        usage: dict[str, Any] = {
            "text": {
                "input_tokens": in_tok,
                "output_tokens": out_tok,
                "total_tokens": in_tok + out_tok,
            }
        }
        price_mode: dict[str, Any] | None = None
        if spec.batch and "batch" not in spec.model.lower():
            price_mode = {"service_tier": "batch"}

        ctx = VetchContext(
            region=spec.region,
            emit=False,
            provider_hint=spec.provider,
            _manual=True,
        )
        with ctx:
            active = get_active_context()
            assert active is not None
            active.capture(
                model=spec.model,
                provider=provider,
                usage=usage,
                complete=True,
                cache_read_tokens=spec.cache_read_tokens or None,
                cache_creation_tokens=spec.cache_creation_tokens or None,
                price_mode=price_mode,
            )
        event = ctx.event
        assert event is not None

    return {
        "id": spec.case_id,
        "inputs": {
            "at": spec.at,
            "batch": spec.batch,
            "cache_creation_tokens": spec.cache_creation_tokens,
            "cache_read_tokens": spec.cache_read_tokens,
            "grid_intensity_gco2e_kwh": spec.grid_intensity_gco2e_kwh,
            "input_tokens": spec.input_tokens,
            "model": spec.model,
            "output_tokens": spec.output_tokens,
            "provider": spec.provider,
            "region": spec.region,
        },
        "expected": {
            "billing_tier": event["billing_tier"],
            "carbon_g": event["estimated_carbon_g"],
            "cost_cache_read_usd": event["estimated_cost_cache_read_usd"],
            "cost_cache_write_usd": event["estimated_cost_cache_write_usd"],
            "cost_input_usd": event["estimated_cost_input_usd"],
            "cost_output_usd": event["estimated_cost_output_usd"],
            "cost_usd": event["estimated_cost_usd"],
            "energy_wh": event["estimated_energy_wh"],
            "model_match": match.precision,
            "resolved_model": match.name,
            "warnings": list(event.get("vetch_warnings") or []),
            "water_l": event["estimated_water_l"],
        },
    }


def generate_cases() -> dict[str, Any]:
    """Generate the full shared calculation fixture payload in an isolated environment."""
    import vetch.calibrate as calibrate
    import vetch.storage as storage

    saved_env = {k: os.environ.get(k) for k in _CLEAR_ENV}
    saved_defaults = {
        name: getattr(vetch, name)
        for name in (
            "_default_region",
            "_default_tags",
            "_default_provider_hint",
            "_default_energy_override",
            "_default_wue_override",
        )
    }
    saved_calib_dir = calibrate.CALIBRATION_DIR
    saved_storage_enabled = storage._STORAGE_ENABLED
    saved_storage_path = storage.DB_PATH

    try:
        for key in _CLEAR_ENV:
            os.environ.pop(key, None)
        os.environ["VETCH_REGION"] = DEFAULT_REGION
        for name in saved_defaults:
            setattr(vetch, name, None)
        storage.configure_storage(enabled=False)
        clear_budgets()
        _reset_registries()

        with tempfile.TemporaryDirectory(prefix="vetch-shared-cases-") as tmp:
            calibrate.CALIBRATION_DIR = Path(tmp) / "calibrations"
            calibrate.CALIBRATION_DIR.mkdir()
            _clear_calibration_cache()
            cases = [_run_case(spec) for spec in build_case_specs()]
    finally:
        for key, value in saved_env.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
        for name, value in saved_defaults.items():
            setattr(vetch, name, value)
        calibrate.CALIBRATION_DIR = saved_calib_dir
        _clear_calibration_cache()
        _reset_registries()
        clear_budgets()
        if saved_storage_enabled:
            storage.configure_storage(enabled=True, path=saved_storage_path)

    return {
        "schema_version": 1,
        "generator": "scripts/build_shared_cases.py",
        "default_at": DEFAULT_AT,
        "default_grid_intensity_gco2e_kwh": DEFAULT_GRID_GCO2E_KWH,
        "cases": cases,
    }


def render_cases_json() -> bytes:
    payload = generate_cases()
    return (json.dumps(payload, sort_keys=True, allow_nan=False, indent=2) + "\n").encode("utf-8")


def main() -> None:
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    rendered = render_cases_json()
    OUTPUT_PATH.write_bytes(rendered)
    count = len(json.loads(rendered)["cases"])
    print(f"Wrote {OUTPUT_PATH.relative_to(REPO_ROOT)} ({count} cases, {len(rendered)} bytes)")


if __name__ == "__main__":
    main()
