"""The JS package's parity fixture must be what Python computes today.

packages/vetch-ai-sdk/test/parity.test.mjs checks the TypeScript calculation
against this file. Without this test the file is only as current as the last
time someone remembered to regenerate it.

Regenerate with: PYTHONPATH=src python tests/test_js_parity_fixture.py
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from vetch.calculation import prepare_inference_metrics

FIXTURE = (
    Path(__file__).resolve().parent.parent
    / "packages/vetch-ai-sdk/test/fixtures/python-gpt-41-mini-cache.json"
)

pytestmark = pytest.mark.skipif(
    not FIXTURE.exists(), reason="JS package not present (e.g. running from the sdist)"
)

# Fixture field -> InferenceMetrics attribute
FIELDS = {
    "estimated_energy_wh": "energy_wh",
    "estimated_carbon_g": "carbon_g",
    "estimated_water_l": "water_l",
    "estimated_cost_usd": "cost_usd",
    "estimated_cost_input_usd": "cost_in_usd",
    "estimated_cost_output_usd": "cost_out_usd",
    "estimated_cost_cache_write_usd": "cost_cache_write_usd",
    "estimated_cost_cache_read_usd": "cost_cache_read_usd",
    "billing_tier": "billing_tier",
    "signal_quality": "signal_quality",
    "energy_tier": "energy_tier",
    "energy_uncertainty_pct": "energy_uncertainty_pct",
    "energy_source": "energy_source",
    "grid_intensity_gco2e_kwh": "grid_val",
    "pue": "pue",
    "estimated_facility_energy_wh": "facility_energy_wh",
    "pue_tier": "pue_tier",
    "tracking_degraded": "tracking_degraded",
    "cache_energy_saving_wh": "cache_energy_saving_wh",
    "cache_cost_saving_usd": "cache_cost_saving_usd",
    "cache_carbon_saving_g": "cache_carbon_saving_g",
    "model_known": "model_known",
}


def compute(inputs: dict[str, Any]) -> dict[str, Any]:
    text_out, reasoning = inputs["text_output_tokens"], inputs["reasoning_output_tokens"]
    metrics = prepare_inference_metrics(
        model=inputs["model"],
        provider=inputs["provider"],
        usage={
            "text": {
                "input_tokens": inputs["input_tokens"],
                "output_tokens": text_out,
                "total_tokens": inputs["input_tokens"] + text_out,
            },
            "reasoning": {
                "input_tokens": 0,
                "output_tokens": reasoning,
                "total_tokens": reasoning,
            },
        },
        accumulated_chars=0,
        region=inputs["region"],
        price_multiplier=inputs["price_multiplier"],
        energy_override=None,
        cache_read_tokens=inputs["cache_read_tokens"],
        cache_creation_tokens=inputs["cache_creation_tokens"],
        existing_warnings=[],
    )
    return {field: getattr(metrics, attr) for field, attr in FIELDS.items()}


def test_fixture_matches_python(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("ELECTRICITY_MAPS_API_KEY", raising=False)
    monkeypatch.delenv("VETCH_DEFAULT_PUE", raising=False)
    fixture = json.loads(FIXTURE.read_text())
    computed = compute(fixture["inputs"])
    assert set(computed) == set(fixture["fields"])
    for field, expected in fixture["fields"].items():
        if isinstance(expected, float):
            assert computed[field] == pytest.approx(expected, rel=1e-12), field
        else:
            assert computed[field] == expected, field


if __name__ == "__main__":
    data = json.loads(FIXTURE.read_text())
    data["fields"] = compute(data["inputs"])
    FIXTURE.write_text(json.dumps(data, indent=2) + "\n")
