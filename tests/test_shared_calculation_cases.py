"""Verify tests/shared/calculation_cases.json matches a fresh Python generation."""

from __future__ import annotations

import difflib
import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
BUILD_SCRIPT = REPO_ROOT / "scripts" / "build_shared_cases.py"
SHARED_CASES_PATH = REPO_ROOT / "tests" / "shared" / "calculation_cases.json"
PRICING_PATH = REPO_ROOT / "src" / "vetch" / "registry" / "pricing.json"


def _load_builder() -> Any:
    spec = importlib.util.spec_from_file_location("build_shared_cases", BUILD_SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_shared_calculation_cases_up_to_date() -> None:
    """Committed tests/shared/calculation_cases.json must match fresh generation."""
    assert SHARED_CASES_PATH.is_file(), (
        f"Missing {SHARED_CASES_PATH}; run: python scripts/build_shared_cases.py"
    )
    builder = _load_builder()
    fresh = builder.render_cases_json()
    committed = SHARED_CASES_PATH.read_bytes()
    if fresh != committed:
        diff = "\n".join(
            difflib.unified_diff(
                committed.decode("utf-8").splitlines(),
                fresh.decode("utf-8").splitlines(),
                fromfile="committed:tests/shared/calculation_cases.json",
                tofile="fresh:tests/shared/calculation_cases.json",
                lineterm="",
                n=2,
            )
        )
        raise AssertionError(
            "tests/shared/calculation_cases.json is out of date. "
            "Run: python scripts/build_shared_cases.py\n"
            + diff[:4000]
        )


def test_shared_cases_cover_every_pricing_model_and_required_scenarios() -> None:
    """Sanity check that the committed fixture covers every model and key scenario."""
    data = json.loads(SHARED_CASES_PATH.read_text(encoding="utf-8"))
    cases = data["cases"]
    ids = {c["id"] for c in cases}

    pricing = json.loads(PRICING_PATH.read_text(encoding="utf-8"))
    models = sorted(k for k in pricing if not k.startswith("_"))
    for model in models:
        for bucket in ("short", "medium", "long"):
            assert f"model/{model}/{bucket}" in ids, f"missing {model} ({bucket})"

    required_ids = (
        "dated/gemini-3.8-flash/before-2027-01-01",
        "dated/gemini-3.8-flash/on-2027-01-01",
        "lifecycle/gpt-5/before-shutdown",
        "lifecycle/gpt-5/after-shutdown",
        "lifecycle/gemini-2.5-pro/before-shutdown",
        "lifecycle/gemini-2.5-pro/after-shutdown-intro-rate",
        "lifecycle/gemini-2.5-pro/after-shutdown-standard-rate",
        "lifecycle/gemini-3.5-flash/answered-by",
        "cache/gpt-4o/read-published",
        "cache/gpt-5.4-pro/read-unpublished",
        "batch/gpt-4o-batch/name",
        "batch/claude-sonnet-4-6/service-tier",
        "edge/unknown-model",
        "edge/nan-grid-intensity",
        "edge/open-weights/no-list-price",
    )
    for case_id in required_ids:
        assert case_id in ids, f"missing required case {case_id}"
