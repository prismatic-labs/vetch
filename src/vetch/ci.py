"""An end-of-run summary for CI jobs, printed only when asked for.

Set ``VETCH_CI_SUMMARY=1`` and Vetch adds up the calls of the process and
prints a short summary to stdout when it exits. Running in CI (``CI=true`` or
``GITHUB_ACTIONS=true``) is not enough on its own, because a library that
writes to a job's stdout uninvited can break tools that read it.

Note: This module is EXPERIMENTAL and may change in future versions.
"""

from __future__ import annotations

import atexit
import os
import warnings
from typing import Any

from vetch.schema import is_carbon_unknown, is_unpriced

# Track if warning has been issued
_EXPERIMENTAL_WARNING_ISSUED = False
_SUMMARY_REGISTERED = False
_TRUTHY = frozenset({"1", "true", "yes", "on"})

# Global counters for CI summary
_CI_STATS = {
    "count": 0,
    "energy_wh": 0.0,
    "carbon_g": 0.0,
    "cost_usd": 0.0,
    "unpriced": 0,
    "carbon_unknown": 0,
}

def is_ci() -> bool:
    """Check if running in a CI environment."""
    return os.environ.get("CI") == "true" or os.environ.get("GITHUB_ACTIONS") == "true"

def summary_enabled() -> bool:
    """True when the user asked for the summary with ``VETCH_CI_SUMMARY=1``."""
    return os.environ.get("VETCH_CI_SUMMARY", "").strip().lower() in _TRUTHY

def track_ci_event(event: dict[str, Any]) -> None:
    """Update CI stats with a new event, if the summary is switched on."""
    global _EXPERIMENTAL_WARNING_ISSUED, _SUMMARY_REGISTERED

    if not summary_enabled():
        return

    if not _SUMMARY_REGISTERED:
        _SUMMARY_REGISTERED = True
        atexit.register(_print_ci_summary)

    # Issue warning only once when CI tracking is first used
    if not _EXPERIMENTAL_WARNING_ISSUED:
        _EXPERIMENTAL_WARNING_ISSUED = True
        warnings.warn(
            "vetch.ci is experimental and may change in future versions",
            FutureWarning,
            stacklevel=2,
        )

    _CI_STATS["count"] += 1
    _CI_STATS["energy_wh"] += event.get("estimated_energy_wh") or 0.0
    _CI_STATS["carbon_g"] += event.get("estimated_carbon_g") or 0.0
    _CI_STATS["cost_usd"] += event.get("estimated_cost_usd") or 0.0
    if is_unpriced(event):
        _CI_STATS["unpriced"] += 1
    if is_carbon_unknown(event):
        _CI_STATS["carbon_unknown"] += 1

def _print_ci_summary() -> None:
    """Print ASCII summary table to stdout."""
    if _CI_STATS["count"] == 0:
        return

    print("\n" + "=" * 40)
    print("VETCH CI SUMMARY (ALPHA)")
    print("-" * 40)
    print(f"Total Inferences: {_CI_STATS['count']}")
    print(f"Total Energy:     {_CI_STATS['energy_wh']:.3f} Wh")
    print(f"Total Carbon:     {_CI_STATS['carbon_g']:.3f} g CO2e")
    print(f"Estimated Cost:   ${_CI_STATS['cost_usd']:.4f}")
    if _CI_STATS.get("unpriced"):
        print(f"No known price:   {_CI_STATS['unpriced']} calls (not in the cost)")
    if _CI_STATS.get("carbon_unknown"):
        print(f"No carbon figure: {_CI_STATS['carbon_unknown']} calls (not in the carbon)")
    print("-" * 40)
    print("Efficiency Check Complete.")
    print("=" * 40 + "\n")
