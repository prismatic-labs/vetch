"""CI detection and automatic summary reporting.

If Vetch detects it is running in a CI environment (GitHub Actions, CI=true),
it will automatically aggregate stats and print a summary to stdout at exit.

Note: This module is EXPERIMENTAL and may change in future versions.
"""

from __future__ import annotations

import atexit
import os
import warnings
from typing import Any

from vetch.schema import is_unpriced

# Track if warning has been issued
_EXPERIMENTAL_WARNING_ISSUED = False

# Global counters for CI summary
_CI_STATS = {
    "count": 0,
    "energy_wh": 0.0,
    "carbon_g": 0.0,
    "cost_usd": 0.0,
    "unpriced": 0,
}

def is_ci() -> bool:
    """Check if running in a CI environment."""
    return os.environ.get("CI") == "true" or os.environ.get("GITHUB_ACTIONS") == "true"

def track_ci_event(event: dict[str, Any]) -> None:
    """Update CI stats with a new event."""
    global _EXPERIMENTAL_WARNING_ISSUED

    if not is_ci():
        return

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
    print("-" * 40)
    print("Efficiency Check Complete.")
    print("=" * 40 + "\n")

# Register cleanup handler
if is_ci():
    atexit.register(_print_ci_summary)
