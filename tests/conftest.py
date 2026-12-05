"""Global test configuration and fixtures."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

import pytest

# Vetch resolves ~/.vetch at import time in several modules, so the test home has
# to be in place before the first vetch import. Without it the suite rewrites the
# developer's own ~/.vetch (circuit state, config, calibrations).
_TEST_HOME = Path(tempfile.mkdtemp(prefix="vetch-tests-"))
os.environ["HOME"] = str(_TEST_HOME)
os.environ["USERPROFILE"] = str(_TEST_HOME)
os.environ["VETCH_HOME"] = str(_TEST_HOME / ".vetch")
os.environ.setdefault("VETCH_CACHE_PATH", str(_TEST_HOME / "grid_intensity_cache.json"))

from vetch.calculation import _reset_registries  # noqa: E402
from vetch.config import _reset_config  # noqa: E402
from vetch.sensing.cache import reset_file_cache  # noqa: E402
from vetch.sensing.grid import reset_fetch_state  # noqa: E402
from vetch.stats import _reset_session_stats  # noqa: E402


@pytest.fixture(autouse=True)
def reset_global_state():
    """Reset all global state between tests."""
    _reset_config()
    _reset_registries()
    reset_file_cache()
    reset_fetch_state()
    _reset_session_stats()

    # Also reset CI stats if possible, but let's start with config
    from vetch.ci import _CI_STATS
    _CI_STATS["count"] = 0
    _CI_STATS["energy_wh"] = 0.0
    _CI_STATS["carbon_g"] = 0.0
    _CI_STATS["cost_usd"] = 0.0

    yield

    _reset_config()
    _reset_registries()
    reset_file_cache()
    reset_fetch_state()
    _reset_session_stats()
