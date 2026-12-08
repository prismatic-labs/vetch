"""Electricity Maps API client for carbon intensity data.

Fetches real-time grid carbon intensity with:
- Multi-tier caching (memory + file), refreshed when the cached value expires
- Cloud region names translated to Electricity Maps zones
- Graceful fallback to regional/global averages
- Jittered retry on transient errors
- Signal quality tracking
"""

from __future__ import annotations

import json
import logging
import math
import os
import random
import re
import socket
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from vetch._security import describe_error
from vetch.sensing.cache import CachedIntensity, FileCache, get_file_cache
from vetch.sensing.memory_cache import MemoryCache, get_grid_cache

logger = logging.getLogger(__name__)

# API configuration
ELECTRICITY_MAPS_API_URL = "https://api.electricitymaps.com/v3/carbon-intensity/latest"
CONNECT_TIMEOUT_SECONDS = 0.5
READ_TIMEOUT_SECONDS = 1.0
MAX_RETRIES = 2
RETRY_DELAY_BASE_SECONDS = 0.1

# Signal quality thresholds (in seconds)
LIVE_THRESHOLD_SECONDS = 300  # 5 minutes
DELAYED_THRESHOLD_SECONDS = 1800  # 30 minutes

# When a refresh fails, the last value is still a better estimate than the annual
# average, but only for so long.
MAX_STALE_SECONDS = 24 * 3600

# After a failed lookup, leave the API alone for this long instead of paying its
# timeout again.
FETCH_COOLDOWN_SECONDS = 300
_fetch_not_before: dict[str, float] = {}
# Regions with a lookup under way, so there is never more than one per region.
_fetch_inflight: set[str] = set()
_fetch_lock = threading.Lock()

# Cloud region -> Electricity Maps zone
_REGION_ZONES_PATH = Path(__file__).parent / "region_zones.json"
_REGION_ZONES: dict[str, str] | None = None
_ZONE_RE = re.compile(r"^[A-Z]{2}(-[A-Z0-9]+)*$")
_unmapped_regions_warned: set[str] = set()

# Load global averages
_AVERAGES_PATH = Path(__file__).parent / "global_averages.json"
_AVERAGES: dict[str, object] | None = None


def _load_averages() -> dict[str, object]:
    """Load global averages from JSON file."""
    global _AVERAGES
    if _AVERAGES is None:
        _AVERAGES = json.loads(_AVERAGES_PATH.read_text())
    return _AVERAGES


def electricity_maps_zone(region: str) -> str | None:
    """Translate a region to an Electricity Maps zone.

    Args:
        region: A cloud region ("us-east-1", "eastus", "europe-west4") or a zone
            ("DE", "US-CAL-CISO").

    Returns:
        The zone, or None if the region is not known.
    """
    global _REGION_ZONES
    if _REGION_ZONES is None:
        _REGION_ZONES = dict(json.loads(_REGION_ZONES_PATH.read_text())["zones"])
    zone = _REGION_ZONES.get(region.lower())
    if zone is not None:
        return zone
    return region if _ZONE_RE.match(region) else None


SignalQuality = Literal["live", "delayed", "blind", "unknown"]


@dataclass
class GridIntensity:
    """Grid carbon intensity result."""

    intensity_gco2e_kwh: float
    signal_quality: SignalQuality
    timestamp: float | None = None


def usable_intensity(value: object) -> float | None:
    """The value as a float if it is a finite number of zero or more, else None.

    JSON allows NaN and Infinity, and a feed or cache file can hold anything, so
    every grid value is checked where it enters. A rejected value falls back to
    the annual average, labelled as such.
    """
    if isinstance(value, bool):
        return None
    try:
        number = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    if not math.isfinite(number) or number < 0:
        return None
    return number


def _get_signal_quality(age_seconds: float | None) -> SignalQuality:
    """Determine signal quality based on data age.

    Args:
        age_seconds: Age of data in seconds, or None if unknown.

    Returns:
        Signal quality: "live", "delayed", "blind", or "unknown".
    """
    if age_seconds is None:
        return "unknown"

    if age_seconds < LIVE_THRESHOLD_SECONDS:
        return "live"
    elif age_seconds < DELAYED_THRESHOLD_SECONDS:
        return "delayed"
    else:
        return "blind"


def _get_fallback_intensity(region: str | None) -> float:
    """Get fallback intensity from regional or global averages.

    Args:
        region: Region identifier, or None for global average.

    Returns:
        Carbon intensity in gCO2e/kWh.
    """
    averages = _load_averages()

    if region is not None:
        # Try region-specific average
        regions = averages.get("regions", {})
        if isinstance(regions, dict) and region in regions:
            value = regions[region]
            if isinstance(value, (int, float)):
                return float(value)

        # Try the country: from the zone ("eastus" -> "US-MIDA-PJM" -> "US"),
        # or from the region name if it has no known zone.
        zone = electricity_maps_zone(region)
        country_code = zone[:2] if zone is not None else _extract_country_code(region)
        if country_code:
            countries = averages.get("country_defaults", {})
            if isinstance(countries, dict) and country_code in countries:
                value = countries[country_code]
                if isinstance(value, (int, float)):
                    return float(value)

    # Fall back to the world average (Ember 2025; only a broken file misses it)
    global_avg = averages.get("global", 459)
    if isinstance(global_avg, (int, float)):
        return float(global_avg)
    return 459.0


def _extract_country_code(region: str) -> str | None:
    """Extract country code from region identifier.

    Handles patterns like:
    - us-east-1 -> US
    - eu-west-1 -> (region-specific, no country)
    - europe-west1 -> (region-specific, no country)
    - ap-northeast-1 -> (region-specific, no country)

    Args:
        region: Region identifier.

    Returns:
        Two-letter country code or None.
    """
    region_lower = region.lower()

    # Direct country mappings
    country_prefixes = {
        "us-": "US",
        "ca-": "CA",
        "sa-": "BR",  # South America defaults to Brazil
    }

    for prefix, code in country_prefixes.items():
        if region_lower.startswith(prefix):
            return code

    # Australia
    if "australia" in region_lower:
        return "AU"

    # Japan
    if "northeast" in region_lower and "asia" in region_lower:
        return "JP"

    return None


def _fetch_from_api(
    region: str,
    api_key: str,
) -> GridIntensity | None:
    """Fetch carbon intensity from Electricity Maps API.

    Args:
        region: Grid region identifier.
        api_key: Electricity Maps API key.

    Returns:
        GridIntensity if successful, None on failure.
    """
    zone = electricity_maps_zone(region)
    if zone is None:
        if region not in _unmapped_regions_warned:
            _unmapped_regions_warned.add(region)
            logger.warning(
                "Region %r has no known Electricity Maps zone, so its carbon uses an annual "
                "average. Pass the zone itself (e.g. 'DE', 'US-CAL-CISO') for live data: "
                "https://api.electricitymaps.com/v3/zones",
                region,
            )
        return None

    # Build request (URL-encode the zone to prevent parameter injection)
    url = f"{ELECTRICITY_MAPS_API_URL}?zone={urllib.parse.quote(zone, safe='')}"
    headers = {
        "auth-token": api_key,
        "Accept": "application/json",
    }

    request = urllib.request.Request(url, headers=headers)

    for attempt in range(MAX_RETRIES + 1):
        try:
            with urllib.request.urlopen(
                request,
                timeout=CONNECT_TIMEOUT_SECONDS + READ_TIMEOUT_SECONDS,
            ) as response:
                data = json.loads(response.read().decode("utf-8"))

                # Extract carbon intensity
                intensity = data.get("carbonIntensity")
                if intensity is None:
                    logger.warning(f"No carbonIntensity in API response for {region}")
                    return None
                value = usable_intensity(intensity)
                if value is None:
                    logger.warning(
                        "Electricity Maps returned carbonIntensity %r for %s, which is not "
                        "a usable number; using the annual average instead",
                        intensity,
                        region,
                    )
                    return None

                return GridIntensity(
                    intensity_gco2e_kwh=value,
                    signal_quality="live",
                    timestamp=time.time(),
                )

        except urllib.error.HTTPError as e:
            if e.code == 429:
                # Rate limited - retry with jitter
                if attempt < MAX_RETRIES:
                    delay = RETRY_DELAY_BASE_SECONDS * (2**attempt) * (0.5 + random.random())
                    logger.debug(f"Rate limited, retrying in {delay:.2f}s")
                    time.sleep(delay)
                    continue
            elif e.code >= 500:
                # Server error - retry with jitter
                if attempt < MAX_RETRIES:
                    delay = RETRY_DELAY_BASE_SECONDS * (2**attempt) * (0.5 + random.random())
                    logger.debug(f"Server error {e.code}, retrying in {delay:.2f}s")
                    time.sleep(delay)
                    continue

            logger.warning(f"API error for {region}: {e.code}")
            return None

        except (OSError, json.JSONDecodeError) as e:  # OSError covers URLError and timeouts
            # A timeout has already cost the host its full wait; don't repeat it.
            # (Before Python 3.10, socket.timeout is not a TimeoutError.)
            timeouts = (TimeoutError, socket.timeout)
            timed_out = isinstance(e, timeouts) or isinstance(
                getattr(e, "reason", None), timeouts
            )
            if attempt < MAX_RETRIES and not timed_out:
                delay = RETRY_DELAY_BASE_SECONDS * (2**attempt) * (0.5 + random.random())
                logger.debug(f"Request failed ({describe_error(e)}), retrying in {delay:.2f}s")
                time.sleep(delay)
                continue

            logger.warning(f"Failed to fetch intensity for {region}: {describe_error(e)}")
            return None

    return None


def _from_cache(intensity: float, age_seconds: float) -> GridIntensity:
    return GridIntensity(
        intensity_gco2e_kwh=intensity,
        signal_quality=_get_signal_quality(age_seconds),
        timestamp=time.time() - age_seconds,
    )


def _claim_fetch(region: str) -> bool:
    """Whether this caller should query the API for ``region`` now.

    False during the cooldown after a failure, and while another thread is
    already fetching: callers then use the last known value instead of queueing.
    """
    now = time.monotonic()
    with _fetch_lock:
        if region in _fetch_inflight or now < _fetch_not_before.get(region, 0.0):
            return False
        _fetch_inflight.add(region)
        return True


def _release_fetch(region: str, succeeded: bool) -> None:
    with _fetch_lock:
        _fetch_inflight.discard(region)
        if succeeded:
            _fetch_not_before.pop(region, None)
        else:
            _fetch_not_before[region] = time.monotonic() + FETCH_COOLDOWN_SECONDS


def reset_fetch_state() -> None:
    """Forget failed and running lookups. Primarily for testing."""
    global _fetch_lock
    _fetch_lock = threading.Lock()
    _fetch_not_before.clear()
    _fetch_inflight.clear()
    _unmapped_regions_warned.clear()


# A lookup thread does not survive fork(); without this a child would think the
# parent's lookup is still running and never refresh that region.
if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=reset_fetch_state)


def _fetch_and_store(
    region: str, api_key: str, memory_cache: MemoryCache[float], file_cache: FileCache
) -> GridIntensity | None:
    """Query the API for a region already claimed, and cache what it returns."""
    result: GridIntensity | None = None
    try:
        result = _fetch_from_api(region, api_key)
        if result is not None:
            memory_cache.set(region, result.intensity_gco2e_kwh)
            file_cache.set(
                region,
                CachedIntensity(
                    intensity_gco2e_kwh=result.intensity_gco2e_kwh,
                    timestamp=result.timestamp or time.time(),
                    signal_quality="live",
                ),
            )
    except Exception as exc:  # fail-open: a broken lookup must not reach the host
        logger.debug("Grid lookup for %s failed: %s", region, describe_error(exc))
        result = None
    finally:
        _release_fetch(region, succeeded=result is not None)
    return result


def _refresh_in_background(
    region: str, api_key: str, memory_cache: MemoryCache[float], file_cache: FileCache
) -> None:
    """Start one lookup for ``region`` on its own thread, unless one is running."""
    if not _claim_fetch(region):
        return
    try:
        threading.Thread(
            target=_fetch_and_store,
            args=(region, api_key, memory_cache, file_cache),
            name=f"vetch-grid-{region}",
            daemon=True,
        ).start()
    except Exception as exc:
        _release_fetch(region, succeeded=False)
        logger.debug("Could not start a grid lookup for %s: %s", region, describe_error(exc))


def get_carbon_intensity(
    region: str | None,
    memory_cache: MemoryCache[float] | None = None,
    file_cache: FileCache | None = None,
    api_key: str | None = None,
    force_refresh: bool = False,
    background: bool = False,
) -> GridIntensity:
    """Get carbon intensity for a region.

    Uses multi-tier caching strategy:
    1. In-memory cache (fastest, per-process), until its TTL expires
    2. File cache (shared across processes), under the same TTL
    3. Electricity Maps API (live data)
    4. The last cached value, if a refresh was not possible and it is under a day old
    5. Regional/global averages (fallback)

    With ``background=True`` (how Vetch calls it while recording an LLM call),
    step 3 never waits: it starts at most one lookup per region on a background
    thread and answers from steps 4 and 5 at once. Later calls get the live
    value from the caches. A recorded event keeps the value it was computed with.

    Args:
        region: Cloud region or Electricity Maps zone, or None for global average.
        memory_cache: Optional memory cache (defaults to global).
        file_cache: Optional file cache (defaults to global).
        api_key: Electricity Maps API key. If None, uses
            ELECTRICITY_MAPS_API_KEY env var.
        force_refresh: Skip caches and fetch fresh data, waiting for it.
        background: Never wait for the API; refresh on a background thread.

    Returns:
        GridIntensity with value and signal quality.
    """
    # Default to global caches
    if memory_cache is None:
        memory_cache = get_grid_cache()
    if file_cache is None:
        file_cache = get_file_cache()

    # If no region, return global average
    if region is None:
        return GridIntensity(
            intensity_gco2e_kwh=_get_fallback_intensity(None),
            signal_quality="unknown",
        )

    # The freshest value seen so far that is past its TTL: (intensity, age).
    stale: tuple[float, float] | None = None

    if not force_refresh:
        # Tier 1: Memory cache
        value, is_fresh = memory_cache.get(region)
        age = memory_cache.get_age(region)
        if value is not None and age is not None:
            if is_fresh:
                return _from_cache(value, age)
            stale = (value, age)

        # Tier 2: File cache
        cached = file_cache.get(region)
        if cached is not None:
            # Wall-clock timestamps, because the file outlives the process. If the
            # clock went backwards, treat the value as new.
            file_age = max(0.0, time.time() - cached.timestamp)
            if file_age < memory_cache.ttl:
                memory_cache.set(region, cached.intensity_gco2e_kwh, age_seconds=file_age)
                return _from_cache(cached.intensity_gco2e_kwh, file_age)
            if stale is None or file_age < stale[1]:
                stale = (cached.intensity_gco2e_kwh, file_age)

    # Tier 3: API fetch
    if api_key is None:
        api_key = os.environ.get("ELECTRICITY_MAPS_API_KEY")

    if api_key and background and not force_refresh:
        _refresh_in_background(region, api_key, memory_cache, file_cache)
    elif api_key and (_claim_fetch(region) or force_refresh):
        result = _fetch_and_store(region, api_key, memory_cache, file_cache)
        if result is not None:
            return result

    # Tier 4: Last known value, labelled with its real age
    if stale is not None and stale[1] <= MAX_STALE_SECONDS:
        return _from_cache(*stale)

    # Tier 5: Fallback to averages
    return GridIntensity(
        intensity_gco2e_kwh=_get_fallback_intensity(region),
        signal_quality="blind",
    )


def get_cleanest_region(
    candidates: list[str],
    api_key: str | None = None,
) -> tuple[str, float]:
    """Find the region with the lowest carbon intensity.

    Use this to route background tasks to the cleanest available datacenter.

    Args:
        candidates: List of region identifiers to compare (e.g., ["us-east-1", "eu-west-1"]).
        api_key: Optional Electricity Maps API key for live data.

    Returns:
        Tuple of (cleanest_region, intensity_gco2e_kwh).

    Example::

        # Route batch job to cleanest region
        region, intensity = get_cleanest_region(["us-east-1", "us-west-2", "eu-west-1"])
        print(f"Running in {region} ({intensity:.0f} gCO2e/kWh)")

    Note:
        Falls back to regional averages if live data unavailable.
        Returns first candidate if all have same intensity.
    """
    if not candidates:
        raise ValueError("candidates list cannot be empty")

    from concurrent.futures import ThreadPoolExecutor, as_completed

    def _fetch(region: str) -> tuple[str, float]:
        result = get_carbon_intensity(region, api_key=api_key)
        return region, result.intensity_gco2e_kwh

    # Fetch all regions concurrently (I/O-bound: network + file cache)
    with ThreadPoolExecutor(max_workers=min(len(candidates), 8)) as pool:
        futures = {pool.submit(_fetch, r): r for r in candidates}
        results: list[tuple[str, float]] = []
        for future in as_completed(futures):
            try:
                results.append(future.result())
            except Exception:
                pass  # Fail-open: skip regions that error

    if not results:
        # All fetches failed — fall back to first candidate with unknown intensity
        return candidates[0], float("inf")

    # Return the region with lowest intensity; preserve input order on ties
    order = {r: i for i, r in enumerate(candidates)}
    best = min(results, key=lambda x: (x[1], order.get(x[0], len(candidates))))
    return best[0], best[1]
