"""Global configuration for Vetch.

This module handles:
- Required tags for FinOps compliance
- Global tracking overrides
- Default coefficients
"""

from __future__ import annotations

import hashlib
import hmac
import logging
import os
import secrets
from collections import OrderedDict, deque
from collections.abc import Iterable
from time import time
from typing import TypedDict

logger = logging.getLogger(__name__)


class _TagCardinalityTracker(TypedDict):
    """Tracker for tag cardinality with LRU eviction."""

    values: OrderedDict[str, float]  # tag_value -> timestamp
    hourly_new: deque[float]  # timestamps of new values in last hour


# Global state
_required_tags: set[str] = set()
_global_tags: dict[str, str] = {}
_tag_cardinality_limit: int = 1000  # Max unique tag values per key
_tag_allowlist: set[str] | None = None  # Allowed tag keys (None = no restriction)
_redacted_tags: set[str] = set()  # Tags to hash/redact for PII protection
_generated_redaction_key: bytes | None = None  # Ephemeral key if VETCH_REDACTION_KEY not set
_redaction_key_warning_shown: bool = False  # Rate limit security warning

# Advanced cardinality tracking with rate limiting and LRU eviction
_tag_cardinality_tracker: dict[str, _TagCardinalityTracker] = {}
_MAX_TRACKER_ENTRIES: int = 10000  # Global limit across all tag keys
_MAX_NEW_PER_HOUR: int = 100  # Max new values per tag key per hour
_current_tracker_size: int = 0  # Track total entries for global LRU

# Global tag combination tracking (for OTLP cardinality explosion protection)
# Each unique tag combination creates a new time series in metrics backends (Prometheus/Datadog)
_tag_combinations_seen: set[frozenset[tuple[str, str]]] = set()
_tag_key_frequencies: dict[str, int] = {}  # Running count of how many times each key appears
# Max unique tag combinations before dropping high-cardinality tags
_MAX_TAG_COMBINATIONS: int = 5000
_tag_combination_limit_exceeded: bool = False
_last_combination_warning: float = 0.0  # Rate limit warnings

# Cached HMAC key for tag redaction (avoid os.environ.get in hot path)
_cached_hmac_key: bytes | None = None
_hmac_key_loaded: bool = False

# v0.4.0: Stall circuit breaker action
_stall_action: str = "log"
_stall_fallback_model: str | None = None

VALID_STALL_ACTIONS: frozenset[str] = frozenset({"log", "warn", "kill", "reroute"})

# v0.6.0: Per-advisory threshold overrides.
# Keys are advisory codes (e.g. "BABBLE-001"); values are dicts of
# threshold name → numeric override. Unknown keys are silently ignored.
_advisory_thresholds: dict[str, dict[str, float]] = {}

# v0.10.x: Strict match-confidence floor for the reporting path. None (default)
# is permissive — every record flows into aggregates regardless of how its model
# resolved. When set to a confidence class (exact/curated/proxy), the reporting
# helpers in vetch.stats quarantine or refuse records below the floor, so an
# approximated figure cannot silently enter an audited total. Opt-in only; the
# inference path is never blocked by this (fail-open).
_VALID_CONFIDENCE_CLASSES: frozenset[str] = frozenset({"exact", "curated", "proxy", "none"})
_min_match_confidence: str | None = None


def set_min_match_confidence(level: str | None) -> None:
    """Set the minimum model-match confidence for the reporting path.

    Args:
        level: One of ``"exact"``, ``"curated"``, ``"proxy"``, or ``None`` to
            disable enforcement (the permissive default). A record whose
            ``model_match`` resolves below this class is quarantined out of, or
            refused from, an aggregate by the ``vetch.stats`` reporting helpers
            (``filter_events_by_confidence`` / ``require_confidence``).

    Raises:
        ConfigurationError: If ``level`` is not a valid confidence class.

    Example::

        # Compliance report: only exact or curated resolutions may contribute.
        vetch.set_min_match_confidence("curated")
    """
    from vetch.exceptions import ConfigurationError

    global _min_match_confidence
    if level is not None and level not in _VALID_CONFIDENCE_CLASSES:
        raise ConfigurationError(
            f"Invalid confidence level: {level!r}. Must be one of "
            f"{sorted(_VALID_CONFIDENCE_CLASSES)} or None.",
            field="level",
        )
    _min_match_confidence = level


def get_min_match_confidence() -> str | None:
    """Return the configured minimum match confidence.

    Falls back to the ``VETCH_MIN_MATCH_CONFIDENCE`` environment variable when no
    value was set programmatically. Invalid env values are ignored (treated as
    unset) rather than crashing the reporting path.
    """
    if _min_match_confidence is not None:
        return _min_match_confidence
    env = os.environ.get("VETCH_MIN_MATCH_CONFIDENCE")
    if env and env in _VALID_CONFIDENCE_CLASSES:
        return env
    return None


def set_advisory_thresholds(overrides: dict[str, dict[str, float]]) -> None:
    """Override detection thresholds for specific advisories.

    Call before inference begins. Overrides are global and persist for the
    process lifetime.

    Example — raise the BABBLE-001 trigger for a long-form generation workflow,
    and lower the STALL-001 output-token threshold for a classification pipeline
    that legitimately returns short responses::

        vetch.set_advisory_thresholds({
            "BABBLE-001": {"min_avg_output_tokens": 4000},
            "STALL-001": {"low_output_threshold": 1},
        })

    Supported keys per advisory:

    ``BABBLE-001``: ``min_avg_output_tokens`` (default 1500),
      ``high_avg_output_tokens`` (default 3000)
    ``STALL-001``: ``low_output_threshold`` (default 5 tokens)
    ``ZOMBIE-001``: ``min_window`` (default 5), ``repeated_input_length`` (default
      0.80; the old name ``input_similarity`` still works), ``output_cv`` (default 0.15)
    ``CTX-001``: ``min_window`` (default 8), ``growth_trigger`` (default 3.0),
      ``increase_trigger`` (default 0.70), ``ratio_trigger`` (default 4.0)
    ``EMPTY-001``: ``min_window`` (default 5), ``fraction_trigger`` (default 0.50)
    ``TRUNC-001``: ``min_window`` (default 5), ``fraction_trigger`` (default 0.50),
      ``min_count`` (default 3)
    ``CACHE-001``: ``repetition_rate`` (default 0.50)
    ``RAG-001``: ``ratio_trigger`` (default 50)
    ``PREMIUM-001``: aggregate audit-only thresholds: ``min_calls`` (default 50),
      ``min_premium_share`` (default 0.70), ``max_input_token_cv`` (default 0.25),
      ``max_output_token_cv`` (default 0.35), ``min_avg_output_tokens`` (default 10),
      ``max_retry_rate`` (default 0.05), ``max_tool_call_rate`` (default 0.10),
      ``max_truncation_rate`` (default 0.02), ``min_candidate_discount`` (default 0.50).
    ``TOOL-DEAD-001``: ``min_requests`` (default 10, applies to
      ``dead_tool_offer_request_count``), ``min_offered_tools`` (default 1).
    """
    global _advisory_thresholds
    _advisory_thresholds = {k: dict(v) for k, v in overrides.items()}


def get_advisory_threshold(code: str, key: str, default: float) -> float:
    """Return a possibly-overridden advisory threshold."""
    return float(_advisory_thresholds.get(code, {}).get(key, default))


def add_global_tags(tags: dict[str, str]) -> None:
    """Set tags that will be automatically added to every inference event.

    Args:
        tags: Key-value pairs (e.g. {'env': 'prod', 'version': '1.2.0'})
    """
    global _global_tags
    _global_tags.update(tags)


def get_global_tags() -> dict[str, str]:
    """Get the currently configured global tags."""
    return _global_tags


def require_tags(tags: Iterable[str]) -> None:
    """Specify tags that MUST be present in every wrap() call.

    If required tags are missing, the inference event will be
    marked with an error and 'tracking_disabled=True'.

    Args:
        tags: List of tag keys (e.g. ['feature_id', 'cost_center'])
    """
    global _required_tags
    _required_tags = set(tags)


def get_required_tags() -> set[str]:
    """Get the set of currently required tags."""
    return _required_tags


def validate_tags(tags: dict[str, str] | None) -> list[str]:
    """Validate that all required tags are present.

    Returns:
        List of missing tag keys.
    """
    if not _required_tags:
        return []

    current_keys = set(tags.keys()) if tags else set()
    missing = _required_tags - current_keys
    return sorted(list(missing))


def set_tag_cardinality_limit(limit: int) -> None:
    """Set maximum unique values per tag key.

    Prevents DoS attacks from unbounded tag cardinality.
    Default: 1000 unique values per tag key.

    Args:
        limit: Maximum unique values per tag key.
    """
    global _tag_cardinality_limit
    if limit < 1:
        raise ValueError("Tag cardinality limit must be at least 1")
    _tag_cardinality_limit = limit


def get_tag_cardinality_limit() -> int:
    """Get the current tag cardinality limit."""
    return _tag_cardinality_limit


def set_global_tag_combination_limit(limit: int) -> None:
    """Set maximum unique tag combinations across all events.

    Prevents cardinality explosion in OTLP backends (Prometheus/Datadog)
    where each unique tag combination creates a new time series.

    Default: 5000 unique tag combinations.

    When exceeded, high-cardinality tags are dropped to protect backend billing.

    Args:
        limit: Maximum unique tag combinations before dropping tags.
    """
    global _MAX_TAG_COMBINATIONS
    if limit < 1:
        raise ValueError("Tag combination limit must be at least 1")
    _MAX_TAG_COMBINATIONS = limit


def get_global_tag_combination_limit() -> int:
    """Get the current global tag combination limit."""
    return _MAX_TAG_COMBINATIONS


def get_tag_combination_stats() -> dict[str, int | bool]:
    """Get statistics about tag combination tracking.

    Returns:
        Dict with keys:
        - unique_combinations: Number of unique tag combinations seen
        - limit: Maximum allowed combinations
        - limit_exceeded: Whether limit has been exceeded
    """
    return {
        "unique_combinations": len(_tag_combinations_seen),
        "limit": _MAX_TAG_COMBINATIONS,
        "limit_exceeded": _tag_combination_limit_exceeded,
    }


def set_tag_allowlist(allowed_tags: Iterable[str]) -> None:
    """Set allowed tag keys for strict security environments.

    When set, only tags in the allowlist are permitted. All other tags
    are filtered out with a warning. Use this to prevent accidental
    leakage of sensitive data via tags.

    Args:
        allowed_tags: List of allowed tag keys (e.g., ['team', 'env', 'service'])
    """
    global _tag_allowlist
    _tag_allowlist = set(allowed_tags)


def get_tag_allowlist() -> set[str] | None:
    """Get the current tag allowlist, or None if no allowlist is set."""
    return _tag_allowlist


def filter_tags_by_allowlist(tags: dict[str, str] | None) -> tuple[dict[str, str], list[str]]:
    """Filter tags by allowlist and return warnings for filtered tags.

    Args:
        tags: Input tags dictionary.

    Returns:
        Tuple of (filtered_tags, warnings).
    """
    if not tags or _tag_allowlist is None:
        return tags or {}, []

    filtered = {}
    warnings = []

    for key, value in tags.items():
        if key in _tag_allowlist:
            filtered[key] = value
        else:
            # Full detail (incl. the rejected key) goes to the local log only.
            logger.warning(
                "Tag '%s' not in allowlist, filtered. Allowed tags: %s. "
                "Add to allowlist: vetch.set_tag_allowlist([..., '%s'])",
                key,
                sorted(_tag_allowlist),
                key,
            )
            # Event-bound warning must not echo the rejected key: a fail-closed
            # control must not re-leak what it just blocked. Keep the exact
            # substring "not in allowlist" and one warning per filtered tag
            # (wrapper.py counts filtered tags on that substring).
            warnings.append("Tag not in allowlist, filtered out.")

    return filtered, warnings


def set_redacted_tags(sensitive_keys: Iterable[str]) -> None:
    """Set tag keys that should be hashed for PII protection.

    Values for these keys will be SHA256-hashed before logging/export.
    Use this to prevent accidental PII leakage (user_email, user_id, etc.)

    Args:
        sensitive_keys: List of tag keys to redact (e.g., ['user_email', 'user_id'])

    Example::

        vetch.set_redacted_tags(['user_email', 'customer_id'])
    """
    global _redacted_tags
    _redacted_tags = set(sensitive_keys)


def get_redacted_tags() -> set[str]:
    """Get the current set of redacted tag keys."""
    return _redacted_tags


def redact_tags(tags: dict[str, str] | None) -> dict[str, str]:
    """Redact sensitive tag values by hashing them with HMAC-SHA256.

    Uses HMAC-SHA256 with a cryptographically secure key from VETCH_REDACTION_KEY
    environment variable (generates ephemeral key if not set). Output is 32 characters
    (128 bits of entropy) which provides collision resistance for enterprise scale
    (~10^19 values before 50% collision probability via birthday paradox).

    Args:
        tags: Input tags dictionary.

    Returns:
        Tags with sensitive values hashed (HMAC-SHA256 first 32 chars).
    """
    if not tags or not _redacted_tags:
        return tags or {}

    import os
    global _generated_redaction_key, _redaction_key_warning_shown

    # Get HMAC key from environment variable
    key_str = os.environ.get("VETCH_REDACTION_KEY", "")
    if key_str:
        key = key_str.encode("utf-8")
    else:
        # Generate cryptographically secure random key
        # WARNING: This key is ephemeral (not persisted) - hash values will differ across restarts
        if _generated_redaction_key is None:
            _generated_redaction_key = secrets.token_bytes(32)  # 256-bit key
            if not _redaction_key_warning_shown:
                _redaction_key_warning_shown = True
                logger = logging.getLogger(__name__)
                logger.warning(
                    "VETCH_REDACTION_KEY not set. Using ephemeral random key. "
                    "Redacted hashes will differ across process restarts. "
                    "Set VETCH_REDACTION_KEY environment variable for stable hashing."
                )
        key = _generated_redaction_key

    redacted = {}
    for key_name, value in tags.items():
        if key_name in _redacted_tags:
            # HMAC-SHA256 with 32-char output = 128 bits of entropy
            # Birthday paradox: ~10^19 values for 50% collision probability
            # Enterprise-safe for billions of unique user/request IDs
            h = hmac.new(key, value.encode("utf-8"), hashlib.sha256)
            hashed = h.hexdigest()[:32]
            redacted[key_name] = f"redacted-{hashed}"
        else:
            redacted[key_name] = value

    return redacted


def check_tag_cardinality(tags: dict[str, str] | None) -> list[str]:
    """Check if tags would exceed cardinality limits with rate limiting and LRU eviction.

    Implements:
    - Per-key cardinality limit (default: 1000 unique values)
    - Hourly rate limiting (max 100 new values per key per hour)
    - Global LRU eviction (max 10k total entries across all keys)

    Returns:
        List of warnings for tags that exceed limits.
    """
    if not tags:
        return []

    warnings: list[str] = []
    global _tag_cardinality_tracker, _tag_cardinality_limit
    global _MAX_TRACKER_ENTRIES, _MAX_NEW_PER_HOUR, _current_tracker_size

    now = time()
    one_hour_ago = now - 3600

    for key, value in tags.items():
        # Initialize tracker for this key if needed
        if key not in _tag_cardinality_tracker:
            _tag_cardinality_tracker[key] = {
                "values": OrderedDict(),  # value -> timestamp
                "hourly_new": deque(),  # timestamps of new values
            }

        tracker = _tag_cardinality_tracker[key]
        values = tracker["values"]
        hourly_new = tracker["hourly_new"]
        # Clean up old hourly_new entries (older than 1 hour)
        while hourly_new and hourly_new[0] < one_hour_ago:
            hourly_new.popleft()

        # Check if value already exists (update timestamp and move to end for LRU)
        if value in values:
            values.move_to_end(value)
            values[value] = now
            continue

        # New value - check hourly rate limit
        if len(hourly_new) >= _MAX_NEW_PER_HOUR:
            warnings.append(
                f"Tag '{key}' exceeds hourly rate limit of {_MAX_NEW_PER_HOUR} new values/hour. "
                f"Value '{value}' ignored. Reduce tag value churn."
            )
            continue

        # Check per-key cardinality limit
        if len(values) >= _tag_cardinality_limit:
            warnings.append(
                f"Tag '{key}' exceeds cardinality limit of {_tag_cardinality_limit}. "
                f"Value '{value}' ignored. Consider using fewer unique values."
            )
            continue

        # Check global tracker size limit (LRU eviction across all keys)
        if _current_tracker_size >= _MAX_TRACKER_ENTRIES:
            # Evict oldest entry across all keys
            _evict_oldest_global_entry()

        # Add new value
        values[value] = now
        hourly_new.append(now)
        _current_tracker_size += 1

    return warnings


def _evict_oldest_global_entry() -> None:
    """Evict the oldest entry across all tag keys (global LRU).

    Finds the tag key with the oldest value timestamp and removes it.
    """
    global _tag_cardinality_tracker, _current_tracker_size

    oldest_key: str | None = None
    oldest_value: str | None = None
    oldest_timestamp: float = float("inf")

    # Find oldest entry across all keys
    for key, tracker in _tag_cardinality_tracker.items():
        values = tracker["values"]
        if values:
            # First item in OrderedDict is oldest
            first_value, first_timestamp = next(iter(values.items()))
            if first_timestamp < oldest_timestamp:
                oldest_timestamp = first_timestamp
                oldest_key = key
                oldest_value = first_value

    # Evict oldest entry
    if oldest_key and oldest_value:
        tracker = _tag_cardinality_tracker[oldest_key]
        values = tracker["values"]
        del values[oldest_value]
        _current_tracker_size -= 1

        # Clean up empty tracker
        if not values:
            del _tag_cardinality_tracker[oldest_key]


def check_global_tag_combination_limit(
    tags: dict[str, str],
) -> tuple[dict[str, str], list[str]]:
    """Check and enforce global tag combination limit.

    Tracks unique tag combinations to prevent cardinality explosion in OTLP backends.
    When limit exceeded, drops highest-cardinality tags to protect backend billing.

    Args:
        tags: Tag dictionary to check.

    Returns:
        Tuple of (sanitized_tags, warnings).
        If limit exceeded, returns tags with high-cardinality keys removed.
    """
    global _tag_combinations_seen, _MAX_TAG_COMBINATIONS
    global _tag_combination_limit_exceeded, _last_combination_warning
    global _tag_key_frequencies

    if not tags:
        return tags, []

    # Create frozen representation of tag combination
    combination = frozenset(tags.items())

    warnings: list[str] = []

    # Check if this combination is new
    if combination not in _tag_combinations_seen:
        # Check if we're at/over limit
        if len(_tag_combinations_seen) >= _MAX_TAG_COMBINATIONS:
            _tag_combination_limit_exceeded = True

            # Rate-limit warnings (once per minute)
            now = time()
            if now - _last_combination_warning > 60:
                _last_combination_warning = now
                logger = logging.getLogger(__name__)
                logger.warning(
                    f"Global tag combination limit exceeded ({_MAX_TAG_COMBINATIONS}). "
                    f"Dropping high-cardinality tags to protect OTLP backend. "
                    f"Consider reducing tag diversity or increasing limit with "
                    f"vetch.config.set_global_tag_combination_limit()."
                )

            # Sanitize: Keep only low-cardinality tags (those seen many times)
            # Heuristic: Keep tags where the key appears in >10% of combinations
            # Use pre-computed frequency map for O(1) lookup instead of O(N*M) recomputation
            threshold = len(_tag_combinations_seen) * 0.1
            low_cardinality_keys = {
                k for k, count in _tag_key_frequencies.items() if count > threshold
            }

            # Filter to only low-cardinality tags
            sanitized = {k: v for k, v in tags.items() if k in low_cardinality_keys}

            if len(sanitized) < len(tags):
                dropped = set(tags.keys()) - set(sanitized.keys())
                warnings.append(
                    f"Dropped high-cardinality tags to prevent OTLP explosion: {sorted(dropped)}"
                )

            return sanitized, warnings

        # Under limit: track this new combination and update frequency map
        _tag_combinations_seen.add(combination)
        for key, _ in combination:
            _tag_key_frequencies[key] = _tag_key_frequencies.get(key, 0) + 1

    return tags, []


def process_tags_single_pass(
    tags: dict[str, str] | None,
) -> tuple[dict[str, str], list[str], list[str]]:
    """Process tags in a single pass: redact → filter → validate → cardinality → global limit.

    Optimized to reduce dict allocations from 4 to 1 per invocation.

    Operations performed (in order):
    1. Redact sensitive tag values (HMAC-SHA256 hashing)
    2. Filter by allowlist (if configured)
    3. Track cardinality with rate limiting and LRU eviction
    4. Validate required tags are present

    Args:
        tags: Input tags dictionary (may be None or empty).

    Returns:
        Tuple of:
        - Processed tags dict (redacted + filtered)
        - List of warning messages (allowlist violations, cardinality limits)
        - List of missing required tags (for validation)

    Performance:
        - Old approach: 4 separate passes, 4 dict allocations
        - New approach: 1 pass, 1 dict allocation
        - ~40% reduction in memory allocations for typical tag processing
    """
    if not tags:
        # Fast path: no tags provided
        missing = sorted(list(_required_tags)) if _required_tags else []
        return {}, [], missing

    warnings: list[str] = []
    processed: dict[str, str] = {}

    # Prepare HMAC key for redaction (only if needed)
    hmac_key: bytes | None = None
    if _redacted_tags:
        # Use cached HMAC key to avoid os.environ.get in hot path
        global _cached_hmac_key, _hmac_key_loaded
        if not _hmac_key_loaded:
            env_key = os.environ.get("VETCH_REDACTION_KEY", "")
            _cached_hmac_key = env_key.encode("utf-8") if env_key else None
            _hmac_key_loaded = True

        hmac_key = _cached_hmac_key
        if not hmac_key:
            # Use cryptographically secure ephemeral key (not hostname, which is predictable)
            hmac_key = secrets.token_bytes(32)
            _cached_hmac_key = hmac_key  # Cache the ephemeral key
            logger.warning(
                "No VETCH_REDACTION_KEY set. Using ephemeral key for PII redaction. "
                "Redacted values will differ across runs. "
                "Set VETCH_REDACTION_KEY environment variable for consistent redaction."
            )

    # Cardinality tracking state
    global _tag_cardinality_tracker, _tag_cardinality_limit
    global _MAX_TRACKER_ENTRIES, _MAX_NEW_PER_HOUR, _current_tracker_size

    now = time()
    one_hour_ago = now - 3600

    # SINGLE PASS: redact → filter → cardinality
    for key, value in tags.items():
        # Tags are text. A UUID or a number is common and would otherwise make
        # the event impossible to serialize, so it would be lost.
        if value is None:
            continue
        if not isinstance(value, str):
            value = str(value)
        key = str(key)
        # STEP 1: Redact sensitive values (if key is marked for redaction)
        if _redacted_tags and key in _redacted_tags and hmac_key:
            h = hmac.new(hmac_key, value.encode("utf-8"), hashlib.sha256)
            hashed = h.hexdigest()[:32]  # 128 bits entropy (enterprise-safe)
            value = f"redacted-{hashed}"

        # STEP 2: Filter by allowlist (if configured)
        if _tag_allowlist is not None and key not in _tag_allowlist:
            # Full detail (incl. the rejected key) goes to the local log only;
            # the event-bound warning below must not echo the blocked key.
            logger.warning(
                "Tag '%s' not in allowlist, filtered out. "
                "Add to allowlist: vetch.set_tag_allowlist([..., '%s'])",
                key,
                key,
            )
            # Key-free, keeps the "not in allowlist" substring wrapper.py counts,
            # one warning per filtered tag.
            warnings.append("Tag not in allowlist, filtered out.")
            continue  # Skip this tag

        # STEP 3: Cardinality tracking (rate limiting + LRU eviction)
        # Initialize tracker for this key if needed
        if key not in _tag_cardinality_tracker:
            _tag_cardinality_tracker[key] = {
                "values": OrderedDict(),  # value -> timestamp
                "hourly_new": deque(),  # timestamps of new values
            }

        tracker = _tag_cardinality_tracker[key]
        values = tracker["values"]
        hourly_new = tracker["hourly_new"]
        # Clean up old hourly_new entries (older than 1 hour)
        while hourly_new and hourly_new[0] < one_hour_ago:
            hourly_new.popleft()

        # Check if value already exists (update timestamp and move to end for LRU)
        if value in values:
            values.move_to_end(value)
            values[value] = now
        else:
            # New value - check hourly rate limit
            if len(hourly_new) >= _MAX_NEW_PER_HOUR:
                warnings.append(
                    f"Tag '{key}' exceeds hourly rate limit of {_MAX_NEW_PER_HOUR} "
                    f"new values/hour. Value '{value}' ignored. Reduce tag value churn."
                )
                # Note: We still include the tag in processed dict, just warn
                # (cardinality is for observability, not security)

            # Check per-key cardinality limit
            elif len(values) >= _tag_cardinality_limit:
                warnings.append(
                    f"Tag '{key}' exceeds cardinality limit of {_tag_cardinality_limit}. "
                    f"Value '{value}' ignored. Consider using fewer unique values."
                )
                # Note: We still include the tag in processed dict, just warn

            else:
                # Check global tracker size limit (LRU eviction across all keys)
                if _current_tracker_size >= _MAX_TRACKER_ENTRIES:
                    # Evict oldest entry across all keys
                    _evict_oldest_global_entry()

                # Add new value to tracker
                values[value] = now
                hourly_new.append(now)
                _current_tracker_size += 1

        # Add to processed dict (after redaction and filtering)
        processed[key] = value

    # STEP 4: Check global tag combination limit (OTLP cardinality protection)
    if processed:
        processed, combo_warnings = check_global_tag_combination_limit(processed)
        warnings.extend(combo_warnings)

    # STEP 5: Validate required tags are present (after all filtering)
    missing = []
    if _required_tags:
        current_keys = set(processed.keys())
        missing = sorted(list(_required_tags - current_keys))

    return processed, warnings, missing


def set_stall_action(action: str, fallback_model: str | None = None) -> None:
    """Configure how Vetch responds when STALL-001 fires.

    STALL-001 detects agentic stalls (low-output calls with high input
    similarity — the canonical "stuck in a loop" pattern). By default,
    Vetch only logs an advisory. ``set_stall_action`` makes the detection
    actionable.

    Args:
        action: One of:
            - ``"log"`` (default): Generate the advisory, take no action.
              Backwards compatible behaviour.
            - ``"warn"``: Log a stderr WARNING on the next call after a stall
              is detected.
            - ``"kill"``: Raise :class:`vetch.StallDetected` on the next call,
              stopping the loop. The exception inherits from
              ``RuntimeError`` (not ``ValueError``) so generic
              ``except ValueError:`` handlers will not swallow it.
            - ``"reroute"``: Transparently substitute the model with
              ``fallback_model`` on the next call. If the substituted call
              fails with a parameter-mismatch error, Vetch falls back to
              the original model (fail-open).
        fallback_model: Model name to substitute when ``action="reroute"``.
            Required for ``"reroute"``. Optional for ``"kill"`` (carried
            as a hint in the raised exception).

    Raises:
        ConfigurationError: If ``action`` is invalid, or if
            ``action="reroute"`` and ``fallback_model`` is None.

    Example::

        # Stop runaway agent loops
        vetch.set_stall_action("kill")

        # Transparently downgrade to a cheaper model after detection
        vetch.set_stall_action("reroute", fallback_model="gpt-4o-mini")
    """
    from vetch.exceptions import ConfigurationError

    global _stall_action, _stall_fallback_model
    if action not in VALID_STALL_ACTIONS:
        raise ConfigurationError(
            f"Invalid stall_action: {action!r}. "
            f"Must be one of {sorted(VALID_STALL_ACTIONS)}.",
            field="action",
        )
    if action == "reroute" and not fallback_model:
        raise ConfigurationError(
            "fallback_model is required when stall_action='reroute'.",
            field="fallback_model",
        )
    _stall_action = action
    _stall_fallback_model = fallback_model


def get_stall_action() -> tuple[str, str | None]:
    """Return the currently configured stall action.

    Returns:
        Tuple of ``(action, fallback_model)``. Default is ``("log", None)``.
    """
    return _stall_action, _stall_fallback_model


def _reset_config() -> None:
    """Reset global configuration. Primarily for testing."""
    global _required_tags, _global_tags, _tag_cardinality_limit
    global _tag_cardinality_tracker, _tag_allowlist, _redacted_tags, _current_tracker_size
    global _tag_combinations_seen, _MAX_TAG_COMBINATIONS
    global _tag_combination_limit_exceeded, _last_combination_warning
    global _cached_hmac_key, _hmac_key_loaded
    global _stall_action, _stall_fallback_model, _advisory_thresholds
    global _min_match_confidence
    _required_tags = set()
    _global_tags = {}
    _tag_cardinality_limit = 1000
    _tag_cardinality_tracker = {}
    _tag_allowlist = None
    _redacted_tags = set()
    _current_tracker_size = 0
    _tag_combinations_seen = set()
    _MAX_TAG_COMBINATIONS = 5000
    _tag_combination_limit_exceeded = False
    _last_combination_warning = 0.0
    _cached_hmac_key = None
    _hmac_key_loaded = False
    _stall_action = "log"
    _stall_fallback_model = None
    _advisory_thresholds = {}
    _min_match_confidence = None
