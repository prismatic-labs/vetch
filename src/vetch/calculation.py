"""Energy, carbon, and cost calculation engine.

This module implements the core Vetch formulas to estimate:
- Energy (Wh) based on model-specific token intensity
- Carbon (gCO2e) based on energy and grid intensity
- Cost (USD) based on public list pricing
"""

from __future__ import annotations

import json
import logging
import math
import os
import re
from collections.abc import Mapping
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal, NamedTuple, TypedDict, cast

from vetch._security import describe_error

logger = logging.getLogger(__name__)

METHODOLOGY_VERSION = "1.5"

# Provider labels for endpoints that do not bill OpenAI/vendor list prices.
# Self-hosted: no per-token API charge (cost is a definite 0; you pay hardware,
# captured via energy). Unknown-price: a third-party OpenAI-compatible endpoint
# whose pricing we don't track (leave cost unknown rather than apply OpenAI's).
_SELF_HOSTED_PROVIDERS = frozenset({"self-hosted", "ollama"})
_UNKNOWN_PRICE_PROVIDERS = frozenset({"openai-compatible"})

# Provider labels Vetch recognises for cost / PUE / water / self-hosted handling.
# Used to validate an explicit provider_hint so a typo (e.g. "selfhosted") is
# surfaced loudly rather than silently billed at cloud rates.
KNOWN_PROVIDERS = frozenset(
    {
        "openai",
        "anthropic",
        "google",
        "aws",
        "azure",
        "bedrock",
        "deepseek",
        "vertexai",
        "self-hosted",
        "ollama",
        "openai-compatible",
    }
)

# Providers that report cache-read tokens DISJOINT from input_tokens.
# The cost/energy math (calculate_cost, calculate_energy) expects the OpenAI
# convention where input_tokens already INCLUDES cache-read tokens (cached is a
# subset of prompt_tokens). Anthropic instead reports usage.input_tokens as the
# fresh, uncached count and cache_read_input_tokens separately, with no overlap.
# For these providers we add cache-read back into the billable input before the
# math runs, so the subtraction in calculate_cost/calculate_energy recovers the
# correct fresh-token count. The emitted usage.input_tokens is left untouched so
# it still reconciles with the provider's own dashboard.
#
# MAINTAINER NOTE: membership is keyed on the provider STRING, and Claude reports
# disjoint counts regardless of the gateway serving it. If Claude is ever wired in
# under a different provider string (Bedrock, or Vertex/`vertexai` gaining Claude
# cache extraction), that string MUST be added here or the fresh-input cost will be
# silently zeroed again. openai/google_genai are correctly absent: openai uses the
# inclusive convention and google_genai does not surface cache-read tokens today.
_CACHE_READ_DISJOINT_PROVIDERS = frozenset({"anthropic"})

# Threshold for the tracking-degradation score (see prepare_inference_metrics).
# Calibrated so the flag means "Vetch had to compensate for degraded tracking
# inputs" — it fires for unknown models, prefix/family proxies, estimated usage,
# and missing usage, while a healthy call (exact match, real usage, even an
# honest Tier-3 model) stays clean. The score maxes at 2.0; do not set >= 2.0 or
# the flag becomes unreachable (the bug this replaced: old threshold was 2.5).
TRACKING_DEGRADED_THRESHOLD = 1.0

# Registry paths
_REGISTRY_DIR = Path(__file__).parent / "registry"
_ENERGY_PATH = _REGISTRY_DIR / "energy.json"
_PRICING_PATH = _REGISTRY_DIR / "pricing.json"
_ALIASES_PATH = _REGISTRY_DIR / "aliases.json"

# Lazy-loaded registries
_ENERGY: dict[str, dict[str, Any]] | None = None
_PRICING: dict[str, dict[str, float]] | None = None
_ALIASES: dict[str, str] | None = None



def _load_json_with_override(default_path: Path, override_name: str) -> dict[str, Any]:
    """Load JSON file with optional local override.

    Checks for:
    1. .vetch/{override_name} in current directory
    2. default_path

    Args:
        default_path: Path to the bundled registry file.
        override_name: Name of the override file (e.g., "energy.json").

    Returns:
        Loaded dictionary.
    """
    # Check for local override
    cwd = Path(os.getcwd())
    local_override = cwd / ".vetch" / override_name

    if local_override.exists():
        try:
            logger.info(f"Loading local registry override: {local_override}")
            return cast("dict[str, Any]", json.loads(local_override.read_text()))
        except Exception as e:
            logger.warning(f"Failed to load override {local_override}: {describe_error(e)}")

    # Fallback to default
    try:
        return cast("dict[str, Any]", json.loads(default_path.read_text()))
    except Exception as e:
        logger.error(f"Failed to load registry {default_path}: {describe_error(e)}")
        return {}


def _load_registry() -> None:
    """Load registry files into memory.

    Checks in order:
    1. VETCH_REGISTRY_PATH (offline/air-gapped mode)
    2. Local .vetch/ overrides
    3. Bundled defaults
    4. Remote registry merge (if enabled)
    """
    global _ENERGY, _PRICING, _ALIASES

    # Check for offline mode
    offline_path = os.environ.get("VETCH_REGISTRY_PATH")

    if _ENERGY is None:
        if offline_path:
            from vetch.registry.remote import load_offline_registry

            offline_energy = load_offline_registry(offline_path, "energy.json")
            if offline_energy is not None:
                _ENERGY = cast("dict[str, dict[str, Any]]", offline_energy)

        if _ENERGY is None:
            _ENERGY = cast(
                "dict[str, dict[str, Any]]",
                _load_json_with_override(_ENERGY_PATH, "energy.json"),
            )

        # Merge with remote registry if enabled
        _ENERGY = _merge_remote_energy(_ENERGY)

    if _PRICING is None:
        if offline_path:
            from vetch.registry.remote import load_offline_registry

            offline_pricing = load_offline_registry(offline_path, "pricing.json")
            if offline_pricing is not None:
                _PRICING = cast("dict[str, dict[str, float]]", offline_pricing)

        if _PRICING is None:
            _PRICING = cast(
                "dict[str, dict[str, float]]",
                _load_json_with_override(_PRICING_PATH, "pricing.json"),
            )

        # Merge with remote registry if enabled
        _PRICING = _merge_remote_pricing(_PRICING)

    if _ALIASES is None:
        if offline_path:
            from vetch.registry.remote import load_offline_registry

            offline_aliases = load_offline_registry(offline_path, "aliases.json")
            if offline_aliases is not None:
                _ALIASES = cast("dict[str, str]", offline_aliases)

        if _ALIASES is None:
            _ALIASES = cast(
                "dict[str, str]", _load_json_with_override(_ALIASES_PATH, "aliases.json")
            )


def _merge_remote_energy(bundled: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Merge bundled energy data with remote if available.

    Skips merge if bundled data is empty (indicates load failure).
    """
    if not bundled:
        return bundled
    try:
        from vetch.registry.remote import get_remote_fetcher

        fetcher = get_remote_fetcher()
        if fetcher is not None:
            return cast("dict[str, dict[str, Any]]", fetcher.get_energy(bundled))
    except Exception as e:
        logger.debug(f"Failed to merge remote energy registry: {describe_error(e)}")
    return bundled


def _merge_remote_pricing(bundled: dict[str, dict[str, float]]) -> dict[str, dict[str, float]]:
    """Merge bundled pricing data with remote if available.

    Skips merge if bundled data is empty (indicates load failure).
    """
    if not bundled:
        return bundled
    try:
        from vetch.registry.remote import get_remote_fetcher

        fetcher = get_remote_fetcher()
        if fetcher is not None:
            return cast("dict[str, dict[str, float]]", fetcher.get_pricing(bundled))
    except Exception as e:
        logger.debug(f"Failed to merge remote pricing registry: {describe_error(e)}")
    return bundled


def _reset_registries() -> None:
    """Reset registries to None. Primarily for testing."""
    global _ENERGY, _PRICING, _ALIASES
    _ENERGY = None
    _PRICING = None
    _ALIASES = None




_calibration_cache: dict[tuple[Any, ...], Any] = {}


def _clear_calibration_cache() -> None:
    """Flush the local-calibration file cache. Call after writing a new calibration."""
    _calibration_cache.clear()


# Non-text modalities priced by the shared visual coefficient (v1: one coeff).
_MEDIA_USAGE_KEYS = ("image", "audio", "video")


def media_input_tokens_from_usage(usage: Any) -> int:
    """Sum provider-reported input tokens across image + audio + video."""
    if not isinstance(usage, dict):
        return 0
    total = 0
    for key in _MEDIA_USAGE_KEYS:
        bucket = usage.get(key)
        if isinstance(bucket, dict):
            total += _int_or_zero(bucket.get("input_tokens"))
    return total


def media_units_from_usage(usage: Any) -> float:
    """Sum discrete media units across image + audio + video.

    Image prefers ``image_count`` / ``visual_units``; audio and video prefer
    ``visual_units`` when present, else 1.0 when the bucket has input tokens
    (schema has no native audio/video count field yet).
    """
    if not isinstance(usage, dict):
        return 0.0
    units = 0.0
    for key in _MEDIA_USAGE_KEYS:
        bucket = usage.get(key)
        if not isinstance(bucket, dict):
            continue
        # Take the largest available unit signal for the bucket, so a coarse
        # image_count never shadows a finer visual_units count (or vice-versa).
        cand = 0.0
        count = bucket.get("image_count")
        if isinstance(count, int) and not isinstance(count, bool) and count > 0:
            cand = max(cand, float(count))
        vu = bucket.get("visual_units")
        if isinstance(vu, (int, float)) and not isinstance(vu, bool) and vu > 0:
            cand = max(cand, float(vu))
        if cand == 0.0 and _int_or_zero(bucket.get("input_tokens")) > 0:
            cand = 1.0  # tokens present but no explicit count: mark one unit
        units += cand
    return units


def _effective_text_input_tokens(
    input_tokens: int,
    n_images: float,
    image_input_tokens: int,
    visual_tokens_per_image: int | None,
) -> int:
    """Text-only input tokens for Tier-0 coeffs fit on decoupled prompt counts.

    ``n_images`` / ``image_input_tokens`` are the aggregated media unit count and
    media token sub-total (image + audio + video), kept under the historical
    parameter names for call-site compatibility.
    """
    in_tokens = max(0, input_tokens)
    if not visual_tokens_per_image or visual_tokens_per_image <= 0:
        return in_tokens
    visual_total = max(0.0, float(n_images)) * visual_tokens_per_image
    if image_input_tokens > 0:
        visual_total = max(visual_total, float(image_input_tokens))
    return max(0, in_tokens - int(visual_total))


def _coerce_nonneg_float(value: Any) -> float | None:
    """Return ``value`` as a non-negative float, or None if it isn't one."""
    if isinstance(value, bool):  # bool is an int subclass; reject it explicitly
        return None
    if isinstance(value, (int, float)) and value >= 0:
        return float(value)
    return None


def _override_visual_wh(energy_override: dict[str, Any] | None) -> float | None:
    """Per-image vision-encoder energy declared by a calibration/override, if any.

    Single source of truth shared by :func:`calculate_energy` (which applies it)
    and the completeness check in :func:`prepare_inference_metrics` (which asks
    whether a visual coefficient exists), so the two can never disagree.
    """
    if not energy_override:
        return None
    return _coerce_nonneg_float(energy_override.get("wh_per_image"))


def _registry_visual_wh(entry: dict[str, Any] | None) -> float | None:
    """Per-visual-unit energy declared by a registry entry, if any.

    Registry VLM rows model the visual term as energy per normalized visual unit
    (tile/patch), converted from provider image tokens via ``visual_tokens_per_unit``.
    Returns None when the entry declares no visual coefficient, which is the
    current state of every shipped row (see METHODOLOGY.md).
    """
    if not entry:
        return None
    return _coerce_nonneg_float(entry.get("wh_per_visual_unit"))


def visual_coefficient_present(
    match: ModelMatch, energy_override: dict[str, Any] | None
) -> bool:
    """True if a visual energy coefficient applies to this call's model.

    Mirrors the branch selection in :func:`calculate_energy`: an override/
    calibration supplies ``wh_per_image``; a registry entry supplies
    ``wh_per_visual_unit``. Used to decide ``energy_completeness`` — when a call
    has visual input but no coefficient is present, the energy is text-only.
    """
    if energy_override:
        return _override_visual_wh(energy_override) is not None
    _load_registry()
    if match.known and _ENERGY is not None:
        return _registry_visual_wh(_ENERGY.get(match.name)) is not None
    return False


def _get_local_calibration(
    provider: str,
    model: str,
    hints: Any | None = None,
) -> Any:
    """Return a cached CalibrationResult for (provider, model[, hints]), or None."""
    hint_key = None
    if hints is not None and hasattr(hints, "as_cache_key"):
        hint_key = hints.as_cache_key()
    key: tuple[Any, ...] = (provider, model, hint_key)
    if key not in _calibration_cache:
        try:
            from vetch.calibrate import load_calibration
            from vetch.community_calibrations import lookup_community_calibration

            cal = load_calibration(provider, model, hints=hints)
            if cal is None and not (hints is not None and hints.any_set()):
                # Only consult a community prior when the operator did NOT assert a
                # specific serving stack via VETCH_CALIB_*. If hints were set and
                # matched nothing, stay fail-loud: return None so the registry path
                # applies, rather than silently attaching another operator's
                # hardware numbers as if they were this deployment's.
                cal = lookup_community_calibration(provider, model)
            _calibration_cache[key] = cal
        except (ImportError, OSError, ValueError) as e:
            logger.debug(
                "Failed to load local calibration for %s/%s: %s",
                provider,
                model,
                describe_error(e),
            )
            _calibration_cache[key] = None
    return _calibration_cache[key]


MatchPrecision = Literal["exact", "alias", "prefix", "family", "fallback"]


class ModelMatch(NamedTuple):
    """Result of resolving a model name against the registry.

    Attributes:
        name: The resolved registry key (or the original model on no match).
        known: True if the name resolved to a registry entry (any precision
            except ``fallback``).
        precision: How the match was made. ``exact`` and ``alias`` are
            high-confidence (the entry's tier is trusted as-is); ``prefix`` and
            ``family`` are low-confidence proxies (the reported tier is floored
            to 3 by ``calculate_energy``); ``fallback`` means no match at all.
    """

    name: str
    known: bool
    precision: MatchPrecision


# Deterministic, conservative per-family fallback. When an unknown model can be
# attributed to a provider family but matches no entry, proxy to a representative
# row of that family rather than the provider-agnostic generic fallback. Each
# family declares a large and small representative; the unknown ID is classified
# by tier keyword (see _FAMILY_LARGE_HINTS / _FAMILY_SMALL_HINTS). When the class
# is ambiguous we bias to the larger (higher-energy) row so the fallback never
# silently undercounts energy. All targets must exist in energy.json.
_FAMILY_FALLBACK: dict[str, dict[str, str]] = {
    "openai": {"large": "gpt-4o", "small": "gpt-4o-mini", "default": "gpt-4o"},
    "anthropic": {
        "large": "claude-opus-4-6",
        "small": "claude-haiku-4-5",
        "default": "claude-sonnet-4-6",
    },
    "google": {
        "large": "gemini-3.1-pro",
        "small": "gemini-3-flash",
        "default": "gemini-3.1-pro",
    },
    "aws": {"large": "llama-3-70b", "small": "llama-3.1-8b", "default": "llama-3-70b"},
    "deepseek": {"large": "deepseek-r1", "small": "deepseek-v3", "default": "deepseek-r1"},
}

# Alpha tier hints, matched against hyphen/dot-split tokens (not raw substrings,
# so "mini" doesn't match inside an unrelated word). Parameter sizes ("31b") are
# parsed numerically instead, because substring matching mis-fires ("31b"
# contains "1b"). Large >= 30B, small <= 15B; the ambiguous middle biases large.
_FAMILY_LARGE_HINTS = frozenset({"pro", "ultra", "opus", "max", "large"})
_FAMILY_SMALL_HINTS = frozenset(
    {"flash", "lite", "nano", "mini", "haiku", "small", "tiny"}
)
_PARAM_SIZE_RE = re.compile(r"(?<!\d)(\d+(?:\.\d+)?)\s*b(?![a-z0-9])")
_FAMILY_LARGE_PARAM_B = 30.0
_FAMILY_SMALL_PARAM_B = 15.0


def _classify_family_subtier(model_lower: str) -> str:
    """Classify an unknown model as 'large' / 'small' / 'default' (conservative).

    Bias to 'large' (higher energy) whenever the class is ambiguous, so a family
    proxy never silently undercounts.
    """
    tokens = set(re.split(r"[-_.]+", model_lower))
    sizes = [float(m) for m in _PARAM_SIZE_RE.findall(model_lower)]
    max_size = max(sizes) if sizes else None

    if tokens & _FAMILY_LARGE_HINTS or (max_size is not None and max_size >= _FAMILY_LARGE_PARAM_B):
        return "large"
    if tokens & _FAMILY_SMALL_HINTS or (max_size is not None and max_size <= _FAMILY_SMALL_PARAM_B):
        return "small"
    return "default"


def _family_fallback(model_lower: str) -> ModelMatch | None:
    """Proxy an unknown model to a conservative same-family representative."""
    provider = _infer_provider_from_model(model_lower)
    family = _FAMILY_FALLBACK.get(provider or "")
    if family is None:
        return None
    target = family[_classify_family_subtier(model_lower)]
    # Guard against a missing/failed registry load: never claim a proxy is known
    # if the target row isn't actually present (falls through to generic fallback).
    if _ENERGY is None or target not in _ENERGY:
        return None
    return ModelMatch(target, True, "family")


def resolve_model_match(model: str, at: datetime | None = None) -> ModelMatch:
    """Resolve a model name to a registry entry, with match precision.

    Resolution order: exact key, curated alias, algorithmic prefix shorten,
    deterministic family fallback, then no match. Matching is case-insensitive;
    the returned ``name`` preserves the canonical registry key's casing.

    A model its provider has shut down and now answers with another model
    (``routes_to`` on its pricing row, from its ``shutdown_on`` date) resolves to
    that other model, because its price and its energy are what the call costs.
    The precision stays the one of the name the caller gave.

    Args:
        model: Original model name from SDK.
        at: The moment of the call, for the shutdown date. Defaults to now.

    Returns:
        A :class:`ModelMatch`.
    """
    match = _resolve_registry_name(model)
    if not match.known:
        return match
    routed = _routed_to(match.name, at)
    return match if routed is None else ModelMatch(routed, True, match.precision)


def _lifecycle_day(at: datetime | None) -> str:
    moment = at or datetime.now(timezone.utc)
    if moment.tzinfo is not None:
        moment = moment.astimezone(timezone.utc)
    return moment.date().isoformat()


def _routed_to(name: str, at: datetime | None) -> str | None:
    """The model that answers for ``name`` at ``at``, when its provider reroutes it."""
    row = cast("dict[str, Any] | None", (_PRICING or {}).get(name))
    if not isinstance(row, Mapping):
        return None
    target, since = row.get("routes_to"), row.get("shutdown_on")
    if not isinstance(target, str) or not isinstance(since, str):
        return None
    if _lifecycle_day(at) < since or _ENERGY is None or target not in _ENERGY:
        return None
    return target


def lifecycle_warning(model: str, at: datetime | None = None) -> str | None:
    """The event warning for a model its provider has shut down or now answers
    with another model.

    A row with ``answered_by`` and no ``shutdown_on`` is one the provider answers
    with another model without publishing the rates for it, so the row keeps its
    own price and only says so. None when the row has neither field.
    """
    match = _resolve_registry_name(model)
    if not match.known:
        return None
    row = cast("dict[str, Any] | None", (_PRICING or {}).get(match.name))
    if not isinstance(row, Mapping):
        return None
    name = match.name
    if not isinstance(row.get("shutdown_on"), str):
        other = row.get("answered_by")
        if not isinstance(other, str):
            return None
        return (
            f"Its provider answers '{name}' requests with '{other}' and does not publish "
            f"the rates for them, so the cost uses the last published price of '{name}'."
        )
    since = row["shutdown_on"]
    target = row.get("routes_to") if isinstance(row.get("routes_to"), str) else None
    if _lifecycle_day(at) < since:
        if target:
            return (
                f"'{name}' shuts down on {since}. From then its provider answers its "
                f"requests with '{target}' and bills that model's rates."
            )
        return f"'{name}' shuts down on {since}, according to its provider."
    if target:
        return (
            f"Since {since} its provider answers '{name}' requests with '{target}' "
            f"and bills that model's rates, so this call is estimated as '{target}'."
        )
    return f"'{name}' was shut down on {since}, so its cost uses the last published price."


def _resolve_registry_name(model: str) -> ModelMatch:
    """The registry entry a model name matches, before any provider rerouting."""
    _load_registry()
    assert _ENERGY is not None
    assert _ALIASES is not None

    # Tolerate non-string model identifiers (degraded/mocked paths) rather than
    # crashing the resolver; treat them as unknown.
    if not isinstance(model, str):
        return ModelMatch(model, False, "fallback")

    model_lower = model.lower()

    # HF/hub ids carry an org prefix ("qwen/qwen2.5-32b-instruct") that registry keys
    # ("qwen2.5-32b-instruct") don't. Try the org-stripped basename as an equal-standing
    # form so a self-hosted model tagged with its repo id resolves exactly instead
    # of falling through to a wrong-family proxy. Order preserves full-id priority.
    forms = [model_lower]
    if "/" in model_lower:
        base = model_lower.rsplit("/", 1)[-1]
        if base and base not in forms:
            forms.append(base)

    # 1. Direct match (case-insensitive; registry keys are lowercase)
    for form in forms:
        if form in _ENERGY:
            return ModelMatch(form, True, "exact")

    # 2. Alias match (curated, high-confidence equivalence)
    for form in forms:
        if form in _ALIASES:
            resolved = _ALIASES[form]
            if resolved in _ENERGY:
                return ModelMatch(resolved, True, "alias")

    # 3. Prefix matching (gpt-4-0613 -> gpt-4): low-confidence proxy.
    # Hyphen splitting alone cannot reach a major-version registry key from a
    # dotted minor version: for example, "vendor-5.6-preview" yields "vendor-5.6"
    # then "vendor", never "vendor-5". For each prefix candidate, also try
    # dropping a trailing dotted minor so any existing same-family major key can
    # act as the conservative landing pad.
    # Range includes the full name (i == len) so a bare minor bump with no
    # suffix (gpt-5.7 -> gpt-5) also degrades; the full-name exact/alias case is
    # already handled above, so only its degraded form can newly match here.
    for form in forms:
        parts = form.split("-")
        for i in range(len(parts), 0, -1):
            prefix = "-".join(parts[:i])
            candidates = [prefix]
            degraded = re.sub(r"(\d+)\.\d+$", r"\1", prefix)
            if degraded != prefix:  # only when the minor version actually degrades
                candidates.append(degraded)
            for candidate in candidates:
                if candidate in _ENERGY:
                    return ModelMatch(candidate, True, "prefix")
                if candidate in _ALIASES:
                    resolved = _ALIASES[candidate]
                    if resolved in _ENERGY:
                        return ModelMatch(resolved, True, "prefix")

    # 4. Deterministic family fallback before the generic one
    family_match = _family_fallback(model_lower)
    if family_match is not None:
        return family_match

    return ModelMatch(model, False, "fallback")


# Suffixes that name a snapshot or calling mode of the same model at the same list
# price: dates (20250929, 2025-04-16, 0613, 06-05), revisions (001, v1:0), and
# -latest / -preview / -thinking / -batch. (Vetch appends -thinking itself; the
# batch discount is applied separately.)
_SAME_PRICE_SUFFIX_RE = re.compile(
    r"(?:[-@](?:\d{8}|\d{4}-\d{2}-\d{2}|\d{2}-\d{4}|\d{2}-\d{2}|\d{4}|\d{3}"
    r"|v\d+(?::\d+)?|latest|preview|thinking|batch))+$"
)


def price_applies(model: str, match: ModelMatch) -> bool:
    """Whether the matched registry row's list price is this model's price.

    Energy can be proxied from a neighbouring model with a wider uncertainty. A
    price cannot: gpt-5.5-pro shares a prefix with gpt-5 and costs 24 times as
    much. So an exact or alias match is priced, a prefix match is priced only if
    nothing but a snapshot suffix was dropped, and a family match never is.
    """
    if match.precision in ("exact", "alias"):
        return True
    if match.precision != "prefix" or not isinstance(model, str):
        return False
    _load_registry()
    assert _ENERGY is not None
    assert _ALIASES is not None
    name = model.lower()
    for form in (name, name.rsplit("/", 1)[-1]):
        base = _SAME_PRICE_SUFFIX_RE.sub("", form)
        if base != form and (base in _ENERGY or base in _ALIASES):
            return True
    return False


def resolve_model(model: str) -> tuple[str, bool]:
    """Resolve a model name to a registry entry, handling aliases.

    Thin back-compat wrapper over :func:`resolve_model_match`. Note that a
    family-fallback proxy reports ``known=True`` here (it resolved to a real
    entry); callers needing the precision distinction should use
    :func:`resolve_model_match`.

    Args:
        model: Original model name from SDK.

    Returns:
        Tuple of (resolved_model_name, is_known).
    """
    m = resolve_model_match(model)
    return m.name, m.known


def get_conservative_energy() -> dict[str, Any]:
    """Get conservative fallback values for unknown models."""
    return {
        "wh_per_1k_input": 1.4,  # Slightly higher than Claude 3 Opus
        "wh_per_1k_output": 4.2,
        "tier": 3,
        "basis": "Conservative fallback for unknown model",
    }


def _is_reasoning_compute_model(model: str) -> bool:
    """Return True when visible tokens may omit test-time compute."""
    resolved_model, known = resolve_model(model)
    if known:
        _load_registry()
        assert _ENERGY is not None
        architecture = str(_ENERGY.get(resolved_model, {}).get("architecture", "")).lower()
        if architecture == "reasoning":
            return True

    model_l = model.lower()
    if any(hint in model_l for hint in ("thinking", "reasoning", "deepseek-r1")):
        return True
    return any(
        model_l == prefix or model_l.startswith(f"{prefix}-")
        for prefix in ("o1", "o3", "o4")
    )


# Uncertainty percentage by tier (upper bound of range)
# Tier 0: ±10-20% (measured hardware)
# Tier 1: ±20-50% (vendor-published)
# Tier 2: ±50-100% (validated research)
# Tier 3: order of magnitude (~1000%, i.e., could be 0.1x to 10x)
TIER_UNCERTAINTY_PCT: dict[int, int] = {
    0: 20,
    1: 50,
    2: 100,
    3: 1000,
}


def get_uncertainty_pct(tier: int) -> int:
    """Get uncertainty percentage for a given energy tier.

    Args:
        tier: Energy tier (0-3).

    Returns:
        Uncertainty as percentage (e.g., 20 means ±20%).
    """
    return TIER_UNCERTAINTY_PCT.get(tier, 1000)


def _int_or_zero(value: Any) -> int:
    """Coerce provider token counts to an int without leaking TypeError paths."""
    if value is None or value == "":
        return 0
    try:
        return int(value)
    except (TypeError, ValueError):
        return 0


# Prompt-length bucket thresholds (input tokens).
# Derived from Jegham et al. (2025) experimental design: short=100, medium=1000, long=10000.
# The boundaries sit midway between each scenario's input size.
PROMPT_LENGTH_SHORT_THRESHOLD = 1000   # < 1000 tokens → "short" bucket
PROMPT_LENGTH_MEDIUM_THRESHOLD = 5000  # 1000–4999 tokens → "medium" bucket
                                       # ≥ 5000 tokens → "long" bucket

# Tiktoken availability flag (lazy-loaded)
_TIKTOKEN_AVAILABLE: bool | None = None
_TIKTOKEN_WARNING_ISSUED = False

# Number of accumulated chars after which script-detection sampling stops.
# Language doesn't change mid-response; sampling the first 500 chars is sufficient.
_SCRIPT_SAMPLE_LIMIT = 500

# Characters per token by script, keyed by the content type hint.
_CHARS_PER_TOKEN = {"ja": 1.7, "cjk": 1.5, "en": 4.0}


def _detect_content_type_hint(
    hiragana_katakana_chars: int,
    cjk_ideograph_chars: int,
    hangul_chars: int,
    total_chars: int,
) -> str:
    """Determine content type hint from script character counts.

    Used by all streaming providers (Tier 2 fallback when tiktoken is unavailable).
    Only the first ``_SCRIPT_SAMPLE_LIMIT`` characters of a stream are sampled, so
    ``total_chars`` passed here should be the sampled count, not the full stream length.

    Returns:
        ``"ja"`` (Japanese), ``"cjk"`` (Chinese/Korean), or ``"en"`` (all others).
    """
    if total_chars == 0:
        return "en"
    ja_ratio = hiragana_katakana_chars / total_chars
    cjk_ratio = (cjk_ideograph_chars + hangul_chars) / total_chars
    if ja_ratio > 0.10:
        return "ja"
    if cjk_ratio > 0.15:
        return "cjk"
    return "en"


def _get_tiktoken_encoding(model: str | None) -> Any:
    """Get tiktoken encoding for a model, with lazy loading.

    Args:
        model: Model name (e.g., "gpt-4o", "claude-3-opus").

    Returns:
        tiktoken Encoding object, or None if unavailable.
    """
    global _TIKTOKEN_AVAILABLE, _TIKTOKEN_WARNING_ISSUED

    if _TIKTOKEN_AVAILABLE is False:
        return None

    try:
        import tiktoken  # type: ignore[import-not-found]

        _TIKTOKEN_AVAILABLE = True

        # Try model-specific encoding first
        if model:
            try:
                return tiktoken.encoding_for_model(model)
            except KeyError:
                pass

        # Fall back to cl100k_base (GPT-4, GPT-3.5-turbo, embeddings)
        # This is a reasonable proxy for most modern LLMs
        return tiktoken.get_encoding("cl100k_base")

    except ImportError:
        _TIKTOKEN_AVAILABLE = False
        if not _TIKTOKEN_WARNING_ISSUED:
            logger.info(
                "Performance hint: Install 'tiktoken' for more accurate token estimates. "
                "pip install vetch[tiktoken]"
            )
            _TIKTOKEN_WARNING_ISSUED = True
        return None

    except Exception as e:
        # tiktoken downloads its vocabulary on first use, which fails on hosts
        # without internet access. Stop trying for the rest of the process: each
        # attempt would add a network timeout to a live stream.
        _TIKTOKEN_AVAILABLE = False
        logger.warning(
            "tiktoken could not load its vocabulary (%s); token estimates for this "
            "process use character counts instead.",
            type(e).__name__,
        )
        return None


def count_encoded_tokens(encoding: Any, text: str) -> int:
    """Count tokens, treating special-token text such as ``<|endoftext|>`` as text.

    By default ``encode`` raises ValueError when the text contains one, and a
    model is free to write it.
    """
    return len(encoding.encode(text, disallowed_special=()))


def estimate_tokens_from_chars(chars: int, content_type_hint: str = "en") -> int:
    """Estimate tokens from a character count when no tokenizer is available."""
    if chars <= 0:
        return 0
    return max(1, int(chars / _CHARS_PER_TOKEN.get(content_type_hint, 4.0)))


def estimate_tokens(text: str | None, model: str | None = None) -> int:
    """Estimate token count from text.

    Uses tiktoken if available (accurate for OpenAI models, good proxy for others).
    Falls back to character-ratio heuristic if tiktoken not installed.

    Args:
        text: The text to estimate.
        model: Optional model name for model-specific encoding.

    Returns:
        Estimated token count.
    """
    if not text:
        return 0

    # Try tiktoken first
    encoding = _get_tiktoken_encoding(model)
    if encoding is not None:
        try:
            return count_encoded_tokens(encoding, text)
        except Exception as e:
            logger.debug(
                "tiktoken encoding failed: %s; using a heuristic",
                describe_error(e),
            )

    # Fallback: character-ratio heuristic
    # ~4 chars/token for English, but adjust for other content types
    char_count = len(text)

    # Detect likely content type and adjust ratio
    # CJK characters are roughly 1.5-2 tokens each
    # Code tends to have more tokens per character
    cjk_count = sum(1 for c in text if "\u4e00" <= c <= "\u9fff")
    if cjk_count > char_count * 0.3:
        # Predominantly CJK text: ~1.5 chars per token
        return max(1, int(char_count / 1.5))

    # Check for code-like content (high punctuation/operator density)
    code_chars = sum(1 for c in text if c in "{}[]()<>;:=+-*/&|!@#$%^")
    if code_chars > char_count * 0.1:
        # Code-like: ~3 chars per token
        return max(1, char_count // 3)

    # Default: English prose ~4 chars per token
    return max(1, char_count // 4)


CACHE_READ_ENERGY_FACTOR = 0.15
"""Energy fraction for cached input tokens vs. fresh prefill.

Cache reads skip the prefill (KV-cache population), which is the most
compute-intensive part of inference. Only memory-bandwidth is needed to
load the existing KV-cache entries.

Estimated at 10–20% of standard prefill energy (midpoint: 15%).
Source: architectural analysis — no direct empirical measurement available;
treat as Tier 2 (±100%) estimate for the discount itself.
"""


def calculate_energy(
    input_tokens: int,
    output_tokens: int,
    model: str,
    energy_override: dict[str, Any] | None = None,
    cache_read_tokens: int = 0,
    n_images: float = 0,
    image_input_tokens: int = 0,
    _match: ModelMatch | None = None,
) -> tuple[float, int, int, str, str, bool]:
    """Calculate energy consumption in Watt-hours.

    ``n_images`` / ``image_input_tokens`` accept the aggregated media unit count
    and media token sub-total (image + audio + video). The shared visual
    coefficient prices that sub-total; one coeff for all non-text modalities in
    v1.

    Supports prompt-length-aware coefficients (non-linear model):
    - Short prompts (< 1000 input tokens)
    - Medium prompts (1000-5000 input tokens)
    - Long prompts (> 5000 input tokens)

    Note: Category is determined by input_tokens only, not total_tokens.
    This reflects the physics: prefill (input) has fixed costs that amortize,
    while decode (output) is autoregressive and linear per-token.

    Falls back to linear model for entries without prompt-length data.

    Args:
        input_tokens: Number of input tokens.
        output_tokens: Number of output tokens.
        model: Model identifier.
        energy_override: User-provided energy values.
        cache_read_tokens: Tokens read from prompt cache. These skip prefill
            computation and use only ~15% of standard input energy.

    Returns:
        Tuple of (energy_wh, tier, uncertainty_pct, source, basis, model_known).
    """
    # Clamp negative tokens to 0
    in_tokens = max(0, input_tokens)
    out_tokens = max(0, output_tokens)

    # Resolve once; callers (prepare_inference_metrics) may pass a precomputed
    # match to avoid resolving the same model name twice.
    match = _match if _match is not None else resolve_model_match(model)

    if energy_override:
        raw_in = energy_override.get("wh_per_1k_input")
        raw_out = energy_override.get("wh_per_1k_output")
        wh_in = float(raw_in) if isinstance(raw_in, (int, float)) else 0.0
        wh_out = float(raw_out) if isinstance(raw_out, (int, float)) else 0.0
        tier = energy_override.get("tier", 1)
        source = energy_override.get("source", "override")
        basis = energy_override.get("basis", "User-provided override")

        visual_tokens_per_image = energy_override.get("visual_tokens_per_image")
        vtok = (
            int(visual_tokens_per_image)
            if isinstance(visual_tokens_per_image, int) and visual_tokens_per_image > 0
            else None
        )
        text_in_tokens = _effective_text_input_tokens(
            in_tokens, n_images, image_input_tokens, vtok
        )

        cache_tokens = min(max(0, cache_read_tokens), text_in_tokens)
        fresh_tokens = text_in_tokens - cache_tokens
        energy_wh = (
            fresh_tokens * wh_in
            + cache_tokens * wh_in * CACHE_READ_ENERGY_FACTOR
            + out_tokens * wh_out
        ) / 1000

        # Add vision-encoder energy for VLM calibrations.
        wh_per_image = energy_override.get("wh_per_image")
        if wh_per_image is not None:
            image_units = float(max(0, n_images))
            if vtok is not None and image_input_tokens > 0:
                token_units = image_input_tokens / vtok
                image_units = max(image_units, token_units)
            if image_units > 0:
                energy_wh += wh_per_image * image_units

        # Add fixed per-request intercept from 4-parameter LS fit (Apple Silicon calibration)
        intercept_wh = energy_override.get("intercept_wh")
        if intercept_wh is not None and intercept_wh > 0:
            energy_wh += intercept_wh

        uncertainty_pct = get_uncertainty_pct(tier)
        # Check if model is known in registry anyway for informational purposes
        known = match.known
        return energy_wh, tier, uncertainty_pct, source, basis, known

    resolved_model, known = match.name, match.known
    _load_registry()
    assert _ENERGY is not None

    if known:
        entry = _ENERGY[resolved_model]

        # Check if entry has prompt-length-aware coefficients (non-linear model)
        if "prompt_length" in entry:
            # Determine prompt length category based on INPUT tokens only.
            # Rationale: Fixed-cost amortization happens during prefill (input).
            # Autoregressive generation (output) is memory-bandwidth bound and linear.
            # Using total_tokens incorrectly subsidizes "chatty" responses.
            if input_tokens < PROMPT_LENGTH_SHORT_THRESHOLD:
                category = "short"
            elif input_tokens < PROMPT_LENGTH_MEDIUM_THRESHOLD:
                category = "medium"
            else:
                category = "long"

            # Get coefficients for this prompt length, falling back to
            # medium if the measured category is unavailable (e.g., gpt-4
            # has no "long" measurement in Jegham et al.)
            pl_data = entry["prompt_length"]
            if category not in pl_data:
                category = "medium"
            pl_entry = pl_data[category]
            wh_in = pl_entry["wh_per_1k_input"]
            wh_out = pl_entry["wh_per_1k_output"]
            basis = entry.get("basis", f"Jegham et al. (2025) measured data ({category} prompt)")
        else:
            # Legacy format: flat coefficients (linear model)
            wh_in = entry["wh_per_1k_input"]
            wh_out = entry["wh_per_1k_output"]
            basis = entry["basis"]

        tier = entry["tier"]
        source = "registry"

        # A prefix/family proxy is not the same model as the entry it matched,
        # so it must not inherit a measured (tier 0/1) confidence it didn't earn.
        # Floor the reported tier to 3 (order-of-magnitude) for proxy matches;
        # exact/alias matches keep the entry's real tier.
        if match.precision in ("prefix", "family") and tier < 3:
            tier = 3
            basis = (
                f"{basis} [Proxy match ({match.precision}): '{model}' is not an "
                f"exact registry entry; confidence downgraded to Tier 3.]"
            )
    else:
        entry = get_conservative_energy()
        wh_in = entry["wh_per_1k_input"]
        wh_out = entry["wh_per_1k_output"]
        tier = entry["tier"]
        basis = entry["basis"]
        source = "fallback"

    # Visual energy term for registry VLM rows. When the matched entry declares a
    # per-visual-unit coefficient, price the visual portion separately and remove
    # its tokens from the text total so they are not double-counted at the text
    # coefficient. Rows without the field (every shipped row today) leave
    # text_in_tokens == in_tokens and add zero visual energy — no behaviour change
    # for text-only or uncalibrated-visual models. See _override_visual_wh for the
    # calibration-path equivalent (wh_per_image), handled in the branch above.
    visual_wh_per_unit = _registry_visual_wh(entry)
    visual_energy_wh = 0.0
    text_in_tokens = in_tokens
    if visual_wh_per_unit is not None:
        raw_vtok = entry.get("visual_tokens_per_unit")
        vtok = int(raw_vtok) if isinstance(raw_vtok, int) and raw_vtok > 0 else None
        text_in_tokens = _effective_text_input_tokens(
            in_tokens, n_images, image_input_tokens, vtok
        )
        visual_units = float(max(0, n_images))
        if vtok is not None and image_input_tokens > 0:
            visual_units = max(visual_units, image_input_tokens / vtok)
        visual_energy_wh = visual_wh_per_unit * visual_units

    # Apply cache read discount: cached tokens skip prefill, use ~15% of normal input energy
    cache_tokens = min(max(0, cache_read_tokens), text_in_tokens)
    fresh_tokens = text_in_tokens - cache_tokens
    energy_wh = (
        fresh_tokens * wh_in
        + cache_tokens * wh_in * CACHE_READ_ENERGY_FACTOR
        + out_tokens * wh_out
    ) / 1000 + visual_energy_wh
    uncertainty_pct = get_uncertainty_pct(tier)
    return energy_wh, tier, uncertainty_pct, source, basis, known


# Default PUE (Power Usage Effectiveness) for data centers
# Hyperscaler average: ~1.09-1.15 (Google, Azure, AWS sustainability reports)
# Global industry average is ~1.54 (Uptime Institute 2025), but LLM inference
# runs in hyperscaler DCs, not enterprise on-prem. 1.2 is a conservative
# default for "probably a hyperscaler we don't recognize."
#
# Why a default is allowed here but not for WUE (see calculate_water):
# a coefficient may carry a default only when the published spread is narrow
# enough that a wrong pick stays within the metric's stated uncertainty.
# Published PUE spans 1.09-1.27, so the worst case here is roughly 15%, inside
# the +/-50% band already claimed for carbon. Published WUE spans 0.02-2.85,
# a ~140x spread, so any default there manufactures a number rather than
# approximating one. Apply that test before adding a DEFAULT_* to any registry.
DEFAULT_PUE = 1.2

# Provider-specific PUE values from official sustainability reports.
#
# Tier is the provenance of the *attribution*, not of the figure. Every value
# below is operator-published. For openai/anthropic the figure is published by
# the assumed host's operator (Microsoft, AWS) while the model vendor does not
# disclose where it serves, so the attribution is an assumption and the entry is
# tier 2. See PROVIDER_PUE_TIER.
# Sources:
#   Google: Google 2026 Environmental Report, FY2025 (fleet-wide 1.09)
#   Azure: Microsoft 2025 Environmental Sustainability Report (newest-gen <1.12)
#   AWS: https://aws.amazon.com/sustainability/data-centers/ (2025 report: 1.14)
#
# Basis caveat: google/aws are fleet-wide averages; azure/openai use Microsoft's
# newest-generation figure (Microsoft does not publish a clean operational fleet
# average). Azure/OpenAI are therefore on a slightly more favorable basis than
# google/aws. Reconciling to a common basis would require an estimated Azure
# fleet PUE (~1.18, tier 2) and is a deliberate methodology change, not a report
# refresh — do not silently swap the value.
PROVIDER_PUE: dict[str, float] = {
    "google": 1.09,      # Google fleet-wide (2026 report, FY2025)
    "vertexai": 1.09,    # Vertex AI runs on Google Cloud
    "azure": 1.12,       # Microsoft newest-gen (2025 report reaffirms <1.12)
    "openai": 1.12,      # Azure figure; OpenAI does not disclose its hosting
    "aws": 1.14,         # AWS global average (2025 report)
    "anthropic": 1.14,   # AWS figure; Anthropic does not disclose its hosting
    "bedrock": 1.14,     # AWS Bedrock
    "deepseek": 1.27,    # DeepSeek own servers (Jegham et al.)
}

# Documentation sources for transparency
PROVIDER_PUE_SOURCES: dict[str, str] = {
    "google": "Google 2026 Environmental Report (FY2025 fleet-wide PUE)",
    "vertexai": "Google 2026 Environmental Report (FY2025 fleet-wide PUE)",
    "azure": "Microsoft 2025 Environmental Sustainability Report (newest-gen PUE)",
    "openai": (
        "Microsoft 2025 Environmental Sustainability Report (newest-gen PUE); "
        "applied on the assumption that OpenAI serves from Azure, which OpenAI "
        "does not disclose"
    ),
    "aws": "AWS 2025 Sustainability Report (global average PUE)",
    "anthropic": (
        "AWS 2025 Sustainability Report (global average PUE); applied on the "
        "assumption that Anthropic serves from AWS, which Anthropic does not "
        "disclose"
    ),
    "bedrock": "AWS 2025 Sustainability Report",
    "deepseek": "Jegham et al. (2025) DeepSeek datacenter PUE",
}

# Provenance of each PUE attribution.
#   1 = the operator publishes this PUE for infrastructure it also operates
#   2 = an operator-published PUE applied through an undisclosed-hosting
#       assumption (figure sourced, host attribution assumed)
# Missing key defaults to 2: an unclassified entry is never treated as disclosed.
PROVIDER_PUE_TIER: dict[str, int] = {
    "google": 1,
    "vertexai": 1,
    "azure": 1,
    "openai": 2,
    "aws": 1,
    "anthropic": 2,
    "bedrock": 1,
    "deepseek": 1,
}

# Model families whose names identify a model, not an operator. Open-weight
# checkpoints can be served anywhere, so resolving a host from the name is an
# assumption even when the resolved operator publishes its PUE.
_OPEN_WEIGHT_MODEL_PREFIXES = ("llama-", "mixtral-", "gemma-")

# Publication/measurement date (ISO) for each provider's PUE figure. Mirrors
# PROVIDER_PUE_SOURCES; consumed by the staleness advisory. None = unknown.
PROVIDER_PUE_AS_OF: dict[str, str | None] = {
    "google": "2026-06-30",
    "vertexai": "2026-06-30",
    "azure": "2025-05-29",
    "openai": "2025-05-29",
    "aws": "2025-01-01",
    "anthropic": "2025-01-01",
    "bedrock": "2025-01-01",
    "deepseek": "2025-01-01",
}


def infer_provider_for_model(model: str) -> str | None:
    """Infer cloud provider from a model name (public API for tooling).

    Returns:
        Provider key for PUE/WUE lookup, or None if unknown.
    """
    return _infer_provider_from_model(model)


def _infer_provider_from_model(model: str) -> str | None:
    """Infer cloud provider from model name patterns.

    Args:
        model: Model identifier (e.g., "gpt-4o", "claude-3-opus")

    Returns:
        Provider key for PUE lookup, or None if unknown.
    """
    model_lower = model.lower()

    # OpenAI models (Azure-backed)
    openai_prefixes = ["gpt-", "o1", "o3", "o4", "text-davinci", "text-embedding"]
    if any(model_lower.startswith(prefix) for prefix in openai_prefixes):
        return "openai"

    # Anthropic models (AWS-backed)
    if model_lower.startswith("claude-"):
        return "anthropic"

    # Google models
    if any(prefix in model_lower for prefix in ["gemini-", "gemma-", "palm-"]):
        return "google"

    # Open-weight models commonly served on AWS (Meta Llama, Mixtral)
    if model_lower.startswith(("llama-", "mixtral-")):
        return "aws"

    # DeepSeek models (DeepSeek own infrastructure)
    if model_lower.startswith("deepseek-"):
        return "deepseek"

    # Unknown
    return None


def get_provider_pue(
    model: str | None = None, provider_hint: str | None = None
) -> tuple[float, int, str]:
    """Get PUE for a model's cloud provider.

    Args:
        model: Model identifier for provider inference.
        provider_hint: Explicit provider override
            ("openai", "anthropic", "vertexai", "aws", "azure", "google").

    Returns:
        Tuple of (pue, tier, source)
        - tier 1: operator-disclosed PUE for infrastructure that operator runs,
          or an explicit user override
        - tier 2: operator-published PUE applied through an undisclosed-hosting
          assumption (the figure is sourced, the host attribution is not)
        - tier 3: no provider resolved, default fallback
    """
    # Check environment variable first (user config, Tier 1: known value)
    env_pue = os.environ.get("VETCH_DEFAULT_PUE")
    if env_pue is not None:
        try:
            pue = float(env_pue)
            if pue >= 1.0:
                return pue, 1, "user config (VETCH_DEFAULT_PUE)"
        except ValueError:
            pass

    # Explicit provider hint: the caller names the operator, so the only open
    # question is whether that operator publishes its own figure.
    if provider_hint:
        provider_lower = provider_hint.lower()
        if provider_lower in PROVIDER_PUE:
            return (
                PROVIDER_PUE[provider_lower],
                PROVIDER_PUE_TIER.get(provider_lower, 2),
                PROVIDER_PUE_SOURCES.get(provider_lower, "vendor report"),
            )

    # Infer provider from model name.
    if model:
        inferred = _infer_provider_from_model(model)
        if inferred and inferred in PROVIDER_PUE:
            tier = PROVIDER_PUE_TIER.get(inferred, 2)
            source = PROVIDER_PUE_SOURCES[inferred]
            if model.lower().startswith(_OPEN_WEIGHT_MODEL_PREFIXES):
                tier = max(tier, 2)
                source = (
                    f"{source}; host assumed from an open-weight model name, "
                    "which does not identify an operator"
                )
            return PROVIDER_PUE[inferred], tier, source

    # Fallback to default (Tier 3: unknown)
    return DEFAULT_PUE, 3, "industry average (no operator resolved)"


def get_default_pue() -> float:
    """Get the default PUE value (deprecated, use get_provider_pue).

    Nothing in Vetch calls it, and it goes in 0.14.

    Returns:
        PUE value from VETCH_DEFAULT_PUE env var, or 1.2 if not set/invalid.
    """
    import warnings

    warnings.warn(
        "vetch.calculation.get_default_pue is deprecated and will be removed in "
        "0.14; use get_provider_pue.",
        DeprecationWarning,
        stacklevel=2,
    )
    env_pue = os.environ.get("VETCH_DEFAULT_PUE")
    if env_pue is None:
        return DEFAULT_PUE

    try:
        pue = float(env_pue)
        # Sanity check: PUE must be >= 1.0 (can't be more efficient than 100%)
        if pue < 1.0:
            logger.warning(
                f"VETCH_DEFAULT_PUE={pue} is invalid (must be >= 1.0), using {DEFAULT_PUE}"
            )
            return DEFAULT_PUE
        return pue
    except ValueError:
        logger.warning(f"VETCH_DEFAULT_PUE={env_pue!r} is not a valid number, using {DEFAULT_PUE}")
        return DEFAULT_PUE


# A defensive ceiling on grid intensity, several times the global average in
# sensing/global_averages.json (459 gCO2e/kWh). A larger reading is far more likely
# a fault than a real grid, so carbon uses the ceiling and the event says so.
MAX_GRID_INTENSITY_GCO2E_KWH = 2000.0


def grid_intensity_problem(value: Any) -> Literal["invalid", "capped"] | None:
    """Why a grid intensity can't be used as given, or None if it can.

    ``"invalid"``: not a finite number of zero or more (NaN, infinity, negative,
    not a number at all). Carbon is then unknown: a broken signal is no evidence
    of clean electricity, or of dirty electricity.
    ``"capped"``: finite but above :data:`MAX_GRID_INTENSITY_GCO2E_KWH`. Carbon
    then uses the ceiling, and callers should flag the result.
    """
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return "invalid"
    if not math.isfinite(value) or value < 0:
        return "invalid"
    if value > MAX_GRID_INTENSITY_GCO2E_KWH:
        return "capped"
    return None


def calculate_carbon(
    energy_wh: float,
    grid_intensity_gco2e_kwh: float,
    model: str | None = None,
    provider_hint: str | None = None,
    pue_override: float | None = None,
    pue: float | None = None,  # Backward compatibility alias for pue_override
) -> tuple[float | None, float, int, str]:
    """Calculate carbon emissions in grams of CO2e with provider-specific PUE.

    Formula:
    carbon_g = energy_wh * PUE * grid_intensity / 1000

    Args:
        energy_wh: Energy in Watt-hours.
        grid_intensity_gco2e_kwh: Carbon intensity in gCO2e/kWh.
        model: Model identifier for provider-specific PUE inference.
        provider_hint: Explicit provider ("openai", "anthropic", "vertexai").
        pue_override: Explicit PUE value (takes precedence over all).
        pue: (Deprecated) Alias for pue_override, kept for backward compatibility.

    Returns:
        Tuple of (carbon_g, pue, pue_tier, pue_source)
        - carbon_g: None when the grid intensity is not a finite number of zero
          or more (see :func:`grid_intensity_problem`). Above the ceiling it
          uses :data:`MAX_GRID_INTENSITY_GCO2E_KWH`.
        - pue_tier: 1=operator-disclosed or user override, 2=sourced figure
          applied through a hosting assumption, 3=default fallback
    """
    # Determine PUE with provider intelligence
    # Support legacy 'pue' parameter for backward compatibility
    effective_override = pue_override if pue_override is not None else pue

    if effective_override is not None:
        pue_val = effective_override
        pue_tier = 1
        pue_source = "explicit override"
    else:
        pue_val, pue_tier, pue_source = get_provider_pue(model, provider_hint)

    problem = grid_intensity_problem(grid_intensity_gco2e_kwh)
    if problem == "invalid":
        return None, pue_val, pue_tier, pue_source
    intensity = (
        MAX_GRID_INTENSITY_GCO2E_KWH if problem == "capped" else grid_intensity_gco2e_kwh
    )

    carbon_g = (energy_wh * pue_val * intensity) / 1000

    return carbon_g, pue_val, pue_tier, pue_source


class WueRecord(TypedDict):
    """One sourced WUE coefficient from wue.json."""

    value: float
    tier: int
    boundary: str
    accounting: str
    basis: str


class WaterResult(NamedTuple):
    """Water estimate plus the provenance needed to interpret it safely."""

    water_l: float | None
    tier: int | None
    basis: str | None
    boundary: str | None
    accounting: str | None
    uncertainty_pct: float | None
    warnings: tuple[str, ...] = ()


# Lazy-loaded WUE registry. Missing keys mean water is unknown (None), not a default.
_WUE_REGISTRY: dict[str, WueRecord] | None = None
_WUE_REGISTRY_WARNINGS: tuple[str, ...] = ()

# Product labels whose physical datacenter operator is known. This mapping is
# safe for region lookup; model-family inference is not (Llama/Gemma can run
# anywhere).
_WUE_PROVIDER_ALIASES = {
    "amazon-bedrock": "aws",
    "bedrock": "aws",
    "google.generative-ai": "google",
    "google.vertex": "google",
    "vertexai": "google",
}

_WUE_REGISTRY_ACCOUNTING_KINDS = {
    "consumption",
    "withdrawal",
    "cooling_and_humidification_water",
}


def _load_wue_registry() -> dict[str, WueRecord]:
    """Load WUE registry from wue.json.

    Returns:
        Mapping of region/provider keys to sourced WUE records. Metadata keys
        (starting with ``_``) are filtered out.
    """
    global _WUE_REGISTRY, _WUE_REGISTRY_WARNINGS
    if _WUE_REGISTRY is not None:
        return _WUE_REGISTRY

    wue_path = _REGISTRY_DIR / "wue.json"
    warnings: list[str] = []
    try:
        data = cast("dict[str, Any]", json.loads(wue_path.read_text()))
        registry: dict[str, WueRecord] = {}
        for key, raw in data.items():
            if key.startswith("_") or not isinstance(raw, dict):
                continue
            try:
                if isinstance(raw["value"], bool) or isinstance(raw["tier"], bool):
                    raise ValueError("numeric fields must not be booleans")
                value = float(raw["value"])
                tier = int(raw["tier"])
                boundary = raw["boundary"]
                accounting = raw["accounting"]
                basis = raw["basis"]
                if not math.isfinite(value) or value < 0:
                    raise ValueError("value must be finite and non-negative")
                if tier not in (1, 2, 3):
                    raise ValueError("tier must be 1, 2, or 3")
                if boundary not in ("onsite", "source"):
                    raise ValueError("boundary must be onsite or source")
                if accounting not in _WUE_REGISTRY_ACCOUNTING_KINDS:
                    raise ValueError("unknown accounting kind")
                if not isinstance(basis, str) or not basis.strip():
                    raise ValueError("basis must be a non-empty string")
                registry[key] = {
                    "value": value,
                    "tier": tier,
                    "boundary": boundary,
                    "accounting": accounting,
                    "basis": basis,
                }
            except (KeyError, OverflowError, TypeError, ValueError) as exc:
                warnings.append(f"WUE registry entry '{key}' is malformed and was ignored.")
                logger.debug("Skipping malformed WUE entry %r: %s", key, describe_error(exc))
        _WUE_REGISTRY = registry
        _WUE_REGISTRY_WARNINGS = tuple(warnings)
        return _WUE_REGISTRY
    except Exception as e:
        logger.debug("Failed to load WUE registry: %s", describe_error(e))
        _WUE_REGISTRY = {}
        _WUE_REGISTRY_WARNINGS = (
            "WUE registry unavailable; water attribution disabled for this event.",
        )
        return _WUE_REGISTRY


def _lookup_wue(
    provider: str | None,
    region: str | None,
) -> WueRecord | None:
    """Resolve a sourced WUE record, or None if nothing is published.

    Order: ``{provider}-{region}`` then provider-level fleet key. No unsourced
    default.
    """
    if not provider:
        return None
    registry = _load_wue_registry()
    provider_key = _WUE_PROVIDER_ALIASES.get(provider.lower(), provider.lower())
    if region:
        region_key = f"{provider_key}-{region.lower()}"
        if region_key in registry:
            return registry[region_key]
    return registry.get(provider_key)


def _infer_wue_provider_from_model(model: str) -> str | None:
    """Infer a host only when the model family identifies one unambiguously."""
    model_lower = model.lower()
    if model_lower.startswith(("gemini-", "palm-")):
        return "google"
    # OpenAI and Anthropic intentionally resolve to absent registry keys: their
    # model developers do not publish facility WUE.
    if model_lower.startswith(("gpt-", "o1", "o3", "o4", "text-davinci", "text-embedding")):
        return "openai"
    if model_lower.startswith("claude-"):
        return "anthropic"
    return None


def calculate_water_with_provenance(
    energy_wh: float,
    model: str | None = None,
    provider_hint: str | None = None,
    region: str | None = None,
    wue_override: float | None = None,
    wue_boundary: str | None = None,
    water_accounting_kind: str | None = None,
    wue_uncertainty_pct: float | None = None,
) -> WaterResult:
    """Calculate water usage in liters for datacenter cooling.

    Formula:
    water_l = (energy_wh / 1000) * WUE

    WUE is taken from a sourced registry entry or an explicit override.
    There is no default coefficient: if nothing is published for the
    provider/region, water is ``None``.

    Lookup order:
        1. ``wue_override`` (always honored)
        2. ``{provider}-{region}`` registry key
        3. Provider-level key, only if that provider publishes a fleet WUE
        4. ``None``

    Args:
        energy_wh: Energy in Watt-hours.
        model: Model identifier for provider inference when no hint is given.
        provider_hint: Explicit provider ("google", "aws", "azure", "vertexai").
        region: Cloud region for location-specific WUE (e.g., "us-east-1").
        wue_override: Explicit WUE value (liters per kWh). Escape hatch for
            self-hosted users who know their facility.
        wue_boundary: Boundary for an explicit override (``onsite`` or ``source``).
        water_accounting_kind: Accounting definition for an explicit override.
        wue_uncertainty_pct: Optional uncertainty percentage for an override.

    Returns:
        :class:`WaterResult` containing the nullable estimate and provenance.
    """
    warnings: tuple[str, ...] = ()
    if wue_override is not None:
        try:
            wue = float("nan") if isinstance(wue_override, bool) else float(wue_override)
        except (TypeError, ValueError):
            wue = float("nan")
        if not math.isfinite(wue) or wue < 0:
            return WaterResult(
                None,
                None,
                None,
                None,
                None,
                None,
                warnings
                + (
                    "Invalid wue_override; expected a finite non-negative "
                    "liters-per-kWh value.",
                ),
            )
        wue_tier: int | None = 1
        wue_basis: str | None = "explicit override"
        boundary = wue_boundary.strip().lower() if wue_boundary else None
        accounting = (
            water_accounting_kind.strip().lower()
            if water_accounting_kind
            else None
        )
        if boundary not in (None, "onsite", "source"):
            warnings += (
                "Invalid wue_boundary; expected 'onsite' or 'source'. "
                "Override will not be aggregated or compared.",
            )
            boundary = None
        if not accounting:
            accounting = None
        try:
            uncertainty_pct = (
                None
                if wue_uncertainty_pct is None
                else (
                    float("nan")
                    if isinstance(wue_uncertainty_pct, bool)
                    else float(wue_uncertainty_pct)
                )
            )
        except (TypeError, ValueError):
            uncertainty_pct = float("nan")
        if uncertainty_pct is not None and (
            not math.isfinite(uncertainty_pct) or uncertainty_pct < 0
        ):
            warnings += (
                "Invalid wue_uncertainty_pct; expected a finite non-negative value.",
            )
            uncertainty_pct = None
        if boundary is None or accounting is None:
            warnings += (
                "WUE override accounting definition is incomplete; provide "
                "wue_boundary and water_accounting_kind to enable aggregation "
                "and comparison.",
            )
    else:
        _load_wue_registry()
        warnings = _WUE_REGISTRY_WARNINGS
        provider = provider_hint.lower() if provider_hint else None
        if provider is None and model:
            provider = _infer_wue_provider_from_model(model)
        entry = _lookup_wue(provider, region)
        if entry is None:
            return WaterResult(None, None, None, None, None, None, warnings)
        wue = entry["value"]
        wue_tier = entry["tier"]
        wue_basis = entry["basis"]
        boundary = entry["boundary"]
        accounting = entry["accounting"]
        # The registry states no uncertainty. Publishers report a WUE, not a
        # band around it. Only an explicit wue_override can carry an
        # uncertainty, because only the caller supplies that value.
        uncertainty_pct = None

    water_l = (energy_wh / 1000) * wue
    return WaterResult(
        water_l,
        wue_tier,
        wue_basis,
        boundary,
        accounting,
        uncertainty_pct,
        warnings,
    )


def calculate_water(
    energy_wh: float,
    model: str | None = None,
    provider_hint: str | None = None,
    region: str | None = None,
    wue_override: float | None = None,
    wue_boundary: str | None = None,
    water_accounting_kind: str | None = None,
    wue_uncertainty_pct: float | None = None,
) -> float | None:
    """Return water in liters, or ``None`` when no sourced WUE applies."""
    return calculate_water_with_provenance(
        energy_wh,
        model=model,
        provider_hint=provider_hint,
        region=region,
        wue_override=wue_override,
        wue_boundary=wue_boundary,
        water_accounting_kind=water_accounting_kind,
        wue_uncertainty_pct=wue_uncertainty_pct,
    ).water_l


def calculate_embodied_carbon(
    input_tokens: int,
    output_tokens: int,
    model: str | None = None,
) -> float:
    """Calculate embodied carbon from hardware manufacturing.

    Embodied carbon is the emissions from manufacturing and transporting
    the hardware used for inference. This is amortized over the hardware
    lifetime and scaled by usage.

    Model size affects embodied carbon significantly:
    - H100 cluster for GPT-4: 220x more emissions than L40S for Llama-8B
    - Embodied carbon scales with active parameters

    Formula:
    embodied_g = (total_tokens / 1000) * embodied_factor

    Args:
        input_tokens: Number of input tokens.
        output_tokens: Number of output tokens.
        model: Model identifier for size-based scaling.

    Returns:
        Embodied carbon in grams CO2e.
    """
    # Default embodied carbon factor: gCO2e per 1k tokens
    # Based on GPU manufacturing emissions amortized over lifetime
    # Source: Patterson et al. (2021)
    DEFAULT_EMBODIED_FACTOR = 0.075  # Medium models (10-100B params)

    # Get model-specific embodied factor from registry
    embodied_factor = DEFAULT_EMBODIED_FACTOR
    if model:
        resolved_model, known = resolve_model(model)
        _load_registry()
        assert _ENERGY is not None

        if known and resolved_model in _ENERGY:
            entry = _ENERGY[resolved_model]
            embodied_factor = entry.get("embodied_factor", DEFAULT_EMBODIED_FACTOR)
        else:
            # Estimate by parameter count if available
            # Small (<10B): 0.02, Medium (10-100B): 0.075, Large (>100B): 0.25, MoE (>1T): 0.8
            embodied_factor = _estimate_embodied_factor_by_model_name(model)

    total_tokens = input_tokens + output_tokens
    return (total_tokens / 1000) * embodied_factor


def _estimate_embodied_factor_by_model_name(model: str) -> float:
    """Estimate embodied carbon factor from model name patterns.

    Args:
        model: Model identifier (e.g., "gpt-4o", "llama-3.1-8b").

    Returns:
        Estimated embodied factor (gCO2e per 1k tokens).
    """
    model_lower = model.lower()

    # Large MoE models (>1T active params)
    if any(x in model_lower for x in ["o1", "o3", "gpt-4", "gpt4", "claude-3-opus"]):
        return 0.25

    # Small models (<10B params)
    if any(x in model_lower for x in ["-7b", "-8b", "small", "mini", "nano"]):
        return 0.02

    # Medium models (10-100B params) - default
    return 0.075


def _calculate_tiered_cost(
    tokens: int,
    base_rate_per_1k: float,
    tier_threshold: int | None,
    tier_multiplier: float | None,
    *,
    threshold_tokens: int | None = None,
) -> float:
    """Calculate cost with optional threshold-based tiered pricing.

    IMPORTANT: Uses THRESHOLD pricing (Google Cloud model), not bracket pricing.
    When token count exceeds threshold, ALL tokens are charged at the higher rate.

    Args:
        tokens: Number of tokens
        base_rate_per_1k: Base rate per 1000 tokens
        tier_threshold: Token count where higher tier kicks in (None = no tiers)
        tier_multiplier: Multiplier for ALL tokens when over threshold (None = no tiers)
        threshold_tokens: Token count used to select the tier. Defaults to
            ``tokens`` for backwards compatibility. Pass prompt/input tokens
            when both input and output rates are selected by prompt length.

    Returns:
        Total cost in USD

    Example:
        >>> # No tiering - standard calculation
        >>> _calculate_tiered_cost(1000, 0.001, None, None)
        0.001

        >>> # Under threshold: 100k tokens, $1.25/M base, threshold at 128k
        >>> # ALL tokens @ $1.25/M = $0.125
        >>> _calculate_tiered_cost(100000, 0.00125, 128000, 2.0)
        0.125

        >>> # Over threshold: 200k tokens, $1.25/M base, 2x over 128k
        >>> # ALL 200k tokens @ $2.50/M (base * multiplier) = $0.50
        >>> _calculate_tiered_cost(200000, 0.00125, 128000, 2.0)
        0.5

    Note:
        Previous implementation used bracket pricing (tax-style), which
        under-reported Gemini costs by ~32% for long-context workloads.
    """
    if tier_threshold is None or tier_multiplier is None:
        # No tiering - standard calculation
        return (tokens * base_rate_per_1k) / 1000

    tier_basis = tokens if threshold_tokens is None else threshold_tokens
    if tier_basis <= tier_threshold:
        # Under threshold - base rate for all tokens
        return (tokens * base_rate_per_1k) / 1000

    # Over threshold - THRESHOLD PRICING: ALL tokens at higher rate
    # This matches Google Cloud's actual billing model
    higher_rate = base_rate_per_1k * tier_multiplier
    return (tokens * higher_rate) / 1000


_STANDARD_TIERS = frozenset({"", "default", "auto", "standard"})


def price_mode_adjustment(
    model: str, provider: str, mode: dict[str, Any]
) -> tuple[float | None, list[str], list[str], float]:
    """How the provider's reported price mode changes a call's list cost.

    Reads the model's ``price_modes`` row (published multipliers, e.g. OpenAI
    ``flex`` 0.5 and ``fast`` 2.0, Anthropic ``batch`` 0.5, ``fast`` 2.0 and
    ``us_inference`` 1.1) and the provider's ``_tool_fees``.

    Returns:
        (multiplier, labels, warnings, tool fees in USD). The multiplier is None
        when the call used a mode with no published price for this model: its
        cost is then unknown, not the standard price.
    """
    match = resolve_model_match(model)
    _load_registry()
    entry = cast("dict[str, Any]", (_PRICING or {}).get(match.name) or {})
    modes = entry.get("price_modes") or {}
    factor = 1.0
    labels: list[str] = []
    applied: list[tuple[str, str]] = []

    tier = str(mode.get("service_tier") or "").lower()
    if tier not in _STANDARD_TIERS:
        applied.append(("fast" if tier in ("priority", "fast") else tier, f"{tier} tier"))
    if str(mode.get("speed") or "").lower() == "fast":
        applied.append(("fast", "fast mode"))
    if str(mode.get("inference_geo") or "").lower() == "us":
        applied.append(("us_inference", "US-only inference"))

    for key, label in applied:
        multiplier = modes.get(key)
        if not isinstance(multiplier, (int, float)):
            return (
                None,
                [label],
                [f"No published price for {label} on '{model}', so its cost is blank."],
                0.0,
            )
        factor *= float(multiplier)
        labels.append(f"{label} ×{multiplier:g}")

    tool_fees = 0.0
    searches = mode.get("web_search_requests")
    if isinstance(searches, int) and searches > 0:
        fees = cast("dict[str, Any]", (_PRICING or {}).get("_tool_fees") or {})
        per_1k = (fees.get(provider) or {}).get("web_search_per_1k")
        if isinstance(per_1k, (int, float)):
            tool_fees = searches * float(per_1k) / 1000
            labels.append(f"{searches} web search(es)")
    return factor, labels, [], tool_fees


# Price fields a dated period may override. Everything else (tiers, cache
# premiums, price modes) belongs to the row.
_PERIOD_PRICE_FIELDS = ("usd_per_1k_input", "usd_per_1k_output", "cache_read_discount")


def effective_price(entry: Mapping[str, Any], at: datetime | None = None) -> dict[str, Any]:
    """The pricing row as it applies on ``at`` (default: now), in UTC.

    A row may list ``price_periods``, each with an ``effective_from`` (inclusive)
    and an ``effective_until`` (exclusive) ISO date, either of which may be left
    open. The first period that contains the date overrides the row's price
    fields. Outside every period the row's own price applies. ``as_of`` on a row
    or period is when its price was checked against the provider's page, which
    is a different thing from when it applies.
    """
    periods = entry.get("price_periods")
    if not isinstance(periods, list) or not periods:
        return dict(entry)
    moment = at or datetime.now(timezone.utc)
    if moment.tzinfo is not None:
        moment = moment.astimezone(timezone.utc)
    day = moment.date().isoformat()
    for period in periods:
        if not isinstance(period, Mapping):
            continue
        start = period.get("effective_from")
        end = period.get("effective_until")
        if (start is None or str(start) <= day) and (end is None or day < str(end)):
            merged = dict(entry)
            for key in _PERIOD_PRICE_FIELDS:
                if key in period:
                    merged[key] = period[key]
            return merged
    return dict(entry)


def cached_price_known(model: str) -> bool:
    """True if the registry has this model's price for cached input tokens."""
    match = resolve_model_match(model)
    _load_registry()
    entry = (_PRICING or {}).get(match.name)
    return isinstance(entry, dict) and "cache_read_discount" in entry


def calculate_cost(
    input_tokens: int,
    output_tokens: int,
    model: str,
    cache_read_tokens: int | None = None,
    cache_creation_tokens: int | None = None,
    cache_creation_1h_tokens: int | None = None,
    prompt_tokens: int | None = None,
    at: datetime | None = None,
) -> tuple[float, float, float, float, float, str]:
    """Calculate estimated cost in USD with cache tier breakdown.

    Supports cache-aware pricing: cache_read tokens are discounted
    (typically 90% cheaper), cache_creation tokens may have extra cost.

    Supports tiered pricing: models with tier_threshold and tier_multiplier
    charge different rates for tokens above the threshold (e.g., Gemini Pro
    models charge 2x for >128k tokens).

    Args:
        input_tokens: Number of input tokens.
        output_tokens: Number of output tokens.
        model: Model identifier.
        cache_read_tokens: Tokens read from prompt cache (cost savings).
        cache_creation_tokens: Total tokens written to prompt cache (extra cost).
        cache_creation_1h_tokens: Subset of cache_creation_tokens written with a
            1-hour TTL, priced at the model's ``cache_creation_premium_1h``. The
            remaining (5-minute) writes use ``cache_creation_premium``. Defaults to
            None, which prices every write at the 5-minute premium (legacy behavior).
        prompt_tokens: Full prompt length, which selects the long-context tier.
            Defaults to ``input_tokens``. Pass it when the provider reports cache
            writes separately from its input count, as Anthropic does.
        at: When the call was made, which selects a dated price (see
            :func:`effective_price`). Defaults to now.

    Returns:
        Tuple of (total_cost, input_cost, output_cost, cache_write_cost, cache_read_cost,
        billing_tier). cache_write_cost: Cost to write tokens to cache (included in total)
        cache_read_cost: Cost for cached token reads (included in total, typically discounted)

    Example:
        >>> # Standard model (no tiers)
        >>> calculate_cost(1000, 500, "gpt-4o")
        (0.0125, 0.005, 0.0075, 0.0, 0.0, 'list')

        >>> # Tiered model (Gemini 2.5 Pro): 300k input, 1k output (threshold pricing)
        >>> # Input: 300k @ $2.50/M (base × 2.0 over 200k threshold) = $0.75
        >>> # Output: 1k @ $15/M (prompt over threshold; base × 1.5) = $0.015
        >>> # Total: $0.765
        >>> calculate_cost(300000, 1000, "gemini-2.5-pro")
        (0.765, 0.75, 0.015, 0.0, 0.0, 'list')
    """
    match = resolve_model_match(model, at)
    resolved_model = match.name
    _load_registry()
    assert _PRICING is not None

    row = cast("dict[str, Any]", _PRICING.get(resolved_model) or {})
    if (
        match.known
        and row
        and price_applies(model, match)
        # Open weights have no provider list price; the cost depends on the host.
        and row.get("cost_scope") != "model_license_only"
    ):
        entry = effective_price(row, at)
        rate_in = entry["usd_per_1k_input"]
        rate_out = entry["usd_per_1k_output"]
        tier_threshold_raw = entry.get("tier_threshold")
        tier_threshold = int(tier_threshold_raw) if tier_threshold_raw is not None else None

        # Support both old (single tier_multiplier) and new (separate input/output) formats
        # New format: tier_multiplier_input/tier_multiplier_output (e.g., Gemini 2.5 Pro)
        # Old format: tier_multiplier (applies to both, e.g., Gemini 1.5 Pro)
        tier_multiplier_input = entry.get("tier_multiplier_input") or entry.get("tier_multiplier")
        tier_multiplier_output = entry.get("tier_multiplier_output") or entry.get("tier_multiplier")
    else:
        # No list price for this model. A billing tier of "none" marks the zeros
        # as "no price known"; events report a null cost.
        return 0.0, 0.0, 0.0, 0.0, 0.0, "none"

    # Cache-aware cost calculation
    # Cache read tokens are charged at the model's published cached-input rate.
    # A row without one prices them at the full input rate, an upper bound,
    # rather than at a discount nobody published (see cached_price_known).
    # Cache creation tokens: 1.0 = same as input price (OpenAI default),
    # 1.25 = Anthropic premium. Only override if the model explicitly sets it.
    cache_read_discount = entry.get("cache_read_discount", 1.0)
    cache_creation_premium = entry.get("cache_creation_premium", 1.0)
    # 1-hour TTL writes cost more than the default 5-minute writes (Anthropic:
    # 2.0x vs 1.25x input). Fall back to the 5-minute premium when a model does
    # not distinguish the two tiers.
    cache_creation_premium_1h = entry.get("cache_creation_premium_1h", cache_creation_premium)
    if prompt_tokens is None:
        prompt_tokens = input_tokens
    long_context = tier_threshold is not None and prompt_tokens > tier_threshold
    input_tier_multiplier = (
        float(tier_multiplier_input) if long_context and tier_multiplier_input else 1.0
    )

    # Base input tokens (excluding cached tokens)
    effective_input = input_tokens
    cache_write_cost = 0.0
    cache_read_cost = 0.0

    if cache_read_tokens and cache_read_tokens > 0:
        # Subtract cache read tokens from base input, add discounted cost
        effective_input = max(0, input_tokens - cache_read_tokens)
        cache_read_cost = (
            cache_read_tokens * rate_in * input_tier_multiplier * cache_read_discount
        ) / 1000

    if cache_creation_tokens and cache_creation_tokens > 0:
        # Cache creation tokens cost extra on top of normal input cost. Split the
        # write into 1-hour and 5-minute TTL buckets so each is priced correctly;
        # the 1h count is a subset of the total, clamped defensively.
        create_1h = min(max(0, cache_creation_1h_tokens or 0), cache_creation_tokens)
        create_5m = cache_creation_tokens - create_1h
        cache_write_cost = (
            create_5m * rate_in * input_tier_multiplier * cache_creation_premium
            + create_1h * rate_in * input_tier_multiplier * cache_creation_premium_1h
        ) / 1000

    # Calculate input cost with tiered pricing
    cost_in = (
        _calculate_tiered_cost(
            effective_input,
            rate_in,
            tier_threshold,
            tier_multiplier_input,
            threshold_tokens=prompt_tokens,
        )
        + cache_write_cost
        + cache_read_cost
    )

    # Calculate output cost with tiered pricing
    cost_out = _calculate_tiered_cost(
        output_tokens,
        rate_out,
        tier_threshold,
        tier_multiplier_output,
        threshold_tokens=prompt_tokens,
    )

    total_cost = cost_in + cost_out

    return total_cost, cost_in, cost_out, cache_write_cost, cache_read_cost, "list"


# ---------------------------------------------------------------------------
# Metrics preparation — extracted from VetchContext._emit_event
# ---------------------------------------------------------------------------


class InferenceMetrics:
    """All computed metrics for a single inference event.

    Returned by :func:`prepare_inference_metrics` and consumed by
    ``VetchContext._emit_event`` to build the final ``InferenceEvent``.
    """

    __slots__ = (
        "energy_wh",
        "energy_tier",
        "energy_uncertainty_pct",
        "energy_source",
        "energy_basis",
        "calibration_match",
        "energy_completeness",
        "energy_axes_unattributed",
        "model_known",
        "model_match",
        "carbon_g",
        "pue",
        "pue_tier",
        "pue_source",
        "water_l",
        "water_tier",
        "water_basis",
        "water_boundary",
        "water_accounting_kind",
        "water_uncertainty_pct",
        "embodied_carbon_g",
        "facility_energy_wh",
        "cost_usd",
        "cost_in_usd",
        "cost_out_usd",
        "cost_cache_write_usd",
        "cost_cache_read_usd",
        "billing_tier",
        "signal_quality",
        "grid_val",
        "grid_ts",
        "usage",
        "usage_estimated",
        "usage_estimation_method",
        "tracking_degraded",
        "request_fingerprint",
        "warnings",
        "cache_energy_saving_wh",
        "cache_cost_saving_usd",
        "cache_carbon_saving_g",
    )

    def __init__(self) -> None:
        self.energy_wh: float | None = None
        self.energy_tier: int = 3
        self.energy_uncertainty_pct: int | None = 1000
        self.energy_source: str = "registry"
        self.energy_basis: str | None = None
        self.calibration_match: Literal["exact", "curated", "proxy"] | None = None
        self.energy_completeness: Literal["complete", "text_only"] = "complete"
        # Coefficient axes the calibration could not resolve, so no energy was
        # attributed on them. Distinct from energy_completeness, which covers
        # modality only. A null coefficient never means zero cost.
        self.energy_axes_unattributed: list[str] = []
        self.model_known: bool = False
        self.model_match: MatchPrecision = "fallback"
        self.carbon_g: float | None = None
        self.pue: float | None = None
        self.pue_tier: int = 3
        self.pue_source: str = "unknown"
        self.water_l: float | None = None
        self.water_tier: int | None = None
        self.water_basis: str | None = None
        self.water_boundary: str | None = None
        self.water_accounting_kind: str | None = None
        self.water_uncertainty_pct: float | None = None
        self.embodied_carbon_g: float | None = None
        self.facility_energy_wh: float | None = None
        self.cost_usd: float | None = None
        self.cost_in_usd: float | None = None
        self.cost_out_usd: float | None = None
        self.cost_cache_write_usd: float = 0.0
        self.cost_cache_read_usd: float = 0.0
        self.billing_tier: str = "list"
        self.signal_quality: Literal["live", "delayed", "blind", "unknown"] = "unknown"
        self.grid_val: float | None = 0.0
        self.grid_ts: str | None = None
        self.usage: Any = None
        self.usage_estimated: bool = False
        self.usage_estimation_method: str | None = None
        self.tracking_degraded: bool = False
        self.request_fingerprint: str | None = None
        self.warnings: list[str] = []
        self.cache_energy_saving_wh: float | None = None
        self.cache_cost_saving_usd: float | None = None
        self.cache_carbon_saving_g: float | None = None


def prepare_inference_metrics(
    model: str,
    provider: str,
    usage: Any,
    accumulated_chars: int,
    region: str | None,
    price_multiplier: float,
    energy_override: dict[str, Any] | None,
    cache_read_tokens: int | None,
    cache_creation_tokens: int | None,
    existing_warnings: list[str],
    accumulated_tik_tokens: int = 0,
    content_type_hint: str = "en",
    n_images: float = 0,
    cache_creation_1h_tokens: int | None = None,
    wue_override: float | None = None,
    water_provider_hint: str | None = None,
    wue_boundary: str | None = None,
    water_accounting_kind: str | None = None,
    wue_uncertainty_pct: float | None = None,
    usage_estimation_method: str | None = None,
) -> InferenceMetrics:
    """Compute all energy/carbon/cost metrics for a single inference call.

    Extracted from ``VetchContext._emit_event`` to keep orchestration logic in
    ``wrapper.py`` thin and all calculation logic here in ``calculation.py``.

    Args:
        model: Resolved model name (e.g. "gpt-4o").
        provider: Provider string (e.g. "openai").
        usage: Nested usage dict from the provider response.
        accumulated_chars: Character count for streams without usage data.
        region: Electricity Maps zone ID for grid lookup.
        price_multiplier: Multiplier applied to list cost (e.g. 0.8 for discount).
        energy_override: Optional user-supplied energy values.
        wue_override: Optional user-supplied WUE in liters per kWh.
        water_provider_hint: Physical hosting provider when known independently
            of the model developer.
        wue_boundary: Boundary metadata for an explicit WUE override.
        water_accounting_kind: Accounting metadata for an explicit WUE override.
        wue_uncertainty_pct: Optional uncertainty for an explicit WUE override.
        cache_read_tokens: Cache-read token count for cost discount.
        cache_creation_tokens: Cache-creation token count for cost premium.
        cache_creation_1h_tokens: Subset of cache_creation_tokens written with a
            1-hour TTL (Anthropic), priced at the higher 1h write premium. The
            remainder is priced at the 5-minute premium. None/0 keeps the legacy
            behavior of pricing all cache writes at the 5-minute premium.
        existing_warnings: Warnings accumulated earlier in the context lifecycle.
        usage_estimation_method: Set when the provider wrapper already estimated
            the output tokens in ``usage`` ("tiktoken" or "char_ratio").

    Returns:
        :class:`InferenceMetrics` with all computed values populated.
    """
    import hashlib

    from vetch.sensing.grid import get_carbon_intensity

    metrics = InferenceMetrics()
    metrics.warnings = list(existing_warnings)

    # Auto-load local hardware calibration when no override is provided.
    # Calibrations saved by `vetch calibrate-apple-silicon` (or `vetch calibrate`)
    # are Tier 0 (hardware-measured) and take precedence over the registry.
    # Results are cached in-process (see _calibration_cache) to avoid file I/O
    # on every inference call.
    if energy_override is None:
        from vetch.calibration_store import hints_from_env

        cal = _get_local_calibration(provider, model, hints=hints_from_env())
        if cal is not None and cal.active:
            # Distinguish a direct hardware measurement (exact same-identity match)
            # from a REUSED calibration (curated/proxy — cross-label or ambiguous).
            # source and basis, not just a trailing note, must reflect this so
            # anything keying on source/tier can't mistake reuse for local hardware.
            confidence = getattr(cal, "energy_confidence", None)
            hw = cal.gpu_name or "local GPU"
            if cal.origin == "community":
                source = "community_calibration"
                basis = f"Community calibration prior ({cal.gpu_name or 'Apple Silicon'})"
                # A community prior is someone else's hardware, not this
                # deployment's. Cap the calibration match at proxy so the event
                # confidence class is floored (an exact model match must not let
                # borrowed energy numbers resolve as exact).
                metrics.calibration_match = "proxy"
                metrics.warnings.append(
                    "Energy from a community calibration prior (not measured on "
                    "your hardware); confidence capped at proxy."
                )
            elif confidence == "exact":
                source = "local_calibration"
                basis = f"Hardware-measured on {hw} [calibration match: exact]"
                metrics.calibration_match = "exact"
            elif confidence in ("curated", "proxy"):
                source = "reused_calibration"
                basis = f"Reused calibration from {hw} [calibration match: {confidence}]"
                metrics.calibration_match = confidence
                metrics.warnings.append(
                    f"Calibration match is {confidence} (not exact measured Tier 0); "
                    f"energy_source={source}."
                )
            else:
                # Loader did not set energy_confidence (legacy / community edge).
                # Treat as local hardware but do NOT claim an "exact" match.
                source = "local_calibration"
                basis = f"Hardware-measured on {hw}"
                metrics.calibration_match = None
                metrics.warnings.append(
                    "Local calibration loaded without an exact match label; "
                    "do not treat as attested Tier 0."
                )
            energy_override = {
                "tier": cal.tier,
                "source": source,
                "basis": basis,
                "wh_per_1k_input": cal.wh_per_1k_input,
                "wh_per_1k_output": cal.wh_per_1k_output,
            }
            if cal.wh_per_1k_input is None:
                metrics.energy_axes_unattributed.append("wh_per_1k_input")
                metrics.warnings.append(
                    "Calibration input coefficient is unidentified; "
                    "not attributing prefill energy on this axis"
                )
            if cal.wh_per_1k_output is None:
                metrics.energy_axes_unattributed.append("wh_per_1k_output")
                metrics.warnings.append(
                    "Calibration output coefficient is unidentified; "
                    "not attributing decode energy on this axis"
                )
            if cal.wh_per_image is not None:
                energy_override["wh_per_image"] = cal.wh_per_image
            if cal.visual_tokens_per_image is not None:
                energy_override["visual_tokens_per_image"] = cal.visual_tokens_per_image
            if cal.intercept_wh is not None:
                energy_override["intercept_wh"] = cal.intercept_wh

    # 1. Grid intensity
    # Never wait on the network inside the host's call (see get_carbon_intensity).
    grid_intensity = get_carbon_intensity(region, background=True)
    metrics.signal_quality = grid_intensity.signal_quality
    metrics.grid_val = grid_intensity.intensity_gco2e_kwh
    grid_problem = grid_intensity_problem(metrics.grid_val)
    if grid_problem == "invalid":
        metrics.warnings.append(
            f"Grid intensity {metrics.grid_val!r} is not a usable number, so this "
            "call's carbon is unknown."
        )
        metrics.signal_quality = "unknown"
        metrics.grid_val = None
    elif grid_problem == "capped":
        metrics.warnings.append(
            f"Grid intensity {metrics.grid_val:g} gCO2e/kWh is above the "
            f"{MAX_GRID_INTENSITY_GCO2E_KWH:g} ceiling, so carbon uses "
            f"{MAX_GRID_INTENSITY_GCO2E_KWH:g}. The reading is probably faulty."
        )
        metrics.grid_val = MAX_GRID_INTENSITY_GCO2E_KWH
    if grid_intensity.timestamp:
        ts = datetime.fromtimestamp(grid_intensity.timestamp, tz=timezone.utc)
        metrics.grid_ts = ts.isoformat().replace("+00:00", "Z")

    # 2. Token estimation fallback for streams without usage data
    if usage_estimation_method is not None:
        metrics.usage_estimated = True
        metrics.usage_estimation_method = usage_estimation_method
    if (not usage or not usage.get("text")) and (
        accumulated_tik_tokens > 0 or accumulated_chars > 0
    ):
        if accumulated_tik_tokens > 0:
            # Tier 1: tiktoken per-chunk counts (~99% accurate, all scripts)
            estimated_output_tokens = max(1, accumulated_tik_tokens)
            estimated_input_tokens = estimated_output_tokens * 2
            metrics.usage_estimated = True
            metrics.usage_estimation_method = "tiktoken"
            metrics.warnings.append(
                f"Token usage estimated from tiktoken ({accumulated_tik_tokens} output tokens). "
                f"Energy uncertainty floored at ±50%."
            )
        else:
            # Tier 2: script-aware char ratio
            _ratio = _CHARS_PER_TOKEN.get(content_type_hint, 4.0)
            estimated_output_tokens = estimate_tokens_from_chars(
                accumulated_chars, content_type_hint
            )
            estimated_input_tokens = estimated_output_tokens * 2
            metrics.usage_estimated = True
            metrics.usage_estimation_method = "char_ratio"
            metrics.warnings.append(
                f"Token usage estimated from {accumulated_chars} chars "
                f"(~{_ratio} chars/token, {content_type_hint} content). "
                f"Energy uncertainty floored at ±50%."
            )
        usage = {
            "text": {
                "input_tokens": estimated_input_tokens,
                "output_tokens": estimated_output_tokens,
                "total_tokens": estimated_input_tokens + estimated_output_tokens,
            }
        }

    metrics.usage = usage

    # 3. Energy / carbon / cost calculations
    if usage and usage.get("text"):
        text = usage["text"]
        if text:
            in_tokens = _int_or_zero(text.get("input_tokens"))
            out_tokens = _int_or_zero(text.get("output_tokens"))
            # Aggregate image + audio + video into one media sub-total. v1 uses a
            # single shared visual coefficient for all non-text modalities.
            media_input_tokens = media_input_tokens_from_usage(usage)
            # Prefer the exact (possibly fractional) unit count derived from the
            # usage record; fall back to the caller-supplied n_images only when
            # the usage carries no media buckets. Do NOT max() them: n_images is a
            # ceiled integer, and max() would let that ceiling inflate a genuine
            # fractional count (e.g. 1.5 tiling units -> 2.0).
            _media_units_usage = media_units_from_usage(usage)
            media_units = (
                _media_units_usage if _media_units_usage > 0 else float(max(0, n_images))
            )

            # Include reasoning tokens (o1/o3 thinking, Gemini thinking).
            # These are generated (decode), so they count as output for energy.
            # Note: OpenAI's provider subtracts reasoning from text.output_tokens
            # to avoid double-counting (completion_tokens includes reasoning).
            # GenAI's candidates_token_count does NOT include thought tokens,
            # so they are additive here.
            reasoning_output_tokens = 0
            if usage.get("reasoning"):
                reasoning = usage["reasoning"]
                if reasoning:
                    reasoning_output_tokens = _int_or_zero(reasoning.get("output_tokens"))
                    out_tokens += reasoning_output_tokens

            if _is_reasoning_compute_model(model) and reasoning_output_tokens == 0:
                metrics.warnings.append(
                    "Reasoning-capable model did not expose reasoning/thinking "
                    "tokens. Vetch records request latency, but energy remains "
                    "visible-token based until a calibrated time-power profile is "
                    "available."
                )

            _cache_tokens = int(cache_read_tokens) if cache_read_tokens else 0
            # Normalize the billable input to the OpenAI convention the cost/energy
            # math assumes (input_tokens includes cache reads). Providers that report
            # cache reads disjoint from input (e.g. Anthropic) would otherwise have
            # their fresh-input cost zeroed out whenever cache_read >= input_tokens,
            # which is the norm for agentic traffic. The emitted usage is untouched.
            # calculate_cost prices cache WRITES separately, so they must not be in
            # the input count it gets: Anthropic already leaves them out, OpenAI
            # includes them. Either way they are part of the prompt: they are
            # prefilled in full, so they carry full input energy, and they count
            # towards long-context price tiers.
            _write_tokens = _int_or_zero(cache_creation_tokens)
            if provider in _CACHE_READ_DISJOINT_PROVIDERS:
                billable_in_tokens = in_tokens + _cache_tokens
                prompt_tokens = billable_in_tokens + _write_tokens
            else:
                billable_in_tokens = max(_cache_tokens, in_tokens - _write_tokens)
                prompt_tokens = in_tokens
            # Resolve once and reuse for both the energy calc and the event field.
            match = resolve_model_match(model)
            # Record how the model name was resolved so downstream can flag
            # prefix/family proxies as low-confidence (see ModelMatch).
            metrics.model_match = match.precision
            (
                metrics.energy_wh,
                metrics.energy_tier,
                metrics.energy_uncertainty_pct,
                metrics.energy_source,
                metrics.energy_basis,
                metrics.model_known,
            ) = calculate_energy(
                prompt_tokens,
                out_tokens,
                model,
                cast("dict[str, Any]", energy_override),
                cache_read_tokens=_cache_tokens,
                n_images=media_units,
                image_input_tokens=media_input_tokens,
                _match=match,
            )

            # A null axis on an EXPLICIT override is the same fact as a null
            # axis on an auto-loaded calibration: that portion of the call was
            # never priced. The auto-load branch above marks its own axes; this
            # covers overrides the caller passed in, which previously produced
            # a warning string and a `point` estimate with nothing machine-
            # readable to say the figure was incomplete. The TS SDK marks both.
            if energy_override:
                for _axis, _label in (
                    ("wh_per_1k_input", "prefill"),
                    ("wh_per_1k_output", "decode"),
                ):
                    _value = energy_override.get(_axis)
                    if isinstance(_value, (int, float)) and not isinstance(_value, bool):
                        continue
                    if _axis in metrics.energy_axes_unattributed:
                        continue
                    metrics.energy_axes_unattributed.append(_axis)
                    _warning = (
                        f"energy_override.{_axis} is null; not attributing "
                        f"{_label} energy on this axis"
                    )
                    if _warning not in metrics.warnings:
                        metrics.warnings.append(_warning)

            # Honest incompleteness: if the call carried non-text media but no
            # visual coefficient priced it, the energy figure covers only the
            # text portion. Flag it text_only and warn, rather than emitting a
            # partial number as if it were the whole. For this workload the
            # media term can dominate, so a silent text-only figure understates
            # true energy by a potentially large multiple.
            has_visual_input = media_units > 0 or media_input_tokens > 0
            if has_visual_input and not visual_coefficient_present(
                match, cast("dict[str, Any]", energy_override)
            ):
                metrics.energy_completeness = "text_only"
                metrics.warnings.append(
                    "Non-text media input (image/audio/video) present but no "
                    f"visual energy coefficient for model '{model}'; "
                    "estimated_energy_wh covers the text portion only "
                    "(energy_completeness='text_only'). Add a VLM calibration "
                    "or registry visual coefficient for a complete figure."
                )

            baseline_energy_wh: float | None = None

            # Compute cache energy saving vs. uncached baseline.
            # Media units are passed so visual energy cancels symmetrically on both sides.
            if _cache_tokens > 0 and metrics.energy_wh is not None:
                (baseline_energy_wh, *_) = calculate_energy(
                    prompt_tokens,
                    out_tokens,
                    model,
                    cast("dict[str, Any]", energy_override),
                    cache_read_tokens=0,
                    n_images=media_units,
                    image_input_tokens=media_input_tokens,
                )
                if baseline_energy_wh is not None:
                    metrics.cache_energy_saving_wh = baseline_energy_wh - metrics.energy_wh

            if not metrics.model_known and model != "unknown":
                metrics.warnings.append(
                    f"Model '{model}' not in registry, using conservative fallback estimates. "
                    f"Energy/cost estimates may be inaccurate (±100% uncertainty)"
                )

            if metrics.energy_wh is not None:
                metrics.carbon_g, metrics.pue, metrics.pue_tier, metrics.pue_source = (
                    calculate_carbon(
                        metrics.energy_wh,
                        metrics.grid_val if metrics.grid_val is not None else math.nan,
                        model=model,
                        provider_hint=provider,
                    )
                )
                # The IT energy above plus the datacentre's overhead (cooling,
                # power conversion), through the same PUE as carbon uses.
                if metrics.pue is not None:
                    metrics.facility_energy_wh = metrics.energy_wh * metrics.pue
                water = calculate_water_with_provenance(
                    metrics.energy_wh,
                    model=model,
                    provider_hint=water_provider_hint,
                    region=region,
                    wue_override=wue_override,
                    wue_boundary=wue_boundary,
                    water_accounting_kind=water_accounting_kind,
                    wue_uncertainty_pct=wue_uncertainty_pct,
                )
                metrics.water_l = water.water_l
                metrics.water_tier = water.tier
                metrics.water_basis = water.basis
                metrics.water_boundary = water.boundary
                metrics.water_accounting_kind = water.accounting
                metrics.water_uncertainty_pct = water.uncertainty_pct
                metrics.warnings.extend(water.warnings)
                metrics.embodied_carbon_g = calculate_embodied_carbon(
                    in_tokens, out_tokens, model
                )
                if (
                    baseline_energy_wh is not None
                    and metrics.carbon_g is not None
                    and metrics.grid_val is not None
                ):
                    baseline_carbon_g, *_ = calculate_carbon(
                        baseline_energy_wh,
                        metrics.grid_val,
                        model=model,
                        provider_hint=provider,
                    )
                    if baseline_carbon_g is not None:
                        metrics.cache_carbon_saving_g = max(
                            0.0,
                            baseline_carbon_g - metrics.carbon_g,
                        )

            if provider in _SELF_HOSTED_PROVIDERS:
                # A self-hosted model has no per-token API price (you pay for the
                # hardware, captured via energy), so cost is a definite 0.
                metrics.cost_usd = 0.0
                metrics.cost_in_usd = 0.0
                metrics.cost_out_usd = 0.0
                metrics.billing_tier = "self-hosted"
            elif provider in _UNKNOWN_PRICE_PROVIDERS:
                # An OpenAI-compatible third-party endpoint (vLLM/TGI on a public
                # host, OpenRouter, Together, ...) does NOT bill OpenAI's rates.
                # We don't know its price, so leave cost unknown rather than wrong.
                metrics.cost_usd = None
                metrics.cost_in_usd = None
                metrics.cost_out_usd = None
                metrics.billing_tier = "unknown"
            else:
                # One moment for every price lookup in this call, so a call made
                # as a dated price ends is priced on one side of the change.
                priced_at = datetime.now(timezone.utc)
                (
                    metrics.cost_usd,
                    metrics.cost_in_usd,
                    metrics.cost_out_usd,
                    metrics.cost_cache_write_usd,
                    metrics.cost_cache_read_usd,
                    metrics.billing_tier,
                ) = calculate_cost(
                    billable_in_tokens,
                    out_tokens,
                    model,
                    cache_read_tokens=cache_read_tokens,
                    cache_creation_tokens=cache_creation_tokens,
                    cache_creation_1h_tokens=cache_creation_1h_tokens,
                    prompt_tokens=prompt_tokens,
                    at=priced_at,
                )
                row = cast("dict[str, Any]", (_PRICING or {}).get(match.name) or {})
                route = row.get("billing_route")
                lifecycle = lifecycle_warning(model, priced_at)
                if metrics.billing_tier != "none" and lifecycle:
                    metrics.warnings.append(lifecycle)
                elif metrics.billing_tier != "none" and row.get("unlisted_since"):
                    metrics.warnings.append(
                        f"'{match.name}' is no longer on its provider's pricing page "
                        f"(checked {row['unlisted_since']}), so its cost uses the last "
                        "published price."
                    )
                if (
                    metrics.billing_tier != "none"
                    and provider == "vertexai"
                    and route == "gemini-developer-api"
                ):
                    metrics.warnings.append(
                        f"The registry price for '{match.name}' is the Gemini Developer "
                        "API's. Vertex AI may bill this model differently."
                    )
                if (
                    cache_read_tokens
                    and metrics.billing_tier != "none"
                    and not cached_price_known(model)
                ):
                    metrics.warnings.append(
                        f"No published price for cached input on '{model}': its "
                        f"{cache_read_tokens} cached tokens are priced at the full "
                        "input rate, so the cost is an upper bound."
                    )
                if metrics.billing_tier == "none":
                    metrics.cost_usd = None
                    metrics.cost_in_usd = None
                    metrics.cost_out_usd = None
                    priced_row = cast("dict[str, Any]", (_PRICING or {}).get(match.name) or {})
                    open_weights = priced_row.get("cost_scope") == "model_license_only"
                    if open_weights:
                        metrics.warnings.append(
                            f"'{match.name}' has open weights and no provider list "
                            "price, so its cost is blank, not zero. Pass "
                            "provider_hint='self-hosted' when you run it yourself."
                        )
                    else:
                        metrics.warnings.append(
                            f"No list price for model '{model}', so its cost is blank, "
                            "not zero."
                            + (
                                f" The nearest registry entry, '{match.name}', may cost "
                                "much more or less."
                                if match.known
                                else ""
                            )
                        )

            # Apply price multiplier
            if price_multiplier != 1.0 and metrics.cost_usd is not None:
                metrics.cost_usd *= price_multiplier
                if metrics.cost_in_usd is not None:
                    metrics.cost_in_usd *= price_multiplier
                if metrics.cost_out_usd is not None:
                    metrics.cost_out_usd *= price_multiplier
                metrics.cost_cache_write_usd *= price_multiplier
                metrics.cost_cache_read_usd *= price_multiplier
                metrics.billing_tier = f"list×{price_multiplier}"

            # Compute cache cost saving vs. uncached baseline.
            # Both sides scaled by price_multiplier so the comparison is apples-to-apples:
            # metrics.cost_usd already includes the multiplier; apply it to uncached_cost too.
            if _cache_tokens > 0 and metrics.cost_usd is not None:
                (uncached_cost, *_) = calculate_cost(
                    billable_in_tokens,
                    out_tokens,
                    model,
                    cache_read_tokens=0,
                    cache_creation_tokens=cache_creation_tokens,
                    cache_creation_1h_tokens=cache_creation_1h_tokens,
                    prompt_tokens=prompt_tokens,
                    at=priced_at,
                )
                if uncached_cost is not None:
                    adjusted_uncached = uncached_cost * price_multiplier
                    metrics.cache_cost_saving_usd = max(0.0, adjusted_uncached - metrics.cost_usd)

    # 3b. Floor energy uncertainty when token counts are estimated.
    # Only applied when energy_wh is non-zero — a zero-energy result has no meaningful
    # uncertainty to floor (50% of 0 Wh = 0 Wh, but it pollutes dashboard filters).
    if (
        metrics.usage_estimated
        and metrics.energy_uncertainty_pct is not None
        and metrics.energy_wh
    ):
        metrics.energy_uncertainty_pct = max(metrics.energy_uncertainty_pct, 50)

    # 4. Tracking degradation score
    grid_quality_score = {"live": 0.0, "delayed": 1.0, "blind": 2.0, "unknown": 3.0}
    score = (
        (0.0 if metrics.model_known else 0.6)
        + (metrics.energy_tier / 3.0) * 0.6
        + (metrics.pue_tier / 3.0) * 0.2
        + (grid_quality_score.get(metrics.signal_quality, 3.0) / 3.0) * 0.2
        + (0.4 if metrics.usage_estimated else 0.0)
        # A prefix/family proxy is a lower-confidence model match than an exact
        # or curated-alias hit, so it adds to the degradation score.
        + (0.4 if metrics.model_match in ("prefix", "family") else 0.0)
    )
    metrics.tracking_degraded = score > TRACKING_DEGRADED_THRESHOLD

    # 5. Request fingerprint for deduplication
    if usage and usage.get("text"):
        text = usage["text"]
        if text:
            ts_minute = datetime.now(timezone.utc).replace(second=0, microsecond=0)
            fp_input = (
                f"{model}:{text.get('input_tokens', 0)}"
                f":{text.get('output_tokens', 0)}:{ts_minute.isoformat()}"
            )
            metrics.request_fingerprint = hashlib.sha256(fp_input.encode()).hexdigest()[:16]

    return metrics
