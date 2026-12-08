"""Inference event schema definitions.

This module defines the TypedDict for inference events logged by Vetch.
Schema version 2 adds multimodal support (images, audio, video).

Schema version 1 guarantees:
- Fields not removed
- Field names not changed
- Field types not changed
- New fields may be added

Schema version 2 changes:
- Added ImageUsage, AudioUsage, and VideoUsage TypedDicts
- Added multimodal flag to InferenceEvent
- Updated Usage container to support image, audio, and video modalities

Schema v2.2 changes (additive, no version bump — fields may be added):
- ImageUsage gained ``visual_units`` and ``tiling_class`` so a visual input
  carries a normalized, resolution-aware count rather than a flat per-image
  constant.
- InferenceEvent gained ``energy_completeness`` so a call whose visual portion
  was not priced is flagged text-only rather than emitted as a whole number.
- Added a match-confidence taxonomy (``confidence_class`` /
  ``meets_min_confidence``) mapping the resolver's ``model_match`` precision onto
  a coarse class that survives aggregation and drives strict-mode reporting.
"""

from collections.abc import Mapping
from typing import Any, Literal, TypedDict

SCHEMA_VERSION = "2"

# Match-confidence taxonomy (v0.10.x).
#
# ``model_match`` on each event records how the model name resolved against the
# registry (see ``calculation.MatchPrecision``). For aggregation and reporting we
# collapse those five precisions onto four coarse confidence classes that map
# directly onto the consumer categories: an exact identity, a curated one-to-one
# equivalent, an approximate proxy, and no match at all. The class is what a
# roll-up sums over and what strict mode enforces a floor on.
ConfidenceClass = Literal["exact", "curated", "proxy", "none"]

_CONFIDENCE_CLASS_BY_MATCH: dict[str, ConfidenceClass] = {
    "exact": "exact",      # exact registry identity
    "alias": "curated",    # curated, trusted one-to-one equivalence
    "prefix": "proxy",     # approximate proxy (algorithmic shorten)
    "family": "proxy",     # approximate proxy (family stand-in)
    "fallback": "none",    # no match — conservative generic fallback
}

# Ordered least → most trusted, for min-confidence comparisons.
CONFIDENCE_ORDER: dict[ConfidenceClass, int] = {
    "none": 0,
    "proxy": 1,
    "curated": 2,
    "exact": 3,
}


def confidence_class(model_match: str | None) -> ConfidenceClass:
    """Collapse a ``model_match`` precision onto its coarse confidence class.

    Unknown / missing precisions are treated as ``"none"`` (least trusted) so an
    unrecognized value can never be mistaken for a high-confidence match.
    """
    if not model_match:
        return "none"
    return _CONFIDENCE_CLASS_BY_MATCH.get(model_match, "none")


def calibration_confidence_class(
    calibration_match: str | None,
) -> ConfidenceClass | None:
    """Map ``calibration_match`` onto a confidence class, or None if absent.

    ``calibration_match`` is already exact/curated/proxy (or null when no
    hardware calibration applied). Null means "axis not in play" — callers
    should not treat it as ``none``.
    """
    if not calibration_match:
        return None
    if calibration_match in CONFIDENCE_ORDER:
        return calibration_match
    return "none"


def is_unpriced(event: Mapping[str, Any]) -> bool:
    """True if the event used tokens but its model has no known price.

    ``estimated_cost_usd`` is null for these. It is also null for a call that
    failed before using any tokens, which costs nothing and is not "unpriced".
    """
    return event.get("estimated_cost_usd") is None and bool(
        (event.get("usage") or {}).get("text")
    )


def is_carbon_unknown(event: Mapping[str, Any]) -> bool:
    """True if the event used tokens but has no carbon figure.

    ``estimated_carbon_g`` is null when the call's energy is unknown or its grid
    intensity was unusable. Totals leave such calls out and count them, rather
    than adding them as zero.
    """
    return event.get("estimated_carbon_g") is None and bool(
        (event.get("usage") or {}).get("text")
    )


def event_confidence_class(event: Mapping[str, Any]) -> ConfidenceClass:
    """Combined honesty for an event: min(registry match, calibration match).

    Registry ``model_match`` answers "is this the right model row?". Calibration
    match answers "is this the right measured coefficient?". A report that only
    looked at registry match could greenlight ``exact`` model resolution while
    energy came from a ``reused_calibration`` / ``proxy`` — so the floor of the
    two axes is what rollups and strict mode use.
    """
    registry = confidence_class(event.get("model_match"))
    cal = calibration_confidence_class(event.get("calibration_match"))
    if cal is None:
        return registry
    if CONFIDENCE_ORDER[cal] < CONFIDENCE_ORDER[registry]:
        return cal
    return registry


def meets_min_confidence(model_match: str | None, minimum: ConfidenceClass) -> bool:
    """True if ``model_match`` is at least as trusted as ``minimum``."""
    return CONFIDENCE_ORDER[confidence_class(model_match)] >= CONFIDENCE_ORDER[minimum]


def meets_event_min_confidence(
    event: Mapping[str, Any], minimum: ConfidenceClass
) -> bool:
    """True if the event's combined confidence is at least ``minimum``."""
    return CONFIDENCE_ORDER[event_confidence_class(event)] >= CONFIDENCE_ORDER[minimum]


class CapabilityRef(TypedDict):
    """A named capability offered or invoked during inference."""

    name: str
    kind: Literal["function", "builtin", "model", "agent"]


class TextUsage(TypedDict):
    """Token usage for text modality."""

    input_tokens: int
    output_tokens: int
    total_tokens: int


class ImageUsage(TypedDict, total=False):
    """Token usage for image modality.

    Images are tokenized by LLM providers for processing.
    Token counts vary by resolution and model.
    """

    input_tokens: int  # Tokens from input images
    output_tokens: int  # Tokens from generated images (e.g., DALL-E)
    total_tokens: int
    image_count: int  # Number of images processed
    total_pixels: int  # Total pixels across all images (for energy estimation)
    # Normalized visual work, decoupled from raw image count. One image expands
    # into a variable number of visual units as a function of resolution and
    # tiling, so a flat per-image constant is wrong at both high and low res.
    # ``visual_units`` is the count in whatever normalized unit the provider or
    # calibration uses (tiles / patches / visual sub-tokens); ``tiling_class``
    # is a coarse resolution/tiling label (e.g. "low", "high", "512px-tile")
    # preserved so the count can map onto a per-visual-unit coefficient.
    visual_units: float
    tiling_class: str


class AudioUsage(TypedDict, total=False):
    """Token usage for audio modality.

    Audio is tokenized or measured in seconds depending on provider.
    """

    input_tokens: int  # Tokens from input audio (e.g., Whisper)
    output_tokens: int  # Tokens from generated audio (e.g., TTS)
    total_tokens: int
    input_seconds: float  # Duration of input audio in seconds
    output_seconds: float  # Duration of output audio in seconds
    # Optional normalized media units (same semantics as ImageUsage.visual_units)
    # so audio can participate in the shared visual-coefficient split.
    visual_units: float


class VideoUsage(TypedDict, total=False):
    """Token usage for video modality.

    Providers usually report video as token-equivalent counts, sometimes with
    a duration estimate. Energy modelling for video remains high-uncertainty.
    """

    input_tokens: int
    output_tokens: int
    total_tokens: int
    input_seconds: float
    output_seconds: float
    # Optional normalized media units (same semantics as ImageUsage.visual_units).
    visual_units: float


class Usage(TypedDict, total=False):
    """Multi-modal usage container.

    The nested structure supports future extension without breaking schema.
    Schema v2 adds image, audio, and video support.
    Schema v2.1 adds reasoning (extended thinking) support.
    """

    text: TextUsage | None
    image: ImageUsage | None
    audio: AudioUsage | None
    video: VideoUsage | None
    reasoning: TextUsage | None  # Extended thinking tokens (Gemini Flash Thinking, etc.)


class InferenceEvent(TypedDict, total=False):
    """Complete inference event schema.

    All fields are optional (total=False) to support partial events
    from interrupted streams. Required fields in practice:
    - schema_version
    - vetch_version
    - event_id
    - timestamp
    - model
    - provider
    - signal_quality
    """

    # Metadata
    schema_version: str
    vetch_version: str
    event_id: str
    timestamp: str  # ISO8601 UTC with Z suffix

    # Model info
    model: str
    provider: str
    model_known: bool
    # How the model name resolved against the registry (v0.9.0):
    # "exact"/"alias" are high-confidence; "prefix"/"family" are low-confidence
    # proxies (energy_tier is floored to 3 for these); "fallback" = no match.
    model_match: Literal["exact", "alias", "prefix", "family", "fallback"]
    multimodal: bool  # True if request includes non-text modalities (image/audio/video)

    # Usage
    usage: Usage | None
    accumulated_chars: int | None  # For partial streams

    # Estimates
    # Energy at the IT equipment (accelerators and servers), before the
    # datacentre's overhead.
    estimated_energy_wh: float | None
    # estimated_energy_wh x pue: the call's share of the facility's electricity,
    # cooling and power losses included. None when either is unknown; pue_tier and
    # pue_source say whether the PUE was published or assumed.
    estimated_facility_energy_wh: float | None
    estimated_carbon_g: float | None
    estimated_water_l: float | None  # Water usage in liters
    estimated_cost_usd: float | None
    estimated_cost_input_usd: float | None
    estimated_cost_output_usd: float | None
    estimated_cost_cache_write_usd: float | None  # Cost to write tokens to cache
    # Actual discounted cost paid for cache-read tokens, not the saving.
    # See cache_cost_saving_usd for the difference vs. uncached input price.
    estimated_cost_cache_read_usd: float | None
    # Server-side tool fees in estimated_cost_usd, such as Anthropic web search.
    estimated_cost_tools_usd: float | None
    # "list" = public list pricing; "self-hosted" = no per-token API charge
    # (cost 0); "unknown" = OpenAI-compatible third-party endpoint whose price
    # we don't track (cost null). A reported price mode is appended, for
    # example "list (flex tier ×0.5)". See prepare_inference_metrics.
    billing_tier: str
    # The tier or speed the provider reports it served the call with
    # ("flex", "priority", "fast", "batch", ...). None when not reported.
    service_tier: str | None

    # Signal quality
    signal_quality: Literal["live", "delayed", "blind", "unknown"]
    energy_tier: int  # 0=measured, 1=vendor, 2=validated, 3=estimated
    energy_uncertainty_pct: int | None  # Uncertainty %: 20/50/100/1000 for tier 0/1/2/3
    # v0.4.0: Explicit confidence bounds. Both are derived from
    # ``estimated_energy_wh`` and ``energy_uncertainty_pct`` — they don't
    # introduce new modelling, just expose the existing uncertainty as
    # absolute Wh / gCO2 numbers so downstream tooling doesn't have to
    # repeat the math. ``p5_*`` is the lower bound, ``p95_*`` the upper.
    energy_p5_wh: float | None
    energy_p95_wh: float | None
    carbon_p5_g: float | None
    carbon_p95_g: float | None
    # "registry" | "override" | "fallback" | "local_calibration" |
    # "reused_calibration" | "community_calibration"
    energy_source: str
    energy_override_source: str | None
    energy_basis: str | None
    # How a local/hardware calibration resolved for this event (None = no calib).
    # Distinct from model_match (registry name resolution).
    calibration_match: Literal["exact", "curated", "proxy"] | None
    # Modality completeness of the energy figure (v2.2). "complete" means either
    # the call had no visual input, or the visual portion was priced with a
    # visual coefficient. "text_only" means the call carried visual input that
    # was NOT priced (no visual coefficient available for this model), so the
    # emitted energy covers the text portion alone and is a partial measurement,
    # not the whole. Never emit a visual call's text-only energy as "complete".
    energy_completeness: Literal["complete", "text_only"]
    # Coefficient axes the resolved calibration could not identify, so no energy
    # was attributed on them (e.g. ["wh_per_1k_input"] means prefill energy is
    # absent from energy_wh entirely). Empty/absent means every axis was priced.
    # Distinct from energy_completeness, which covers modality only: a call can
    # be "complete" on modality while missing a whole coefficient axis, and a
    # consumer that ignores this field will silently under-report long prompts.
    # A null coefficient never means zero cost.
    energy_axes_unattributed: list[str]
    # Whether the energy figure is a complete estimate or a floor. A call is a
    # "lower_bound" when some of its energy was not priced at all: either a
    # visual portion with no visual coefficient (energy_completeness ==
    # "text_only") or a coefficient axis the calibration could not identify
    # (energy_axes_unattributed non-empty). In either case, the true value is
    # at least the reported value by an unknown margin. On a lower_bound,
    # energy_p95_wh and carbon_p95_g are None because the upper end is unknown.
    # energy_uncertainty_pct continues to describe the portion that WAS priced.
    energy_estimate_kind: Literal["point", "lower_bound"]

    # Grid data
    grid_intensity_gco2e_kwh: float | None
    grid_intensity_timestamp: str | None  # ISO8601 UTC
    grid_intensity_time_of_day: bool  # True if using hourly grid data
    region: str | None
    embodied_carbon_g: float | None  # Hardware manufacturing emissions

    # PUE (Power Usage Effectiveness) metadata
    pue: float | None  # Datacenter efficiency (e.g., 1.10 for Google, 1.15 for AWS)
    pue_tier: int | None  # 1=operator-disclosed/override, 2=host assumed, 3=default
    pue_source: str | None  # Source description (e.g., "Google Environmental Report 2024")
    water_tier: int | None  # 1=region-published, 3=fleet/geography average, None if unknown
    water_basis: str | None  # Citation for the WUE coefficient, or "explicit override"
    water_boundary: str | None  # Measurement boundary, currently "onsite"
    water_accounting_kind: str | None  # consumption, withdrawal, cooling water
    water_uncertainty_pct: float | None  # Set only via an explicit wue_override

    # Request metadata
    is_stream: bool
    is_batch: bool  # True if using batch API (50% discount)
    is_embedding: bool  # True if embedding generation (different energy profile)
    complete: bool
    latency_ms: float | None
    visible_output_chars: int | None  # Output character count; no text stored
    finish_reason: str | None  # Provider finish status, e.g. stop/length
    requested_max_tokens: int | None  # Caller-requested output cap if available

    # Capability observability (v0.10.0)
    tools_offered: list[CapabilityRef] | None
    tools_invoked: list[CapabilityRef] | None
    tool_call_count: int | None
    capabilities_invoked: list[CapabilityRef] | None
    tool_schema_tokens: dict[str, int] | None

    # Attribution
    tags: dict[str, str] | None

    # Error handling
    error: bool
    error_type: str | None
    retry_count: int | None  # Application-level retries for this logical call (0 = first try)

    # Tracking status
    tracking_disabled: bool
    tracking_degraded: bool  # True if tracking is active but with reduced accuracy

    # Diagnostic warnings (fail-loud transparency)
    vetch_warnings: list[str] | None

    # Budget tracking (for threshold hooks)
    budget_energy_wh: float | None
    budget_carbon_g: float | None
    budget_cost_usd: float | None
    budget_exceeded: bool | None

    # Token estimation metadata
    usage_estimated: bool  # True if tokens were heuristically estimated
    usage_estimation_method: str | None  # "char_ratio", "model_default", etc.

    # Prompt caching metadata (Anthropic, OpenAI)
    cache_read_tokens: int | None  # Tokens read from cache (cost savings)
    cache_creation_tokens: int | None  # Tokens written to cache (extra cost)
    cache_hit: bool | None  # True if any cache was used
    cache_energy_saving_wh: float | None  # Energy saved vs. uncached baseline (Wh)
    # Realized cost saving vs. uncached baseline: full input price minus discounted
    # cache-read price. Distinct from estimated_cost_cache_read_usd, the cost paid.
    cache_cost_saving_usd: float | None
    # Carbon saved vs. uncached baseline, using the same grid/PUE path as carbon_g.
    cache_carbon_saving_g: float | None

    # Session tracking (v0.1.6)
    session_id: str | None  # ID of parent session if event is part of a session

    # Distributed tracing (v0.1.8)
    trace_id: str | None  # W3C trace ID for correlation with APM tools
    span_id: str | None  # W3C span ID for correlation with APM tools
    parent_span_id: str | None  # Parent span ID for nested operations

    # Deduplication (v0.1.8)
    request_fingerprint: str | None  # SHA256 hash for duplicate detection (16-char)


class EnergyOverride(TypedDict, total=False):
    """Schema for user-provided energy values.

    A null coefficient means "do not attribute energy on this axis", never zero.
    A partial override (only decode identified, input null) is valid and attaches.

    Tier definitions:
        0: Measured - Hardware measurement (NVIDIA pynvml, or Apple Silicon power estimates)
        1: Vendor-published - Official provider data or peer-reviewed research
        2: Validated - Derived from published research with clear methodology
        3: Estimated - Calculated from parameter count and architecture class
    """

    wh_per_1k_input: float | None
    wh_per_1k_output: float | None
    tier: int  # 0, 1, 2, or 3
    source: str  # Free-text provenance
    basis: str  # Methodology/provenance detail
    wh_per_image: float | None  # VLM only: Wh per image (vision encoder cost)
    intercept_wh: float | None  # Fixed per-request overhead from nested LS fit
    visual_tokens_per_image: int


class ValidationResult:
    """Result of validation with warnings."""

    def __init__(
        self,
        value: EnergyOverride | None,
        warnings: list[str],
    ) -> None:
        self.value = value
        self.warnings = warnings


def validate_energy_override(
    override: dict[str, object],
) -> tuple[EnergyOverride | None, list[str]]:
    """Validate energy_override dict.

    A partial override is valid: null/omitted axes are unidentified (do not
    attribute energy, emit a warning). They never mean zero. At least one of
    ``wh_per_1k_input``, ``wh_per_1k_output``, ``wh_per_image``, or
    ``intercept_wh`` must be a positive number or the override is discarded.

    Returns:
        Tuple of (validated EnergyOverride or None, list of warning messages).
        Invalid overrides return None with explanatory warnings.
    """
    warnings: list[str] = []

    if not isinstance(override, dict):
        warnings.append("energy_override must be a dict, ignoring")
        return None, warnings

    def _axis(key: str) -> float | None:
        if key not in override:
            return None
        val = override[key]
        if val is None:
            warnings.append(
                f"energy_override.{key} is null; not attributing energy on this axis"
            )
            return None
        if isinstance(val, bool) or not isinstance(val, (int, float)):
            warnings.append(
                f"energy_override.{key} must be a positive number or null, "
                f"got {val!r}; not attributing energy on this axis"
            )
            return None
        if val < 0:
            warnings.append(
                f"energy_override.{key} must be a positive number or null, "
                f"got {val!r}; not attributing energy on this axis"
            )
            return None
        if val == 0:
            warnings.append(
                f"energy_override.{key} is 0; treating as unidentified (null), "
                "never zero"
            )
            return None
        return float(val)

    wh_input = _axis("wh_per_1k_input")
    wh_output = _axis("wh_per_1k_output")
    wh_img = _axis("wh_per_image") if "wh_per_image" in override else None
    intercept = _axis("intercept_wh") if "intercept_wh" in override else None

    if wh_input is None and "wh_per_1k_input" not in override:
        warnings.append(
            "energy_override.wh_per_1k_input omitted; not attributing energy on this axis"
        )
    if wh_output is None and "wh_per_1k_output" not in override:
        warnings.append(
            "energy_override.wh_per_1k_output omitted; not attributing energy on this axis"
        )

    if (
        wh_input is None
        and wh_output is None
        and wh_img is None
        and intercept is None
    ):
        warnings.append(
            "energy_override has no identified coefficient "
            "(need at least one positive wh_per_1k_input, wh_per_1k_output, "
            "wh_per_image, or intercept_wh); falling back to registry"
        )
        return None, warnings

    result: EnergyOverride = {}
    if wh_input is not None:
        result["wh_per_1k_input"] = wh_input
    else:
        result["wh_per_1k_input"] = None
    if wh_output is not None:
        result["wh_per_1k_output"] = wh_output
    else:
        result["wh_per_1k_output"] = None
    if wh_img is not None:
        result["wh_per_image"] = wh_img
    if intercept is not None:
        result["intercept_wh"] = intercept

    # Optional tier (default to 1 = vendor-published)
    tier = override.get("tier")
    if tier is not None:
        if isinstance(tier, int) and 0 <= tier <= 3:
            result["tier"] = tier
        else:
            warnings.append(
                f"energy_override.tier must be 0-3, got {tier!r}, using default tier 1"
            )
            result["tier"] = 1

    # Optional source
    source = override.get("source")
    if source is not None and isinstance(source, str):
        result["source"] = source

    # Optional basis/methodology description
    basis = override.get("basis")
    if basis is not None and isinstance(basis, str):
        result["basis"] = basis

    vtok = override.get("visual_tokens_per_image")
    if vtok is not None:
        if isinstance(vtok, int) and vtok > 0:
            result["visual_tokens_per_image"] = vtok
        else:
            warnings.append(
                f"energy_override.visual_tokens_per_image must be a positive int, "
                f"got {vtok!r}, ignoring"
            )

    return result, warnings


def normalize_usage_v1_to_v2(event: InferenceEvent) -> InferenceEvent:
    """Convert Schema v1 flat usage to Schema v2 nested structure.

    Schema v1 had `usage: TextUsage` (flat structure with input_tokens, output_tokens).
    Schema v2 has `usage: {text: TextUsage | None, image: ..., audio: ...}` (nested).

    This helper provides backward compatibility for consumers parsing v1 events.

    Args:
        event: InferenceEvent (may be v1 or v2 format).

    Returns:
        InferenceEvent in v2 format (nested usage structure).

    Example::

        # v1 event (flat usage):
        event_v1 = {"usage": {"input_tokens": 100, "output_tokens": 50, ...}}

        # Convert to v2 (nested usage):
        event_v2 = normalize_usage_v1_to_v2(event_v1)
        # Result: {"usage": {"text": {"input_tokens": 100, "output_tokens": 50, ...}, ...}}
    """
    if not event:
        return event

    usage = event.get("usage")
    if not usage:
        return event

    # Check if already in v2 format (has "text", "image", or "audio" keys)
    if isinstance(usage, dict) and any(k in usage for k in ("text", "image", "audio")):
        return event  # Already v2 format

    # v1 format detected (flat TextUsage) - convert to v2
    if isinstance(usage, dict):
        event["usage"] = {
            "text": usage,  # type: ignore[typeddict-item]
            "image": None,
            "audio": None,
        }

    return event
