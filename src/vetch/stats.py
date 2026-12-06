"""Session statistics for real-time analysis.

Tracks aggregated metrics for the current process to support
advisories and summaries without querying the database.

SessionStats is a self-contained dataclass: every instance carries its
own rolling windows, token counts, and cost accumulators.  The global
``_session_stats`` singleton is a convenience for single-process CLI
usage.  For multi-user / web contexts, each ``vetch.Session`` now
carries its own ``SessionStats`` instance (see ``session.py``).
"""

from __future__ import annotations

import threading
from collections import defaultdict, deque
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from math import sqrt
from typing import Any, NamedTuple

# Rolling window size for recent output token tracking (stall detection)
_RECENT_WINDOW = 20

# Stall detection: fire when this fraction of the window is below the
# output-token threshold.  80 % means 16 of the last 20 calls.
STALL_LOW_OUTPUT_THRESHOLD = 5       # tokens
STALL_FRACTION_TRIGGER = 0.80        # 80 % of window
EMPTY_VISIBLE_OUTPUT_TOKEN_THRESHOLD = 20


class _RecentCall(NamedTuple):
    """Single entry in the stall-detection rolling window."""

    output_tokens: int
    input_tokens: int
    cost_usd: float
    visible_output_chars: int | None = None
    finish_reason: str | None = None
    requested_max_tokens: int | None = None
    error: bool = False
    cache_read_tokens: int = 0
    is_stream: bool = False
    complete: bool = True
    is_reasoning_model: bool = False
    has_reasoning_tokens: bool = False
    reasoning_tokens: int = 0

    @property
    def generated_tokens(self) -> int:
        """Everything the model decoded: visible output plus reasoning.

        OpenAI and Google report reasoning apart from visible output; Anthropic
        includes thinking in its output count. Detectors that ask "did this call
        do any work?" must use this, or a model that thinks for 3,000 tokens and
        answers "ok" looks stalled on one provider and healthy on another.
        """
        return self.output_tokens + self.reasoning_tokens


def _count_trailing_errors(calls: Sequence[_RecentCall]) -> int:
    """Return the number of consecutive error calls at the tail of the window."""
    count = 0
    for call in reversed(calls):
        if call.error:
            count += 1
        else:
            break
    return count


@dataclass
class SessionStats:
    advisory_thresholds: dict[str, dict[str, float]] | None = None
    fire_advisory_hooks: bool = False
    total_requests: int = 0
    total_input_tokens: int = 0
    total_output_tokens: int = 0
    total_reasoning_tokens: int = 0
    total_energy_wh: float = 0.0
    total_carbon_g: float = 0.0
    total_water_ml: float | None = None
    water_attributed_calls: int = 0
    water_unattributed_calls: int = 0
    water_unclassified_calls: int = 0
    water_totals_ml_by_definition: dict[str, float] = field(
        default_factory=lambda: defaultdict(float)
    )
    total_cost_usd: float = 0.0
    # Calls whose model has no known price: total_cost_usd leaves them out.
    unpriced_calls: int = 0
    # Calls with no carbon figure: total_carbon_g leaves them out.
    carbon_unknown_calls: int = 0
    total_effective_input_usd: float = 0.0
    total_billable_input_tokens: int = 0

    # Match-confidence roll-up (v0.10.x). Because energy/cost/carbon are summed,
    # confidence must aggregate too: keyed by coarse confidence class
    # (exact/curated/proxy/none, see schema.confidence_class) so a total can state
    # what fraction of it derives from exact or curated resolutions versus proxies.
    confidence_counts: dict[str, int] = field(default_factory=lambda: defaultdict(int))
    confidence_energy_wh: dict[str, float] = field(default_factory=lambda: defaultdict(float))
    confidence_cost_usd: dict[str, float] = field(default_factory=lambda: defaultdict(float))
    confidence_carbon_g: dict[str, float] = field(default_factory=lambda: defaultdict(float))

    # Energy-completeness roll-up (v0.10.x). Tracks energy attributed to calls
    # whose visual portion was not priced, so a total can disclose how much of it
    # is a text-only partial rather than a complete measurement.
    energy_text_only_wh: float = 0.0
    energy_text_only_count: int = 0

    # Incompleteness roll-up (v0.12.x). `energy_text_only_*` counts one CAUSE of
    # an incomplete figure (an unpriced modality). An unidentified coefficient
    # axis is the other, and it leaves `energy_completeness == "complete"`, so
    # it never reached the counters above. `energy_estimate_kind` is the union:
    # every event whose energy is a floor rather than a point.
    energy_lower_bound_wh: float = 0.0
    energy_lower_bound_count: int = 0

    # Min-confidence floor roll-up (v0.11.x). When get_min_match_confidence() is
    # set, events below the floor are still counted (fail-open at emit) but
    # surfaced so a consumer can quarantine without dropping the event path.
    below_min_confidence_count: int = 0
    below_min_confidence_energy_wh: float = 0.0
    below_min_confidence_cost_usd: float = 0.0
    below_min_confidence_carbon_g: float = 0.0

    # Capability observability (v0.10.0)
    expected_capabilities: list[str] | None = None
    function_tools_offered: set[str] = field(default_factory=set)
    # Offered tools on events where tools_invoked was known (not None).
    function_tools_offered_when_invocation_known: set[str] = field(default_factory=set)
    function_tools_invoked: set[str] = field(default_factory=set)
    capabilities_invoked: set[tuple[str, str]] = field(default_factory=set)
    capability_invocation_counts: dict[str, int] = field(default_factory=lambda: defaultdict(int))
    tool_schema_tokens: dict[str, int] = field(default_factory=dict)
    tool_call_events: int = 0
    dead_tool_offer_requests: int = 0
    _capability_names_bounded: bool = field(default=False, repr=False)

    # For pattern detection
    input_token_counts: dict[int, int] = field(default_factory=lambda: defaultdict(int))
    models_used: set[str] = field(default_factory=set)

    # Rolling window for stall detection (bounded, memory-safe).
    # Each entry stores (output_tokens, input_tokens, cost_usd) so we
    # can compute per-call wasted cost and detect repeated input lengths.
    recent_calls: deque[_RecentCall] = field(
        default_factory=lambda: deque(maxlen=_RECENT_WINDOW)
    )

    def __post_init__(self) -> None:
        # Not a dataclass field — excluded from __init__, __eq__, repr.
        if self.advisory_thresholds is not None:
            self.advisory_thresholds = {
                code: dict(overrides)
                for code, overrides in self.advisory_thresholds.items()
            }
        object.__setattr__(self, "_lock", threading.Lock())
        object.__setattr__(self, "_summary_cache", None)
        object.__setattr__(self, "_summary_dirty", True)

    def advisory_threshold(self, code: str, key: str, default: float) -> float:
        """Return a threshold override scoped to this stats object if present."""
        if self.advisory_thresholds:
            scoped = self.advisory_thresholds.get(code, {})
            if key in scoped:
                return float(scoped[key])
        from vetch.config import get_advisory_threshold

        return get_advisory_threshold(code, key, default)

    # Backward-compat shim: ``recent_output_tokens`` is derived from
    # ``recent_calls`` so existing callers keep working.
    @property
    def recent_output_tokens(self) -> list[int]:
        return [c.output_tokens for c in self.recent_calls]

    def update(self, event: Mapping[str, Any]) -> None:
        with self._lock:  # type: ignore[attr-defined]
            self._update_locked(event)
            object.__setattr__(self, "_summary_dirty", True)
        if self.fire_advisory_hooks:
            _fire_advisory_hooks(self)

    def _update_locked(self, event: Mapping[str, Any]) -> None:
        from vetch.schema import (
            event_confidence_class,
            is_carbon_unknown,
            is_unpriced,
            meets_event_min_confidence,
        )

        self.total_requests += 1

        usage = event.get("usage", {}) or {}
        text = usage.get("text", {}) or {}
        in_tok = text.get("input_tokens", 0)
        out_tok = text.get("output_tokens", 0)
        call_cost = event.get("estimated_cost_usd") or 0.0
        visible_chars = event.get("visible_output_chars")
        if visible_chars is None:
            visible_chars = event.get("accumulated_chars")
        if not isinstance(visible_chars, int):
            visible_chars = None
        raw_finish_reason = event.get("finish_reason")
        finish_reason = raw_finish_reason if isinstance(raw_finish_reason, str) else None
        raw_requested_max_tokens = event.get("requested_max_tokens")
        requested_max_tokens = (
            raw_requested_max_tokens
            if isinstance(raw_requested_max_tokens, int)
            and raw_requested_max_tokens > 0
            else None
        )
        is_error = bool(event.get("error"))
        raw_crt = event.get("cache_read_tokens")
        cache_read_tokens = int(raw_crt) if isinstance(raw_crt, int) else 0
        is_stream = bool(event.get("is_stream"))
        complete = bool(event.get("complete", True))

        # Reasoning model detection — lazy import to avoid circular dependency.
        model_name = str(event.get("model") or "")
        is_reasoning_model = False
        has_reasoning_tokens = False
        if model_name:
            try:
                from vetch.calculation import _is_reasoning_compute_model
                is_reasoning_model = _is_reasoning_compute_model(model_name)
            except Exception:
                pass
        reasoning_usage = (usage.get("reasoning") or {}) if isinstance(usage, dict) else {}
        reasoning_tokens = 0
        if isinstance(reasoning_usage, dict):
            reasoning_tokens = int(reasoning_usage.get("output_tokens") or 0)
            has_reasoning_tokens = reasoning_tokens > 0

        self.total_input_tokens += in_tok
        self.total_output_tokens += out_tok
        self.total_reasoning_tokens += reasoning_tokens
        call_energy = event.get("estimated_energy_wh") or 0.0
        call_carbon = event.get("estimated_carbon_g") or 0.0
        self.total_energy_wh += call_energy
        self.total_carbon_g += call_carbon
        self.total_cost_usd += call_cost
        if is_unpriced(event):
            self.unpriced_calls += 1
        if is_carbon_unknown(event):
            self.carbon_unknown_calls += 1

        # Confidence roll-up: floor of registry model_match and calibration_match
        # (see schema.event_confidence_class) so a reused/proxy calibration cannot
        # hide behind an exact registry hit in aggregates.
        conf = event_confidence_class(event)
        self.confidence_counts[conf] += 1
        self.confidence_energy_wh[conf] += call_energy
        self.confidence_cost_usd[conf] += call_cost
        self.confidence_carbon_g[conf] += call_carbon

        # Opt-in floor: surface sub-threshold events without blocking emit.
        try:
            from vetch.config import get_min_match_confidence

            floor = get_min_match_confidence()
        except Exception:
            floor = None
        if floor is not None and not meets_event_min_confidence(event, floor):  # type: ignore[arg-type]
            self.below_min_confidence_count += 1
            self.below_min_confidence_energy_wh += call_energy
            self.below_min_confidence_cost_usd += call_cost
            self.below_min_confidence_carbon_g += call_carbon

        # Energy-completeness roll-up: a "text_only" figure priced a visual call's
        # text portion alone, so track it separately from complete measurements.
        if event.get("energy_completeness") == "text_only":
            self.energy_text_only_wh += call_energy
            self.energy_text_only_count += 1

        # Floor figures of every cause, including an unidentified coefficient
        # axis on a text-only call, which `energy_completeness` cannot see.
        if event.get("energy_estimate_kind") == "lower_bound":
            self.energy_lower_bound_wh += call_energy
            self.energy_lower_bound_count += 1

        cost_in = float(event.get("estimated_cost_input_usd") or 0.0)
        cost_cache_read = float(event.get("estimated_cost_cache_read_usd") or 0.0)
        self.total_effective_input_usd += max(0.0, cost_in - cost_cache_read)
        self.total_billable_input_tokens += max(0, in_tok - cache_read_tokens)

        self._accumulate_capability_fields(event)

        # Water: wrapper emits liters, MCP tools emit ml — accept both.
        # None means unpublished WUE, not zero consumption. Count attributed
        # vs unattributed so a total of 0 mL is distinguishable from no data.
        water_ml_raw = event.get("estimated_water_ml")
        water_l_raw = event.get("estimated_water_l")
        if water_ml_raw is None and water_l_raw is None:
            self.water_unattributed_calls += 1
        else:
            self.water_attributed_calls += 1
            water_ml = float(water_ml_raw or 0.0)
            water_l = float(water_l_raw or 0.0)
            attributed_ml = water_ml + water_l * 1000
            boundary = str(event.get("water_boundary") or "").strip().lower()
            accounting = str(
                event.get("water_accounting_kind") or ""
            ).strip().lower()
            if boundary and accounting:
                definition = f"{boundary}:{accounting}"
                self.water_totals_ml_by_definition[definition] += attributed_ml
            else:
                self.water_unclassified_calls += 1
            self.total_water_ml = (
                next(iter(self.water_totals_ml_by_definition.values()))
                if len(self.water_totals_ml_by_definition) == 1
                and self.water_unclassified_calls == 0
                else None
            )

        # Track for advisory
        if in_tok > 0:
            self.input_token_counts[in_tok] += 1

        # Rolling window for stall / error / stream / cache / reasoning detection
        self.recent_calls.append(
            _RecentCall(
                out_tok,
                in_tok,
                call_cost,
                visible_chars,
                finish_reason,
                requested_max_tokens,
                is_error,
                cache_read_tokens,
                is_stream,
                complete,
                is_reasoning_model,
                has_reasoning_tokens,
                reasoning_tokens,
            ),
        )

        model = event.get("model")
        if model:
            self.models_used.add(model)

    def _capability_cardinality_limit(self) -> int:
        from vetch.config import get_tag_cardinality_limit

        return get_tag_cardinality_limit()

    def _accumulate_capability_fields(self, event: Mapping[str, Any]) -> None:
        limit = self._capability_cardinality_limit()
        warnings_needed = False

        offered = event.get("tools_offered")
        if isinstance(offered, list):
            for ref in offered:
                if not isinstance(ref, dict):
                    continue
                name = ref.get("name")
                if not isinstance(name, str) or not name:
                    continue
                if (
                    len(self.function_tools_offered) >= limit
                    and name not in self.function_tools_offered
                ):
                    warnings_needed = True
                    self._capability_names_bounded = True
                    continue
                self.function_tools_offered.add(name)

        invoked = event.get("tools_invoked")
        if isinstance(invoked, list):
            for ref in invoked:
                if not isinstance(ref, dict):
                    continue
                name = ref.get("name")
                if not isinstance(name, str) or not name:
                    continue
                if (
                    len(self.function_tools_invoked) >= limit
                    and name not in self.function_tools_invoked
                ):
                    warnings_needed = True
                    self._capability_names_bounded = True
                    continue
                self.function_tools_invoked.add(name)

        raw_count = event.get("tool_call_count")
        if isinstance(raw_count, int) and raw_count > 0:
            self.tool_call_events += 1

        caps = event.get("capabilities_invoked")
        if isinstance(caps, list):
            for ref in caps:
                if not isinstance(ref, dict):
                    continue
                kind = ref.get("kind")
                name = ref.get("name")
                if not isinstance(kind, str) or not isinstance(name, str):
                    continue
                key = (kind, name)
                if len(self.capabilities_invoked) >= limit and key not in self.capabilities_invoked:
                    warnings_needed = True
                    self._capability_names_bounded = True
                    continue
                self.capabilities_invoked.add(key)
                cap_key = f"{kind}:{name}"
                self.capability_invocation_counts[cap_key] += 1

        schema_tokens = event.get("tool_schema_tokens")
        if isinstance(schema_tokens, dict):
            for name, tokens in schema_tokens.items():
                if not isinstance(name, str):
                    continue
                if name not in self.tool_schema_tokens and isinstance(tokens, int):
                    self.tool_schema_tokens[name] = tokens

        # Only attribute a dead-tool retransmit when we actually know what was
        # invoked. If tools_invoked is unknown (None — e.g. a manual capture()
        # that passed offered tools but not invoked), we cannot tell which
        # offered tools went uncalled, so skip rather than count them all as
        # dead (which would overstate wasted-schema cost on partial captures).
        if isinstance(offered, list) and offered and isinstance(invoked, list):
            offered_names: set[str] = set()
            for ref in offered:
                if not isinstance(ref, dict):
                    continue
                name = ref.get("name")
                if isinstance(name, str) and name:
                    offered_names.add(name)
            # Bound this set by the same cardinality limit as
            # function_tools_offered. Without the cap it grows without limit
            # (the DoS vector the sibling set's cap exists to prevent), and it
            # would diverge from function_tools_offered so that never-called
            # tools could be reported that were never admitted as offered.
            known = self.function_tools_offered_when_invocation_known
            for name in offered_names:
                if len(known) >= limit and name not in known:
                    warnings_needed = True
                    self._capability_names_bounded = True
                    continue
                known.add(name)
            invoked_names: set[str] = set()
            for ref in invoked:
                if not isinstance(ref, dict):
                    continue
                name = ref.get("name")
                if isinstance(name, str) and name:
                    invoked_names.add(name)
            if offered_names - invoked_names:
                self.dead_tool_offer_requests += 1

        if warnings_needed and not getattr(self, "_capability_bound_warned", False):
            object.__setattr__(self, "_capability_bound_warned", True)

    def _capability_summary(self) -> dict[str, Any]:
        from vetch.capabilities import get_expected_capabilities

        # Intersect with function_tools_offered so a never-called tool is always
        # one we actually tracked as offered. The two sets are capped
        # independently, so without this a name admitted to one but not the
        # other could otherwise leak into the summary.
        never_called = sorted(
            (self.function_tools_offered_when_invocation_known - self.function_tools_invoked)
            & self.function_tools_offered
        )
        wasted_tokens_per_request = sum(
            self.tool_schema_tokens.get(name, 0) for name in never_called
        )
        if self.total_billable_input_tokens > 0:
            session_input_rate = (
                self.total_effective_input_usd / self.total_billable_input_tokens
            )
            wasted_cost_per_request = wasted_tokens_per_request * session_input_rate
        else:
            wasted_cost_per_request = 0.0

        retransmit_count = self.dead_tool_offer_requests
        wasted_cost_session = wasted_cost_per_request * retransmit_count
        wasted_tokens_session = wasted_tokens_per_request * retransmit_count

        expected = (
            list(self.expected_capabilities)
            if self.expected_capabilities is not None
            else get_expected_capabilities()
        )
        invoked_keys = {f"{k}:{n}" for k, n in self.capabilities_invoked}
        declared_silent = sorted(
            cap for cap in expected if cap not in invoked_keys
        )

        tool_call_event_rate = (
            self.tool_call_events / self.total_requests if self.total_requests else 0.0
        )

        result: dict[str, Any] = {
            "function_tools_never_called": never_called,
            "wasted_tool_schema_tokens_per_request": wasted_tokens_per_request,
            "wasted_tool_schema_tokens": wasted_tokens_session,
            "wasted_tool_schema_session_tokens": wasted_tokens_session,
            "wasted_tool_schema_cost_per_request_usd": round(wasted_cost_per_request, 6),
            "wasted_tool_schema_session_cost_usd": round(wasted_cost_session, 6),
            "wasted_tool_schema_cost_usd": round(wasted_cost_session, 6),
            "dead_tool_offer_request_count": retransmit_count,
            "declared_capabilities_silent": declared_silent,
            "capability_invocation_counts": dict(self.capability_invocation_counts),
            "tool_call_event_rate": round(tool_call_event_rate, 4),
        }
        if self.total_billable_input_tokens == 0 and wasted_tokens_per_request > 0:
            result["wasted_tool_schema_cost_note"] = (
                "fully_cached_session: billable_input_tokens=0, session cost reported as $0"
            )
        if self._capability_names_bounded:
            result["capability_cardinality_bounded"] = True
        return result

    def _confidence_summary(self) -> dict[str, Any]:
        """Roll up match confidence and energy completeness across the session.

        Reports per-class counts and summed energy/cost/carbon, plus the fraction
        of total energy and cost that derives from high-confidence resolutions
        (exact or curated) versus proxies. A consumer uses ``high_confidence_*``
        to judge whether an aggregate is fit to report, and the ``text_only_*``
        fields to see how much of the energy total is a partial measurement.
        """
        classes = ("exact", "curated", "proxy", "none")
        by_class = {
            cls: {
                "count": self.confidence_counts.get(cls, 0),
                "energy_wh": round(self.confidence_energy_wh.get(cls, 0.0), 6),
                "cost_usd": round(self.confidence_cost_usd.get(cls, 0.0), 6),
                "carbon_g": round(self.confidence_carbon_g.get(cls, 0.0), 6),
            }
            for cls in classes
        }
        high_energy = self.confidence_energy_wh.get("exact", 0.0) + self.confidence_energy_wh.get(
            "curated", 0.0
        )
        high_cost = self.confidence_cost_usd.get("exact", 0.0) + self.confidence_cost_usd.get(
            "curated", 0.0
        )
        total_energy = sum(self.confidence_energy_wh.values())
        total_cost = sum(self.confidence_cost_usd.values())
        try:
            from vetch.config import get_min_match_confidence

            floor = get_min_match_confidence()
        except Exception:
            floor = None
        return {
            "by_class": by_class,
            "high_confidence_energy_fraction": (
                round(high_energy / total_energy, 4) if total_energy > 0 else None
            ),
            "high_confidence_cost_fraction": (
                round(high_cost / total_cost, 4) if total_cost > 0 else None
            ),
            "energy_text_only_wh": round(self.energy_text_only_wh, 6),
            "energy_text_only_count": self.energy_text_only_count,
            "energy_text_only_fraction": (
                round(self.energy_text_only_wh / self.total_energy_wh, 4)
                if self.total_energy_wh > 0
                else None
            ),
            "energy_lower_bound_wh": round(self.energy_lower_bound_wh, 6),
            "energy_lower_bound_count": self.energy_lower_bound_count,
            "energy_lower_bound_fraction": (
                round(self.energy_lower_bound_wh / self.total_energy_wh, 4)
                if self.total_energy_wh > 0
                else None
            ),
            "min_match_confidence": floor,
            "below_min_confidence_count": self.below_min_confidence_count,
            "below_min_confidence_energy_wh": round(self.below_min_confidence_energy_wh, 6),
            "below_min_confidence_cost_usd": round(self.below_min_confidence_cost_usd, 6),
            "below_min_confidence_carbon_g": round(self.below_min_confidence_carbon_g, 6),
        }

    def summary(self) -> dict[str, Any]:
        with self._lock:  # type: ignore[attr-defined]
            if not self._summary_dirty and self._summary_cache is not None:  # type: ignore[attr-defined]
                return dict(self._summary_cache)  # type: ignore[attr-defined]
            result = self._compute_summary()
            object.__setattr__(self, "_summary_cache", result)
            object.__setattr__(self, "_summary_dirty", False)
        return dict(result)

    def _compute_summary(self) -> dict[str, Any]:
        # If output is 0 but input exists, ratio is effectively infinite (input)
        generated = self.total_output_tokens + self.total_reasoning_tokens
        if generated == 0:
            ratio = float(self.total_input_tokens) if self.total_input_tokens > 0 else 0.0
        else:
            ratio = self.total_input_tokens / generated

        # Stall detection metrics — snapshot the deque under the lock to avoid
        # RuntimeError from concurrent mutation during iteration.
        recent = list(self.recent_calls)
        window_size = len(recent)
        out_tokens = [c.output_tokens for c in recent]
        recent_avg = sum(out_tokens) / window_size if window_size else 0.0
        if window_size and recent_avg > 0:
            output_variance = sum((tokens - recent_avg) ** 2 for tokens in out_tokens)
            recent_output_cv = sqrt(output_variance / window_size) / recent_avg
        else:
            recent_output_cv = 0.0
        stall_low_output_threshold = int(
            self.advisory_threshold(
                "STALL-001",
                "low_output_threshold",
                STALL_LOW_OUTPUT_THRESHOLD,
            )
        )
        recent_low_count = sum(
            1 for c in recent if c.generated_tokens <= stall_low_output_threshold
        )
        recent_low_fraction = recent_low_count / window_size if window_size else 0.0

        # Wasted cost: sum of per-call costs for low-output calls only
        stalled_cost = sum(
            c.cost_usd for c in recent
            if c.generated_tokens <= stall_low_output_threshold
        )

        # Repeated input length: the fraction of recent calls sharing the most
        # common input token count. It is a sign of a repeated request shape,
        # not a measure of similar content: Vetch never compares prompts.
        in_tokens = [c.input_tokens for c in recent if c.input_tokens > 0]
        input_counts: dict[int, int] = defaultdict(int)
        for tokens in in_tokens:
            input_counts[tokens] += 1

        max_same_input = max(input_counts.values()) if input_counts else 0
        repeated_input_length = max_same_input / window_size if window_size else 0.0

        if len(in_tokens) >= 2:
            transitions = zip(in_tokens, in_tokens[1:], strict=False)
            increases = sum(1 for before, after in transitions if after > before)
            input_increase_fraction = increases / (len(in_tokens) - 1)
            edge = min(3, len(in_tokens))
            first_avg = sum(in_tokens[:edge]) / edge
            last_avg = sum(in_tokens[-edge:]) / edge
            input_growth_ratio = last_avg / first_avg if first_avg > 0 else 0.0
            input_growth_tokens = last_avg - first_avg
        else:
            input_increase_fraction = 0.0
            input_growth_ratio = 0.0
            input_growth_tokens = 0.0

        calls_with_visible_counts = [
            c for c in recent if c.visible_output_chars is not None
        ]
        empty_visible_output_count = sum(
            1 for c in calls_with_visible_counts
            if (
                c.generated_tokens >= EMPTY_VISIBLE_OUTPUT_TOKEN_THRESHOLD
                and (c.visible_output_chars or 0) <= 2
                and c.finish_reason not in {"tool_calls", "tool_use"}
            )
        )
        visible_count_window = len(calls_with_visible_counts)
        empty_visible_output_fraction = (
            empty_visible_output_count / visible_count_window
            if visible_count_window
            else 0.0
        )
        calls_with_requested_caps = [
            c for c in recent if c.requested_max_tokens is not None
        ]
        output_cap_hit_count = sum(
            1 for c in calls_with_requested_caps
            if c.generated_tokens >= (c.requested_max_tokens or 0)
        )
        output_cap_window = len(calls_with_requested_caps)
        output_cap_hit_fraction = (
            output_cap_hit_count / output_cap_window
            if output_cap_window
            else 0.0
        )

        # Truncation via finish_reason: provider-reported max_tokens hits.
        # Complements output_cap_hit_count (which requires requested_max_tokens
        # to be set); this works even when the user didn't set an explicit cap.
        max_tokens_finish_count = sum(
            1 for c in recent if c.finish_reason in {"max_tokens", "length"}
        )
        max_tokens_finish_fraction = (
            max_tokens_finish_count / window_size if window_size else 0.0
        )

        return {
            "total_requests": self.total_requests,
            "total_input_tokens": self.total_input_tokens,
            "total_output_tokens": self.total_output_tokens,
            "total_reasoning_tokens": self.total_reasoning_tokens,
            "unpriced_calls": self.unpriced_calls,
            "carbon_unknown_calls": self.carbon_unknown_calls,
            "total_water_ml": self.total_water_ml,
            "water_attributed_calls": self.water_attributed_calls,
            "water_unattributed_calls": self.water_unattributed_calls,
            "water_unclassified_calls": self.water_unclassified_calls,
            "water_totals_ml_by_definition": dict(
                self.water_totals_ml_by_definition
            ),
            "average_input_output_ratio": ratio,
            "confidence": self._confidence_summary(),
            **self._capability_summary(),
            "recent_avg_output_tokens": recent_avg,
            "recent_avg_generated_tokens": (
                sum(c.generated_tokens for c in recent) / window_size if window_size else 0.0
            ),
            "recent_output_token_cv": round(recent_output_cv, 4),
            "recent_low_output_threshold": stall_low_output_threshold,
            "recent_low_output_count": recent_low_count,
            "recent_low_output_fraction": recent_low_fraction,
            "recent_window_size": window_size,
            "recent_stalled_cost_usd": round(stalled_cost, 4),
            "recent_repeated_input_length": round(repeated_input_length, 4),
            # Deprecated in 0.13.1: the same value under its old name.
            "recent_input_similarity": round(repeated_input_length, 4),
            "recent_input_growth_ratio": round(input_growth_ratio, 4),
            "recent_input_increase_fraction": round(input_increase_fraction, 4),
            "recent_input_growth_tokens": round(input_growth_tokens, 2),
            "recent_empty_visible_output_count": empty_visible_output_count,
            "recent_empty_visible_output_fraction": round(
                empty_visible_output_fraction, 4,
            ),
            "recent_visible_output_count_window": visible_count_window,
            "recent_output_cap_hit_count": output_cap_hit_count,
            "recent_output_cap_hit_fraction": round(output_cap_hit_fraction, 4),
            "recent_output_cap_count_window": output_cap_window,
            "recent_max_tokens_finish_count": max_tokens_finish_count,
            "recent_max_tokens_finish_fraction": round(max_tokens_finish_fraction, 4),
            "recent_error_count": sum(1 for c in recent if c.error),
            "recent_error_fraction": round(
                sum(1 for c in recent if c.error) / window_size if window_size else 0.0,
                4,
            ),
            "recent_consecutive_errors": _count_trailing_errors(recent),
            # Cache miss detection: calls where no cache tokens were read
            "recent_cache_miss_count": sum(1 for c in recent if c.cache_read_tokens == 0),
            "recent_cache_miss_fraction": round(
                sum(1 for c in recent if c.cache_read_tokens == 0) / window_size
                if window_size else 0.0,
                4,
            ),
            # Incomplete stream detection
            "recent_stream_count": sum(1 for c in recent if c.is_stream),
            "recent_stream_incomplete_count": sum(
                1 for c in recent if c.is_stream and not c.complete
            ),
            # Reasoning model with no reasoning tokens
            "recent_reasoning_model_count": sum(1 for c in recent if c.is_reasoning_model),
            "recent_reasoning_missing_count": sum(
                1 for c in recent
                if c.is_reasoning_model and not c.has_reasoning_tokens and c.output_tokens > 20
            ),
        }


# Global singleton — appropriate for single-process CLI / SDK usage.
# For multi-user contexts, use ``vetch.Session`` which carries its own
# ``SessionStats`` instance.
_session_stats = SessionStats(fire_advisory_hooks=True)

# Advisory push hooks — called after every update() on the global singleton.
# Receive a non-empty list of Advisory objects (from vetch.advisory). Hooks are
# polled every _ADVISORY_HOOK_INTERVAL calls to avoid computing advisories on
# every single inference.
_advisory_hooks: list[Callable[..., None]] = []
_advisory_hooks_lock = threading.Lock()
_ADVISORY_HOOK_INTERVAL = 10


def _fire_advisory_hooks(stats: SessionStats) -> None:
    with _advisory_hooks_lock:
        hooks = list(_advisory_hooks)
    if not hooks or stats.total_requests % _ADVISORY_HOOK_INTERVAL != 0:
        return
    try:
        from vetch.advisory import generate_advisories  # lazy — avoids circular import
        advisories = generate_advisories(stats)
        if not advisories:
            return
        for hook in hooks:
            hook(advisories)
    except Exception:
        pass  # hooks must never crash the calling thread


def on_advisory(callback: Callable[..., None]) -> Callable[..., None]:
    """Register a callback invoked when advisories fire in auto-instrumented mode.

    The callback receives a list of ``Advisory`` namedtuples. It is called every
    ``_ADVISORY_HOOK_INTERVAL`` updates on the global singleton (not per-call).
    For ``Session``-scoped stats, call ``generate_advisories(session.stats)``
    directly.

    Example::

        @vetch.on_advisory
        def handle(advisories):
            for adv in advisories:
                logging.warning("[%s] %s", adv.code, adv.title)
    """
    with _advisory_hooks_lock:
        _advisory_hooks.append(callback)
    return callback  # allow use as a decorator


def _reset_advisory_hooks() -> None:
    """Clear registered advisory hooks. Test-only."""
    with _advisory_hooks_lock:
        _advisory_hooks.clear()


def get_session_stats() -> SessionStats:
    from vetch._streams import drain_abandoned_streams

    drain_abandoned_streams()
    return _session_stats


def _reset_session_stats() -> None:
    """Reset the global singleton. Test-only."""
    global _session_stats
    _session_stats = SessionStats(fire_advisory_hooks=True)
    _reset_advisory_hooks()


def track_session_event(event: dict[str, Any]) -> None:
    """Update global session stats."""
    _session_stats.update(event)


# ---------------------------------------------------------------------------
# Confidence-aware reporting helpers (v0.10.x)
#
# These operate on a list of already-emitted events, for the reporting/audit
# path where figures leave the building. They are separate from the always-on
# SessionStats roll-up so a consumer can enforce a floor at the moment of
# aggregation without changing how inference is metered (fail-open is preserved:
# nothing here runs during a live call).
# ---------------------------------------------------------------------------


def rollup_confidence_from_events(events: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Aggregate match confidence and energy completeness over a list of events.

    Same shape as the ``confidence`` block of :meth:`SessionStats.summary`, but
    computed from events a consumer already holds (e.g. queried from storage),
    so a report can state what fraction of a total derives from exact/curated
    resolutions versus proxies without replaying them through a live session.
    """
    stats = SessionStats(fire_advisory_hooks=False)
    for event in events:
        stats.update(event)
    return stats._confidence_summary()


def filter_events_by_confidence(
    events: Sequence[Mapping[str, Any]],
    min_confidence: str | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Split events into those meeting a confidence floor and those quarantined.

    Args:
        events: Emitted inference events.
        min_confidence: Minimum confidence class (``"exact"``/``"curated"``/
            ``"proxy"``). ``None`` reads the configured floor
            (:func:`vetch.config.get_min_match_confidence`); if that is also
            unset, no floor applies and everything is included.

    Returns:
        ``(included, quarantined)`` — the quarantined list holds records below
        the floor, kept out of the aggregate rather than silently mixed in.
    """
    from vetch.schema import meets_event_min_confidence

    if min_confidence is None:
        from vetch.config import get_min_match_confidence

        min_confidence = get_min_match_confidence()

    if not min_confidence:
        return [dict(e) for e in events], []

    included: list[dict[str, Any]] = []
    quarantined: list[dict[str, Any]] = []
    for event in events:
        ok = meets_event_min_confidence(event, min_confidence)  # type: ignore[arg-type]
        (included if ok else quarantined).append(dict(event))
    return included, quarantined


def require_confidence(
    events: Sequence[Mapping[str, Any]],
    min_confidence: str | None = None,
) -> list[dict[str, Any]]:
    """Return ``events`` unchanged, or fail loudly if any is below the floor.

    Strict-mode gate for a compliance/reporting context: rather than quarantining
    silently, raise so a below-floor record cannot flow into an audited figure
    unnoticed.

    Raises:
        ConfidenceError: If any event resolves below ``min_confidence`` (or the
            configured floor when ``min_confidence`` is None). The exception lists
            the offending models. If no floor is configured, nothing is enforced.
    """
    included, quarantined = filter_events_by_confidence(events, min_confidence)
    if quarantined:
        from vetch.exceptions import ConfidenceError

        floor = min_confidence
        if floor is None:
            from vetch.config import get_min_match_confidence

            floor = get_min_match_confidence()
        offenders = sorted(
            {str(e.get("model", "unknown")) for e in quarantined}
        )
        raise ConfidenceError(
            f"{len(quarantined)} event(s) below required match confidence "
            f"'{floor}': {offenders}. Resolve the models or lower the floor.",
            min_confidence=floor,
        )
    return included
