"""LlamaIndex integration for Vetch tracking.

This module provides a native LlamaIndex callback handler that automatically
tracks energy, carbon, water, and cost for all LLM calls in LlamaIndex pipelines.

Usage::

    from vetch.integrations.llamaindex import VetchCallbackHandler
    from llama_index.core import Settings

    handler = VetchCallbackHandler(region="us-east-1", tags={"agent": "researcher"})
    Settings.callback_manager.add_handler(handler)

    # All LLM calls in LlamaIndex will now be tracked
"""

from __future__ import annotations

import importlib
import logging
from collections import deque
from typing import TYPE_CHECKING, Any, cast

from vetch._instrumentation import CallCounter, counter_for_run
from vetch._security import describe_error
from vetch.schema import is_carbon_unknown, is_unpriced

if TYPE_CHECKING:
    from llama_index.core.callbacks.schema import CBEventType  # type: ignore[import-not-found]

logger = logging.getLogger(__name__)


class _CallbackHandlerFallback:
    """What the handler needs from LlamaIndex's base class, when it is absent."""

    def __init__(self, event_starts_to_ignore: Any, event_ends_to_ignore: Any) -> None:
        self.event_starts_to_ignore = tuple(event_starts_to_ignore)
        self.event_ends_to_ignore = tuple(event_ends_to_ignore)


def _resolve_base() -> type[_CallbackHandlerFallback]:
    """LlamaIndex's ``BaseCallbackHandler``: its CallbackManager reads its attributes."""
    try:
        module = importlib.import_module("llama_index.core.callbacks.base_handler")
    except ImportError:
        return _CallbackHandlerFallback
    return cast(type[_CallbackHandlerFallback], module.BaseCallbackHandler)


if TYPE_CHECKING:
    _CallbackHandlerBase = _CallbackHandlerFallback
else:
    _CallbackHandlerBase = _resolve_base()


def _field(obj: Any, name: str) -> Any:
    """Read ``name`` from a response object or from the dict some integrations keep."""
    if obj is None:
        return None
    if isinstance(obj, dict):
        return obj.get(name)
    return getattr(obj, name, None)


def _count(value: Any) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) and value >= 0 else None


def _usage_from_raw(raw: Any) -> dict[str, Any] | None:
    """Model, token counts and cache counts from a provider response.

    OpenAI-style usage counts cached tokens inside ``prompt_tokens``; Anthropic-style
    usage reports them apart from ``input_tokens``. Vetch's provider label follows
    the convention, because the cost maths depends on it.
    """
    usage = _field(raw, "usage")
    if usage is None:
        usage = _field(_field(raw, "additional_kwargs"), "usage")
    if usage is None:
        return None
    model = _field(raw, "model")
    prompt, completion = _count(_field(usage, "prompt_tokens")), _count(
        _field(usage, "completion_tokens")
    )
    if prompt is not None or completion is not None:
        cached = _count(_field(_field(usage, "prompt_tokens_details"), "cached_tokens"))
        provider = "google_genai" if "gemini" in str(model).lower() else "openai"
        return {
            "model": model,
            "provider": provider,
            "input_tokens": prompt or 0,
            "output_tokens": completion or 0,
            "cache_read_tokens": cached,
            "cache_creation_tokens": None,
        }
    inp, out = _count(_field(usage, "input_tokens")), _count(_field(usage, "output_tokens"))
    if inp is not None or out is not None:
        return {
            "model": model,
            "provider": "anthropic",
            "input_tokens": inp or 0,
            "output_tokens": out or 0,
            "cache_read_tokens": _count(_field(usage, "cache_read_input_tokens")),
            "cache_creation_tokens": _count(_field(usage, "cache_creation_input_tokens")),
        }
    return None


class VetchCallbackHandler(_CallbackHandlerBase):
    """LlamaIndex callback handler for Vetch energy/carbon tracking.

    Integrates with LlamaIndex's callback system to automatically track
    all LLM calls in query engines, agents, and custom pipelines.

    With ``vetch.instrument()``, or inside ``vetch.wrap()``, Vetch already records
    calls to the OpenAI, Anthropic and Google SDKs. The handler then leaves those
    calls alone, so each call gets one event, and its totals cover only the calls
    it recorded itself.

    Attributes:
        total_cost: Cumulative cost across all LLM calls (USD)
        total_energy_wh: Cumulative energy across all LLM calls (Wh)
        total_carbon_g: Cumulative carbon across all LLM calls (gCO2e)
        call_count: Number of LLM calls tracked
    """

    def __init__(
        self,
        region: str | None = None,
        tags: dict[str, str] | None = None,
        session_id: str | None = None,
    ) -> None:
        """Initialize VetchCallbackHandler.

        Args:
            region: Grid region for carbon calculations (e.g., "us-east-1")
            tags: Default tags to add to all events
            session_id: Optional session ID for grouping related calls
        """
        super().__init__(event_starts_to_ignore=[], event_ends_to_ignore=[])
        self.region = region
        self.tags = tags or {}
        self.session_id = session_id

        # Aggregated metrics
        self.total_cost: float = 0.0
        self.total_energy_wh: float = 0.0
        self.total_carbon_g: float = 0.0
        # Calls the cost or carbon total leaves out because the figure is unknown.
        self.unpriced_calls: int = 0
        self.carbon_unknown_calls: int = 0
        self.total_water_l: float | None = None
        self.water_attributed_calls: int = 0
        self.water_unattributed_calls: int = 0
        self.water_unclassified_calls: int = 0
        self.water_totals_l_by_definition: dict[str, float] = {}
        self.call_count: int = 0

        # Track individual events for detailed analysis
        self.events: deque[dict[str, Any]] = deque(maxlen=1000)  # Bounded to prevent OOM
        # Per LLM event: the call counter and its value when the event started.
        self._recorded_at_start: dict[str, tuple[CallCounter, int]] = {}

        # Try to import vetch (fail gracefully if not installed)
        try:
            from vetch import wrap

            self._wrap = wrap
            self._vetch_available = True
        except ImportError:
            logger.warning("Vetch not installed. VetchCallbackHandler will not track metrics.")
            self._vetch_available = False

    @staticmethod
    def _is_llm(event_type: Any) -> bool:
        try:
            from llama_index.core.callbacks.schema import CBEventType
        except ImportError:
            return False
        return bool(event_type == CBEventType.LLM)

    def on_event_start(
        self,
        event_type: CBEventType,
        payload: dict[str, Any] | None = None,
        event_id: str = "",
        parent_id: str = "",
        **kwargs: Any,
    ) -> str:
        """Note how many calls Vetch had recorded when an LLM event starts."""
        if self._is_llm(event_type):
            counter = counter_for_run()
            counter.open_runs += 1
            self._recorded_at_start[event_id] = (counter, counter.calls)
        return event_id

    def _recorded_by_vetch(self, event_id: str) -> bool:
        started = self._recorded_at_start.pop(event_id, None)
        if started is None:
            return False
        counter, calls_at_start = started
        counter.open_runs -= 1
        return counter.calls > calls_at_start

    def on_event_end(
        self,
        event_type: CBEventType,
        payload: dict[str, Any] | None = None,
        event_id: str = "",
        **kwargs: Any,
    ) -> None:
        """Record an LLM call from its usage metadata, unless Vetch already has."""
        if not self._is_llm(event_type):
            return
        if self._recorded_by_vetch(event_id) or not self._vetch_available or not payload:
            return

        try:
            from llama_index.core.callbacks.schema import EventPayload

            response = payload.get(EventPayload.RESPONSE)
            if response is None:
                return
            found = _usage_from_raw(getattr(response, "raw", None)) or _usage_from_raw(response)
            if found is None:
                logger.debug("No usage metadata in LlamaIndex response, skipping Vetch tracking")
                return

            with self._wrap(region=self.region, tags=self.tags, emit=True) as ctx:
                from vetch.context import get_active_context

                active_ctx = get_active_context()
                if active_ctx:
                    inp, out = found["input_tokens"], found["output_tokens"]
                    active_ctx.capture(
                        model=found["model"] or "unknown",
                        provider=found["provider"],
                        usage={  # type: ignore[arg-type]
                            "text": {
                                "input_tokens": inp,
                                "output_tokens": out,
                                "total_tokens": inp + out,
                            }
                        },
                        cache_read_tokens=found["cache_read_tokens"],
                        cache_creation_tokens=found["cache_creation_tokens"],
                        is_stream=False,
                        complete=True,
                    )

            # Aggregate metrics
            if ctx.event:
                self.total_cost += ctx.event.get("estimated_cost_usd", 0) or 0
                self.total_energy_wh += ctx.event.get("estimated_energy_wh", 0) or 0
                self.total_carbon_g += ctx.event.get("estimated_carbon_g", 0) or 0
                if is_unpriced(ctx.event):
                    self.unpriced_calls += 1
                if is_carbon_unknown(ctx.event):
                    self.carbon_unknown_calls += 1
                water_l = ctx.event.get("estimated_water_l")
                if water_l is None:
                    self.water_unattributed_calls += 1
                else:
                    self.water_attributed_calls += 1
                    boundary = str(ctx.event.get("water_boundary") or "").strip().lower()
                    accounting = str(
                        ctx.event.get("water_accounting_kind") or ""
                    ).strip().lower()
                    if boundary and accounting:
                        definition = f"{boundary}:{accounting}"
                        self.water_totals_l_by_definition[definition] = (
                            self.water_totals_l_by_definition.get(definition, 0.0)
                            + water_l
                        )
                    else:
                        self.water_unclassified_calls += 1
                    self.total_water_l = (
                        next(iter(self.water_totals_l_by_definition.values()))
                        if len(self.water_totals_l_by_definition) == 1
                        and self.water_unclassified_calls == 0
                        else None
                    )
                self.call_count += 1
                self.events.append(dict(ctx.event))

        except Exception as e:
            logger.debug(f"Vetch tracking failed for LlamaIndex call: {describe_error(e)}")

    def start_trace(self, trace_id: str | None = None) -> None:
        """Start a new trace (no-op for compatibility)."""
        pass

    def end_trace(
        self,
        trace_id: str | None = None,
        trace_map: dict[str, list[str]] | None = None,
    ) -> None:
        """End a trace (no-op for compatibility)."""
        pass

    def reset(self) -> None:
        """Reset aggregated metrics.

        Useful for tracking metrics across multiple queries/chains.
        """
        self.total_cost = 0.0
        self.total_energy_wh = 0.0
        self.total_carbon_g = 0.0
        self.unpriced_calls = 0
        self.carbon_unknown_calls = 0
        self.total_water_l = None
        self.water_attributed_calls = 0
        self.water_unattributed_calls = 0
        self.water_unclassified_calls = 0
        self.water_totals_l_by_definition = {}
        self.call_count = 0
        self.events = deque(maxlen=1000)
        self._recorded_at_start.clear()

    def get_summary(self) -> dict[str, Any]:
        """Get summary of aggregated metrics.

        Returns:
            Dict with total_cost, total_energy_wh, total_carbon_g, call_count
        """
        return {
            "total_cost_usd": self.total_cost,
            "total_energy_wh": self.total_energy_wh,
            "total_carbon_g": self.total_carbon_g,
            "unpriced_calls": self.unpriced_calls,
            "carbon_unknown_calls": self.carbon_unknown_calls,
            "total_water_l": self.total_water_l,
            "water_attributed_calls": self.water_attributed_calls,
            "water_unattributed_calls": self.water_unattributed_calls,
            "water_unclassified_calls": self.water_unclassified_calls,
            "water_totals_l_by_definition": dict(
                self.water_totals_l_by_definition
            ),
            "call_count": self.call_count,
            # Over the calls with a known price, which are the ones in total_cost.
            "avg_cost_per_call": (
                self.total_cost / (self.call_count - self.unpriced_calls)
                if self.call_count > self.unpriced_calls
                else 0
            ),
            "avg_energy_per_call": (
                self.total_energy_wh / self.call_count if self.call_count > 0 else 0
            ),
        }
