"""LangChain integration for Vetch tracking.

This module provides a native LangChain callback handler that automatically
tracks energy, carbon, water, and cost for all LLM calls in LangChain pipelines.

Usage::

    from vetch.integrations.langchain import VetchCallbackHandler
    from langchain.llms import OpenAI

    handler = VetchCallbackHandler(region="us-east-1", tags={"agent": "researcher"})
    llm = OpenAI(callbacks=[handler])
    response = llm("What is the capital of France?")

    # Access aggregated metrics
    print(f"Total cost: ${handler.total_cost}")
    print(f"Total energy: {handler.total_energy_wh} Wh")
"""

from __future__ import annotations

import logging
from collections import deque
from typing import TYPE_CHECKING, Any, Protocol

from vetch._instrumentation import CallCounter, counter_for_run
from vetch._security import describe_error
from vetch.integrations._langchain_base import (
    BaseCallbackHandlerFallback,
    resolve_callback_handler_base,
)
from vetch.schema import CapabilityRef, is_carbon_unknown, is_unpriced

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    _CallbackHandlerBase = BaseCallbackHandlerFallback
else:
    _CallbackHandlerBase = resolve_callback_handler_base()


class _LLMResultLike(Protocol):
    """Subset of LangChain ``LLMResult`` used by :class:`VetchCallbackHandler`."""

    llm_output: dict[str, Any] | None
    generations: list[list[Any]]


class VetchCallbackHandler(_CallbackHandlerBase):
    """LangChain callback handler for Vetch energy/carbon tracking.

    Integrates with LangChain's callback system to automatically track
    all LLM calls in chains, agents, and LCEL pipelines.

    With ``vetch.instrument()``, or inside ``vetch.wrap()``, Vetch already records
    calls to the OpenAI, Anthropic and Google SDKs. The handler then leaves those
    calls alone, so each call gets one event, and its totals cover only the calls
    it recorded itself.

    Note:
        This handler wraps an already-completed LLM call, so ``latency_ms`` on
        events it emits reflects the wrap block (~0 ms), not the real LLM call.
        Treat latency from handler-emitted events as not meaningful.

    Attributes:
        total_cost: Cumulative cost across all LLM calls (USD)
        total_energy_wh: Cumulative energy across all LLM calls (Wh)
        total_carbon_g: Cumulative carbon across all LLM calls (gCO2e)
        call_count: Number of LLM calls tracked
    """

    # In async runs LangChain would call a sync handler in a copy of the context,
    # where the call counter set at the start of a run is invisible to the call.
    run_inline = True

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
        self._pending_tools_by_run: dict[str, list[CapabilityRef]] = {}
        self._pending_schema_tokens_by_run: dict[str, dict[str, int]] = {}
        # Per run: the call counter and its value when the run started.
        self._recorded_at_start: dict[str, tuple[CallCounter, int]] = {}

        # Try to import vetch (fail gracefully if not installed)
        try:
            from vetch import wrap

            self._wrap = wrap
            self._vetch_available = True
        except ImportError:
            logger.warning("Vetch not installed. VetchCallbackHandler will not track metrics.")
            self._vetch_available = False

    def _stash_tools_offered(self, **kwargs: Any) -> None:
        """Record offered tools from LangChain start callbacks (keyed by run_id)."""
        run_id = kwargs.get("run_id")
        if run_id is None:
            return
        counter = counter_for_run()
        counter.open_runs += 1
        self._recorded_at_start[str(run_id)] = (counter, counter.calls)
        try:
            from vetch.capabilities import extract_langchain_tools_offered

            inv = kwargs.get("invocation_params") or {}
            offered, schema_tokens = extract_langchain_tools_offered(inv)
            key = str(run_id)
            if offered is not None:
                self._pending_tools_by_run[key] = offered
            if schema_tokens is not None:
                self._pending_schema_tokens_by_run[key] = schema_tokens
        except Exception as exc:
            logger.debug("LangChain tools_offered stash failed: %s", describe_error(exc))

    def _pop_pending_tools(
        self, **kwargs: Any
    ) -> tuple[list[CapabilityRef] | None, dict[str, int] | None]:
        run_id = kwargs.get("run_id")
        if run_id is None:
            return None, None
        key = str(run_id)
        offered = self._pending_tools_by_run.pop(key, None)
        schema_tokens = self._pending_schema_tokens_by_run.pop(key, None)
        return offered, schema_tokens

    def on_chat_model_start(
        self,
        serialized: dict[str, Any],
        messages: list[list[Any]],
        **kwargs: Any,
    ) -> None:
        """Capture tools bound for chat-model calls before the response arrives."""
        self._stash_tools_offered(**kwargs)

    def on_llm_start(
        self,
        serialized: dict[str, Any],
        prompts: list[str],
        **kwargs: Any,
    ) -> None:
        """Capture tools bound for legacy LLM calls before the response arrives."""
        self._stash_tools_offered(**kwargs)

    def _finish_run(self, **kwargs: Any) -> bool:
        """Close a run. True if Vetch recorded its SDK call itself."""
        started = self._recorded_at_start.pop(str(kwargs.get("run_id")), None)
        if started is None:
            return False
        counter, calls_at_start = started
        counter.open_runs -= 1
        return counter.calls > calls_at_start

    @staticmethod
    def _um_get(um: Any, key: str) -> int:
        """Read a usage_metadata field whether it is a dict or an object.

        Never raises: returns 0 for anything non-numeric (e.g. test doubles).
        """
        try:
            val = um.get(key, 0) if hasattr(um, "get") else getattr(um, key, 0)
            return int(val or 0)
        except Exception:
            return 0

    def _cache_counts(self, response: _LLMResultLike) -> tuple[int, int]:
        """Cached prompt tokens (read, written), summed over the generations.

        LangChain's ``input_tokens`` already includes both, for every provider.
        """
        read = written = 0
        for gen_list in response.generations:
            for gen in gen_list:
                um = getattr(getattr(gen, "message", None), "usage_metadata", None)
                getter = getattr(um, "get", None)
                details = (
                    getter("input_token_details") if callable(getter) else None
                ) or getattr(um, "input_token_details", None)
                if details:
                    read += self._um_get(details, "cache_read")
                    written += self._um_get(details, "cache_creation")
        if not read:
            llm_output = response.llm_output or {}
            details = (llm_output.get("token_usage") or {}).get("prompt_tokens_details") or {}
            read = self._um_get(details, "cached_tokens")
        return read, written

    def _extract_usage_and_model(
        self, response: _LLMResultLike
    ) -> tuple[int, int, int, str | None] | None:
        """Return (input_tokens, output_tokens, total_tokens, model) or None.

        Handles both the standardized LangChain ``usage_metadata`` on the message
        (Gemini and, increasingly, all providers) and the legacy
        ``llm_output["token_usage"]`` shape (langchain-openai).
        """
        llm_output = response.llm_output or {}
        model = llm_output.get("model_name") or llm_output.get("model")

        # 1. Standardized usage_metadata on the message. Sum across generations.
        in_tok = out_tok = total = 0
        found = False
        for gen_list in response.generations:
            for gen in gen_list:
                msg = getattr(gen, "message", None)
                um = getattr(msg, "usage_metadata", None)
                if um:
                    found = True
                    in_tok += self._um_get(um, "input_tokens")
                    out_tok += self._um_get(um, "output_tokens")
                    total += self._um_get(um, "total_tokens")
                if model is None and msg is not None:
                    rm = getattr(msg, "response_metadata", None) or {}
                    model = rm.get("model_name") or rm.get("model")
        if found:
            return in_tok, out_tok, total, model

        # 2. Legacy llm_output["token_usage"] (langchain-openai)
        tu = llm_output.get("token_usage") or {}
        if tu:
            return (
                int(tu.get("prompt_tokens", 0) or 0),
                int(tu.get("completion_tokens", 0) or 0),
                int(tu.get("total_tokens", 0) or 0),
                model,
            )
        return None

    def on_llm_end(
        self,
        response: _LLMResultLike,
        **kwargs: Any,
    ) -> None:
        """Called when LLM finishes running.

        This is where we capture usage metadata and calculate energy/carbon.
        """
        if not self._vetch_available:
            return

        try:
            # Extract LLM response metadata
            # LangChain's LLMResult has generations and llm_output
            if not response.generations:
                return

            # With vetch.instrument() or inside vetch.wrap(), Vetch has recorded
            # the SDK call already, with its full usage. A second event would
            # count the call twice.
            if self._finish_run(**kwargs):
                self._pop_pending_tools(**kwargs)
                return

            extracted = self._extract_usage_and_model(response)
            if extracted is None:
                logger.debug("No token usage in LangChain response, skipping Vetch tracking")
                return
            in_tok, out_tok, total, model = extracted

            from vetch.capabilities import extract_langchain_tools_invoked

            tools_invoked, tool_call_count = extract_langchain_tools_invoked(response)
            tools_offered, tool_schema_tokens = self._pop_pending_tools(**kwargs)

            # Create Vetch wrapper with inherited config
            with self._wrap(region=self.region, tags=self.tags, emit=True) as ctx:
                # Manually capture the metadata (since LangChain already made the call)
                # We use Vetch's internal context to calculate energy/carbon/cost
                from vetch.context import get_active_context

                active_ctx = get_active_context()
                if active_ctx:
                    # Detect provider from model name
                    provider = "unknown"
                    if model:
                        ml = model.lower()
                        if "gpt" in ml or "o1" in ml:
                            provider = "openai"
                        elif "claude" in ml:
                            provider = "anthropic"
                        elif "gemini" in ml:
                            provider = "google_genai"

                    # Cached prompt tokens are cheaper. Vetch counts Anthropic's
                    # apart from the input, as the Anthropic API does.
                    cache_read, cache_written = self._cache_counts(response)
                    if provider == "anthropic":
                        in_tok = max(0, in_tok - cache_read - cache_written)
                    usage: dict[str, Any] = {
                        "text": {
                            "input_tokens": in_tok,
                            "output_tokens": out_tok,
                            "total_tokens": total,
                        }
                    }

                    # Capture metadata into Vetch context
                    active_ctx.capture(
                        model=model or "unknown",
                        provider=provider,
                        usage=usage,  # type: ignore[arg-type]
                        cache_read_tokens=cache_read or None,
                        cache_creation_tokens=cache_written or None,
                        is_stream=False,
                        complete=True,
                        tools_offered=tools_offered,
                        tools_invoked=tools_invoked,
                        tool_call_count=tool_call_count,
                        tool_schema_tokens=tool_schema_tokens,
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
            logger.debug("Vetch tracking failed for LangChain call: %s", describe_error(e))

    def on_llm_error(
        self,
        error: BaseException,
        **kwargs: Any,
    ) -> None:
        """Called when LLM errors."""
        # Discard tools stashed for this run so the pending dicts don't leak when
        # on_llm_end never fires (errored / cancelled runs).
        try:
            self._pop_pending_tools(**kwargs)
            self._finish_run(**kwargs)
        except Exception as exc:
            logger.debug("LangChain pending-tools cleanup failed: %s", describe_error(exc))
        # The framework's error is the host's call. Keep its class, not its text.
        logger.debug("LLM error in LangChain: %s", describe_error(error, host=True))

    def on_llm_new_token(
        self,
        token: str | list[str | dict[str, Any]],
        **kwargs: Any,
    ) -> None:
        """Called when LLM generates a new token during streaming.

        Note: For streaming calls, we track on a per-call basis and capture
        metrics when the stream completes (on_llm_end). This callback is
        here for compatibility but doesn't need to track anything since
        LangChain will call on_llm_end with full usage metadata.
        """
        # No action needed - on_llm_end will have the full usage
        pass

    def reset(self) -> None:
        """Reset aggregated metrics.

        Useful for tracking metrics across multiple chains/runs.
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
        self._pending_tools_by_run.clear()
        self._pending_schema_tokens_by_run.clear()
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
