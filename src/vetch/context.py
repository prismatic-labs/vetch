"""Context variable management for thread-safe tracking.

This module provides ContextVar-based storage for:
- Active tracking context (for nested wrapping)
- Captured metadata from LLM calls
- Configuration inheritance

ContextVars are safe for threading and asyncio.
"""

from __future__ import annotations

import threading
import time
import weakref
from collections.abc import Callable
from contextvars import ContextVar, Token
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from vetch.schema import CapabilityRef, EnergyOverride, Usage

# Active tracking context stack
_active_context: ContextVar[TrackingContext | None] = ContextVar(
    "vetch_active_context", default=None
)


# When the provider call now being metered was sent (time.perf_counter()).
_call_started_at: ContextVar[float | None] = ContextVar(
    "vetch_call_started_at", default=None
)


def mark_call_start(started_at: float | None = None) -> None:
    """Note that a provider call is being sent, so its latency can be measured.

    Args:
        started_at: A ``time.perf_counter()`` value noted earlier (streams restore
            theirs when they finish). Defaults to now.
    """
    _call_started_at.set(time.perf_counter() if started_at is None else started_at)


def get_call_start() -> float | None:
    """When the current provider call was sent, or None if it was not marked."""
    return _call_started_at.get()


@dataclass
class CapturedCall:
    """Metadata captured from an LLM API call.

    This stores everything we need from the response without
    storing any prompt/completion content.
    """

    model: str
    provider: str
    usage: Usage | None = None
    is_stream: bool = False
    is_embedding: bool = False  # True if embedding generation (not text completion)
    accumulated_chars: int = 0
    complete: bool = True
    error: bool = False
    error_type: str | None = None
    warnings: list[str] = field(default_factory=list)
    # Prompt caching metadata
    cache_read_tokens: int | None = None
    cache_creation_tokens: int | None = None
    # Subset of cache_creation_tokens written with a 1-hour TTL (Anthropic),
    # priced at the higher 1h write premium. None keeps 5-minute pricing.
    cache_creation_1h_tokens: int | None = None
    # Streaming token estimation (tiktoken or script-aware char ratio)
    accumulated_tik_tokens: int = 0
    content_type_hint: str = "en"
    # Privacy-safe output diagnostics: counts/status only, never content.
    visible_output_chars: int | None = None
    finish_reason: str | None = None
    requested_max_tokens: int | None = None
    tools_offered: list[CapabilityRef] | None = None
    tools_invoked: list[CapabilityRef] | None = None
    tool_call_count: int | None = None
    capabilities_invoked: list[CapabilityRef] | None = None
    tool_schema_tokens: dict[str, int] | None = None
    # Set when the provider wrapper estimated the output tokens itself
    # ("tiktoken" / "char_ratio"), e.g. for a stream that was cut short.
    usage_estimation_method: str | None = None
    # How the provider says it served and billed the call: service tier, speed,
    # inference location, server-side tool use. See price_mode_adjustment().
    price_mode: dict[str, Any] | None = None
    # Model to attribute the call to after a stall reroute.
    attribution_model: str | None = None
    # Measured request latency, or None if the provider wrapper did not mark a
    # start. ``elapsed_ms`` is the time since the context opened or since its
    # previous call, the best available figure when there is no measurement.
    latency_ms: float | None = None
    elapsed_ms: float | None = None


@dataclass
class TrackingContext:
    """Thread-safe context for a single wrap() invocation.

    Stores configuration and captures LLM call metadata.
    Supports nesting through parent reference.
    """

    region: str | None = None
    tags: dict[str, str] | None = None
    energy_override: EnergyOverride | None = None
    parent: TrackingContext | None = None

    # Captured during the wrapped call
    captured_call: CapturedCall | None = None
    warnings: list[str] = field(default_factory=list)

    # Token for context restoration
    _token: Token[TrackingContext | None] | None = field(default=None, repr=False)

    # Staged before stall reroute (provider wrappers)
    pending_tools_offered: list[CapabilityRef] | None = field(default=None, repr=False)
    pending_tool_schema_tokens: dict[str, int] | None = field(default=None, repr=False)
    attribution_model: str | None = field(default=None, repr=False)
    # The stall check failed open. The call still runs; its event is degraded.
    stall_check_degraded: bool = field(default=False, repr=False)

    # One wrap() can hold several calls. ``captured_call`` is the latest; when a
    # new call is captured, the previous one is handed to this hook so that it
    # gets an event of its own instead of being overwritten.
    on_superseded: Callable[[CapturedCall], None] | None = field(default=None, repr=False)
    # True after __exit__. A task or stream that outlives its wrap() still sees
    # this context through a copied contextvars.Context and must not report to it.
    closed: bool = field(default=False, repr=False)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)
    _segment_started_at: float = field(default_factory=time.perf_counter, repr=False)
    _streams: list[weakref.ref[Any]] = field(default_factory=list, repr=False)

    def __enter__(self) -> TrackingContext:
        """Enter context and set as active."""
        # Get current context as parent
        self.parent = _active_context.get()

        # Inherit region from parent if not specified
        if self.region is None and self.parent is not None:
            self.region = self.parent.region

        # Merge tags (child overrides parent on conflict)
        if self.parent is not None and self.parent.tags:
            merged_tags = dict(self.parent.tags)
            if self.tags:
                merged_tags.update(self.tags)
            self.tags = merged_tags

        # Set this context as active
        self._token = _active_context.set(self)
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: object,
    ) -> None:
        """Exit context and restore previous."""
        self.closed = True
        if self._token is not None:
            _active_context.reset(self._token)
            self._token = None

    def track_stream(self, stream: Any) -> None:
        """Remember a stream opened in this context (weakly)."""
        with self._lock:
            self._streams = [ref for ref in self._streams if ref() is not None]
            self._streams.append(weakref.ref(stream))

    def finish_streams(self) -> None:
        """Record streams that were read from but not finished.

        A loop that does ``break`` leaves the stream open and unrecorded. One
        that has not been read at all is left alone: the host may be handing it
        out of the block to be consumed later.
        """
        with self._lock:
            streams = [ref() for ref in self._streams]
            self._streams = []
        for stream in streams:
            if stream is not None and stream._started:
                stream._finish()

    def capture(
        self,
        model: str,
        provider: str,
        usage: Usage | None = None,
        is_stream: bool = False,
        is_embedding: bool = False,
        accumulated_chars: int = 0,
        complete: bool = True,
        error: bool = False,
        error_type: str | None = None,
        warnings: list[str] | None = None,
        cache_read_tokens: int | None = None,
        cache_creation_tokens: int | None = None,
        cache_creation_1h_tokens: int | None = None,
        accumulated_tik_tokens: int = 0,
        content_type_hint: str = "en",
        visible_output_chars: int | None = None,
        finish_reason: str | None = None,
        requested_max_tokens: int | None = None,
        tools_offered: list[CapabilityRef] | None = None,
        tools_invoked: list[CapabilityRef] | None = None,
        tool_call_count: int | None = None,
        capabilities_invoked: list[CapabilityRef] | None = None,
        tool_schema_tokens: dict[str, int] | None = None,
        usage_estimation_method: str | None = None,
        price_mode: dict[str, Any] | None = None,
    ) -> None:
        """Capture metadata from an LLM call.

        Each captured call becomes one event. Capturing a second call in the same
        context emits the first; the last one is emitted when the context exits.

        Args:
            model: Model identifier from the response.
            provider: Provider name (openai, vertexai).
            usage: Token usage from response.
            is_stream: Whether this was a streaming call.
            is_embedding: Whether this is an embedding generation call.
            accumulated_chars: Character count for streams.
            complete: Whether the call completed successfully.
            error: Whether an error occurred.
            error_type: Exception class name if error.
            warnings: Diagnostic warnings.
            cache_read_tokens: Tokens read from prompt cache (cost savings).
            cache_creation_tokens: Tokens written to prompt cache (extra cost).
            visible_output_chars: Number of visible output characters, without content.
            finish_reason: Provider finish status when exposed.
            requested_max_tokens: Output-token cap requested by the caller.
            usage_estimation_method: How the caller estimated the output tokens,
                if the provider did not report them.
        """
        from vetch.capabilities import sanitize_capability_capture_fields

        tools_offered, tools_invoked, tool_schema_tokens = sanitize_capability_capture_fields(
            tools_offered=tools_offered,
            tools_invoked=tools_invoked,
            tool_schema_tokens=tool_schema_tokens,
        )
        call = CapturedCall(
            model=model,
            provider=provider,
            usage=usage,
            is_stream=is_stream,
            is_embedding=is_embedding,
            accumulated_chars=accumulated_chars,
            complete=complete,
            error=error,
            error_type=error_type,
            warnings=warnings or [],
            cache_read_tokens=cache_read_tokens,
            cache_creation_tokens=cache_creation_tokens,
            cache_creation_1h_tokens=cache_creation_1h_tokens,
            accumulated_tik_tokens=accumulated_tik_tokens,
            content_type_hint=content_type_hint,
            visible_output_chars=visible_output_chars,
            finish_reason=finish_reason,
            requested_max_tokens=requested_max_tokens,
            tools_offered=tools_offered,
            tools_invoked=tools_invoked,
            tool_call_count=tool_call_count,
            capabilities_invoked=capabilities_invoked,
            tool_schema_tokens=tool_schema_tokens,
            usage_estimation_method=usage_estimation_method,
            price_mode=price_mode or None,
            attribution_model=self.attribution_model,
        )
        self.attribution_model = None  # Applies to one rerouted call only.

        now = time.perf_counter()
        started_at = _call_started_at.get()
        if started_at is not None:
            call.latency_ms = (now - started_at) * 1000
            _call_started_at.set(None)
        with self._lock:
            call.elapsed_ms = (now - self._segment_started_at) * 1000
            self._segment_started_at = now
            previous, self.captured_call = self.captured_call, call
        if previous is not None and self.on_superseded is not None:
            self.on_superseded(previous)


def get_active_context() -> TrackingContext | None:
    """Get the currently active tracking context.

    Returns:
        The active TrackingContext, or None if not in a wrap() block.
    """
    ctx = _active_context.get()
    while ctx is not None and ctx.closed:
        ctx = ctx.parent
    return ctx


def has_active_context() -> bool:
    """Check if there's an active tracking context.

    Returns:
        True if inside a wrap() block, False otherwise.
    """
    return get_active_context() is not None
