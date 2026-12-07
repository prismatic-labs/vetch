"""Anthropic SDK provider wrapper.

This module handles patching the Anthropic Python SDK to capture
inference metadata without reading prompt/completion content.

Supports:
- Sync messages (client.messages.create)
- Async messages (await client.messages.create)
- Streaming messages (stream=True)
- Async streaming messages (stream=True)
- The streaming helper (client.messages.stream) and structured outputs
  (client.messages.parse), sync and async
"""

from __future__ import annotations

import logging
import threading
import time
import weakref
from typing import TYPE_CHECKING, Any, cast
from weakref import WeakKeyDictionary

from vetch._instrumentation import (
    HookedOriginal,
    hook_method,
    is_metered,
    original_of,
    report_not_hooked,
)
from vetch._stall import apply_stall_action, looks_like_param_mismatch
from vetch._streams import (
    AsyncStreamMixin,
    BaseStreamWrapper,
    fail_open_metering,
    is_async_callable,
    meter_raw_response,
    patch_init,
    raw_response_mode,
    restore_instance_method,
)
from vetch.compat import get_anthropic_version, warn_if_untested
from vetch.context import get_active_context, mark_call_start

if TYPE_CHECKING:
    from vetch.schema import Usage

logger = logging.getLogger(__name__)

# Thread-safe per-client storage for original methods
_client_originals: WeakKeyDictionary[Any, Any] = WeakKeyDictionary()
_client_lock = threading.Lock()

# messages.parse posts directly and messages.stream opens its own request, so
# neither goes through create. Guarded by _client_lock.
_parse_originals: WeakKeyDictionary[Any, Any] = WeakKeyDictionary()
_stream_originals: WeakKeyDictionary[Any, Any] = WeakKeyDictionary()


def _is_thinking_call(kwargs: dict[str, Any]) -> bool:
    thinking = kwargs.get("thinking")
    return isinstance(thinking, dict) and thinking.get("type") == "enabled"


def _meter_result(result: Any, kwargs: dict[str, Any], stream_cls: Any) -> Any:
    """Meter a Messages API call and return what the host should receive."""
    is_stream = bool(kwargs.get("stream", False))

    def observe(value: Any) -> Any:
        if is_stream:
            return stream_cls(
                value,
                model_hint=kwargs.get("model", "unknown"),
                is_thinking=_is_thinking_call(kwargs),
            )
        _after_create(value, **kwargs)
        return value

    mode = raw_response_mode(kwargs)
    if mode is not None:
        # with_raw_response / with_streaming_response: the host gets the SDK's
        # response object back, and Vetch meters what it parses to.
        meter_raw_response(result, mode, observe, is_stream=is_stream)
        return result
    try:
        return observe(result)
    except Exception as e:  # noqa: BLE001 - fail-open is mandatory here
        logger.warning("vetch: could not meter the call (%s); continuing without tracking", e)
        return result


class _WeakMessagesWrapper:
    """Wrapper for sync messages.create with weak reference.

    Problem: Closures that capture `original` (bound method) create reference cycles:
      messages -> create (wrapper) -> closure -> original (bound) -> messages

    Solution: Use weak reference to messages object and retrieve original from dict.
    """

    __slots__ = ("_messages_ref", "_originals_dict", "vetch_patched", "_vetch_original")

    def __init__(self, messages: Any, originals_dict: WeakKeyDictionary[Any, Any]) -> None:
        self._messages_ref = weakref.ref(messages)
        self._originals_dict = originals_dict

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        messages = self._messages_ref()
        if messages is None:
            raise RuntimeError("Messages object was garbage collected")
        mark_call_start()

        original = self._originals_dict[messages]

        # original is stored as create.__func__ (unbound) to avoid GC cycles.
        # Pass the messages instance explicitly when original has no __self__.
        bound_args = args if hasattr(original, "__self__") else (messages, *args)

        from vetch.capabilities import stage_request_tools

        stage_request_tools("anthropic", kwargs)
        ctx = get_active_context()

        # v0.4.0: Stall circuit breaker.
        rerouted, original_model = apply_stall_action(kwargs, ctx)
        if rerouted and original_model and ctx is not None:
            ctx.attribution_model = original_model

        try:
            result = original(*bound_args, **kwargs)
            return _meter_result(result, kwargs, StreamWrapper)

        except Exception as e:
            # Fail-open reroute: retry with original model on param mismatch.
            if rerouted and original_model and looks_like_param_mismatch(e):
                ctx = get_active_context()
                if ctx is not None:
                    ctx.warnings.append(
                        f"STALL-001 reroute failed ({type(e).__name__}); "
                        f"falling back to original model {original_model}"
                    )
                kwargs["model"] = original_model
                try:
                    result = original(*bound_args, **kwargs)
                    return _meter_result(result, kwargs, StreamWrapper)
                except Exception as fallback_err:
                    _on_create_error(fallback_err)
                    raise
            _on_create_error(e)
            raise


class _WeakAsyncMessagesWrapper:
    """Async wrapper for messages.create with weak reference."""

    __slots__ = ("_messages_ref", "_originals_dict", "vetch_patched", "_vetch_original")

    def __init__(self, messages: Any, originals_dict: WeakKeyDictionary[Any, Any]) -> None:
        self._messages_ref = weakref.ref(messages)
        self._originals_dict = originals_dict

    async def __call__(self, *args: Any, **kwargs: Any) -> Any:
        messages = self._messages_ref()
        if messages is None:
            raise RuntimeError("Messages object was garbage collected")
        mark_call_start()

        original = self._originals_dict[messages]
        bound_args = args if hasattr(original, "__self__") else (messages, *args)

        from vetch.capabilities import stage_request_tools

        stage_request_tools("anthropic", kwargs)
        ctx = get_active_context()

        # v0.4.0: Stall circuit breaker.
        rerouted, original_model = apply_stall_action(kwargs, ctx)
        if rerouted and original_model and ctx is not None:
            ctx.attribution_model = original_model

        try:
            result = await original(*bound_args, **kwargs)
            return _meter_result(result, kwargs, AsyncStreamWrapper)

        except Exception as e:
            # Fail-open reroute: retry with original model on param mismatch.
            if rerouted and original_model and looks_like_param_mismatch(e):
                ctx = get_active_context()
                if ctx is not None:
                    ctx.warnings.append(
                        f"STALL-001 reroute failed ({type(e).__name__}); "
                        f"falling back to original model {original_model}"
                    )
                kwargs["model"] = original_model
                try:
                    result = await original(*bound_args, **kwargs)
                    return _meter_result(result, kwargs, AsyncStreamWrapper)
                except Exception as fallback_err:
                    _on_create_error(fallback_err)
                    raise
            _on_create_error(e)
            raise


def _extract_visible_chars(response: Any) -> int | None:
    """Count visible text chars from an Anthropic response, skipping thinking blocks.

    Counts non-whitespace characters so whitespace-only responses are not
    mistaken for meaningful output (EMPTY-001 bypass via e.g. bare newlines).
    """
    content = getattr(response, "content", None)
    if not isinstance(content, list):
        return None
    total = 0
    for block in content:
        if getattr(block, "type", "") == "text":
            text = getattr(block, "text", "") or ""
            total += sum(1 for char in text if not char.isspace())
    return total


def _extract_stop_reason(response: Any) -> str | None:
    """Extract stop_reason from an Anthropic response and return as finish_reason."""
    value = getattr(response, "stop_reason", None)
    return value if isinstance(value, str) else None


def extract_usage(response: Any) -> tuple[Usage | None, int | None, int | None]:
    """Extract usage metadata from Anthropic response.

    Args:
        response: Anthropic Message object.

    Returns:
        Tuple of (Usage dict, cache_read_tokens, cache_creation_tokens).
    """
    usage = getattr(response, "usage", None)
    if usage is None:
        return None, None, None

    # Anthropic prompt caching tokens
    cache_read_tokens = getattr(usage, "cache_read_input_tokens", None)
    cache_creation_tokens = getattr(usage, "cache_creation_input_tokens", None)

    return (
        cast(
            "Usage",
            {
                "text": {
                    "input_tokens": getattr(usage, "input_tokens", 0) or 0,
                    "output_tokens": getattr(usage, "output_tokens", 0) or 0,
                    "total_tokens": (getattr(usage, "input_tokens", 0) or 0)
                    + (getattr(usage, "output_tokens", 0) or 0),
                }
            },
        ),
        cache_read_tokens,
        cache_creation_tokens,
    )


def _extract_cache_creation_1h(usage: Any) -> int | None:
    """Extract 1-hour-TTL cache-write tokens from an Anthropic usage object.

    Anthropic reports the per-TTL breakdown under ``usage.cache_creation`` as
    ``ephemeral_5m_input_tokens`` / ``ephemeral_1h_input_tokens`` (extended cache
    TTL). The top-level ``cache_creation_input_tokens`` is their sum. We only need
    the 1-hour portion here; the remainder is priced at the 5-minute premium.

    Returns None when the breakdown is absent (older SDKs / 5-minute-only usage),
    which keeps cost pricing on the legacy 5-minute assumption.
    """
    if usage is None:
        return None
    breakdown = getattr(usage, "cache_creation", None)
    if breakdown is None:
        return None
    value = getattr(breakdown, "ephemeral_1h_input_tokens", None)
    return value if isinstance(value, int) else None


def extract_model(response: Any) -> str:
    """Extract model name from Anthropic response.

    Args:
        response: Anthropic Message object.

    Returns:
        Model identifier string.
    """
    return getattr(response, "model", "unknown")


@fail_open_metering
def _after_create(result: Any, *args: Any, **kwargs: Any) -> None:
    """Hook called after messages.create.

    Captures metadata from the response into the active context.
    """
    if kwargs.get("stream", False):
        # Stream wrapper handles context creation
        return
    _capture_message(result, kwargs)


def _price_mode(usage: Any, server_tool_use: Any = None) -> dict[str, Any] | None:
    """Speed, location, tier and web searches, as Anthropic's usage reports them."""
    if usage is None:
        return None
    mode: dict[str, Any] = {}
    for name in ("service_tier", "speed", "inference_geo"):
        value = usage.get(name) if isinstance(usage, dict) else getattr(usage, name, None)
        if isinstance(value, str) and value:
            mode[name] = value
    tools = server_tool_use if server_tool_use is not None else getattr(
        usage, "server_tool_use", None
    )
    # Older SDKs keep fields they do not know about as plain dicts.
    searches = (
        tools.get("web_search_requests")
        if isinstance(tools, dict)
        else getattr(tools, "web_search_requests", None)
    )
    if isinstance(searches, int) and searches > 0:
        mode["web_search_requests"] = searches
    return mode or None


def _capture_message(
    message: Any,
    kwargs: dict[str, Any],
    *,
    is_stream: bool = False,
    complete: bool = True,
    error: bool = False,
    error_type: str | None = None,
) -> None:
    """Report one Anthropic ``Message`` to the active or an automatic context."""
    from vetch.wrapper import auto_context_for_instrumented_call

    # Auto-create context if needed, or use existing manual wrap() context
    with auto_context_for_instrumented_call("anthropic"):
        usage, cache_read, cache_create = extract_usage(message)
        cache_create_1h = _extract_cache_creation_1h(getattr(message, "usage", None))
        model = extract_model(message) if message is not None else "unknown"
        if model == "unknown" and isinstance(kwargs.get("model"), str):
            model = kwargs["model"]

        # Extended Thinking auto-detection
        if _is_thinking_call(kwargs):
            model = model + "-thinking"

        # Extract visible chars (text blocks only; thinking blocks excluded).
        # Required for EMPTY-001 to fire on thinking-mode calls where output_tokens
        # includes hidden reasoning tokens but visible text may be near zero.
        visible_chars = _extract_visible_chars(message)
        finish_reason = _extract_stop_reason(message)

        ctx = get_active_context()
        if ctx is None:
            return
        if ctx.attribution_model:
            model = ctx.attribution_model

        from vetch.capabilities import (
            extract_anthropic_tools_invoked,
            merge_capability_capture,
        )

        invoked, tool_count = extract_anthropic_tools_invoked(message)
        cap_kwargs = merge_capability_capture(
            tools_invoked=invoked,
            tool_call_count=tool_count,
        )
        warnings: list[str] = []
        estimation_method: str | None = None
        if not complete:
            warnings.append(
                "Stream ended before the provider finished; counts cover what was received."
            )
            # Until message_delta arrives the snapshot's output count is a
            # placeholder from message_start, so use the text if that is longer.
            from vetch.calculation import estimate_tokens_from_chars

            estimate = estimate_tokens_from_chars(visible_chars or 0)
            text_usage = usage.get("text") if usage else None
            if text_usage and estimate > text_usage["output_tokens"]:
                text_usage["output_tokens"] = estimate
                text_usage["total_tokens"] = text_usage["input_tokens"] + estimate
                estimation_method = "char_ratio"
        ctx.capture(
            model=model,
            provider="anthropic",
            usage=usage,
            is_stream=is_stream,
            complete=complete,
            error=error,
            error_type=error_type,
            warnings=warnings,
            accumulated_chars=(visible_chars or 0) if is_stream else 0,
            cache_read_tokens=cache_read,
            cache_creation_tokens=cache_create,
            cache_creation_1h_tokens=cache_create_1h,
            visible_output_chars=visible_chars,
            usage_estimation_method=estimation_method,
            finish_reason=finish_reason,
            price_mode=_price_mode(getattr(message, "usage", None)),
            **cap_kwargs,
        )


@fail_open_metering
def _on_create_error(error: BaseException) -> None:
    """Hook called when messages.create fails."""
    from vetch.wrapper import auto_context_for_instrumented_call

    # Auto-create context if needed, or use existing manual wrap() context
    with auto_context_for_instrumented_call("anthropic"):
        ctx = get_active_context()
        if ctx is not None:
            ctx.capture(
                model="unknown",
                provider="anthropic",
                error=True,
                error_type=type(error).__name__,
                complete=False,
            )


class StreamWrapper(BaseStreamWrapper):
    """Wrapper for Anthropic streaming responses.

    Counts characters without accumulating content.
    Captures usage from message_start and message_delta events.
    """

    def __init__(
        self, stream: Any, model_hint: str = "unknown", is_thinking: bool = False
    ) -> None:
        super().__init__(stream)
        # Non-whitespace count. This matches _extract_visible_chars without
        # storing streamed output content.
        self._visible_chars = 0
        self._price_mode: dict[str, Any] | None = None
        self._model = "unknown"
        self._model_hint = model_hint
        self._is_thinking = is_thinking
        self._input_tokens = 0
        self._output_tokens = 0
        self._output_reported = False
        self._cache_read_tokens: int | None = None
        self._cache_creation_tokens: int | None = None
        self._cache_creation_1h_tokens: int | None = None
        self._stop_reason: str | None = None
        self._stream_tool_names: list[str] = []
        self._init_text_meter(model_hint)

    def _process_chunk(self, chunk: Any) -> None:
        # Anthropic chunks are events: message_start, content_block_delta, message_delta, etc.

        event_type = getattr(chunk, "type", "")

        if event_type == "message_start":
            msg = getattr(chunk, "message", None)
            if msg:
                self._model = getattr(msg, "model", "unknown")
                if self._is_thinking:
                    self._model = self._model + "-thinking"
                self._update_usage(getattr(msg, "usage", None))

        elif event_type == "message_delta":
            usage = getattr(chunk, "usage", None)
            self._update_usage(usage)
            output_tokens = getattr(usage, "output_tokens", None)
            if isinstance(output_tokens, int):
                # Cumulative for the message, not an increment (the SDK's own
                # accumulate_event assigns it too).
                self._output_tokens = output_tokens
                self._output_reported = True
            delta = getattr(chunk, "delta", None)
            if delta:
                stop_reason = getattr(delta, "stop_reason", None)
                if isinstance(stop_reason, str):
                    self._stop_reason = stop_reason

        elif event_type == "content_block_delta":
            delta = getattr(chunk, "delta", None)
            if delta:
                text = getattr(delta, "text", "")
                if text:
                    self._visible_chars += sum(1 for c in text if not c.isspace())
                    self._meter_text(text)

        from vetch.capabilities import accumulate_anthropic_stream_tool_use

        accumulate_anthropic_stream_tool_use(self._stream_tool_names, chunk)

    def _update_usage(self, usage: Any) -> None:
        """Take the input-side counts an event reports, ignoring absent ones."""
        if not usage:
            return
        input_tokens = getattr(usage, "input_tokens", None)
        if isinstance(input_tokens, int):
            self._input_tokens = input_tokens
        cache_read = getattr(usage, "cache_read_input_tokens", None)
        if cache_read is not None:
            self._cache_read_tokens = cache_read
        cache_create = getattr(usage, "cache_creation_input_tokens", None)
        if cache_create is not None:
            self._cache_creation_tokens = cache_create
        cache_create_1h = _extract_cache_creation_1h(usage)
        if cache_create_1h is not None:
            self._cache_creation_1h_tokens = cache_create_1h
        # Later events repeat or update these; keep the latest of each.
        mode = _price_mode(usage)
        if mode:
            self._price_mode = {**(self._price_mode or {}), **mode}

    def _capture_to_context(self) -> None:
        if self._captured:
            return
        self._captured = True

        from vetch.wrapper import auto_context_for_instrumented_call

        self._flush_text_meter()

        warnings = self._stream_warnings()
        output_tokens = self._output_tokens
        estimation_method: str | None = None
        if not self._output_reported and self._accumulated_chars > 0:
            # The stream stopped before message_delta, the only event that
            # reports output tokens. Count what arrived instead of recording 0.
            if self._tik_token_count > 0:
                output_tokens, estimation_method = self._tik_token_count, "tiktoken"
            else:
                from vetch.calculation import estimate_tokens_from_chars

                output_tokens = estimate_tokens_from_chars(
                    self._accumulated_chars, self._content_type_hint()
                )
                estimation_method = "char_ratio"
            warnings.append(
                "Anthropic had not reported output tokens when the stream ended; "
                f"output estimated from {self._accumulated_chars} received characters."
            )

        final_usage = {
            "text": {
                "input_tokens": self._input_tokens,
                "output_tokens": output_tokens,
                "total_tokens": self._input_tokens + output_tokens,
            }
        }

        from vetch.capabilities import finalize_anthropic_stream_tools, merge_capability_capture

        invoked, tool_count = finalize_anthropic_stream_tools(
            self._stream_tool_names,
            complete=self._complete,
            error=self._error,
        )
        cap_kwargs = merge_capability_capture(
            tools_invoked=invoked,
            tool_call_count=tool_count,
        )

        # Uses the enclosing wrap() if there is one, otherwise an auto-context
        # that emits as soon as this block ends.
        with auto_context_for_instrumented_call("anthropic"):
            ctx = get_active_context()
            if ctx is None:
                return
            ctx.capture(
                model=ctx.attribution_model or self._model,
                provider="anthropic",
                usage=final_usage,  # type: ignore[arg-type]
                is_stream=True,
                accumulated_chars=self._accumulated_chars,
                visible_output_chars=self._visible_chars,
                complete=self._complete,
                error=self._error,
                error_type=self._error_type,
                warnings=warnings,
                cache_read_tokens=self._cache_read_tokens,
                cache_creation_tokens=self._cache_creation_tokens,
                cache_creation_1h_tokens=self._cache_creation_1h_tokens,
                accumulated_tik_tokens=self._tik_token_count,
                content_type_hint=self._content_type_hint(),
                price_mode=self._price_mode,
                usage_estimation_method=estimation_method,
                finish_reason=self._stop_reason,
                **cap_kwargs,
            )


class AsyncStreamWrapper(AsyncStreamMixin, StreamWrapper):  # type: ignore[misc]
    """Async wrapper for Anthropic streaming responses."""


class _StreamManagerBase:
    """Meters ``client.messages.stream(...)``.

    The helper opens the request when its context is entered and hands the host
    an SDK ``MessageStream``, which keeps its own running snapshot of the
    message. Vetch leaves that object untouched and reads the snapshot's usage
    when the context closes.
    """

    def __init__(self, manager: Any, kwargs: dict[str, Any]) -> None:
        self._manager = manager
        self._kwargs = kwargs
        self._message_stream: Any = None
        self._call_started_at = time.perf_counter()

    def __getattr__(self, name: str) -> Any:
        if name == "_manager":
            raise AttributeError(name)
        return getattr(self._manager, name)

    @fail_open_metering
    def _record(self, exc_type: type[BaseException] | None) -> None:
        if self._message_stream is None:
            return
        try:
            message = self._message_stream.current_message_snapshot
        except AssertionError:
            message = None  # Nothing was received.
        mark_call_start(self._call_started_at)
        stop_reason = _extract_stop_reason(message) if message is not None else None
        failed = exc_type is not None and issubclass(exc_type, Exception)
        _capture_message(
            message,
            self._kwargs,
            is_stream=True,
            complete=stop_reason is not None and not failed,
            error=failed,
            error_type=exc_type.__name__ if failed and exc_type is not None else None,
        )


class _StreamManager(_StreamManagerBase):
    def __enter__(self) -> Any:
        self._call_started_at = time.perf_counter()
        try:
            self._message_stream = self._manager.__enter__()
        except Exception as e:
            _on_create_error(e)
            raise
        return self._message_stream

    def __exit__(
        self, exc_type: type[BaseException] | None, exc_val: BaseException | None, exc_tb: Any
    ) -> Any:
        self._record(exc_type)
        return self._manager.__exit__(exc_type, exc_val, exc_tb)


class _AsyncStreamManager(_StreamManagerBase):
    async def __aenter__(self) -> Any:
        self._call_started_at = time.perf_counter()
        try:
            self._message_stream = await self._manager.__aenter__()
        except Exception as e:
            _on_create_error(e)
            raise
        return self._message_stream

    async def __aexit__(
        self, exc_type: type[BaseException] | None, exc_val: BaseException | None, exc_tb: Any
    ) -> Any:
        self._record(exc_type)
        return await self._manager.__aexit__(exc_type, exc_val, exc_tb)


class _WeakMessagesStreamWrapper:
    """Wrapper for ``messages.stream``, which is a plain function on both clients."""

    __slots__ = ("_messages_ref", "_originals_dict", "vetch_patched", "_vetch_original")

    def __init__(self, messages: Any, originals_dict: WeakKeyDictionary[Any, Any]) -> None:
        self._messages_ref = weakref.ref(messages)
        self._originals_dict = originals_dict

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        messages = self._messages_ref()
        if messages is None:
            raise RuntimeError("Messages object was garbage collected")
        mark_call_start()
        original = self._originals_dict[messages]

        from vetch.capabilities import stage_request_tools

        stage_request_tools("anthropic", kwargs)
        ctx = get_active_context()
        rerouted, original_model = apply_stall_action(kwargs, ctx)
        if rerouted and original_model and ctx is not None:
            ctx.attribution_model = original_model

        manager = original(messages, *args, **kwargs)
        if hasattr(manager, "__aenter__"):
            return _AsyncStreamManager(manager, kwargs)
        return _StreamManager(manager, kwargs)


def _patched_methods() -> tuple[tuple[str, WeakKeyDictionary[Any, Any]], ...]:
    return (
        ("create", _client_originals),
        ("parse", _parse_originals),
        ("stream", _stream_originals),
    )


def _wrapper_for(method_name: str, original: Any) -> Any:
    """The wrapper class that records this method."""
    if method_name == "stream":
        return _WeakMessagesStreamWrapper
    return _WeakAsyncMessagesWrapper if is_async_callable(original) else _WeakMessagesWrapper


def hook_methods(module_name: str, module: Any) -> None:
    """Hook the resource classes in ``module`` (see ``vetch._instrumentation``)."""
    for class_name in ("Messages", "AsyncMessages"):
        for method_name, _ in _patched_methods():
            hook_method(
                getattr(module, class_name, None), method_name, _metered_call(method_name)
            )


def _metered_call(method_name: str) -> Any:
    def metered(resource: Any, original: Any) -> Any:
        return _wrapper_for(method_name, original)(resource, HookedOriginal(resource, original))

    return metered


def patch_anthropic_client(client: Any) -> bool:
    """Patch an Anthropic client instance.

    The fallback for a client whose classes ``hook_methods`` did not find. Methods
    that are recorded already are left alone.

    Thread-safe. Each client's original method is stored separately.

    Args:
        client: Anthropic client instance.

    Returns:
        True if the client's calls are recorded, False otherwise.
    """
    try:
        messages = getattr(client, "messages", None)
        if getattr(messages, "create", None) is None:
            return False

        with _client_lock:
            for method_name, originals in _patched_methods():
                method = getattr(messages, method_name, None)
                if method is None or is_metered(method):
                    continue
                original = original_of(method)
                originals[messages] = original
                wrapper = _wrapper_for(method_name, original)(messages, originals)
                wrapper.vetch_patched = True
                wrapper._vetch_original = original
                setattr(messages, method_name, wrapper)
        return True

    except Exception as e:
        logger.warning(f"Failed to patch Anthropic client: {e}")
        return False


def unpatch_anthropic_client(client: Any) -> bool:
    """Remove patch from Anthropic client.

    Thread-safe. Restores the original method for this specific client.

    Args:
        client: Anthropic client instance.

    Returns:
        True if unpatching succeeded, False otherwise.
    """
    try:
        messages = getattr(client, "messages", None)
        if messages is None:
            return False

        with _client_lock:
            for method_name, originals in _patched_methods():
                original = originals.pop(messages, None)
                if original is not None:
                    restore_instance_method(messages, method_name, original)

        logger.debug("Anthropic client unpatched successfully")
        return True

    except Exception as e:
        logger.warning(f"Failed to unpatch Anthropic client: {e}")
        return False


# Track if module is instrumented
_module_instrumented = False

# Store original __init__ methods for uninstrumentation
_original_anthropic_init: Any | None = None
_original_async_anthropic_init: Any | None = None


def instrument_anthropic_module() -> bool:
    """Instrument the Anthropic module to auto-track all client instances.

    Patches the Anthropic class __init__ to automatically call patch_anthropic_client
    on every new client instance.

    Returns:
        True if instrumentation succeeded, False otherwise.
    """
    global _module_instrumented, _original_anthropic_init, _original_async_anthropic_init
    import sys

    if _module_instrumented:
        return True

    if "anthropic" not in sys.modules:
        return False

    try:
        # Not an import statement: see instrument_openai_module.
        anthropic: Any = sys.modules["anthropic"]

        _original_anthropic_init = patch_init(anthropic.Anthropic, patch_anthropic_client)
        if hasattr(anthropic, "AsyncAnthropic"):
            _original_async_anthropic_init = patch_init(
                anthropic.AsyncAnthropic, patch_anthropic_client
            )

        _module_instrumented = True
        warn_if_untested(get_anthropic_version())
        logger.debug("Anthropic module instrumented")
        return True

    except Exception as e:
        report_not_hooked("anthropic", e)
        return False


def uninstrument_anthropic_module() -> bool:
    """Remove Vetch instrumentation from Anthropic module.

    Restores the original __init__ methods and clears tracking state.

    Returns:
        True if uninstrumentation succeeded, False otherwise.
    """
    global _module_instrumented, _original_anthropic_init, _original_async_anthropic_init
    import sys

    if not _module_instrumented:
        return True

    if "anthropic" not in sys.modules:
        _module_instrumented = False
        return True

    try:
        import anthropic  # type: ignore[import-not-found]

        # Atomic: restore per-client methods first, then __init__
        with _client_lock:
            for method_name, originals in _patched_methods():
                for messages, original in list(originals.items()):
                    restore_instance_method(messages, method_name, original)
                originals.clear()

        if _original_anthropic_init is not None:
            anthropic.Anthropic.__init__ = _original_anthropic_init  # type: ignore[method-assign]

        if _original_async_anthropic_init is not None and hasattr(anthropic, "AsyncAnthropic"):
            anthropic.AsyncAnthropic.__init__ = _original_async_anthropic_init  # type: ignore[method-assign]

        _module_instrumented = False
        _original_anthropic_init = None
        _original_async_anthropic_init = None
        logger.debug("Anthropic module uninstrumented")
        return True

    except Exception as e:
        logger.debug(f"Failed to uninstrument Anthropic module: {e}")
        return False
