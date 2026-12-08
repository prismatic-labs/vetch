"""Shared plumbing for provider hooks: fail-open metering and stream wrappers.

Every provider needs the same guarantees around a live SDK call, so they live
here once:

- a metering error never reaches the host application;
- a wrapped stream still behaves like the SDK's stream (``close()``,
  ``response``, context managers, async variants);
- a stream that the host abandons with ``break`` is still recorded, because the
  provider has already billed for it.
"""

from __future__ import annotations

import atexit
import contextlib
import contextvars
import functools
import inspect
import logging
import queue
import threading
import types
from collections.abc import Callable
from typing import Any

from vetch._security import describe_error

logger = logging.getLogger(__name__)

# Header the OpenAI and Anthropic SDKs set on calls made through
# ``with_raw_response`` ("true"/"raw") and ``with_streaming_response`` ("stream").
_RAW_RESPONSE_HEADER = "x-stainless-raw-response"


def fail_open_metering(func: Any) -> Any:
    """Decorator: a metering hook must never break the host LLM call.

    By the time a hook runs the provider call has succeeded (or has raised its
    own error), so an exception here is always Vetch's problem. It is logged and
    swallowed.
    """

    @functools.wraps(func)
    def _wrapper(*args: Any, **kwargs: Any) -> Any:
        try:
            return func(*args, **kwargs)
        except Exception as e:  # noqa: BLE001 - fail-open is mandatory here
            # A kill is Vetch refusing the call. Metering must not swallow it.
            from vetch.exceptions import VetchInterrupt

            if isinstance(e, VetchInterrupt):
                raise
            logger.warning(
                "vetch: metering hook %s failed (%s); continuing without tracking",
                getattr(func, "__name__", "?"),
                describe_error(e),
            )
            return None

    return _wrapper


def is_async_callable(func: Any) -> bool:
    """True if calling ``func`` returns a coroutine.

    The OpenAI and Anthropic SDKs decorate ``create`` with ``@required_args``,
    which wraps the ``async def`` in a plain function. A bare
    ``inspect.iscoroutinefunction`` therefore reports the async clients as sync.
    Both SDKs use ``functools.wraps``, so ``inspect.unwrap`` finds the real one.
    """
    if inspect.iscoroutinefunction(func):
        return True
    try:
        return inspect.iscoroutinefunction(inspect.unwrap(func))
    except Exception:
        return False


def restore_instance_method(obj: Any, method_name: str, original: Any) -> None:
    """Restore a patched instance method to its pre-patch dispatch.

    Patching shadows a class method with an instance attribute holding a Vetch
    wrapper. We store the *unbound function* (``create.__func__``) so the weak
    registry does not strongly reference the resource object; restoring that via
    ``setattr`` would leave ``self`` unbound (the next real call would map the
    first keyword, e.g. ``model=``, onto ``self`` and break the client). So
    when the original is a plain function we remove the instance-level shadow and
    let class-method dispatch resume. Non-function originals (e.g. a test mock
    assigned before patching) are restored as-is.

    Used for every patched OpenAI and Anthropic resource.
    """
    with contextlib.suppress(Exception):
        if inspect.isfunction(original):
            try:
                delattr(obj, method_name)
            except AttributeError:
                setattr(obj, method_name, types.MethodType(original, obj))
        else:
            setattr(obj, method_name, original)


def patch_init(cls: Any, after_init: Callable[[Any], Any]) -> Any:
    """Make every new instance of ``cls`` run ``after_init``. Returns the original.

    Safe to repeat: an ``__init__`` that Vetch already patched is left alone and its
    true original is returned. Taking a patched ``__init__`` for the original is
    what makes repeated instrument() / uninstrument() cycles recurse. For the same
    reason the original is bound here and not looked up in a module global.
    """
    original = cls.__init__
    if getattr(original, "_vetch_patched_init", False) is True:
        return original._vetch_original_init

    @functools.wraps(original)
    def patched_init(self: Any, *args: Any, **kwargs: Any) -> None:
        original(self, *args, **kwargs)
        with contextlib.suppress(Exception):
            after_init(self)

    patched_init._vetch_patched_init = True  # type: ignore[attr-defined]
    patched_init._vetch_original_init = original  # type: ignore[attr-defined]
    cls.__init__ = patched_init
    return original


def raw_response_mode(kwargs: dict[str, Any]) -> str | None:
    """Return the SDK's raw-response mode for this call, or None if not raw."""
    headers = kwargs.get("extra_headers")
    if not isinstance(headers, dict):
        return None
    for name, value in headers.items():
        if isinstance(name, str) and name.lower() == _RAW_RESPONSE_HEADER:
            return str(value)
    return None


def meter_raw_response(
    result: Any,
    mode: str,
    observe: Callable[[Any], Any],
    *,
    is_stream: bool,
) -> None:
    """Meter a call whose result is an SDK response object, not the parsed model.

    ``observe`` receives the parsed value and returns what the host should get
    (the value itself, or a wrapped stream). The response body of a plain
    ``with_raw_response`` call is already in memory, so it is parsed right away
    (the SDK caches the result). Otherwise ``parse`` is hooked, so metering
    happens when the host parses the response and never consumes the body early.
    """
    try:
        original_parse = result.parse
        if not is_stream and mode != "stream":
            parsed = original_parse()
            if not inspect.isawaitable(parsed):
                observe(parsed)
                return
            close = getattr(parsed, "close", None)
            if close is not None:
                close()

        seen: list[Any] = []

        def _observe_once(value: Any) -> Any:
            if not seen:
                seen.append(observe(value))
            return seen[0] if is_stream else value

        async def _observe_awaitable(awaitable: Any) -> Any:
            return _observe_once(await awaitable)

        @functools.wraps(original_parse)
        def parse(*args: Any, **kwargs: Any) -> Any:
            value = original_parse(*args, **kwargs)
            if inspect.isawaitable(value):
                return _observe_awaitable(value)
            return _observe_once(value)

        result.parse = parse
    except Exception as e:  # noqa: BLE001 - fail-open is mandatory here
        logger.debug("vetch: could not meter raw response (%s)", describe_error(e))


# ---------------------------------------------------------------------------
# Abandoned streams
# ---------------------------------------------------------------------------

# ``for chunk in stream: break`` calls neither ``close()`` nor ``__exit__``; the
# only sign is that the wrapper is garbage collected. ``__del__`` can run at any
# point, including while this thread holds one of Vetch's locks, so it must not
# emit an event itself. It hands over through a SimpleQueue, whose ``put`` is
# documented as safe to call from destructors, and the event is recorded at the
# next Vetch activity (a call or new stream, a session exit, a stats or storage read) or at
# interpreter exit.
_abandoned: queue.SimpleQueue[tuple[contextvars.Context, BaseStreamWrapper]] = (
    queue.SimpleQueue()
)
_drain_state = threading.local()


def drain_abandoned_streams() -> int:
    """Record streams that were garbage collected before they finished.

    Returns:
        The number of streams handled.
    """
    if _abandoned.empty() or getattr(_drain_state, "active", False):
        return 0
    _drain_state.active = True
    handled = 0
    try:
        while True:
            try:
                context, wrapper = _abandoned.get_nowait()
            except queue.Empty:
                return handled
            with contextlib.suppress(Exception):
                context.run(wrapper._finish)
            handled += 1
    finally:
        _drain_state.active = False


atexit.register(drain_abandoned_streams)


class BaseStreamWrapper:
    """Iterates an SDK stream, counts as it goes, records one event at the end.

    Subclasses implement ``_process_chunk`` (update counters from one chunk) and
    ``_capture_to_context`` (report the totals to the tracking context). Content
    is counted and passed on, never accumulated.
    """

    # Class-level defaults keep ``__getattr__`` and ``__del__`` safe on an
    # instance whose ``__init__`` did not finish.
    _captured = False
    _started = False
    _complete = False
    _error = False
    _error_type: str | None = None
    _metering_errors = 0
    _accumulated_chars = 0
    _call_started_at: float | None = None

    def __init__(self, stream: Any) -> None:
        # A host that breaks out of every stream may never touch Vetch otherwise,
        # and the queue would grow without end.
        drain_abandoned_streams()
        self._stream = stream
        self._context = contextvars.copy_context()

        from vetch.context import get_call_start

        self._call_started_at = get_call_start()
        self._register_with_context()

    # -- transparency -------------------------------------------------------

    def __getattr__(self, name: str) -> Any:
        # Only called for attributes this wrapper lacks: forward them so that
        # ``stream.response`` and friends keep working. Guard our own slots to
        # avoid recursion before __init__ has run.
        if name in ("_stream", "_context"):
            raise AttributeError(name)
        return getattr(self._stream, name)

    def __iter__(self) -> Any:
        return self

    def __next__(self) -> Any:
        self._started = True
        while True:
            try:
                chunk = next(self._stream)
            except StopIteration:
                self._complete = True
                self._finish()
                raise
            except BaseException as e:
                self._fail(e)
                raise
            self._observe(chunk)
            if not self._is_internal_chunk(chunk):
                return chunk

    def close(self) -> Any:
        """Record the call and close the underlying stream."""
        self._finish()
        close = getattr(self._stream, "close", None)
        if close is not None:
            close()

    def __enter__(self) -> Any:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: types.TracebackType | None,
    ) -> None:
        if exc_type is not None:
            self._error = True
            self._error_type = exc_type.__name__
        BaseStreamWrapper.close(self)

    def __del__(self) -> None:
        try:
            if self._captured or not self._started:
                return
            # Release the HTTP stream now; recording does not need it.
            self._stream = None
            _abandoned.put((self._context, self))
        except Exception:
            pass  # Interpreter shutdown: nothing left to record with.

    # -- metering -----------------------------------------------------------

    def _process_chunk(self, chunk: Any) -> None:
        raise NotImplementedError

    def _capture_to_context(self) -> None:
        raise NotImplementedError

    def _is_internal_chunk(self, chunk: Any) -> bool:
        """True for a chunk that exists only because Vetch asked for it."""
        return False

    def _observe(self, chunk: Any) -> None:
        try:
            self._process_chunk(chunk)
        except Exception as e:  # noqa: BLE001 - fail-open is mandatory here
            self._metering_errors += 1
            if self._metering_errors == 1:
                logger.warning(
                    "vetch: could not meter a stream chunk (%s); the stream continues "
                    "and its event may be incomplete",
                    describe_error(e),
                )

    def _fail(self, error: BaseException) -> None:
        # Cancellation and interrupts are not provider errors: leave the call
        # marked incomplete rather than failed.
        if isinstance(error, Exception):
            self._error = True
            self._error_type = type(error).__name__
        self._finish()

    def _finish(self) -> None:
        """Record the call once. Never raises."""
        if self._captured:
            return
        try:
            if self._call_started_at is not None:
                from vetch.context import mark_call_start

                mark_call_start(self._call_started_at)
            self._capture_to_context()
        except Exception as e:  # noqa: BLE001 - fail-open is mandatory here
            logger.warning(
                "vetch: could not record a stream (%s); continuing without tracking",
                describe_error(e),
            )
        finally:
            self._captured = True

    def _stream_warnings(self) -> list[str]:
        """Diagnostics for the event: what this stream's figures are missing."""
        warnings: list[str] = []
        if self._metering_errors:
            warnings.append(
                f"{self._metering_errors} stream chunk(s) could not be metered; "
                "token counts may be incomplete."
            )
        if not self._complete and not self._error:
            warnings.append(
                "Stream ended before the provider finished (break, close or "
                "cancellation). Counts cover what was received; the provider may "
                "bill for more."
            )
        return warnings

    def _register_with_context(self) -> None:
        """Let an enclosing wrap() record this stream if it is left half-read."""
        from vetch.context import get_active_context

        ctx = get_active_context()
        if ctx is not None:
            ctx.track_stream(self)

    # -- token estimation for streams without provider usage ------------------

    def _init_text_meter(self, model_hint: str | None) -> None:
        from vetch.calculation import _get_tiktoken_encoding

        # Tier 1: tiktoken, buffered to reduce encode() calls.
        self._tiktoken_enc = _get_tiktoken_encoding(model_hint)
        self._tik_token_count = 0
        self._tik_buffer = ""  # flushed every ~100 chars

        # Tier 2: script-aware char counting over the first
        # _SCRIPT_SAMPLE_LIMIT chars.
        self._hiragana_katakana_chars = 0  # ぀-ヿ
        self._cjk_ideograph_chars = 0  # 一-鿿
        self._hangul_chars = 0  # 가-힣
        self._script_sample_chars = 0  # chars seen during sampling window

    def _meter_text(self, text: str) -> None:
        self._accumulated_chars += len(text)
        if self._tiktoken_enc is not None:
            self._tik_buffer += text
            if len(self._tik_buffer) >= 100:
                self._flush_text_meter()
            return

        from vetch.calculation import _SCRIPT_SAMPLE_LIMIT

        if self._script_sample_chars < _SCRIPT_SAMPLE_LIMIT:
            for ch in text:
                cp = ord(ch)
                if 0x3040 <= cp <= 0x30FF:
                    self._hiragana_katakana_chars += 1
                elif 0x4E00 <= cp <= 0x9FFF:
                    self._cjk_ideograph_chars += 1
                elif 0xAC00 <= cp <= 0xD7A3:
                    self._hangul_chars += 1
            self._script_sample_chars += len(text)

    def _flush_text_meter(self) -> None:
        if self._tiktoken_enc is None or not self._tik_buffer:
            return
        from vetch.calculation import count_encoded_tokens

        buffered, self._tik_buffer = self._tik_buffer, ""
        self._tik_token_count += count_encoded_tokens(self._tiktoken_enc, buffered)

    def _content_type_hint(self) -> str:
        if self._tiktoken_enc is not None:
            return "en"
        from vetch.calculation import _detect_content_type_hint

        return _detect_content_type_hint(
            self._hiragana_katakana_chars,
            self._cjk_ideograph_chars,
            self._hangul_chars,
            self._script_sample_chars,
        )


class AsyncStreamMixin:
    """Async iteration and closing for a ``BaseStreamWrapper`` subclass."""

    _stream: Any
    _started: bool
    _complete: bool
    _error: bool
    _error_type: str | None

    def __aiter__(self) -> Any:
        return self

    async def __anext__(self) -> Any:
        self._started = True
        while True:
            try:
                chunk = await self._stream.__anext__()
            except StopAsyncIteration:
                self._complete = True
                self._finish()  # type: ignore[attr-defined]
                raise
            except BaseException as e:
                self._fail(e)  # type: ignore[attr-defined]
                raise
            self._observe(chunk)  # type: ignore[attr-defined]
            if not self._is_internal_chunk(chunk):  # type: ignore[attr-defined]
                return chunk

    async def close(self) -> None:
        """Record the call and close the underlying stream."""
        self._finish()  # type: ignore[attr-defined]
        # SDK streams expose ``close``; plain async generators expose ``aclose``.
        close = getattr(self._stream, "close", None) or getattr(
            self._stream, "aclose", None
        )
        if close is None:
            return
        result = close()
        if inspect.isawaitable(result):
            await result

    async def aclose(self) -> None:
        await self.close()

    async def __aenter__(self) -> Any:
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: types.TracebackType | None,
    ) -> None:
        if exc_type is not None:
            self._error = True
            self._error_type = exc_type.__name__
        await self.close()
