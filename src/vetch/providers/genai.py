"""Google GenAI SDK provider wrapper.

This module handles patching the Google GenAI Python SDK to capture
inference metadata without reading prompt/completion content.

Supports:
- Sync content generation (client.models.generate_content)
- Async content generation (client.aio.models.generate_content)
- Embeddings (client.models.embed_content)
- Streaming (client.models.generate_content_stream / aio.models.generate_content_stream)

Privacy guarantee: We only read model, usage, and timing metadata.
"""

from __future__ import annotations

import contextlib
import logging
import re
import sys
import threading
import weakref
from collections.abc import AsyncGenerator, Generator
from typing import TYPE_CHECKING, Any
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
    patch_init,
    restore_instance_method,
)
from vetch.compat import get_genai_version, warn_if_untested
from vetch.context import get_active_context, mark_call_start
from vetch.providers._google_usage import build_google_usage, extract_cached_tokens
from vetch.proxy import is_vetch_patched

if TYPE_CHECKING:
    from vetch.schema import Usage

logger = logging.getLogger(__name__)

# Pre-compiled regex for model name normalization
_VERSION_SUFFIX_PATTERN = re.compile(r"-\d{3,4}$")

# Thread-safe per-client storage for original methods
_client_originals: WeakKeyDictionary[Any, Any] = WeakKeyDictionary()
_client_lock = threading.Lock()

# Module-level storage for original Client.__init__ (strong reference)
_module_original_init: Any = None


@fail_open_metering
def _capture_genai_error(model_kwarg: Any, exc: BaseException) -> None:
    """Capture error metadata to active context before re-raising."""
    from vetch.wrapper import auto_context_for_instrumented_call

    model = _normalize_model_name(str(model_kwarg)) if model_kwarg else "unknown"
    ctx = get_active_context()
    if ctx is not None:
        ctx.capture(
            model=model,
            provider="google_genai",
            error=True,
            error_type=type(exc).__name__,
            complete=False,
        )
    else:
        with auto_context_for_instrumented_call("google_genai"):
            inner_ctx = get_active_context()
            if inner_ctx is not None:
                inner_ctx.capture(
                    model=model,
                    provider="google_genai",
                    error=True,
                    error_type=type(exc).__name__,
                    complete=False,
                )


class _GenAIStreamWrapper(BaseStreamWrapper):
    """Sync wrapper for Google GenAI streaming responses.

    Iterates over chunks, extracts usage from the final chunk,
    and emits a single tracking event on stream completion or error.
    """

    def __init__(self, stream: Any, model: str) -> None:
        super().__init__(stream)
        self._model = model
        self._final_usage: Usage | None = None
        self._cache_read_tokens: int | None = None

    def _process_chunk(self, chunk: Any) -> None:
        usage_metadata = getattr(chunk, "usage_metadata", None)
        if usage_metadata:
            self._final_usage = build_google_usage(usage_metadata)
            self._cache_read_tokens = extract_cached_tokens(usage_metadata)
        text = getattr(chunk, "text", None)
        if text:
            self._accumulated_chars += len(text)

    def _capture_to_context(self) -> None:
        if self._captured:
            return
        self._captured = True

        from vetch.wrapper import auto_context_for_instrumented_call

        with auto_context_for_instrumented_call("google_genai"):
            ctx = get_active_context()
            if ctx is None:
                return
            ctx.capture(
                model=self._model,
                provider="google_genai",
                usage=self._final_usage,
                cache_read_tokens=self._cache_read_tokens,
                is_stream=True,
                accumulated_chars=self._accumulated_chars,
                complete=self._complete,
                error=self._error,
                error_type=self._error_type,
                warnings=self._stream_warnings(),
            )


class _AsyncGenAIStreamWrapper(AsyncStreamMixin, _GenAIStreamWrapper):  # type: ignore[misc]
    """Async wrapper for Google GenAI streaming responses."""


@fail_open_metering
def _capture_genai_response(response: Any, requested_model: Any = None) -> None:
    """Report a non-streaming response to the active context."""
    usage, cache_read, cache_create = extract_usage(response)
    model = extract_model(response)
    if model == "unknown" and isinstance(requested_model, str):
        model = _normalize_model_name(requested_model)

    ctx = get_active_context()
    if ctx is None:
        return

    from vetch.capabilities import (
        extract_genai_tools_invoked,
        merge_capability_capture,
    )

    invoked, tool_count = extract_genai_tools_invoked(response)
    cap_kwargs = merge_capability_capture(
        tools_invoked=invoked,
        tool_call_count=tool_count,
    )
    if ctx.attribution_model:
        model = ctx.attribution_model
    ctx.capture(
        model=model,
        provider="google_genai",
        usage=usage,
        cache_read_tokens=cache_read,
        cache_creation_tokens=cache_create,
        **cap_kwargs,
    )


def _record_reroute_fallback(exc: Exception, original_model: str) -> None:
    message = (
        f"STALL-001 reroute failed ({type(exc).__name__}); "
        f"falling back to original model {original_model}"
    )
    logger.warning(message)
    ctx = get_active_context()
    if ctx is not None:
        ctx.warnings.append(message)


class _WeakMethodWrapper:
    """Wrapper that holds weak reference to client to avoid GC cycles.

    Problem: Closures that capture `client` create reference cycles:
      client -> method -> closure -> client

    Solution: Use weak reference to client in wrapper class.
    """

    __slots__ = ("_client_ref", "_method_name", "_originals_dict")

    def __init__(
        self, client: Any, method_name: str, originals_dict: WeakKeyDictionary[Any, Any]
    ) -> None:
        self._client_ref = weakref.ref(client)
        self._method_name = method_name
        self._originals_dict = originals_dict

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        from vetch.wrapper import auto_context_for_instrumented_call

        client = self._client_ref()
        if client is None:
            raise RuntimeError("Client was garbage collected")
        mark_call_start()

        original = self._originals_dict[client][self._method_name]

        # Auto-create context if needed, or use existing manual wrap() context
        with auto_context_for_instrumented_call("google_genai"):
            # v0.4.0: Stall circuit breaker. Only applied to generation
            # methods — embeddings won't ever trigger STALL-001 and we
            # don't want to substitute an embedding model.
            rerouted = False
            original_model: str | None = None
            if "generate_content" in self._method_name:
                from vetch.capabilities import stage_request_tools

                stage_request_tools("google_genai", kwargs)
                ctx = get_active_context()
                rerouted, original_model = apply_stall_action(kwargs, ctx)
                if rerouted and original_model and ctx is not None:
                    ctx.attribution_model = original_model

            try:
                if isinstance(original, tuple):
                    orig_func, orig_self = original
                    response = orig_func(orig_self, *args, **kwargs)
                else:
                    response = original(*args, **kwargs)
            except Exception as e:
                if rerouted and original_model and looks_like_param_mismatch(e):
                    _record_reroute_fallback(e, original_model)
                    kwargs["model"] = original_model
                    try:
                        if isinstance(original, tuple):
                            orig_func, orig_self = original
                            response = orig_func(orig_self, *args, **kwargs)
                        else:
                            response = original(*args, **kwargs)
                    except Exception as retry_e:
                        _capture_genai_error(kwargs.get("model"), retry_e)
                        raise
                else:
                    _capture_genai_error(kwargs.get("model"), e)
                    raise

            # If the response is a stream (has __next__ but no usage_metadata),
            # wrap it so usage is captured at iteration time.
            if hasattr(response, "__next__") and not hasattr(response, "usage_metadata"):
                model_name = _normalize_model_name(str(kwargs.get("model", "unknown")))
                return _GenAIStreamWrapper(response, model_name)

            _capture_genai_response(response, kwargs.get("model"))
            return response


class _WeakAsyncMethodWrapper:
    """Async version of _WeakMethodWrapper."""

    __slots__ = ("_client_ref", "_method_name", "_originals_dict")

    def __init__(
        self, client: Any, method_name: str, originals_dict: WeakKeyDictionary[Any, Any]
    ) -> None:
        self._client_ref = weakref.ref(client)
        self._method_name = method_name
        self._originals_dict = originals_dict

    async def __call__(self, *args: Any, **kwargs: Any) -> Any:
        from vetch.wrapper import async_auto_context_for_instrumented_call

        client = self._client_ref()
        if client is None:
            raise RuntimeError("Client was garbage collected")
        mark_call_start()

        original = self._originals_dict[client][self._method_name]

        # Auto-create context if needed, or use existing manual wrap() context
        async with async_auto_context_for_instrumented_call("google_genai"):
            # v0.4.0: Stall circuit breaker. Generation methods only.
            rerouted = False
            original_model: str | None = None
            if "generate_content" in self._method_name:
                from vetch.capabilities import stage_request_tools

                stage_request_tools("google_genai", kwargs)
                ctx = get_active_context()
                rerouted, original_model = apply_stall_action(kwargs, ctx)
                if rerouted and original_model and ctx is not None:
                    ctx.attribution_model = original_model

            try:
                if isinstance(original, tuple):
                    orig_func, orig_self = original
                    response = await orig_func(orig_self, *args, **kwargs)
                else:
                    response = await original(*args, **kwargs)
            except Exception as e:
                if rerouted and original_model and looks_like_param_mismatch(e):
                    _record_reroute_fallback(e, original_model)
                    kwargs["model"] = original_model
                    try:
                        if isinstance(original, tuple):
                            orig_func, orig_self = original
                            response = await orig_func(orig_self, *args, **kwargs)
                        else:
                            response = await original(*args, **kwargs)
                    except Exception as retry_e:
                        _capture_genai_error(kwargs.get("model"), retry_e)
                        raise
                else:
                    _capture_genai_error(kwargs.get("model"), e)
                    raise

            # If the response is an async stream, wrap it for deferred capture.
            if hasattr(response, "__anext__") and not hasattr(response, "usage_metadata"):
                model_name = _normalize_model_name(str(kwargs.get("model", "unknown")))
                return _AsyncGenAIStreamWrapper(response, model_name)

            _capture_genai_response(response, kwargs.get("model"))
            return response


@fail_open_metering
def _capture_genai_embedding(response: Any, kwargs: dict[str, Any]) -> None:
    """Report an embedding call (usage has ``prompt_token_count`` only)."""
    usage_metadata = getattr(response, "usage_metadata", None)
    ctx = get_active_context()
    if not usage_metadata or ctx is None:
        return

    model = kwargs.get("model", "text-embedding-004")
    if isinstance(model, str):
        model = _normalize_model_name(model)

    input_tokens = getattr(usage_metadata, "prompt_token_count", 0)
    ctx.capture(
        model=model,
        provider="google_genai",
        usage={
            "text": {
                "input_tokens": input_tokens,
                "output_tokens": 0,  # Embeddings don't generate tokens
                "total_tokens": input_tokens,
            }
        },
        is_embedding=True,
    )


class _WeakEmbedWrapper:
    """Wrapper for embed_content with weak reference."""

    __slots__ = ("_client_ref", "_method_name", "_originals_dict")

    def __init__(
        self, client: Any, method_name: str, originals_dict: WeakKeyDictionary[Any, Any]
    ) -> None:
        self._client_ref = weakref.ref(client)
        self._method_name = method_name
        self._originals_dict = originals_dict

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        from vetch.wrapper import auto_context_for_instrumented_call

        client = self._client_ref()
        if client is None:
            raise RuntimeError("Client was garbage collected")
        mark_call_start()

        original = self._originals_dict[client][self._method_name]

        # Auto-create context if needed, or use existing manual wrap() context
        with auto_context_for_instrumented_call("google_genai"):
            if isinstance(original, tuple):
                orig_func, orig_self = original
                response = orig_func(orig_self, *args, **kwargs)
            else:
                response = original(*args, **kwargs)

            _capture_genai_embedding(response, kwargs)
            return response


def extract_usage(response: Any) -> tuple[Usage | None, int | None, int | None]:
    """Extract usage metadata from Google GenAI response.

    Args:
        response: Google GenAI GenerateContentResponse object.

    Returns:
        Tuple of (Usage dict, cache_read_tokens, cache_creation_tokens).
    """
    usage_metadata = getattr(response, "usage_metadata", None)
    if usage_metadata is None:
        return None, None, None

    # Writes to an explicit cache are billed when the cache is created, not per
    # call, so there is no cache-creation count here.
    return build_google_usage(usage_metadata), extract_cached_tokens(usage_metadata), None


def _normalize_model_name(model: str) -> str:
    """Normalize Google GenAI model names.

    Strips "models/" prefix and version suffixes like "-001".

    Args:
        model: Raw model name from Google GenAI SDK.

    Returns:
        Normalized model name (e.g., "gemini-1.5-pro").
    """
    # Strip "models/" prefix
    if model.startswith("models/"):
        model = model[7:]

    # Strip version suffixes like "-001", "-002" (pattern: -NNN or -NNNN at end)
    model = _VERSION_SUFFIX_PATTERN.sub("", model)

    return model


def extract_model(response: Any) -> str:
    """Extract and normalize model name from Google GenAI response.

    Args:
        response: Google GenAI response object.

    Returns:
        Normalized model identifier string.
    """
    # The SDK reports the model that answered as ``model_version``, sometimes in
    # the form "models/gemini-1.5-pro-001", normalized to "gemini-1.5-pro".
    model = next(
        (
            value
            for value in (getattr(response, name, None) for name in ("model_version", "model_name"))
            if isinstance(value, str) and value
        ),
        "unknown",
    )

    if model == "unknown":
        return model

    return _normalize_model_name(model)


# (name in _client_originals, path from the client to the object, method, wrapper)
_CLIENT_METHODS: tuple[tuple[str, tuple[str, ...], str, Any], ...] = (
    ("generate_content", ("models",), "generate_content", _WeakMethodWrapper),
    ("generate_content_stream", ("models",), "generate_content_stream", _WeakMethodWrapper),
    ("embed_content", ("models",), "embed_content", _WeakEmbedWrapper),
    ("aio_generate_content", ("aio", "models"), "generate_content", _WeakAsyncMethodWrapper),
    (
        "aio_generate_content_stream",
        ("aio", "models"),
        "generate_content_stream",
        _WeakAsyncMethodWrapper,
    ),
)


def _metered_call(key: str, wrapper_cls: Any) -> Any:
    def metered(resource: Any, original: Any) -> Any:
        originals = HookedOriginal(resource, {key: (original, resource)})
        return wrapper_cls(resource, key, originals)

    return metered


def hook_methods(module_name: str, module: Any) -> None:
    """Hook the resource classes in ``module`` (see ``vetch._instrumentation``)."""
    for key, path, method_name, wrapper_cls in _CLIENT_METHODS:
        hook_method(
            getattr(module, "AsyncModels" if "aio" in path else "Models", None),
            method_name,
            _metered_call(key, wrapper_cls),
        )


def patch_client(client: Any) -> None:
    """Patch a Google GenAI client to track inference.

    The fallback for a client whose classes ``hook_methods`` did not find. Methods
    that are recorded already are left alone.

    Args:
        client: google.genai.Client instance to patch.
    """
    if is_vetch_patched(client):
        return

    with _client_lock:
        if is_vetch_patched(client):
            return

        originals: dict[str, Any] = {}
        for key, path, method_name, wrapper_cls in _CLIENT_METHODS:
            resource = client
            for attribute in path:
                resource = getattr(resource, attribute, None)
            method = getattr(resource, method_name, None)
            if method is None or is_metered(method):
                continue
            original = original_of(method)
            # A real method is stored unbound next to the object it belongs to. A
            # test double is called as it is.
            originals[key] = (
                (original, resource) if hasattr(method, "__func__") else original
            )
            setattr(resource, method_name, wrapper_cls(client, key, _client_originals))

        if not originals:
            return
        _client_originals[client] = originals
        client.vetch_patched = True
        logger.debug(f"Patched Google GenAI client: {client}")


def unpatch_client(client: Any) -> None:
    """Remove vetch patches from a Google GenAI client.

    Args:
        client: google.genai.Client instance to unpatch.
    """
    if not is_vetch_patched(client):
        return

    with _client_lock:
        originals = _client_originals.pop(client, None)
        if originals is None:
            return

        for key, path, method_name, _ in _CLIENT_METHODS:
            original = originals.get(key)
            if original is None:
                continue
            resource = client
            for attribute in path:
                resource = getattr(resource, attribute)
            if isinstance(original, tuple):
                restore_instance_method(resource, method_name, original[0])
            else:
                setattr(resource, method_name, original)

        delattr(client, "vetch_patched")
        logger.debug(f"Unpatched Google GenAI client: {client}")


@contextlib.contextmanager
def track_genai(client: Any) -> Generator[Any, None, None]:
    """Context manager to temporarily track a Google GenAI client (sync).

    Example:
        >>> import google.genai as genai
        >>> from vetch.providers.genai import track_genai
        >>>
        >>> client = genai.Client(api_key="...")
        >>> with track_genai(client):
        ...     response = client.models.generate_content(
        ...         model="gemini-1.5-pro",
        ...         contents="Hello!",
        ...     )

    Args:
        client: google.genai.Client instance to track.

    Yields:
        The patched client.
    """
    patch_client(client)
    try:
        yield client
    finally:
        unpatch_client(client)


@contextlib.asynccontextmanager
async def atrack_genai(client: Any) -> AsyncGenerator[Any, None]:
    """Async context manager to temporarily track a Google GenAI client.

    Example:
        >>> import google.genai as genai
        >>> from vetch.providers.genai import atrack_genai
        >>>
        >>> client = genai.Client(api_key="...")
        >>> async with atrack_genai(client):
        ...     response = await client.aio.models.generate_content(
        ...         model="gemini-2.0-flash",
        ...         contents="Hello!",
        ...     )

    Args:
        client: google.genai.Client instance to track.

    Yields:
        The patched client.
    """
    patch_client(client)
    try:
        yield client
    finally:
        unpatch_client(client)


# Module-level instrumentation (for vetch.instrument())
_module_instrumented = False


def instrument_genai_module() -> bool:
    """Instrument the google.genai module for automatic tracking.

    This patches the default Client constructor to automatically track
    all GenAI API calls without needing explicit context managers.

    Returns:
        True if instrumentation succeeded, False if module not available.

    Example:
        >>> import vetch
        >>> vetch.instrument()
        >>> import google.genai as genai  # Calls this function
        >>> client = genai.Client(api_key="...")
        >>> # All calls are now automatically tracked!
    """
    global _module_instrumented, _module_original_init

    if _module_instrumented:
        return True

    # Not an import statement: see instrument_openai_module.
    genai: Any = sys.modules.get("google.genai")
    if genai is None:
        return False

    try:
        _module_original_init = patch_init(genai.Client, patch_client)
    except Exception as e:
        report_not_hooked("google.genai", e)
        return False

    _module_instrumented = True
    warn_if_untested(get_genai_version())
    logger.info("Google GenAI module instrumented for automatic tracking")
    return True


def uninstrument_genai_module() -> bool:
    """Remove instrumentation from the google.genai module.

    Returns:
        True if uninstrumentation succeeded, False otherwise.
    """
    global _module_instrumented, _module_original_init

    if not _module_instrumented:
        return True

    # Restore original Client.__init__ if we have it
    if _module_original_init is not None:
        try:
            import google.genai as genai

            genai.Client.__init__ = _module_original_init  # type: ignore[method-assign]
            _module_original_init = None
        except ImportError:
            pass

    _module_instrumented = False
    logger.info("Google GenAI module uninstrumented")
    return True
