"""Vertex AI SDK provider wrapper.

This module handles patching the Google Vertex AI Python SDK to capture
inference metadata without reading prompt/completion content.

Supports:
- Sync completions (model.generate_content)
- Async completions (model.generate_content_async)
- Streaming completions (stream=True)
- Async streaming completions (stream=True)

Privacy guarantee: We only read model, usage, and timing metadata.
"""

from __future__ import annotations

import functools
import inspect
import logging
import re
import threading
import weakref
from typing import TYPE_CHECKING, Any, NamedTuple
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
)
from vetch.compat import get_vertexai_version, warn_if_untested
from vetch.context import get_active_context, mark_call_start
from vetch.providers._google_usage import build_google_usage, extract_cached_tokens

if TYPE_CHECKING:
    from vetch.schema import Usage

logger = logging.getLogger(__name__)


class _ModelOriginals(NamedTuple):
    """Stores original methods for a single model instance."""

    generate: Any
    generate_async: Any


# Thread-safe per-model storage for original methods
_model_originals: WeakKeyDictionary[Any, _ModelOriginals] = WeakKeyDictionary()
_model_lock = threading.Lock()


def _record_reroute_fallback(exc: Exception, original_model: str) -> None:
    message = (
        f"STALL-001 reroute failed ({type(exc).__name__}); "
        f"falling back to original model {original_model}"
    )
    logger.warning(message)
    ctx = get_active_context()
    if ctx is not None:
        ctx.warnings.append(message)


def _bind(original: Any, model: Any) -> Any:
    """The SDK's methods are stored unbound, so they need their model back."""
    return functools.partial(original, model) if inspect.isfunction(original) else original


class _WeakGenerateWrapper:
    """Wrapper for sync generate_content with weak reference.

    Problem: Closures that capture `original` and `model_obj` create reference cycles:
      model -> generate_content (wrapper) -> closure -> original/model_obj -> model

    Solution: Use weak reference to model object and retrieve original from dict.
    """

    __slots__ = ("_model_ref", "_originals_dict", "vetch_patched", "_vetch_original")

    def __init__(self, model: Any, originals_dict: WeakKeyDictionary[Any, _ModelOriginals]) -> None:
        self._model_ref = weakref.ref(model)
        self._originals_dict = originals_dict

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        model = self._model_ref()
        if model is None:
            raise RuntimeError("Model object was garbage collected")
        mark_call_start()

        originals = self._originals_dict[model]
        original = _bind(originals.generate, model)
        model_name = extract_model(model)

        # v0.4.0: Stall circuit breaker. Vertex AI binds the model name to
        # the GenerativeModel instance (not kwargs), so "reroute" degrades to
        # a no-op with a warning. "kill"/"warn"/"log" all work normally.
        from vetch.capabilities import stage_request_tools

        stage_request_tools("vertexai", kwargs)
        ctx = get_active_context()
        rerouted, original_model = apply_stall_action(kwargs, ctx)
        if rerouted and original_model and ctx is not None:
            ctx.attribution_model = original_model

        is_stream = kwargs.get("stream", False)

        try:
            result = original(*args, **kwargs)

            if is_stream:
                return StreamWrapper(
                    result, model_name, region=infer_vertex_region(model)
                )

            _after_generate(result, model, *args, **kwargs)
            return result

        except Exception as e:
            if rerouted and original_model and looks_like_param_mismatch(e):
                _record_reroute_fallback(e, original_model)
                kwargs["model"] = original_model
                try:
                    result = original(*args, **kwargs)
                    if is_stream:
                        return StreamWrapper(
                    result, model_name, region=infer_vertex_region(model)
                )
                    _after_generate(result, model, *args, **kwargs)
                    return result
                except Exception as fallback_err:
                    _on_generate_error(fallback_err)
                    raise
            _on_generate_error(e)
            raise


class _WeakGenerateAsyncWrapper:
    """Async wrapper for generate_content_async with weak reference."""

    __slots__ = ("_model_ref", "_originals_dict", "vetch_patched", "_vetch_original")

    def __init__(self, model: Any, originals_dict: WeakKeyDictionary[Any, _ModelOriginals]) -> None:
        self._model_ref = weakref.ref(model)
        self._originals_dict = originals_dict

    async def __call__(self, *args: Any, **kwargs: Any) -> Any:
        model = self._model_ref()
        if model is None:
            raise RuntimeError("Model object was garbage collected")
        mark_call_start()

        originals = self._originals_dict[model]
        original = _bind(originals.generate_async, model)
        model_name = extract_model(model)

        # v0.4.0: Stall circuit breaker.
        from vetch.capabilities import stage_request_tools

        stage_request_tools("vertexai", kwargs)
        ctx = get_active_context()
        rerouted, original_model = apply_stall_action(kwargs, ctx)
        if rerouted and original_model and ctx is not None:
            ctx.attribution_model = original_model

        is_stream = kwargs.get("stream", False)

        try:
            result = await original(*args, **kwargs)

            if is_stream:
                return AsyncStreamWrapper(
                    result, model_name, region=infer_vertex_region(model)
                )

            _after_generate(result, model, *args, **kwargs)
            return result

        except Exception as e:
            if rerouted and original_model and looks_like_param_mismatch(e):
                _record_reroute_fallback(e, original_model)
                kwargs["model"] = original_model
                try:
                    result = await original(*args, **kwargs)
                    if is_stream:
                        return AsyncStreamWrapper(
                    result, model_name, region=infer_vertex_region(model)
                )
                    _after_generate(result, model, *args, **kwargs)
                    return result
                except Exception as fallback_err:
                    _on_generate_error(fallback_err)
                    raise
            _on_generate_error(e)
            raise


def extract_usage(response: Any) -> Usage | None:
    """Extract usage metadata from Vertex AI response.

    Args:
        response: Vertex AI GenerateContentResponse object.

    Returns:
        Usage dict with text token counts, or None if unavailable.
    """
    # Vertex AI uses usage_metadata attribute
    usage_metadata = getattr(response, "usage_metadata", None)
    if usage_metadata is None:
        return None

    return build_google_usage(usage_metadata)


def extract_model(model_obj: Any) -> str:
    """Extract model name from Vertex AI model object.

    Args:
        model_obj: Vertex AI GenerativeModel instance.

    Returns:
        Model identifier string.
    """
    # Try to get model name from the model object
    model_name = getattr(model_obj, "_model_name", None)
    if model_name:
        # Clean up the model name (e.g., "models/gemini-1.5-pro" -> "gemini-1.5-pro")
        if "/" in model_name:
            return str(model_name.split("/")[-1])
        return str(model_name)
    return "unknown"


def infer_region_from_endpoint(endpoint: str | None) -> str | None:
    """Infer region from Vertex AI endpoint URL.

    Supports patterns like:
    - us-central1-aiplatform.googleapis.com

    Args:
        endpoint: The API endpoint URL.

    Returns:
        Inferred region or None.
    """
    if endpoint is None:
        return None

    # Pattern: region-aiplatform.googleapis.com
    match = re.match(r"([a-z]+-[a-z]+\d+)-aiplatform\.googleapis\.com", endpoint)
    if match:
        return match.group(1)

    return None


def infer_vertex_region(model_obj: Any) -> str | None:
    """Infer GCP region from a Vertex GenerativeModel or its client."""
    location = getattr(model_obj, "location", None)
    if isinstance(location, str) and location.strip():
        return location.strip()

    for holder in (model_obj, getattr(model_obj, "_client", None)):
        if holder is None:
            continue
        for attr in ("api_endpoint", "_api_endpoint"):
            endpoint = getattr(holder, attr, None)
            if isinstance(endpoint, str):
                region = infer_region_from_endpoint(endpoint)
                if region:
                    return region
    return None


@fail_open_metering
def _after_generate(result: Any, model_obj: Any, *args: Any, **kwargs: Any) -> None:
    """Hook called after model.generate_content.

    Captures metadata from the response into the active context.
    """
    from vetch.wrapper import auto_context_for_instrumented_call

    # Check if this is a streaming response
    is_stream = kwargs.get("stream", False)

    if is_stream:
        # For streams, we can't auto-wrap here
        # Stream wrapper handles context creation
        return

    # Auto-create context if needed, or use existing manual wrap() context
    with auto_context_for_instrumented_call(
        "vertexai", region=infer_vertex_region(model_obj)
    ):
        # Non-streaming: capture immediately
        usage = extract_usage(result)
        model = extract_model(model_obj)
        usage_metadata = getattr(result, "usage_metadata", None)
        cache_read = extract_cached_tokens(usage_metadata) if usage_metadata else None

        ctx = get_active_context()
        if ctx is not None:
            from vetch.capabilities import (
                extract_genai_tools_invoked,
                merge_capability_capture,
            )

            invoked, tool_count = extract_genai_tools_invoked(result)
            cap_kwargs = merge_capability_capture(
                tools_invoked=invoked,
                tool_call_count=tool_count,
            )
            if ctx.attribution_model:
                model = ctx.attribution_model
            ctx.capture(
                model=model,
                provider="vertexai",
                usage=usage,
                cache_read_tokens=cache_read,
                is_stream=False,
                complete=True,
                **cap_kwargs,
            )


@fail_open_metering
def _on_generate_error(error: BaseException) -> None:
    """Hook called when model.generate_content fails."""
    from vetch.wrapper import auto_context_for_instrumented_call

    # Auto-create context if needed, or use existing manual wrap() context
    with auto_context_for_instrumented_call("vertexai"):
        ctx = get_active_context()
        if ctx is not None:
            ctx.capture(
                model="unknown",
                provider="vertexai",
                error=True,
                error_type=type(error).__name__,
                complete=False,
            )


class StreamWrapper(BaseStreamWrapper):
    """Wrapper for Vertex AI streaming responses.

    Counts characters without accumulating content.
    Captures final usage from the last chunk if available.
    """

    def __init__(
        self,
        stream: Any,
        model_name: str,
        region: str | None = None,
    ) -> None:
        """Initialize stream wrapper.

        Args:
            stream: The original Vertex AI stream.
            model_name: Model identifier for capture.
            region: GCP region for carbon grid lookup (optional).
        """
        super().__init__(stream)
        self._model = model_name
        self._region = region
        self._final_usage: Usage | None = None
        self._cache_read_tokens: int | None = None
        self._init_text_meter(model_name)

    def _process_chunk(self, chunk: Any) -> None:
        """Process a single chunk to update counters."""
        usage_metadata = getattr(chunk, "usage_metadata", None)
        if usage_metadata:
            self._final_usage = build_google_usage(usage_metadata)
            self._cache_read_tokens = extract_cached_tokens(usage_metadata)

        # Count characters from text content (not accumulate)
        text = getattr(chunk, "text", None)
        if text:
            self._meter_text(text)

    def _capture_to_context(self) -> None:
        """Capture final metadata to active context (or create auto-context)."""
        if self._captured:
            return
        self._captured = True

        from vetch.wrapper import auto_context_for_instrumented_call

        self._flush_text_meter()

        # Uses the enclosing wrap() if there is one, otherwise an auto-context
        # that emits as soon as this block ends.
        with auto_context_for_instrumented_call("vertexai", region=self._region):
            ctx = get_active_context()
            if ctx is None:
                return
            ctx.capture(
                model=self._model,
                provider="vertexai",
                usage=self._final_usage,
                cache_read_tokens=self._cache_read_tokens,
                is_stream=True,
                accumulated_chars=self._accumulated_chars,
                complete=self._complete,
                error=self._error,
                error_type=self._error_type,
                warnings=self._stream_warnings(),
                accumulated_tik_tokens=self._tik_token_count,
                content_type_hint=self._content_type_hint(),
            )


class AsyncStreamWrapper(AsyncStreamMixin, StreamWrapper):  # type: ignore[misc]
    """Async wrapper for Vertex AI streaming responses."""


def _wrapped_generate(original: Any, model_obj: Any) -> Any:
    """Create wrapped version of model.generate_content.

    Args:
        original: The original generate_content method.
        model_obj: The GenerativeModel instance.

    Returns:
        Wrapped method that captures metadata.
    """
    model_name = extract_model(model_obj)

    def wrapper(*args: Any, **kwargs: Any) -> Any:
        is_stream = kwargs.get("stream", False)

        try:
            result = original(*args, **kwargs)

            if is_stream:
                # Wrap the stream to capture during iteration
                return StreamWrapper(
                    result, model_name, region=infer_vertex_region(model_obj)
                )

            # Non-streaming: capture immediately
            _after_generate(result, model_obj, *args, **kwargs)
            return result

        except Exception as e:
            _on_generate_error(e)
            raise

    wrapper.vetch_patched = True  # type: ignore[attr-defined]
    wrapper._vetch_original = original  # type: ignore[attr-defined]

    return wrapper


def _wrapped_generate_async(original: Any, model_obj: Any) -> Any:
    """Create wrapped version of model.generate_content_async.

    Args:
        original: The original generate_content_async method.
        model_obj: The GenerativeModel instance.

    Returns:
        Wrapped method that captures metadata.
    """
    model_name = extract_model(model_obj)

    async def wrapper(*args: Any, **kwargs: Any) -> Any:
        is_stream = kwargs.get("stream", False)

        try:
            result = await original(*args, **kwargs)

            if is_stream:
                # Wrap the stream to capture during iteration
                return AsyncStreamWrapper(
                    result, model_name, region=infer_vertex_region(model_obj)
                )

            # Non-streaming: capture immediately
            _after_generate(result, model_obj, *args, **kwargs)
            return result

        except Exception as e:
            _on_generate_error(e)
            raise

    wrapper.vetch_patched = True  # type: ignore[attr-defined]
    wrapper._vetch_original = original  # type: ignore[attr-defined]

    return wrapper


def hook_methods(module_name: str, module: Any) -> None:
    """Hook the model class in ``module`` (see ``vetch._instrumentation``)."""
    model_cls = getattr(module, "GenerativeModel", None)
    hook_method(
        model_cls,
        "generate_content",
        lambda model, original: _WeakGenerateWrapper(
            model, HookedOriginal(model, _ModelOriginals(original, None))  # type: ignore[arg-type]
        ),
    )
    hook_method(
        model_cls,
        "generate_content_async",
        lambda model, original: _WeakGenerateAsyncWrapper(
            model, HookedOriginal(model, _ModelOriginals(None, original))  # type: ignore[arg-type]
        ),
    )


def patch_vertexai_model(model: Any) -> bool:
    """Patch a Vertex AI GenerativeModel instance.

    The fallback for a model whose class ``hook_methods`` did not find. Methods
    that are recorded already are left alone.

    Thread-safe. Each model's original methods are stored separately.

    Args:
        model: GenerativeModel instance.

    Returns:
        True if the model's calls are recorded, False otherwise.
    """
    try:
        with _model_lock:
            generate = getattr(model, "generate_content", None)
            generate_async = getattr(model, "generate_content_async", None)
            patch_sync = bool(generate) and not is_metered(generate)
            patch_async = bool(generate_async) and not is_metered(generate_async)
            if not patch_sync and not patch_async:
                return True

            originals = _ModelOriginals(
                generate=original_of(generate) if patch_sync else None,
                generate_async=original_of(generate_async) if patch_async else None,
            )
            _model_originals[model] = originals
            if patch_sync:
                wrapper: Any = _WeakGenerateWrapper(model, _model_originals)
                wrapper.vetch_patched = True
                wrapper._vetch_original = originals.generate
                model.generate_content = wrapper
            if patch_async:
                wrapper = _WeakGenerateAsyncWrapper(model, _model_originals)
                wrapper.vetch_patched = True
                wrapper._vetch_original = originals.generate_async
                model.generate_content_async = wrapper
        return True

    except Exception as e:
        logger.warning(f"Failed to patch Vertex AI model: {e}")
        return False


def unpatch_vertexai_model(model: Any) -> bool:
    """Remove Vetch patch from a Vertex AI model.

    Thread-safe. Restores original methods for this specific model.

    Args:
        model: GenerativeModel instance.

    Returns:
        True if unpatching succeeded, False otherwise.
    """
    try:
        with _model_lock:
            originals = _model_originals.pop(model, None)
            if originals is None:
                return True  # Not patched by us

            # Restore originals (may be unbound functions or direct methods)
            if originals.generate:
                if hasattr(originals.generate, "__get__"):
                    # Unbound function - bind it back to the model
                    model.generate_content = originals.generate.__get__(model, type(model))
                else:
                    model.generate_content = originals.generate

            if originals.generate_async:
                if hasattr(originals.generate_async, "__get__"):
                    # Unbound function - bind it back to the model
                    model.generate_content_async = originals.generate_async.__get__(
                        model, type(model)
                    )
                else:
                    model.generate_content_async = originals.generate_async

        logger.debug("Vertex AI model unpatched successfully")
        return True

    except Exception as e:
        logger.warning(f"Failed to unpatch Vertex AI model: {e}")
        return False


# Track if module is instrumented
_module_instrumented = False

# Store original __init__ for uninstrumentation
_original_generative_model_init: Any | None = None


def instrument_vertexai_module() -> bool:
    """Instrument the Vertex AI module to auto-track all model instances.

    Patches GenerativeModel.__init__ to automatically call patch_vertexai_client
    on every new model instance.

    Returns:
        True if instrumentation succeeded, False otherwise.
    """
    global _module_instrumented, _original_generative_model_init
    import sys

    if _module_instrumented:
        return True

    # Not an import statement: see instrument_openai_module.
    generative_models: Any = sys.modules.get("vertexai.generative_models")
    if generative_models is None:
        return False

    try:
        GenerativeModel = generative_models.GenerativeModel  # noqa: N806

        _original_generative_model_init = patch_init(GenerativeModel, patch_vertexai_model)

        _module_instrumented = True
        warn_if_untested(get_vertexai_version())
        logger.debug("Vertex AI module instrumented")
        return True

    except Exception as e:
        report_not_hooked("vertexai.generative_models", e)
        return False


def uninstrument_vertexai_module() -> bool:
    """Remove Vetch instrumentation from Vertex AI module.

    Restores the original __init__ method and clears tracking state.

    Returns:
        True if uninstrumentation succeeded, False otherwise.
    """
    global _module_instrumented, _original_generative_model_init
    import sys

    if not _module_instrumented:
        return True

    # Check for Vertex AI modules
    if not any(m in sys.modules for m in ["google.cloud.aiplatform", "vertexai"]):
        _module_instrumented = False
        return True

    try:
        from vertexai.generative_models import GenerativeModel  # type: ignore[import-not-found]

        # Atomic: restore per-model methods first, then __init__
        with _model_lock:
            for model, originals in list(_model_originals.items()):
                try:
                    if originals.generate:
                        model.generate_content = originals.generate
                    if originals.generate_async:
                        model.generate_content_async = originals.generate_async
                except Exception:
                    pass  # Model may have been garbage collected
            _model_originals.clear()

        if _original_generative_model_init is not None:
            GenerativeModel.__init__ = _original_generative_model_init

        _module_instrumented = False
        _original_generative_model_init = None
        logger.debug("Vertex AI module uninstrumented")
        return True

    except Exception as e:
        logger.debug(f"Failed to uninstrument Vertex AI module: {e}")
        return False
