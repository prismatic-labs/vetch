"""OpenAI SDK provider wrapper.

This module handles patching the OpenAI Python SDK to capture
inference metadata without reading prompt/completion content.

Supports:
- Sync completions (client.chat.completions.create)
- Async completions (await client.chat.completions.create)
- Streaming completions (stream=True)
- Async streaming completions (stream=True)
- Responses API (client.responses.create / client.responses.parse), sync + async,
  including streaming and reasoning-token accounting
- Embeddings (client.embeddings.create)

Privacy guarantee: We read model, usage, timing metadata, and output length/status.
We never store prompt or completion text.
"""

from __future__ import annotations

import logging
import re
import threading
import weakref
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
    is_async_callable,
    meter_raw_response,
    patch_init,
    raw_response_mode,
    restore_instance_method,
)
from vetch.compat import get_openai_version, warn_if_untested
from vetch.context import get_active_context, mark_call_start

if TYPE_CHECKING:
    from vetch.schema import Usage

logger = logging.getLogger(__name__)


# Thread-safe per-client storage for original methods
# Using WeakKeyDictionary so clients can be garbage collected
_client_originals: WeakKeyDictionary[Any, Any] = WeakKeyDictionary()
_client_lock = threading.Lock()

# chat.completions.parse (structured outputs) posts directly instead of going
# through create, so it has its own original. Guarded by _client_lock.
_parse_originals: WeakKeyDictionary[Any, Any] = WeakKeyDictionary()

# Responses API (client.responses.create / .parse) originals. A single
# ``responses`` object carries two patchable methods, so we store a per-object
# {method_name: original_callable} map rather than a single callable (as
# _client_originals does for chat/embeddings). Guarded by _client_lock.
_responses_originals: WeakKeyDictionary[Any, dict[str, Any]] = WeakKeyDictionary()


def _request_stream_usage(kwargs: dict[str, Any]) -> bool:
    """Ask OpenAI for the final usage chunk unless the caller already decided.

    The caller's ``stream_options`` may be absent, ``None``, the SDK's "omitted"
    sentinel, or a dict they reuse elsewhere, so it is copied and never mutated.

    Returns:
        True if the usage chunk is there only because Vetch asked for it. That
        chunk has an empty ``choices`` list, which breaks the usual
        ``chunk.choices[0]`` loop, so the stream wrapper keeps it to itself.
    """
    options = kwargs.get("stream_options")
    merged = dict(options) if isinstance(options, dict) else {}
    if "include_usage" in merged:
        return False
    merged["include_usage"] = True
    kwargs["stream_options"] = merged
    return True


def _meter_chat_result(
    result: Any,
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
    provider: str,
    stream_cls: Any,
    hide_usage_chunk: bool,
) -> Any:
    """Meter a chat completion and return what the host should receive."""
    is_stream = bool(kwargs.get("stream", False))

    def observe(value: Any) -> Any:
        if is_stream:
            return stream_cls(
                value,
                model_hint=kwargs.get("model", "unknown"),
                provider=provider,
                hide_usage_chunk=hide_usage_chunk,
            )
        _after_create(value, *args, _vetch_provider=provider, **kwargs)
        return value

    return _observe_result(result, kwargs, observe, is_stream)


def _meter_responses_result(
    result: Any,
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
    provider: str,
    stream_cls: Any,
) -> Any:
    """Meter a Responses API call and return what the host should receive."""
    is_stream = bool(kwargs.get("stream", False))

    def observe(value: Any) -> Any:
        if is_stream:
            return stream_cls(
                value, model_hint=kwargs.get("model", "unknown"), provider=provider
            )
        _after_responses_create(value, *args, _vetch_provider=provider, **kwargs)
        return value

    return _observe_result(result, kwargs, observe, is_stream)


def _observe_result(result: Any, kwargs: dict[str, Any], observe: Any, is_stream: bool) -> Any:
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


class _WeakChatWrapper:
    """Wrapper for sync chat.completions.create with weak reference.

    Problem: Closures that capture `original` (bound method) create reference cycles:
      completions -> create (wrapper) -> closure -> original (bound) -> completions

    Solution: Use weak reference to completions object and retrieve original from dict.
    """

    __slots__ = (
        "_completions_ref", "_originals_dict", "vetch_patched", "_vetch_original", "_provider"
    )

    def __init__(
        self,
        completions: Any,
        originals_dict: WeakKeyDictionary[Any, Any],
        provider: str = "openai",
    ) -> None:
        self._completions_ref = weakref.ref(completions)
        self._originals_dict = originals_dict
        self._provider = provider

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        completions = self._completions_ref()
        if completions is None:
            raise RuntimeError("Completions object was garbage collected")
        mark_call_start()

        original = self._originals_dict[completions]

        from vetch.capabilities import stage_request_tools

        stage_request_tools(self._provider, kwargs)
        ctx = get_active_context()

        # v0.4.0: Stall circuit breaker. May raise StallDetected for "kill"
        # action or mutate kwargs["model"] for "reroute" action.
        rerouted, original_model = apply_stall_action(kwargs, ctx)
        if rerouted and original_model and ctx is not None:
            ctx.attribution_model = original_model

        is_stream = bool(kwargs.get("stream", False))
        hide_usage_chunk = False

        if is_stream:
            hide_usage_chunk = _request_stream_usage(kwargs)

        try:
            result = original(completions, *args, **kwargs)
            return _meter_chat_result(
                result, args, kwargs, self._provider, StreamWrapper, hide_usage_chunk
            )

        except Exception as e:
            # Fail-open reroute: if the substituted model rejected the call
            # (e.g. parameter mismatch), retry with the original model so
            # the user's app keeps working.
            if rerouted and original_model and looks_like_param_mismatch(e):
                ctx = get_active_context()
                if ctx is not None:
                    ctx.warnings.append(
                        f"STALL-001 reroute failed ({type(e).__name__}); "
                        f"falling back to original model {original_model}"
                    )
                kwargs["model"] = original_model
                try:
                    result = original(completions, *args, **kwargs)
                    return _meter_chat_result(
                        result, args, kwargs, self._provider, StreamWrapper, hide_usage_chunk
                    )
                except Exception as fallback_err:
                    _on_create_error(fallback_err, provider=self._provider)
                    raise
            _on_create_error(e, provider=self._provider)
            raise


class _WeakAsyncChatWrapper:
    """Async wrapper for chat.completions.create with weak reference."""

    __slots__ = (
        "_completions_ref", "_originals_dict", "vetch_patched", "_vetch_original", "_provider"
    )

    def __init__(
        self,
        completions: Any,
        originals_dict: WeakKeyDictionary[Any, Any],
        provider: str = "openai",
    ) -> None:
        self._completions_ref = weakref.ref(completions)
        self._originals_dict = originals_dict
        self._provider = provider

    async def __call__(self, *args: Any, **kwargs: Any) -> Any:
        completions = self._completions_ref()
        if completions is None:
            raise RuntimeError("Completions object was garbage collected")
        mark_call_start()

        original = self._originals_dict[completions]

        from vetch.capabilities import stage_request_tools

        stage_request_tools(self._provider, kwargs)
        ctx = get_active_context()

        # v0.4.0: Stall circuit breaker.
        rerouted, original_model = apply_stall_action(kwargs, ctx)
        if rerouted and original_model and ctx is not None:
            ctx.attribution_model = original_model

        is_stream = bool(kwargs.get("stream", False))
        hide_usage_chunk = False

        if is_stream:
            hide_usage_chunk = _request_stream_usage(kwargs)

        try:
            result = await original(completions, *args, **kwargs)
            return _meter_chat_result(
                result, args, kwargs, self._provider, AsyncStreamWrapper, hide_usage_chunk
            )

        except Exception as e:
            # Fail-open reroute (see sync wrapper for rationale).
            if rerouted and original_model and looks_like_param_mismatch(e):
                ctx = get_active_context()
                if ctx is not None:
                    ctx.warnings.append(
                        f"STALL-001 reroute failed ({type(e).__name__}); "
                        f"falling back to original model {original_model}"
                    )
                kwargs["model"] = original_model
                try:
                    result = await original(completions, *args, **kwargs)
                    return _meter_chat_result(
                        result,
                        args,
                        kwargs,
                        self._provider,
                        AsyncStreamWrapper,
                        hide_usage_chunk,
                    )
                except Exception as fallback_err:
                    _on_create_error(fallback_err, provider=self._provider)
                    raise
            _on_create_error(e, provider=self._provider)
            raise


class _WeakEmbeddingsWrapper:
    """Wrapper for sync embeddings.create with weak reference."""

    __slots__ = (
        "_embeddings_ref",
        "_originals_dict",
        "_provider",
        "vetch_patched",
        "_vetch_original",
    )

    def __init__(
        self,
        embeddings: Any,
        originals_dict: WeakKeyDictionary[Any, Any],
        provider: str = "openai",
    ) -> None:
        self._embeddings_ref = weakref.ref(embeddings)
        self._originals_dict = originals_dict
        self._provider = provider

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        embeddings = self._embeddings_ref()
        if embeddings is None:
            raise RuntimeError("Embeddings object was garbage collected")
        mark_call_start()

        original = self._originals_dict[embeddings]

        try:
            result = original(embeddings, *args, **kwargs)
            _after_embeddings_create(result, *args, _vetch_provider=self._provider, **kwargs)
            return result

        except Exception as e:
            _on_embeddings_error(e, _vetch_provider=self._provider)
            raise


class _WeakAsyncEmbeddingsWrapper:
    """Async wrapper for embeddings.create with weak reference."""

    __slots__ = (
        "_embeddings_ref",
        "_originals_dict",
        "_provider",
        "vetch_patched",
        "_vetch_original",
    )

    def __init__(
        self,
        embeddings: Any,
        originals_dict: WeakKeyDictionary[Any, Any],
        provider: str = "openai",
    ) -> None:
        self._embeddings_ref = weakref.ref(embeddings)
        self._originals_dict = originals_dict
        self._provider = provider

    async def __call__(self, *args: Any, **kwargs: Any) -> Any:
        embeddings = self._embeddings_ref()
        if embeddings is None:
            raise RuntimeError("Embeddings object was garbage collected")
        mark_call_start()

        original = self._originals_dict[embeddings]

        try:
            result = await original(embeddings, *args, **kwargs)
            _after_embeddings_create(result, *args, _vetch_provider=self._provider, **kwargs)
            return result

        except Exception as e:
            _on_embeddings_error(e, _vetch_provider=self._provider)
            raise


class _WeakResponsesWrapper:
    """Wrapper for sync ``responses.create`` / ``responses.parse``.

    The Responses API (``/v1/responses``) is a separate endpoint from chat
    completions; ``parse`` calls ``self._post`` directly rather than routing
    through ``create``, so both methods must be patched independently. One
    wrapper instance is installed per (responses object, method name).
    """

    __slots__ = (
        "_responses_ref", "_originals_dict", "_method_name", "_provider",
        "vetch_patched", "_vetch_original",
    )

    def __init__(
        self,
        responses: Any,
        originals_dict: WeakKeyDictionary[Any, dict[str, Any]],
        method_name: str,
        provider: str = "openai",
    ) -> None:
        self._responses_ref = weakref.ref(responses)
        self._originals_dict = originals_dict
        self._method_name = method_name
        self._provider = provider

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        responses = self._responses_ref()
        if responses is None:
            raise RuntimeError("Responses object was garbage collected")
        mark_call_start()

        original = self._originals_dict[responses][self._method_name]
        ctx = get_active_context()

        # Stall circuit breaker (parity with chat): may raise for "kill" or
        # mutate kwargs["model"] for "reroute".
        rerouted, original_model = apply_stall_action(kwargs, ctx)
        if rerouted and original_model and ctx is not None:
            ctx.attribution_model = original_model

        try:
            result = original(responses, *args, **kwargs)
            return _meter_responses_result(
                result, args, kwargs, self._provider, ResponsesStreamWrapper
            )

        except Exception as e:
            if rerouted and original_model and looks_like_param_mismatch(e):
                ctx = get_active_context()
                if ctx is not None:
                    ctx.warnings.append(
                        f"STALL-001 reroute failed ({type(e).__name__}); "
                        f"falling back to original model {original_model}"
                    )
                kwargs["model"] = original_model
                try:
                    result = original(responses, *args, **kwargs)
                    return _meter_responses_result(
                        result, args, kwargs, self._provider, ResponsesStreamWrapper
                    )
                except Exception as fallback_err:
                    _on_create_error(fallback_err, provider=self._provider)
                    raise
            _on_create_error(e, provider=self._provider)
            raise


class _WeakAsyncResponsesWrapper:
    """Async wrapper for ``responses.create`` / ``responses.parse``."""

    __slots__ = (
        "_responses_ref", "_originals_dict", "_method_name", "_provider",
        "vetch_patched", "_vetch_original",
    )

    def __init__(
        self,
        responses: Any,
        originals_dict: WeakKeyDictionary[Any, dict[str, Any]],
        method_name: str,
        provider: str = "openai",
    ) -> None:
        self._responses_ref = weakref.ref(responses)
        self._originals_dict = originals_dict
        self._method_name = method_name
        self._provider = provider

    async def __call__(self, *args: Any, **kwargs: Any) -> Any:
        responses = self._responses_ref()
        if responses is None:
            raise RuntimeError("Responses object was garbage collected")
        mark_call_start()

        original = self._originals_dict[responses][self._method_name]
        ctx = get_active_context()

        rerouted, original_model = apply_stall_action(kwargs, ctx)
        if rerouted and original_model and ctx is not None:
            ctx.attribution_model = original_model

        try:
            result = await original(responses, *args, **kwargs)
            return _meter_responses_result(
                result, args, kwargs, self._provider, AsyncResponsesStreamWrapper
            )

        except Exception as e:
            if rerouted and original_model and looks_like_param_mismatch(e):
                ctx = get_active_context()
                if ctx is not None:
                    ctx.warnings.append(
                        f"STALL-001 reroute failed ({type(e).__name__}); "
                        f"falling back to original model {original_model}"
                    )
                kwargs["model"] = original_model
                try:
                    result = await original(responses, *args, **kwargs)
                    return _meter_responses_result(
                        result, args, kwargs, self._provider, AsyncResponsesStreamWrapper
                    )
                except Exception as fallback_err:
                    _on_create_error(fallback_err, provider=self._provider)
                    raise
            _on_create_error(e, provider=self._provider)
            raise


def _cache_write_tokens(details: Any) -> int | None:
    """Tokens written to the prompt cache, which newer models price above input.

    Already part of the prompt count. The Python SDK does not declare the field
    yet, but passes through what the API sends.
    """
    value = getattr(details, "cache_write_tokens", None)
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def extract_usage(response: Any) -> tuple[Usage | None, int | None, int | None]:
    """Extract usage metadata from OpenAI response including image tokens.

    Args:
        response: OpenAI ChatCompletion response object.

    Returns:
        Tuple of (Usage dict, cache_read_tokens, cache_creation_tokens).
    """
    usage = getattr(response, "usage", None)
    if usage is None:
        return None, None, None

    # Extract cache tokens if available (OpenAI prompt caching)
    # OpenAI includes these in prompt_tokens_details
    cache_read_tokens = None
    cache_creation_tokens = None

    prompt_details = getattr(usage, "prompt_tokens_details", None)
    if prompt_details:
        cache_read_tokens = getattr(prompt_details, "cached_tokens", None)
        cache_creation_tokens = _cache_write_tokens(prompt_details)

    # Extract image tokens if available (GPT-4 Vision, GPT-4o)
    # OpenAI API includes image tokens in prompt_tokens_details
    image_input_tokens = 0
    if prompt_details:
        # GPT-4 Vision includes image tokens separately
        image_input_tokens = getattr(prompt_details, "image_tokens", 0) or getattr(
            prompt_details, "cached_image_tokens", 0
        )

    # Extract reasoning tokens if available (o1, o3, o1-mini models)
    # OpenAI includes these in completion_tokens_details
    reasoning_tokens = 0
    completion_details = getattr(usage, "completion_tokens_details", None)
    if completion_details is not None:
        raw_reasoning = getattr(completion_details, "reasoning_tokens", 0)
        if isinstance(raw_reasoning, int):
            reasoning_tokens = raw_reasoning

    # Build usage dict with text and optional image/reasoning
    # OpenAI's completion_tokens INCLUDES reasoning_tokens, so we subtract
    # them here to avoid double-counting when the calculation engine adds
    # reasoning.output_tokens separately for energy purposes.
    completion_tokens = getattr(usage, "completion_tokens", 0)
    # Clamp against malformed usage where reasoning exceeds visible completion.
    visible_output_tokens = max(0, completion_tokens - reasoning_tokens)

    usage_dict: Usage = {
        "text": {
            "input_tokens": getattr(usage, "prompt_tokens", 0),
            "output_tokens": visible_output_tokens,
            "total_tokens": getattr(usage, "total_tokens", 0),
        }
    }

    # Add image usage if present
    if isinstance(image_input_tokens, int) and image_input_tokens > 0:
        usage_dict["image"] = {
            "input_tokens": image_input_tokens,
            "output_tokens": 0,
            "total_tokens": image_input_tokens,
            "image_count": 0,  # Not provided by OpenAI API
            "total_pixels": 0,  # Not provided by OpenAI API
        }

    # Add reasoning usage if present (o1/o3 thinking models)
    if isinstance(reasoning_tokens, int) and reasoning_tokens > 0:
        usage_dict["reasoning"] = {
            "input_tokens": 0,
            "output_tokens": reasoning_tokens,  # Generated (decode), not prefill
            "total_tokens": reasoning_tokens,
        }

    return usage_dict, cache_read_tokens, cache_creation_tokens


def extract_model(response: Any) -> str:
    """Extract model name from OpenAI response.

    Args:
        response: OpenAI ChatCompletion response object.

    Returns:
        Model identifier string.
    """
    return getattr(response, "model", "unknown")


def _visible_char_count(content: Any) -> int | None:
    """Count visible response characters without retaining response content."""
    if content is None:
        return 0
    if isinstance(content, str):
        return len(content)
    if isinstance(content, list):
        total = 0
        saw_text = False
        for part in content:
            text = getattr(part, "text", None)
            if text is None and isinstance(part, dict):
                text = part.get("text")
            if isinstance(text, str):
                saw_text = True
                total += len(text)
        return total if saw_text else None
    return None


def extract_response_diagnostics(response: Any) -> tuple[int | None, str | None]:
    """Extract privacy-safe output diagnostics from an OpenAI chat response."""
    choices = getattr(response, "choices", None)
    if not choices:
        return None, None

    first = choices[0]
    finish_reason = getattr(first, "finish_reason", None)
    if finish_reason is not None:
        finish_reason = str(finish_reason)

    message = getattr(first, "message", None)
    if message is None:
        return None, finish_reason
    return _visible_char_count(getattr(message, "content", None)), finish_reason


def _requested_max_tokens(kwargs: dict[str, Any]) -> int | None:
    raw = kwargs.get("max_completion_tokens", kwargs.get("max_tokens"))
    if isinstance(raw, bool):
        return None
    if isinstance(raw, int):
        return max(0, raw)
    return None


def extract_responses_usage(response: Any) -> tuple[Usage | None, int | None, int | None]:
    """Extract usage from an OpenAI Responses API response.

    The Responses shape differs from chat completions: ``usage.input_tokens`` /
    ``usage.output_tokens`` (not ``prompt_tokens`` / ``completion_tokens``),
    cache reads in ``usage.input_tokens_details.cached_tokens``, and reasoning
    tokens in ``usage.output_tokens_details.reasoning_tokens``.

    As with chat, ``output_tokens`` already INCLUDES reasoning tokens, so we
    subtract them from visible output and surface reasoning separately; the
    calculation engine re-adds reasoning for energy purposes.

    Returns:
        Tuple of (Usage dict, cache_read_tokens, cache_creation_tokens).
    """
    usage = getattr(response, "usage", None)
    if usage is None:
        return None, None, None

    input_tokens = getattr(usage, "input_tokens", 0) or 0
    output_tokens = getattr(usage, "output_tokens", 0) or 0
    total_tokens = getattr(usage, "total_tokens", 0) or 0

    cache_read_tokens = None
    cache_creation_tokens: int | None = None
    image_input_tokens = 0
    image_count = 0
    input_details = getattr(usage, "input_tokens_details", None)
    if input_details is not None:
        cache_read_tokens = getattr(input_details, "cached_tokens", None)
        cache_creation_tokens = _cache_write_tokens(input_details)
        # Visual input breakdown. The Responses API folds image tokens into
        # ``input_tokens``; when it also itemizes them under input_tokens_details
        # we surface the visual portion as a first-class quantity so it can be
        # priced with a visual coefficient rather than blended at the text rate.
        # Field names are not guaranteed stable across SDK versions, so read
        # defensively and degrade to text-only (no image usage) when absent —
        # the calculation layer then flags energy_completeness="text_only".
        raw_img = getattr(input_details, "image_tokens", 0) or getattr(
            input_details, "image_input_tokens", 0
        )
        if isinstance(raw_img, int) and raw_img > 0:
            image_input_tokens = raw_img
        raw_img_count = getattr(input_details, "image_count", 0)
        if isinstance(raw_img_count, int) and raw_img_count > 0:
            image_count = raw_img_count

    reasoning_tokens = 0
    output_details = getattr(usage, "output_tokens_details", None)
    if output_details is not None:
        raw_reasoning = getattr(output_details, "reasoning_tokens", 0)
        if isinstance(raw_reasoning, int):
            reasoning_tokens = raw_reasoning

    # Clamp: guard against SDK drift / malformed usage where reasoning exceeds
    # total output, which would otherwise emit negative visible-output tokens.
    visible_output_tokens = max(0, output_tokens - reasoning_tokens)

    usage_dict: Usage = {
        "text": {
            "input_tokens": input_tokens,
            "output_tokens": visible_output_tokens,
            "total_tokens": total_tokens,
        }
    }

    if image_input_tokens > 0:
        usage_dict["image"] = {
            "input_tokens": image_input_tokens,
            "output_tokens": 0,
            "total_tokens": image_input_tokens,
            "image_count": image_count,  # 0 when the API doesn't itemize a count
            "total_pixels": 0,  # not reported by the Responses API
        }

    if reasoning_tokens > 0:
        usage_dict["reasoning"] = {
            "input_tokens": 0,
            "output_tokens": reasoning_tokens,  # Generated (decode), not prefill
            "total_tokens": reasoning_tokens,
        }

    return usage_dict, cache_read_tokens, cache_creation_tokens


def extract_responses_diagnostics(response: Any) -> tuple[int | None, str | None]:
    """Extract privacy-safe output diagnostics from a Responses API response.

    Uses ``response.output_text`` (a convenience string property) for a visible
    character count without retaining content, and ``response.status`` as the
    finish reason.
    """
    status = getattr(response, "status", None)
    finish_reason = str(status) if status is not None else None

    output_text = getattr(response, "output_text", None)
    visible_chars = len(output_text) if isinstance(output_text, str) else None
    return visible_chars, finish_reason


def _requested_responses_max_tokens(kwargs: dict[str, Any]) -> int | None:
    """Responses API caps output with ``max_output_tokens``."""
    raw = kwargs.get("max_output_tokens")
    if isinstance(raw, bool):
        return None
    if isinstance(raw, int):
        return max(0, raw)
    return None


def extract_embeddings_usage(response: Any) -> Usage | None:
    """Extract usage metadata from OpenAI embeddings response.

    Args:
        response: OpenAI CreateEmbeddingResponse object.

    Returns:
        Usage dict with input tokens only (embeddings don't generate output).
    """
    usage = getattr(response, "usage", None)
    if usage is None:
        return None

    # Embeddings only consume input tokens, no output generation
    usage_dict: Usage = {
        "text": {
            "input_tokens": getattr(usage, "prompt_tokens", 0),
            "output_tokens": 0,  # Embeddings don't generate tokens
            "total_tokens": getattr(usage, "total_tokens", 0),
        }
    }

    return usage_dict


def infer_region_from_base_url(base_url: str | None) -> str | None:
    """Infer region from OpenAI base URL.

    Supports Azure OpenAI URL patterns:
    - https://eastus.api.cognitive.microsoft.com/...
    - https://my-resource.openai.azure.com/... (uses resource name)

    Args:
        base_url: The client's base URL.

    Returns:
        Inferred region or None.
    """
    if base_url is None:
        return None

    # Azure pattern: region in subdomain
    azure_match = re.match(r"https://([a-z0-9-]+)\.(api\.cognitive|openai\.azure)", base_url)
    if azure_match:
        return azure_match.group(1)

    return None


# Official OpenAI / Azure-OpenAI hosts. Anything pointed here uses OpenAI energy
# and list pricing. A proxy/gateway that forwards to real OpenAI but presents a
# different host is, by design, treated as openai-compatible (cost left unknown)
# rather than silently billed OpenAI rates — opt back in with VETCH_SELF_HOSTED
# unset and a recognised host, or set the provider explicitly.
_OPENAI_OFFICIAL_HOST_SUFFIXES = (
    "api.openai.com",
    "openai.azure.com",
    "api.cognitive.microsoft.com",
)


def _is_private_host(host: str) -> bool:
    """True for loopback / .local / RFC-1918 private hosts (self-hosted)."""
    host = host.strip("[]")  # strip IPv6 brackets
    if host in ("localhost", "127.0.0.1", "::1") or host.endswith(".local"):
        return True
    try:
        import ipaddress

        return ipaddress.ip_address(host).is_private
    except ValueError:
        return False


def _infer_openai_provider(base_url: str | None) -> str:
    """Classify an OpenAI-SDK client by its base_url into a provider label.

    Four buckets:

    - ``"openai"`` — official OpenAI or Azure-OpenAI, or no base_url. OpenAI
      energy + list pricing.
    - ``"ollama"`` — local Ollama OpenAI-compat endpoint (``OLLAMA_HOST`` or
      ``:11434``). Ollama calibrations apply.
    - ``"self-hosted"`` — loopback / private-network / ``VETCH_SELF_HOSTED`` host.
      Calibration energy; no per-token list price (you pay for the hardware).
    - ``"openai-compatible"`` — any other non-OpenAI host (vLLM/TGI/LM Studio on a
      public host, or an aggregator like OpenRouter/Together/Groq). Energy is
      resolved from the model registry, but OpenAI list pricing is **not**
      applied — cost is left unknown rather than wrong.
    """
    import os
    from urllib.parse import urlparse

    if os.environ.get("OLLAMA_HOST"):
        return "ollama"
    if os.environ.get("VETCH_SELF_HOSTED", "").lower() in ("1", "true", "yes"):
        return "self-hosted"

    if base_url is None:
        return "openai"

    host = (urlparse(base_url).hostname or "").lower()
    if not host:
        return "openai"

    if any(host == s or host.endswith("." + s) for s in _OPENAI_OFFICIAL_HOST_SUFFIXES):
        return "openai"

    if ":11434" in base_url or host == "ollama":
        return "ollama"

    if _is_private_host(host):
        return "self-hosted"

    return "openai-compatible"


def _price_mode(response: Any) -> dict[str, Any] | None:
    """The service tier OpenAI says it used (flex, priority/fast, default)."""
    tier = getattr(response, "service_tier", None)
    return {"service_tier": tier} if isinstance(tier, str) and tier else None


@fail_open_metering
def _after_create(
    result: Any, *args: Any, _vetch_provider: str = "openai", **kwargs: Any
) -> None:
    """Hook called after chat.completions.create.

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
    with auto_context_for_instrumented_call(_vetch_provider):
        # Non-streaming: capture immediately
        usage, cache_read, cache_create = extract_usage(result)
        model = extract_model(result)
        visible_chars, finish_reason = extract_response_diagnostics(result)

        from vetch.capabilities import (
            extract_openai_tools_invoked,
            merge_capability_capture,
        )

        invoked, tool_count = extract_openai_tools_invoked(result)
        cap_kwargs = merge_capability_capture(
            tools_invoked=invoked,
            tool_call_count=tool_count,
        )

        # Get active context (either auto-created or manual wrap())
        ctx = get_active_context()
        if ctx is not None:
            if ctx.attribution_model:
                model = ctx.attribution_model
            ctx.capture(
                model=model,
                provider=_vetch_provider,
                usage=usage,
                is_stream=False,
                complete=True,
                cache_read_tokens=cache_read,
                cache_creation_tokens=cache_create,
                visible_output_chars=visible_chars,
                finish_reason=finish_reason,
                requested_max_tokens=_requested_max_tokens(kwargs),
                price_mode=_price_mode(result),
                **cap_kwargs,
            )


@fail_open_metering
def _on_create_error(error: BaseException, provider: str = "openai") -> None:
    """Hook called when chat.completions.create fails."""
    from vetch.wrapper import auto_context_for_instrumented_call

    with auto_context_for_instrumented_call(provider):
        ctx = get_active_context()
        if ctx is not None:
            ctx.capture(
                model="unknown",
                provider=provider,
                error=True,
                error_type=type(error).__name__,
                complete=False,
            )


@fail_open_metering
def _after_responses_create(
    result: Any, *args: Any, _vetch_provider: str = "openai", **kwargs: Any
) -> None:
    """Hook called after a non-streaming responses.create / responses.parse.

    Captures usage from the Responses shape into the active context. Streaming
    calls return early here; ResponsesStreamWrapper captures on completion.
    """
    from vetch.wrapper import auto_context_for_instrumented_call

    if kwargs.get("stream", False):
        return

    with auto_context_for_instrumented_call(_vetch_provider):
        usage, cache_read, cache_create = extract_responses_usage(result)
        model = extract_model(result)
        visible_chars, finish_reason = extract_responses_diagnostics(result)

        ctx = get_active_context()
        if ctx is not None:
            if ctx.attribution_model:
                model = ctx.attribution_model
            ctx.capture(
                model=model,
                provider=_vetch_provider,
                usage=usage,
                is_stream=False,
                complete=True,
                cache_read_tokens=cache_read,
                cache_creation_tokens=cache_create,
                visible_output_chars=visible_chars,
                finish_reason=finish_reason,
                requested_max_tokens=_requested_responses_max_tokens(kwargs),
                price_mode=_price_mode(result),
            )


@fail_open_metering
def _after_embeddings_create(
    result: Any, *args: Any, _vetch_provider: str = "openai", **kwargs: Any
) -> None:
    """Hook called after embeddings.create.

    Captures metadata from the embeddings response into the active context.
    Uses the provider inferred from the client's base_url so a self-hosted /
    OpenAI-compatible embedding endpoint is not billed OpenAI's list price.
    """
    from vetch.wrapper import auto_context_for_instrumented_call

    # Auto-create context if needed, or use existing manual wrap() context
    with auto_context_for_instrumented_call(_vetch_provider):
        usage = extract_embeddings_usage(result)
        model = extract_model(result)

        ctx = get_active_context()
        if ctx is not None:
            ctx.capture(
                model=model,
                provider=_vetch_provider,
                usage=usage,
                is_stream=False,
                is_embedding=True,  # Mark as embedding request
                complete=True,
            )


@fail_open_metering
def _on_embeddings_error(error: BaseException, _vetch_provider: str = "openai") -> None:
    """Hook called when embeddings.create fails."""
    from vetch.wrapper import auto_context_for_instrumented_call

    # Auto-create context if needed, or use existing manual wrap() context
    with auto_context_for_instrumented_call(_vetch_provider):
        ctx = get_active_context()
        if ctx is not None:
            ctx.capture(
                model="unknown",
                provider=_vetch_provider,
                error=True,
                error_type=type(error).__name__,
                is_embedding=True,
                complete=False,
            )


class StreamWrapper(BaseStreamWrapper):
    """Wrapper for OpenAI streaming responses.

    Counts characters without accumulating content.
    Captures final usage from the last chunk if available.
    """

    def __init__(
        self,
        stream: Any,
        model_hint: str = "unknown",
        provider: str = "openai",
        hide_usage_chunk: bool = False,
    ) -> None:
        """Initialize stream wrapper.

        Args:
            stream: The original OpenAI stream.
            model_hint: Model name from the request kwargs (used for tiktoken).
            provider: Provider label (e.g. "openai" or "ollama").
            hide_usage_chunk: True when the final usage chunk was requested by
                Vetch and not by the caller, so the caller must not see it.
        """
        super().__init__(stream)
        self._model = "unknown"
        self._price_mode: dict[str, Any] | None = None
        self._model_hint = model_hint if isinstance(model_hint, str) else "unknown"
        self._provider = provider
        self._hide_usage_chunk = hide_usage_chunk
        self._final_usage: Usage | None = None
        self._cache_read_tokens: int | None = None
        self._cache_creation_tokens: int | None = None
        self._stream_tool_calls: dict[int, dict[str, str]] = {}
        self._init_text_meter(model_hint)

    def _is_internal_chunk(self, chunk: Any) -> bool:
        return (
            self._hide_usage_chunk
            and bool(getattr(chunk, "usage", None))
            and not getattr(chunk, "choices", None)
        )

    def _process_chunk(self, chunk: Any) -> None:
        """Process a chunk to update counters."""
        # Extract model from first chunk
        model = getattr(chunk, "model", None)
        if model:
            self._model = model
        self._price_mode = _price_mode(chunk) or self._price_mode

        # Count characters (not accumulate content)
        # Defensive access: verify choices exists and has elements
        choices = getattr(chunk, "choices", None)
        if choices and len(choices) > 0:
            delta = getattr(choices[0], "delta", None)
            if delta:
                content = getattr(delta, "content", None)
                if content:
                    self._meter_text(content)

        from vetch.capabilities import accumulate_openai_stream_tool_call

        accumulate_openai_stream_tool_call(self._stream_tool_calls, chunk)

        # OpenAI includes usage in the final chunk with stream_options.
        if getattr(chunk, "usage", None):
            usage, cache_read, cache_creation = extract_usage(chunk)
            self._final_usage = usage
            self._cache_read_tokens = cache_read
            self._cache_creation_tokens = cache_creation

    def _capture_to_context(self) -> None:
        """Capture final metadata to active context (or create auto-context)."""
        if self._captured:
            return
        self._captured = True

        from vetch.wrapper import auto_context_for_instrumented_call

        self._flush_text_meter()

        from vetch.capabilities import finalize_openai_stream_tools, merge_capability_capture

        invoked, tool_count = finalize_openai_stream_tools(
            self._stream_tool_calls,
            complete=self._complete,
            error=self._error,
        )
        cap_kwargs = merge_capability_capture(
            tools_invoked=invoked,
            tool_call_count=tool_count,
        )

        # Uses the enclosing wrap() if there is one, otherwise an auto-context
        # that emits as soon as this block ends.
        with auto_context_for_instrumented_call(self._provider):
            ctx = get_active_context()
            if ctx is None:
                return
            model = self._model if self._model != "unknown" else self._model_hint
            if ctx.attribution_model:
                model = ctx.attribution_model
            ctx.capture(
                model=model,
                provider=self._provider,
                usage=self._final_usage,
                is_stream=True,
                accumulated_chars=self._accumulated_chars,
                complete=self._complete,
                error=self._error,
                error_type=self._error_type,
                warnings=self._stream_warnings(),
                cache_read_tokens=self._cache_read_tokens,
                cache_creation_tokens=self._cache_creation_tokens,
                accumulated_tik_tokens=self._tik_token_count,
                content_type_hint=self._content_type_hint(),
                visible_output_chars=self._accumulated_chars,
                price_mode=self._price_mode,
                **cap_kwargs,
            )


class AsyncStreamWrapper(AsyncStreamMixin, StreamWrapper):  # type: ignore[misc]
    """Async wrapper for OpenAI streaming responses."""


class ResponsesStreamWrapper(BaseStreamWrapper):
    """Wrapper for OpenAI Responses API streaming (``Stream[ResponseStreamEvent]``).

    Counts visible output characters without accumulating content and captures
    final usage from the ``response.completed`` event (which carries the full
    ``response`` object with ``usage``). Event types are duck-typed rather than
    imported, so new event kinds don't break metering: any event with a string
    ``delta`` contributes to the char count, and any event exposing
    ``response.usage`` supplies the final token counts.
    """

    def __init__(
        self, stream: Any, model_hint: str = "unknown", provider: str = "openai"
    ) -> None:
        super().__init__(stream)
        self._provider = provider
        self._model = model_hint if isinstance(model_hint, str) else "unknown"
        self._price_mode: dict[str, Any] | None = None
        self._final_usage: Usage | None = None
        self._cache_read_tokens: int | None = None
        self._cache_creation_tokens: int | None = None

    def _process_chunk(self, event: Any) -> None:
        # Text deltas (ResponseTextDeltaEvent and friends) expose a str `delta`.
        delta = getattr(event, "delta", None)
        if isinstance(delta, str):
            self._accumulated_chars += len(delta)

        # Completed/incomplete events carry the full response with usage.
        response = getattr(event, "response", None)
        if response is not None:
            model = getattr(response, "model", None)
            if model:
                self._model = model
            self._price_mode = _price_mode(response) or self._price_mode
            usage, cache_read, cache_creation = extract_responses_usage(response)
            if usage is not None:
                self._final_usage = usage
                if cache_read is not None:
                    self._cache_read_tokens = cache_read
                if cache_creation is not None:
                    self._cache_creation_tokens = cache_creation

    def _capture_to_context(self) -> None:
        if self._captured:
            return
        self._captured = True

        from vetch.wrapper import auto_context_for_instrumented_call

        with auto_context_for_instrumented_call(self._provider):
            ctx = get_active_context()
            if ctx is None:
                return
            ctx.capture(
                model=ctx.attribution_model or self._model,
                provider=self._provider,
                usage=self._final_usage,
                is_stream=True,
                accumulated_chars=self._accumulated_chars,
                complete=self._complete,
                error=self._error,
                error_type=self._error_type,
                warnings=self._stream_warnings(),
                cache_read_tokens=self._cache_read_tokens,
                cache_creation_tokens=self._cache_creation_tokens,
                visible_output_chars=self._accumulated_chars,
                price_mode=self._price_mode,
            )


class AsyncResponsesStreamWrapper(AsyncStreamMixin, ResponsesStreamWrapper):  # type: ignore[misc]
    """Async wrapper for OpenAI Responses API streaming."""


# Where the SDK defines the methods Vetch records: {module: {class: wrapper class}}.
_METHOD_WRAPPERS: dict[str, dict[str, Any]] = {
    "openai.resources.chat.completions": {
        "Completions": _WeakChatWrapper,
        "AsyncCompletions": _WeakAsyncChatWrapper,
    },
    "openai.resources.embeddings": {
        "Embeddings": _WeakEmbeddingsWrapper,
        "AsyncEmbeddings": _WeakAsyncEmbeddingsWrapper,
    },
    "openai.resources.responses": {
        "Responses": _WeakResponsesWrapper,
        "AsyncResponses": _WeakAsyncResponsesWrapper,
    },
}


def _provider_of(client: Any) -> str:
    """Classify the endpoint a client talks to from its ``base_url``."""
    base_url = getattr(client, "base_url", None)
    return _infer_openai_provider(str(base_url) if base_url is not None else None)


def hook_methods(module_name: str, module: Any) -> None:
    """Hook the resource classes in ``module`` (see ``vetch._instrumentation``)."""
    for class_name, wrapper_cls in _METHOD_WRAPPERS[module_name].items():
        for method_name in ("create", "parse"):
            hook_method(
                getattr(module, class_name, None),
                method_name,
                _metered_call(wrapper_cls, method_name),
            )


def _metered_call(wrapper_cls: Any, method_name: str) -> Any:
    def metered(resource: Any, original: Any) -> Any:
        provider = _provider_of(getattr(resource, "_client", None))
        if issubclass(wrapper_cls, (_WeakResponsesWrapper, _WeakAsyncResponsesWrapper)):
            originals = HookedOriginal(resource, {method_name: original})
            return wrapper_cls(resource, originals, method_name, provider=provider)
        return wrapper_cls(resource, HookedOriginal(resource, original), provider=provider)

    return metered


def patch_openai_client(client: Any) -> bool:
    """Patch an OpenAI client instance.

    The fallback for a client whose classes ``hook_methods`` did not find. Methods
    that are recorded already are left alone.

    Thread-safe. Each client's original method is stored separately
    using WeakKeyDictionary, allowing proper cleanup and multi-client support.

    Args:
        client: OpenAI client instance.

    Returns:
        True if the client's calls are recorded, False otherwise.
    """
    try:
        completions = getattr(getattr(client, "chat", None), "completions", None)
        if getattr(completions, "create", None) is None:
            logger.debug("OpenAI client has no chat.completions.create method, skipping patch")
            return False

        provider = _provider_of(client)
        _patch_method(completions, "create", _client_originals, "chat", provider)
        _patch_method(completions, "parse", _parse_originals, "chat", provider)
        _patch_method(
            getattr(client, "embeddings", None), "create", _client_originals, "embeddings", provider
        )
        # `parse` does not route through `create` in the SDK, so both are patched.
        responses = getattr(client, "responses", None)
        for method_name in ("create", "parse"):
            _patch_method(responses, method_name, _responses_originals, "responses", provider)
        return True

    except Exception as e:
        logger.warning(f"Failed to patch OpenAI client: {e}")
        return False


_CLIENT_WRAPPERS: dict[str, tuple[Any, Any]] = {  # (sync, async)
    "chat": (_WeakChatWrapper, _WeakAsyncChatWrapper),
    "embeddings": (_WeakEmbeddingsWrapper, _WeakAsyncEmbeddingsWrapper),
    "responses": (_WeakResponsesWrapper, _WeakAsyncResponsesWrapper),
}


def _patch_method(
    resource: Any, method_name: str, originals: Any, kind: str, provider: str
) -> None:
    """Shadow one method of one client with its Vetch wrapper, unless it has one."""
    method = getattr(resource, method_name, None)
    if method is None or is_metered(method):
        return
    with _client_lock:
        method = getattr(resource, method_name, None)
        if method is None or is_metered(method):
            return  # Another thread was first.
        original = original_of(method)
        wrapper_cls = _CLIENT_WRAPPERS[kind][1 if is_async_callable(original) else 0]
        if kind == "responses":
            originals.setdefault(resource, {})[method_name] = original
            wrapper = wrapper_cls(resource, originals, method_name, provider=provider)
        else:
            originals[resource] = original
            wrapper = wrapper_cls(resource, originals, provider=provider)
        wrapper.vetch_patched = True
        wrapper._vetch_original = original
        setattr(resource, method_name, wrapper)


def unpatch_openai_client(client: Any) -> bool:
    """Remove Vetch patch from an OpenAI client.

    Thread-safe. Restores the original method for this specific client.

    Args:
        client: OpenAI client instance.

    Returns:
        True if unpatching succeeded, False otherwise.
    """
    try:
        completions = getattr(client, "chat", None)
        if completions is None:
            return False

        completions = getattr(completions, "completions", None)
        if completions is None:
            return False

        # Thread-safe: retrieve and remove original for chat completions
        with _client_lock:
            original = _client_originals.pop(completions, None)
        if original is not None:
            restore_instance_method(completions, "create", original)
        with _client_lock:
            parse_original = _parse_originals.pop(completions, None)
        if parse_original is not None:
            restore_instance_method(completions, "parse", parse_original)

        # Unpatch embeddings if it was patched
        embeddings = getattr(client, "embeddings", None)
        if embeddings:
            with _client_lock:
                embeddings_original = _client_originals.pop(embeddings, None)
            if embeddings_original is not None:
                restore_instance_method(embeddings, "create", embeddings_original)

        # Unpatch responses methods if patched
        responses = getattr(client, "responses", None)
        if responses is not None:
            with _client_lock:
                responses_originals = _responses_originals.pop(responses, None)
            if responses_originals:
                for method_name, original in responses_originals.items():
                    restore_instance_method(responses, method_name, original)

        logger.debug("OpenAI client unpatched successfully")
        return True

    except Exception as e:
        logger.warning(f"Failed to unpatch OpenAI client: {e}")
        return False


# Track if module is instrumented
_module_instrumented = False
_module_instrumentation_lock = threading.Lock()

# Store original __init__ methods for uninstrumentation
_original_openai_init: Any | None = None
_original_async_openai_init: Any | None = None


def instrument_openai_module() -> bool:
    """Instrument the OpenAI module to auto-track all client instances.

    Patches the OpenAI class __init__ to automatically call patch_openai_client
    on every new client instance.

    Thread-safe: uses lock to prevent race conditions during instrumentation.

    Returns:
        True if instrumentation succeeded, False otherwise.
    """
    global _module_instrumented, _original_openai_init, _original_async_openai_init
    import sys

    # Fast path without lock
    if _module_instrumented:
        return True

    if "openai" not in sys.modules:
        return False

    # Acquire lock for instrumentation
    with _module_instrumentation_lock:
        # Double-check after acquiring lock (another thread may have instrumented)
        if _module_instrumented:
            return True

        try:
            # Not an import statement: that could wait for another thread which is
            # importing openai, and which needs this lock to finish.
            openai = sys.modules["openai"]

            _original_openai_init = patch_init(openai.OpenAI, patch_openai_client)
            if hasattr(openai, "AsyncOpenAI"):
                _original_async_openai_init = patch_init(
                    openai.AsyncOpenAI, patch_openai_client
                )

            _module_instrumented = True
            warn_if_untested(get_openai_version())
            logger.debug("OpenAI module instrumented")
            return True

        except Exception as e:
            report_not_hooked("openai", e)
            return False


def uninstrument_openai_module() -> bool:
    """Remove Vetch instrumentation from OpenAI module.

    Restores the original __init__ methods and clears tracking state.

    Returns:
        True if uninstrumentation succeeded, False otherwise.
    """
    global _module_instrumented, _original_openai_init, _original_async_openai_init
    import sys

    if not _module_instrumented:
        return True

    if "openai" not in sys.modules:
        _module_instrumented = False
        return True

    try:
        import openai  # type: ignore[import-not-found]

        # Atomic: restore all methods under lock, then clear state.
        # Order: restore per-client methods first (so in-flight calls
        # finish against originals), then restore __init__ (so new
        # clients stop getting patched), then clear registry.
        with _client_lock:
            # _client_originals holds both chat-completions and embeddings
            # resource objects; both patch ``.create``.
            for resource, original_create in list(_client_originals.items()):
                restore_instance_method(resource, "create", original_create)
            _client_originals.clear()

            for resource, original_parse in list(_parse_originals.items()):
                restore_instance_method(resource, "parse", original_parse)
            _parse_originals.clear()

            for responses, responses_originals in list(_responses_originals.items()):
                for method_name, original in responses_originals.items():
                    restore_instance_method(responses, method_name, original)
            _responses_originals.clear()

        # Restore original __init__ (after per-client cleanup)
        if _original_openai_init is not None:
            openai.OpenAI.__init__ = _original_openai_init  # type: ignore[method-assign]

        # Restore AsyncOpenAI if we patched it
        if _original_async_openai_init is not None and hasattr(openai, "AsyncOpenAI"):
            openai.AsyncOpenAI.__init__ = _original_async_openai_init  # type: ignore[method-assign]

        _module_instrumented = False
        _original_openai_init = None
        _original_async_openai_init = None
        logger.debug("OpenAI module uninstrumented")
        return True

    except Exception as e:
        logger.debug(f"Failed to uninstrument OpenAI module: {e}")
        return False
