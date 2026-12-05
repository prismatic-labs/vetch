"""Ollama Python SDK instrumentation for Vetch.

Captures model, token usage, and image counts without reading prompt content.
"""

from __future__ import annotations

import sys
from typing import Any

from vetch._instrumentation import hook_method
from vetch._streams import fail_open_metering
from vetch.context import get_active_context, mark_call_start
from vetch.schema import ImageUsage, TextUsage, Usage
from vetch.wrapper import auto_context_for_instrumented_call

_module_instrumented = False


def _count_images(kwargs: dict[str, Any]) -> int:
    images = kwargs.get("images")
    if images is None:
        image = kwargs.get("image")
        if image is not None:
            return 1
        return 0
    if isinstance(images, list):
        return len(images)
    return 1


def _usage_from_response(response: Any, n_images: int) -> Usage:
    prompt_eval = int(getattr(response, "prompt_eval_count", 0) or 0)
    eval_count = int(getattr(response, "eval_count", 0) or 0)
    text: TextUsage = {
        "input_tokens": prompt_eval,
        "output_tokens": eval_count,
        "total_tokens": prompt_eval + eval_count,
    }
    image: ImageUsage | None = None
    if n_images > 0:
        image = {
            "input_tokens": 0,
            "output_tokens": 0,
            "total_tokens": 0,
            "image_count": n_images,
        }
    result: Usage = {"text": text, "image": image, "audio": None, "video": None, "reasoning": None}
    return result


@fail_open_metering
def _capture_after(
    model: str,
    response: Any,
    kwargs: dict[str, Any],
    *,
    error: bool = False,
) -> None:
    ctx = get_active_context()
    if ctx is None:
        return
    n_images = _count_images(kwargs)
    usage = None if error else _usage_from_response(response, n_images)
    visible_chars = 0
    if not error:
        text = getattr(response, "response", None) or getattr(response, "message", None)
        if isinstance(text, str):
            visible_chars = len(text)
        elif text is not None and hasattr(text, "content"):
            visible_chars = len(str(getattr(text, "content", "")))
    cap_kwargs: dict[str, Any] = {}
    if not error:
        from vetch.capabilities import (
            extract_openai_compat_tools_invoked,
            merge_capability_capture,
        )

        invoked, tool_count = extract_openai_compat_tools_invoked(response)
        cap_kwargs = merge_capability_capture(
            tools_invoked=invoked,
            tool_call_count=tool_count,
        )
    if ctx.attribution_model:
        model = ctx.attribution_model
    ctx.capture(
        model=model,
        provider="ollama",
        usage=usage,
        accumulated_chars=visible_chars,
        complete=not error,
        error=error,
        **cap_kwargs,
    )


def _metered_call(client: Any, original: Any) -> Any:
    def call(*args: Any, **kwargs: Any) -> Any:
        model = str(kwargs.get("model") or (args[0] if args else "unknown"))
        with auto_context_for_instrumented_call("ollama", model=model):
            from vetch.capabilities import stage_request_tools

            stage_request_tools("ollama", kwargs)
            mark_call_start()
            try:
                response = original(client, *args, **kwargs)
            except Exception as exc:
                active = get_active_context()
                if active is not None:
                    active.capture(
                        model=model,
                        provider="ollama",
                        error=True,
                        error_type=type(exc).__name__,
                        complete=False,
                    )
                raise
            _capture_after(model, response, kwargs)
            return response

    return call


def hook_methods(module_name: str, module: Any) -> None:
    """Hook the client class in ``module`` (see ``vetch._instrumentation``)."""
    for method_name in ("generate", "chat"):
        hook_method(getattr(module, "Client", None), method_name, _metered_call)


def instrument_ollama_module() -> bool:
    """Hook ollama.Client generate/chat when the package is already imported."""
    global _module_instrumented
    module = sys.modules.get("ollama")
    if module is None or getattr(module, "Client", None) is None:
        return False
    hook_methods("ollama", module)
    _module_instrumented = True
    return True


def uninstrument_ollama_module() -> None:
    """Stop recording. ``vetch.uninstrument()`` takes the method hooks out."""
    global _module_instrumented
    _module_instrumented = False
