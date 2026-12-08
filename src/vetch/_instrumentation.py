"""Reaching every SDK client, whatever order the host's code runs in.

``instrument()`` and ``wrap()`` have to work for a client that already exists and
for an SDK that is imported later. Two mechanisms cover that:

- A **method hook** replaces a method on an SDK class, so it applies to every
  instance, old or new. It only calls the original unless ``instrument()`` was
  called or a ``wrap()`` block is open.
- The **import hook** sees an SDK module finish importing and hooks it then. It
  never imports an SDK itself, so unused SDKs cost nothing.

Patching each new client in its constructor stays as the fallback for an SDK
whose classes are not where Vetch expects them.
"""

from __future__ import annotations

import contextlib
import contextvars
import functools
import importlib
import importlib.abc
import inspect
import logging
import os
import sys
import threading
from collections.abc import Callable
from contextvars import ContextVar
from importlib.machinery import ModuleSpec
from typing import Any

from vetch._security import describe_error
from vetch._stall import apply_stall_action, looks_like_param_mismatch
from vetch.proxy import is_vetch_patched

logger = logging.getLogger(__name__)

# SDK modules that define the methods Vetch records. Once one is imported, the
# provider's ``hook_methods(module_name, module)`` hooks the classes in it.
_METHOD_MODULES: dict[str, str] = {
    "openai.resources.chat.completions": "openai",
    "openai.resources.embeddings": "openai",
    "openai.resources.responses": "openai",
    "anthropic.resources.messages": "anthropic",
    "google.genai.models": "genai",
    "vertexai.generative_models": "vertexai",
    "ollama": "ollama",
}

# SDK modules that define the client constructors. Once one is imported,
# ``instrument_<provider>_module()`` adds the fallback.
_CLIENT_MODULES: dict[str, tuple[str, ...]] = {
    "openai": ("openai", "azure_openai"),
    "anthropic": ("anthropic",),
    "google.genai": ("genai",),
    "vertexai.generative_models": ("vertexai",),
    "ollama": ("ollama",),
}

_WATCHED_MODULES = {*_METHOD_MODULES, *_CLIENT_MODULES}

# Guards the state below. Never held while importing anything or running SDK
# code: the import hook runs under Python's per-module import locks.
_lock = threading.Lock()
_active = False


# ---------------------------------------------------------------------------
# Method hooks
# ---------------------------------------------------------------------------

class CallCounter:
    """Counts the calls the method hooks record while a framework run is open.

    A framework callback (the LangChain handler) compares the count before and
    after a run, so that a call is not recorded twice. It is an object in a
    context variable, not a number, because frameworks make the call in a child
    task: the child sees the same object, and its count reaches the parent.
    """

    __slots__ = ("calls", "open_runs")

    def __init__(self) -> None:
        self.calls = 0
        self.open_runs = 0


_call_counter: ContextVar[CallCounter | None] = ContextVar("vetch_call_counter", default=None)


def counter_for_run() -> CallCounter:
    """The counter for a framework run starting now in this context."""
    counter = _call_counter.get()
    if counter is None or counter.open_runs == 0:
        # A fresh one, so that runs in parallel branches do not share a count.
        counter = CallCounter()
        _call_counter.set(counter)
    return counter


# (class, method name, hook, what the class itself defined before, or None if it
# inherited the method)
_method_hooks: list[tuple[type, str, Any, Any]] = []


def is_instrumented() -> bool:
    """True if ``vetch.instrument()`` is in effect."""
    return bool(getattr(sys.modules.get("vetch"), "_instrumented", False))


def is_recording() -> bool:
    """True if a call made now should be recorded."""
    from vetch.context import get_active_context

    return is_instrumented() or get_active_context() is not None


class HookedOriginal:
    """Lets a per-client wrapper serve a single call made through a method hook.

    The wrappers look their original up in a weak dictionary keyed by the SDK
    object. This stands in for that dictionary, and it keeps the object alive
    until the wrapper is done, which a coroutine needs if it is awaited after the
    host has dropped the client.
    """

    __slots__ = ("_resource", "_value")

    def __init__(self, resource: Any, value: Any) -> None:
        self._resource = resource
        self._value = value

    def __getitem__(self, _key: Any) -> Any:
        return self._value


def hook_method(cls: Any, name: str, metered: Callable[[Any, Any], Any]) -> None:
    """Route ``cls.name`` through Vetch, for existing and future instances.

    Args:
        cls: The SDK class. Anything that is not a class with a plain method of
            that name is left alone, as SDK versions differ.
        name: The method to hook. Hooking it twice is safe.
        metered: Called as ``metered(instance, original)`` for a call that should
            be recorded. Returns the callable that makes and records the call.
    """
    if not inspect.isclass(cls):
        return
    with _lock:
        original = getattr(cls, name, None)
        if not inspect.isfunction(original) or is_method_hook(original):
            return
        func: Any = original

        def prepare(resource: Any) -> Any:
            # The isinstance check leaves out classes that borrow the function
            # (``create = Messages.create``), such as Anthropic's Bedrock client.
            # Whether they see the hook would depend on import order.
            if not isinstance(resource, cls) or not is_recording():
                return None
            try:
                call = metered(resource, func)
            except Exception as e:  # noqa: BLE001 - fail-open is mandatory here
                logger.warning(
                    "vetch: could not prepare %s.%s for recording (%s); the call "
                    "continues untracked",
                    cls.__name__,
                    name,
                    e,
                )
                return None
            counter = _call_counter.get()
            if counter is not None:
                counter.calls += 1
            return call

        if inspect.iscoroutinefunction(func):

            @functools.wraps(func)
            async def async_hook(resource: Any, /, *args: Any, **kwargs: Any) -> Any:
                call = prepare(resource)
                if call is None:
                    return await func(resource, *args, **kwargs)
                return await call(*args, **kwargs)

            hook: Any = async_hook
        else:

            @functools.wraps(func)
            def sync_hook(resource: Any, /, *args: Any, **kwargs: Any) -> Any:
                call = prepare(resource)
                if call is None:
                    return func(resource, *args, **kwargs)
                return call(*args, **kwargs)

            hook = sync_hook

        hook.vetch_patched = True
        hook._vetch_original = func
        hook._vetch_method_hook = True
        own = cls.__dict__.get(name)
        setattr(cls, name, hook)
        _method_hooks.append((cls, name, hook, own))


def is_method_hook(method: Any) -> bool:
    """True if ``method`` (bound or not) is a method hook."""
    return getattr(method, "_vetch_method_hook", False) is True


def is_metered(method: Any) -> bool:
    """True if calls through this attribute are recorded without further patching."""
    return is_vetch_patched(method) and (not is_method_hook(method) or is_instrumented())


def _stall_before(kwargs: dict[str, Any]) -> tuple[bool, str | None]:
    """The one stall decision. A kill propagates; any other error degrades and proceeds."""
    from vetch.context import get_active_context
    from vetch.exceptions import StallDetected

    ctx = get_active_context()
    try:
        rerouted, original_model = apply_stall_action(kwargs, ctx)
        if rerouted and original_model and ctx is not None:
            ctx.attribution_model = original_model
        return bool(rerouted), original_model if isinstance(original_model, str) else None
    except StallDetected:
        raise
    except Exception:
        if ctx is not None:
            ctx.stall_check_degraded = True
        return False, None


def _note_reroute_failure(exc: Exception, original_model: str) -> None:
    from vetch.context import get_active_context

    ctx = get_active_context()
    if ctx is None:
        return
    ctx.warnings.append(
        f"STALL-001 reroute failed ({type(exc).__name__}); "
        f"falling back to original model {original_model}"
    )


def _retry_reroute(
    exc: Exception,
    kwargs: dict[str, Any],
    rerouted: bool,
    original_model: str | None,
    retry: bool,
    note_mismatch: Callable[[Exception, str], None] | None,
) -> bool:
    from vetch.exceptions import VetchInterrupt

    if isinstance(exc, VetchInterrupt):
        return False
    if not (retry and rerouted and original_model and looks_like_param_mismatch(exc)):
        return False
    if note_mismatch is not None:
        note_mismatch(exc, original_model)
    else:
        _note_reroute_failure(exc, original_model)
    kwargs["model"] = original_model
    return True


def invoke_with_stall(
    invoke: Callable[[], Any],
    kwargs: dict[str, Any],
    *,
    retry: bool = True,
    note_mismatch: Callable[[Exception, str], None] | None = None,
    before_call: Callable[[], None] | None = None,
) -> Any:
    """Run one metered call after the shared stall check.

    ``retry`` is false for ``messages.stream``, which has no parameter-mismatch
    retry. ``before_call`` runs once, after a reroute and before either attempt,
    so a stream can ask for a usage chunk on both.
    """
    from vetch.exceptions import VetchInterrupt

    rerouted, original_model = _stall_before(kwargs)
    if before_call is not None:
        before_call()
    try:
        return invoke()
    except VetchInterrupt:
        raise
    except Exception as exc:
        if not _retry_reroute(exc, kwargs, rerouted, original_model, retry, note_mismatch):
            raise
        return invoke()


async def invoke_with_stall_async(
    invoke: Callable[[], Any],
    kwargs: dict[str, Any],
    *,
    retry: bool = True,
    note_mismatch: Callable[[Exception, str], None] | None = None,
    before_call: Callable[[], None] | None = None,
) -> Any:
    """Async form of :func:`invoke_with_stall`."""
    from vetch.exceptions import VetchInterrupt

    rerouted, original_model = _stall_before(kwargs)
    if before_call is not None:
        before_call()
    try:
        return await invoke()
    except VetchInterrupt:
        raise
    except Exception as exc:
        if not _retry_reroute(exc, kwargs, rerouted, original_model, retry, note_mismatch):
            raise
        return await invoke()


def original_of(method: Any) -> Any:
    """The SDK's own function behind ``method``, without Vetch's method hook.

    Returned unbound, because a bound method would keep its object alive.
    """
    if is_method_hook(method):
        return method._vetch_original
    return method.__func__ if hasattr(method, "__func__") else method


def _remove_method_hooks() -> None:
    with _lock:
        while _method_hooks:
            cls, name, hook, own = _method_hooks.pop()
            # If another tool has wrapped the hook since, taking it out would
            # remove that tool too. The hook stays and only calls the original.
            if cls.__dict__.get(name) is not hook:
                continue
            with contextlib.suppress(Exception):
                if own is None:
                    delattr(cls, name)
                else:
                    setattr(cls, name, own)


# ---------------------------------------------------------------------------
# Import hook
# ---------------------------------------------------------------------------


class _SdkImportHook(importlib.abc.MetaPathFinder):
    """Finds SDK modules the normal way, and runs ``_sdk_imported`` after them."""

    def __init__(self) -> None:
        self._finding = threading.local()

    def find_spec(self, fullname: str, path: Any = None, target: Any = None) -> Any:
        if fullname not in _WATCHED_MODULES:
            return None
        # Another tool's finder may also ask all the others: do not ask in circles.
        if getattr(self._finding, "name", None) == fullname:
            return None
        self._finding.name = fullname
        try:
            for finder in list(sys.meta_path):
                find_spec = getattr(finder, "find_spec", None)
                if finder is self or find_spec is None:
                    continue
                spec = find_spec(fullname, path, target)
                if spec is not None:
                    _call_after_import(fullname, spec)
                    return spec
        finally:
            self._finding.name = None
        return None


_import_hook = _SdkImportHook()


def _call_after_import(fullname: str, spec: ModuleSpec) -> None:
    """Make executing this module also call ``_sdk_imported``.

    Only ``exec_module`` on this one loader object is shadowed, and only until it
    runs, so ``module.__loader__`` stays the loader Python chose.
    """
    loader: Any = spec.loader
    if loader is None or isinstance(loader, type) or not hasattr(loader, "exec_module"):
        return
    execute = loader.exec_module

    def exec_module(module: Any) -> None:
        with contextlib.suppress(AttributeError):
            del loader.exec_module
        execute(module)
        if getattr(module, "__name__", None) == fullname:
            _sdk_imported(fullname, sys.modules.get(fullname, module))

    try:
        loader.exec_module = exec_module
    except Exception as e:  # noqa: BLE001 - the import itself must go ahead
        logger.debug("vetch: cannot watch the import of %s (%s)", fullname, describe_error(e))


def _sdk_imported(name: str, module: Any) -> None:
    """Hook an SDK module that has just been imported, or already was."""
    try:
        if name in _METHOD_MODULES:
            _provider(_METHOD_MODULES[name]).hook_methods(name, module)
        # The constructor fallback patches clients for good, so it needs
        # instrument(); a wrap() block alone must not cause it.
        if is_instrumented():
            for provider in _CLIENT_MODULES.get(name, ()):
                getattr(_provider(provider), f"instrument_{provider}_module")()
    except Exception as e:  # noqa: BLE001 - fail-open is mandatory here
        logger.warning(
            "vetch: could not hook %s (%s); its calls will not be recorded",
            name,
            describe_error(e),
        )


def report_not_hooked(sdk_module: str, error: Exception) -> None:
    """Say that an imported SDK could not be instrumented."""
    spec = getattr(sys.modules.get(sdk_module), "__spec__", None)
    if getattr(spec, "_initializing", False) is True:
        return  # Still importing. The import hook tries again when it is done.
    logger.warning(
        "vetch: could not hook %s (%s: %s); its calls will not be recorded",
        sdk_module,
        type(error).__name__,
        describe_error(error),
    )


def _provider(name: str) -> Any:
    return importlib.import_module(f"vetch.providers.{name}")


# ---------------------------------------------------------------------------
# Thread pools
# ---------------------------------------------------------------------------

_original_submit: Any = None


def _in_vetch_scope() -> bool:
    from vetch.context import get_active_context
    from vetch.session import get_active_session

    return get_active_session() is not None or get_active_context() is not None


def propagate_to_thread_pools() -> None:
    """Let work submitted to a thread pool inside a Session or wrap() belong to it.

    A worker thread starts with an empty context, so a call made there was not
    counted by the Session (or its circuit breaker) that submitted it. While a
    Vetch scope is active, ``ThreadPoolExecutor.submit`` now runs the function in
    a copy of the submitting context, as ``asyncio.to_thread`` does. Outside one,
    it is unchanged. Plain ``threading.Thread`` is not covered.
    ``VETCH_THREAD_CONTEXT=false`` turns this off.
    """
    global _original_submit
    if _original_submit is not None:
        return
    if os.environ.get("VETCH_THREAD_CONTEXT", "").strip().lower() in ("0", "false", "no", "off"):
        return
    from concurrent.futures import ThreadPoolExecutor

    with _lock:
        if _original_submit is not None:
            return
        original: Any = ThreadPoolExecutor.submit

        @functools.wraps(original)
        def submit(self: Any, fn: Any, /, *args: Any, **kwargs: Any) -> Any:
            if _in_vetch_scope():
                return original(self, contextvars.copy_context().run, fn, *args, **kwargs)
            return original(self, fn, *args, **kwargs)

        ThreadPoolExecutor.submit = submit  # type: ignore[method-assign]
        _original_submit = original


def _restore_thread_pools() -> None:
    global _original_submit
    if _original_submit is None:
        return
    from concurrent.futures import ThreadPoolExecutor

    with _lock:
        ThreadPoolExecutor.submit = _original_submit  # type: ignore[method-assign]
        _original_submit = None


# ---------------------------------------------------------------------------
# On and off
# ---------------------------------------------------------------------------


def activate() -> None:
    """Hook the SDKs that are imported, and the others when they are.

    Called by ``instrument()`` and on entering every ``wrap()``, so it is a single
    flag check after the first time.
    """
    global _active
    if _active:
        return
    with _lock:
        if _active:
            return
        sys.meta_path.insert(0, _import_hook)
        _active = True
    propagate_to_thread_pools()
    for name in _WATCHED_MODULES:
        module = sys.modules.get(name)
        if module is not None:
            _sdk_imported(name, module)


def deactivate() -> None:
    """Put the SDK classes and the import system back as they were."""
    global _active
    with _lock:
        with contextlib.suppress(ValueError):
            sys.meta_path.remove(_import_hook)
        _active = False
    _remove_method_hooks()
    _restore_thread_pools()
