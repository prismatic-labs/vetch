"""Event emission to configured outputs.

This module handles:
- JSON serialization of InferenceEvents
- Output via standard Python logging (vetch.emitter)
- Environment variable configuration (VETCH_OUTPUT, VETCH_ENDPOINT)
"""

from __future__ import annotations

import ipaddress
import json
import logging
import os
import queue
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import weakref
from http.client import HTTPMessage
from typing import IO, TYPE_CHECKING

from vetch._security import describe_error

if TYPE_CHECKING:
    from vetch.schema import InferenceEvent

# Create logger
logger = logging.getLogger("vetch.emitter")
logger.setLevel(logging.INFO)
# Default to NullHandler so we don't spam unless configured
logger.addHandler(logging.NullHandler())
# Events are data, not log messages. Without this, an app that configures the
# root logger (``logging.basicConfig()``) printed every event in "quiet" mode.
logger.propagate = False


def _add_handler(handler: logging.Handler, formatter: logging.Formatter) -> None:
    """Attach an output handler, marked as Vetch's own so a reconfigure can remove it."""
    handler.setFormatter(formatter)
    handler._vetch_output = True  # type: ignore[attr-defined]
    logger.addHandler(handler)


def _is_loopback_host(host: str) -> bool:
    """True for localhost and a loopback address. Other names stay remote."""
    if host == "localhost" or host.endswith(".localhost"):
        return True
    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        return False
    mapped = getattr(address, "ipv4_mapped", None)
    if mapped is not None:
        return bool(mapped.is_loopback)
    return bool(address.is_loopback)


def _require_remote_endpoint(url: str) -> str:
    """Accept https, or http only when the host is loopback.

    The error text names neither the URL nor any credential in it.
    """
    parts = urllib.parse.urlsplit(url.strip())
    host = parts.hostname or ""
    if parts.scheme == "https" and host:
        return url.strip()
    if parts.scheme == "http" and _is_loopback_host(host):
        return url.strip()
    raise ValueError("remote endpoint must be https")


def _endpoint_label(url: str) -> str:
    """Scheme and host only, so a log line has no user, password, path, or query."""
    parts = urllib.parse.urlsplit(url)
    host = parts.hostname or ""
    if ":" in host:
        host = f"[{host}]"
    port = f":{parts.port}" if parts.port is not None else ""
    return f"{parts.scheme}://{host}{port}"


class _RefuseRedirects(urllib.request.HTTPRedirectHandler):
    """Refuse every redirect from an event endpoint.

    urllib copies the request's headers, Authorization included, to the
    redirect target, which may be another host, and turns a redirected POST
    into a GET without its body. An ingest endpoint has no reason to
    redirect, so a redirect is a failed delivery, never a second request.
    """

    def redirect_request(
        self,
        req: urllib.request.Request,
        fp: IO[bytes],
        code: int,
        msg: str,
        headers: HTTPMessage,
        newurl: str,
    ) -> urllib.request.Request | None:
        raise ValueError(f"event endpoint answered with a redirect ({code}); refused")


def _open_endpoint(request: urllib.request.Request, timeout: float) -> None:
    """POST ``request``. A redirect is refused (see :class:`_RefuseRedirects`)."""
    opener = urllib.request.build_opener(_RefuseRedirects)
    with opener.open(request, timeout=timeout):
        return


def _attach_http_handler(url: str, api_key: str | None, formatter: logging.Formatter) -> None:
    """Install an HTTP handler, or leave HTTP emission off when the URL is refused."""
    try:
        handler = HttpHandler(url, api_key=api_key)
    except ValueError:
        sys.stderr.write(
            "Vetch WARNING: a remote endpoint must use https. HTTP emission is off.\n"
        )
        return
    for existing in logger.handlers[:]:
        if isinstance(existing, HttpHandler) and existing.url == handler.url:
            logger.removeHandler(existing)
    _add_handler(handler, formatter)


def _configure_logging() -> None:
    """Configure logging based on VETCH_OUTPUT / VETCH_ENDPOINT env vars.

    Defaults to 'none' (quiet mode). Set VETCH_OUTPUT=stderr to see JSON output.

    Environment variables:
        VETCH_OUTPUT: 'stderr', 'none', 'logging' (the application's own
            logging setup), or a file path (default: 'none')
        VETCH_ENDPOINT: https URL to POST events to (takes precedence over
            VETCH_OUTPUT=https://... and does not require VETCH_ENABLE_REMOTE)
        VETCH_API_KEY: Optional Bearer token for VETCH_ENDPOINT authentication
    """
    class JsonFormatter(logging.Formatter):
        def format(self, record: logging.LogRecord) -> str:
            return record.getMessage()

    # VETCH_ENDPOINT is first-class: wire it up unconditionally if set.
    # http is accepted only for a loopback host; a remote endpoint must be https.
    endpoint = os.environ.get("VETCH_ENDPOINT", "").strip()
    if endpoint:
        _attach_http_handler(endpoint, os.environ.get("VETCH_API_KEY") or None, JsonFormatter())

    # VETCH_OUTPUT handles local / legacy targets
    target = os.environ.get("VETCH_OUTPUT", "none")

    # "logging" hands events to the application's own logging setup (its root
    # handlers), at INFO on the "vetch.emitter" logger. Off by default, because an
    # app that configures logging would otherwise print every event.
    logger.propagate = target == "logging"
    if target in ("none", "logging"):
        return

    # Remove the stream/file handlers an earlier call added, to avoid writing
    # twice. Handlers the application attached itself stay.
    for h in logger.handlers[:]:
        if getattr(h, "_vetch_output", False) and not isinstance(h, HttpHandler):
            logger.removeHandler(h)

    if target == "stderr":
        handler: logging.Handler = logging.StreamHandler(sys.stderr)
        _add_handler(handler, JsonFormatter())
    elif target.startswith(("http://", "https://")):
        # Legacy: VETCH_OUTPUT=https://... still works but requires VETCH_ENABLE_REMOTE
        # Prefer VETCH_ENDPOINT for new setups (no flag required)
        if os.environ.get("VETCH_ENABLE_REMOTE") == "true":
            _attach_http_handler(target, None, JsonFormatter())
        else:
            sys.stderr.write(
                "Vetch INFO: Use VETCH_ENDPOINT instead of VETCH_OUTPUT for HTTP emission "
                "(no opt-in flag required). Or set VETCH_ENABLE_REMOTE=true for legacy mode.\n"
            )
            handler = logging.StreamHandler(sys.stderr)
            _add_handler(handler, JsonFormatter())
    else:
        # Assume file path - validate against path traversal (defense in depth)
        from pathlib import Path
        from tempfile import gettempdir

        from vetch._security import is_safe_output_path

        try:
            target_path = Path(target).resolve()
        except (OSError, RuntimeError):
            sys.stderr.write(
                f"Vetch WARNING: VETCH_OUTPUT path '{target}' is invalid. "
                "Falling back to stderr.\n"
            )
            handler = logging.StreamHandler(sys.stderr)
            _add_handler(handler, JsonFormatter())
            return

        # Security: Only allow writing to current directory, subdirectories, or temp
        cwd = Path.cwd().resolve()
        tmp = Path(gettempdir()).resolve()
        home_vetch = (Path.home() / ".vetch").resolve()

        if not is_safe_output_path(target_path, [cwd, tmp, home_vetch]):
            sys.stderr.write(
                f"Vetch WARNING: VETCH_OUTPUT path '{target}' is outside allowed directories. "
                "Allowed: current directory, temp, or ~/.vetch. Falling back to stderr.\n"
            )
            handler = logging.StreamHandler(sys.stderr)
            _add_handler(handler, JsonFormatter())
            return

        try:
            # Ensure parent directory exists
            target_path.parent.mkdir(parents=True, exist_ok=True)
            handler = logging.FileHandler(str(target_path), encoding="utf-8")
            _add_handler(handler, JsonFormatter())
        except Exception as e:
            # Fallback to stderr if file fails
            sys.stderr.write(f"Vetch: cannot open {target_path}: {describe_error(e)}. stderr.\n")
            handler = logging.StreamHandler(sys.stderr)
            _add_handler(handler, JsonFormatter())


class HttpHandler(logging.Handler):
    """Logging handler that POSTs JSON to an HTTP endpoint asynchronously.

    Uses a background thread and queue to avoid blocking the main thread
    or async event loops (FastAPI/Tornado).

    The thread starts at the first event, not at import, and a forked child
    (gunicorn ``--preload``, Celery) starts its own: a thread does not survive
    ``fork()``. At exit, queued events are sent first, for up to
    ``_EXIT_DRAIN_SECONDS``.

    Configure via environment variables:
        VETCH_ENDPOINT=https://your-endpoint.example.com/ingest
        VETCH_API_KEY=your-api-key  (optional, sent as Bearer token)

    Or programmatically via vetch.configure_http_endpoint(url, api_key).
    """

    _EXIT_DRAIN_SECONDS = 5.0

    def __init__(self, url: str, api_key: str | None = None) -> None:
        super().__init__()
        self.url = _require_remote_endpoint(url)
        self._api_key = api_key
        self._timeout = 0.5  # Tight timeout to avoid blocking
        self._last_error_log: float = 0.0  # For rate-limited error logging
        self._error_log_interval = 60.0  # Log at most once per minute
        self._reset_worker()
        _http_handlers.add(self)

    def _reset_worker(self) -> None:
        """Fresh queue, lock and no thread. Also what a forked child needs."""
        self._queue: queue.Queue[tuple[str, bytes] | None] = queue.Queue(maxsize=1000)
        self._worker_lock = threading.Lock()
        self._worker_thread: threading.Thread | None = None

    def _ensure_worker(self) -> None:
        if self._worker_thread is not None and self._worker_thread.is_alive():
            return
        with self._worker_lock:
            if self._worker_thread is None or not self._worker_thread.is_alive():
                self._worker_thread = threading.Thread(
                    target=self._worker,
                    args=(self._queue,),
                    daemon=True,
                    name="vetch-http-worker",
                )
                self._worker_thread.start()

    def _worker(self, work: queue.Queue[tuple[str, bytes] | None]) -> None:
        """Background worker that sends HTTP requests until it gets ``None``."""
        while True:
            item = work.get()
            if item is None:
                work.task_done()
                return
            url, payload = item
            try:
                headers: dict[str, str] = {"Content-Type": "application/json"}
                if self._api_key:
                    headers["Authorization"] = f"Bearer {self._api_key}"
                request = urllib.request.Request(
                    url,
                    data=payload,
                    headers=headers,
                    method="POST",
                )
                _open_endpoint(request, self._timeout)
            except Exception as exc:
                # Rate-limited warning: log at most once per minute.
                # Our own ValueError keeps its text. Any other error is the class name.
                now = time.monotonic()
                if now - self._last_error_log >= self._error_log_interval:
                    self._last_error_log = now
                    if isinstance(exc, ValueError):
                        detail = describe_error(exc)
                    else:
                        detail = type(exc).__name__
                    destination = _endpoint_label(url)
                    sys.stderr.write(
                        f"Vetch WARNING: Failed to POST event to {destination}: {detail}. "
                        "Events may be dropped. Check VETCH_ENDPOINT and network access.\n"
                    )
            finally:
                work.task_done()

    def emit(self, record: logging.LogRecord) -> None:
        """Emit a log record asynchronously (non-blocking)."""
        try:
            payload = self.format(record).encode("utf-8")
            self._ensure_worker()
            # Non-blocking: drop if queue is full (fail-open)
            self._queue.put_nowait((self.url, payload))
        except queue.Full:
            # Queue full - drop message (fail-open behavior)
            pass
        except Exception:
            # Fail silently - never block or crash the host app
            pass

    def flush(self, timeout: float | None = None) -> None:
        """Wait until queued events are sent, for at most ``timeout`` seconds."""
        deadline = time.monotonic() + (self._EXIT_DRAIN_SECONDS if timeout is None else timeout)
        worker = self._worker_thread
        while (
            self._queue.unfinished_tasks
            and worker is not None
            and worker.is_alive()
            and time.monotonic() < deadline
        ):
            time.sleep(0.01)

    def close(self) -> None:
        """Send what is queued, then stop the worker."""
        self.flush()
        left = self._queue.unfinished_tasks
        if left and self._worker_thread is not None:
            destination = _endpoint_label(self.url)
            sys.stderr.write(
                "Vetch WARNING: "
                f"{left} event(s) were not sent to {destination} before exit.\n"
            )
        try:
            self._queue.put_nowait(None)
        except queue.Full:
            pass
        if self._worker_thread is not None:
            self._worker_thread.join(timeout=1.0)
        super().close()


_http_handlers: weakref.WeakSet[HttpHandler] = weakref.WeakSet()


def _after_fork_in_child() -> None:
    for handler in list(_http_handlers):
        handler._reset_worker()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_after_fork_in_child)


def configure_http_endpoint(url: str, api_key: str | None = None) -> None:
    """Configure HTTP endpoint for event emission.

    Events are POSTed as JSON to the specified URL asynchronously
    (non-blocking, fire-and-forget with a background thread).

    This is the programmatic equivalent of setting VETCH_ENDPOINT and
    VETCH_API_KEY environment variables.

    Args:
        url: https URL to POST events to. http is accepted only for a loopback host.
             Example: "https://analytics.internal.corp/vetch/ingest"
        api_key: Optional API key sent as ``Authorization: Bearer {key}``.
                 Leave None for endpoints that don't require authentication
                 (e.g., internal services behind a firewall).

    Example::

        import vetch

        vetch.configure_http_endpoint(
            "https://analytics.internal.corp/ingest",
            api_key="my-secret-key",  # omit if behind firewall
        )
        vetch.instrument()

        # All subsequent LLM calls will POST events to the endpoint.
    """

    class JsonFormatter(logging.Formatter):
        def format(self, record: logging.LogRecord) -> str:
            return record.getMessage()

    # A refused URL raises, so the caller sees it. Env setup warns instead.
    endpoint = _require_remote_endpoint(url)
    for existing in logger.handlers[:]:
        if isinstance(existing, HttpHandler) and existing.url == endpoint:
            logger.removeHandler(existing)

    handler = HttpHandler(endpoint, api_key=api_key)
    handler.setFormatter(JsonFormatter())
    logger.addHandler(handler)


# Auto-configure on import if env vars are set (best effort)
_configure_logging()


def serialize_event(event: InferenceEvent) -> str:
    """Serialize an InferenceEvent to JSON.

    Args:
        event: The event to serialize.

    Returns:
        Compact JSON string (single line).
    """
    # Filter out None values for cleaner output
    filtered = {k: v for k, v in event.items() if v is not None}
    return json.dumps(filtered, separators=(",", ":"))


def emit(event: InferenceEvent) -> None:
    """Emit an inference event via logger.

    Args:
        event: The event to emit.
    """
    json_line = serialize_event(event)
    logger.info(json_line)


class BufferedEmitter:
    """Emitter that buffers events for testing.

    Useful for capturing events in tests without stderr pollution.
    """

    def __init__(self) -> None:
        """Initialize empty buffer."""
        self.events: list[InferenceEvent] = []

    def emit(self, event: InferenceEvent) -> None:
        """Store event in buffer.

        Args:
            event: Event to store.
        """
        self.events.append(event)

    def clear(self) -> None:
        """Clear buffered events."""
        self.events.clear()

    def __len__(self) -> int:
        """Get number of buffered events."""
        return len(self.events)


# Global buffered emitter for testing
_test_emitter: BufferedEmitter | None = None


def set_test_emitter(emitter: BufferedEmitter | None) -> None:
    """Set a test emitter to capture events.

    Args:
        emitter: BufferedEmitter instance, or None to disable.
    """
    global _test_emitter
    _test_emitter = emitter


def get_test_emitter() -> BufferedEmitter | None:
    """Get the current test emitter.

    Returns:
        BufferedEmitter if set, None otherwise.
    """
    return _test_emitter


def emit_event(event: InferenceEvent) -> None:
    """Emit an event, using test emitter if set.

    This is the main entry point for event emission.

    Args:
        event: The event to emit.
    """
    if _test_emitter is not None:
        _test_emitter.emit(event)
    else:
        emit(event)
