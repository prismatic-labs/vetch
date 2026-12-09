"""Remote event posts use https, a timeout, and logs without credentials."""

from __future__ import annotations

import logging
import os
import urllib.error
import urllib.request
from email.message import Message

import pytest

from vetch.emitter import (
    HttpHandler,
    _configure_logging,
    _endpoint_label,
    _RefuseRedirects,
    logger,
)


def _restore_env(monkeypatch: pytest.MonkeyPatch, name: str, value: str | None) -> None:
    if value is None:
        monkeypatch.delenv(name, raising=False)
    else:
        monkeypatch.setenv(name, value)


def _record() -> logging.LogRecord:
    return logging.LogRecord(
        name="test",
        level=logging.INFO,
        pathname="",
        lineno=0,
        msg='{"test": true}',
        args=(),
        exc_info=None,
    )


def _location(value: str) -> Message:
    headers = Message()
    headers["location"] = value
    return headers


class _Parent:
    def __init__(self) -> None:
        self.opened: list[str] = []

    def open(self, request: urllib.request.Request, timeout: float | None = None) -> object:
        self.opened.append(request.full_url)
        return request


class _Body:
    def read(self, _amt: int = -1) -> bytes:
        return b""

    def close(self) -> None:
        return None


class _Stopped:
    def is_alive(self) -> bool:
        return False

    def join(self, timeout: float | None = None) -> None:
        return None


def test_a_remote_endpoint_must_be_https() -> None:
    import vetch

    refused = (
        "http://example.com/ingest",
        "http://10.1.2.3/ingest",
        "ftp://example.com/ingest",
    )
    for url in refused:
        with pytest.raises(ValueError, match="remote endpoint must be https"):
            HttpHandler(url)
        with pytest.raises(ValueError, match="remote endpoint must be https"):
            vetch.configure_http_endpoint(url)
    accepted = HttpHandler("https://example.com/ingest")
    assert accepted.url == "https://example.com/ingest"
    accepted.close()


def test_loopback_http_is_accepted() -> None:
    for url in (
        "http://127.0.0.1:9/ingest",
        "http://localhost/ingest",
        "http://[::1]/ingest",
        "http://collector.localhost/ingest",
    ):
        handler = HttpHandler(url)
        assert handler.url == url
        handler.close()


def test_endpoint_label_keeps_the_host_only() -> None:
    url = "https://alice:pw-marker@example.com:8443/hook?access_token=query-marker"
    assert _endpoint_label(url) == "https://example.com:8443"
    assert _endpoint_label("http://[::1]:9/ingest") == "http://[::1]:9"


def test_every_redirect_is_refused() -> None:
    # urllib would copy Authorization to the target, even another https host.
    handler = _RefuseRedirects()
    parent = _Parent()
    handler.parent = parent  # type: ignore[assignment]
    request = urllib.request.Request(
        "https://alice:pw-marker@example.com/hook",
        data=b"{}",
        headers={"Authorization": "Bearer header-marker-value"},
        method="POST",
    )
    request.timeout = 0.5  # type: ignore[attr-defined]
    targets = (
        "https://evil.example/land?access_token=query-marker",
        "/land",
        "http://evil.example/land",
        "http://127.0.0.1/land",
    )
    codes = ((301, "http_error_301"), (302, "http_error_302"), (307, "http_error_307"))
    for target in targets:
        for code, name in codes:
            with pytest.raises(ValueError, match="redirect .* refused") as caught:
                getattr(handler, name)(request, _Body(), code, "Moved", _location(target))
            assert "pw-marker" not in str(caught.value)
            assert "query-marker" not in str(caught.value)
            assert "header-marker-value" not in str(caught.value)
    assert parent.opened == []


def test_the_post_uses_a_timeout(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: dict[str, object] = {}

    class _Opener:
        def open(self, request: urllib.request.Request, timeout: float | None = None) -> object:
            seen["timeout"] = timeout
            seen["auth"] = request.get_header("Authorization")
            seen["url"] = request.full_url
            raise urllib.error.URLError("offline")

    def build_opener(*handlers: object) -> _Opener:
        seen["handlers"] = handlers
        return _Opener()

    monkeypatch.setattr(urllib.request, "build_opener", build_opener)
    handler = HttpHandler("https://example.com/hook", api_key="header-marker-value")
    try:
        handler.emit(_record())
        handler._queue.join()
    finally:
        handler.close()
    assert seen["handlers"] == (_RefuseRedirects,)
    assert seen["timeout"] == handler._timeout
    assert handler._timeout > 0
    assert seen["auth"] == "Bearer header-marker-value"
    assert seen["url"] == "https://example.com/hook"


def test_failure_logs_omit_credentials(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    url = "https://alice:pw-marker@example.com/hook?access_token=query-marker"

    def fail(request: urllib.request.Request, timeout: float) -> None:
        raise urllib.error.HTTPError(
            request.full_url,
            302,
            "Redirection to url 'http://evil.example/?access_token=query-marker' is not allowed",
            hdrs=None,
            fp=None,
        )

    monkeypatch.setattr("vetch.emitter._open_endpoint", fail)
    handler = HttpHandler(url, api_key="header-marker-value")
    try:
        handler.emit(_record())
        handler._queue.join()
        text = capsys.readouterr().err
    finally:
        handler.close()
    assert "https://example.com" in text
    assert "HTTPError" in text
    for secret in ("pw-marker", "query-marker", "header-marker-value", "Bearer", "/hook"):
        assert secret not in text


def test_exit_warning_uses_the_host_only(capsys: pytest.CaptureFixture[str]) -> None:
    url = "https://alice:pw-marker@example.com/hook?access_token=query-marker"
    handler = HttpHandler(url, api_key="header-marker-value")
    handler._worker_thread = _Stopped()  # type: ignore[assignment]
    handler._queue.put_nowait((handler.url, b"{}"))
    handler.close()
    text = capsys.readouterr().err
    assert "https://example.com" in text
    for secret in ("pw-marker", "query-marker", "header-marker-value", "/hook"):
        assert secret not in text


def test_env_refuses_a_remote_http_endpoint_without_echoing_it(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    original_endpoint = os.environ.get("VETCH_ENDPOINT")
    original_output = os.environ.get("VETCH_OUTPUT")
    original_remote = os.environ.get("VETCH_ENABLE_REMOTE")
    secret = "http://alice:pw-marker@example.com/hook?access_token=query-marker"
    before = set(logger.handlers)
    try:
        monkeypatch.setenv("VETCH_ENDPOINT", secret)
        monkeypatch.setenv("VETCH_OUTPUT", "none")
        _configure_logging()
        monkeypatch.delenv("VETCH_ENDPOINT", raising=False)
        monkeypatch.setenv("VETCH_OUTPUT", secret)
        monkeypatch.setenv("VETCH_ENABLE_REMOTE", "true")
        _configure_logging()
        added = [
            handler
            for handler in logger.handlers
            if handler not in before and isinstance(handler, HttpHandler)
        ]
        assert added == []
        text = capsys.readouterr().err
        assert "https" in text
        assert "pw-marker" not in text
        assert "query-marker" not in text
    finally:
        _restore_env(monkeypatch, "VETCH_ENDPOINT", original_endpoint)
        _restore_env(monkeypatch, "VETCH_OUTPUT", original_output)
        _restore_env(monkeypatch, "VETCH_ENABLE_REMOTE", original_remote)
        _configure_logging()
