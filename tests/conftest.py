"""Global test configuration and fixtures."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

import pytest

# Vetch resolves ~/.vetch at import time in several modules, so the test home has
# to be in place before the first vetch import. Without it the suite rewrites the
# developer's own ~/.vetch (circuit state, config, calibrations).
_TEST_HOME = Path(tempfile.mkdtemp(prefix="vetch-tests-"))
os.environ["HOME"] = str(_TEST_HOME)
os.environ["USERPROFILE"] = str(_TEST_HOME)
os.environ["VETCH_HOME"] = str(_TEST_HOME / ".vetch")
os.environ.setdefault("VETCH_CACHE_PATH", str(_TEST_HOME / "grid_intensity_cache.json"))

# Tests never use the network. A test that configures a real endpoint or builds
# a real SDK client must not reach it: once the suite posted its events to
# example.com, and once a Vertex test reached Google. In this process, sockets
# may only connect to loopback addresses or Unix sockets; the programs the tests
# start get a proxy that refuses, with loopback exempt.
_LOOPBACK_NAMES = {"localhost", "127.0.0.1", "::1", "0.0.0.0", ""}


def _is_loopback(host: object) -> bool:
    if host is None:
        return True
    name = host.decode() if isinstance(host, bytes) else str(host)
    return name in _LOOPBACK_NAMES or name.startswith("127.") or name.endswith(".localhost")


def _guard_network() -> None:
    import socket

    real_connect = socket.socket.connect
    real_connect_ex = socket.socket.connect_ex
    real_getaddrinfo = socket.getaddrinfo

    def check(sock: socket.socket, address: object) -> None:
        if sock.family == getattr(socket, "AF_UNIX", None):
            return
        host = address[0] if isinstance(address, tuple) and address else address
        if not _is_loopback(host):
            raise OSError(f"tests may not use the network (tried {host!r})")

    def connect(self: socket.socket, address: object) -> None:
        check(self, address)
        return real_connect(self, address)  # type: ignore[arg-type]

    def connect_ex(self: socket.socket, address: object) -> int:
        check(self, address)
        return real_connect_ex(self, address)  # type: ignore[arg-type]

    def getaddrinfo(host: object, *args: object, **kwargs: object) -> object:
        if not _is_loopback(host):
            raise socket.gaierror(f"tests may not use the network (tried {host!r})")
        return real_getaddrinfo(host, *args, **kwargs)  # type: ignore[arg-type]

    socket.socket.connect = connect  # type: ignore[method-assign]
    socket.socket.connect_ex = connect_ex  # type: ignore[method-assign]
    socket.getaddrinfo = getaddrinfo  # type: ignore[assignment]
    for var in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy"):
        os.environ[var] = "http://127.0.0.1:9"
    for var in ("NO_PROXY", "no_proxy"):
        os.environ[var] = "localhost,127.0.0.1,::1"


_guard_network()

import vetch.storage as _storage  # noqa: E402
from vetch.calculation import _reset_registries  # noqa: E402
from vetch.config import _reset_config  # noqa: E402
from vetch.sensing.cache import reset_file_cache  # noqa: E402
from vetch.sensing.grid import reset_fetch_state  # noqa: E402
from vetch.stats import _reset_session_stats  # noqa: E402
from vetch.storage import _reset_loss_state  # noqa: E402

_DEFAULT_DB_PATH = _storage.DB_PATH


@pytest.fixture(autouse=True)
def reset_global_state():
    """Reset all global state between tests."""
    _reset_config()
    _reset_registries()
    reset_file_cache()
    reset_fetch_state()
    _reset_session_stats()
    _reset_loss_state()

    # Also reset CI stats if possible, but let's start with config
    from vetch.ci import _CI_STATS
    _CI_STATS["count"] = 0
    _CI_STATS["energy_wh"] = 0.0
    _CI_STATS["carbon_g"] = 0.0
    _CI_STATS["cost_usd"] = 0.0
    _CI_STATS["unpriced"] = 0
    _CI_STATS["carbon_unknown"] = 0

    yield

    _reset_config()
    _reset_registries()
    reset_file_cache()
    reset_fetch_state()
    _reset_session_stats()
    _reset_storage()


def _reset_storage() -> None:
    """Leave local storage off and on its default path after every test.

    A test that turns storage on and leaves it on changes the tests that run
    after it in the same process: the MCP budget tool and the audit read
    whatever the store holds. Which tests share a process depends on how
    pytest-xdist assigns files to workers, so a leak shows up on one machine
    and not another.
    """
    if _storage._STORAGE_ENABLED:
        _storage.shutdown_storage()
        _storage.configure_storage(enabled=False)
    _storage.DB_PATH = _DEFAULT_DB_PATH
