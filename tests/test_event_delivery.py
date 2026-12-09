"""Events reach their destination: at exit, after fork, from threads, with odd tags.

Each of these lost events before: a script's last events at exit, every event in
a forked worker, calls from a thread pool inside a Session, and any call tagged
with a UUID.
"""

from __future__ import annotations

import http.server
import json
import os
import subprocess
import sys
import tempfile
import textwrap
import threading
import uuid
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest

import vetch
from tests.minimal_env import minimal_env
from vetch import storage
from vetch.context import get_active_context
from vetch.emitter import BufferedEmitter, set_test_emitter

SRC = Path(__file__).resolve().parents[1] / "src"


def record(**tags: Any) -> None:
    with vetch.wrap(region="DE", tags=tags or None):
        ctx = get_active_context()
        assert ctx is not None
        ctx.capture(
            model="gpt-4o",
            provider="openai",
            usage={"text": {"input_tokens": 1000, "output_tokens": 2, "total_tokens": 1002}},
            complete=True,
        )


class Collector:
    """An HTTP endpoint that counts the events posted to it."""

    def __init__(self) -> None:
        self.events: list[dict[str, Any]] = []
        collector = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, *args: Any) -> None:
                pass

            def do_POST(self) -> None:
                body = self.rfile.read(int(self.headers["content-length"]))
                collector.events.append(json.loads(body))
                self.send_response(200)
                self.send_header("content-length", "0")
                self.end_headers()

        self._server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self._server.server_port}/ingest"
        threading.Thread(target=self._server.serve_forever, daemon=True).start()

    def close(self) -> None:
        self._server.shutdown()
        self._server.server_close()


@pytest.fixture
def collector() -> Iterator[Collector]:
    server = Collector()
    yield server
    server.close()


def run(code: str, **env: str) -> subprocess.CompletedProcess[str]:
    # The child is a user's program, not this CI job: in CI, Vetch prints a summary
    # at exit, which would mix with the output the tests read.
    # macOS refuses some forks of a process that has run threads; Linux does not.
    with tempfile.TemporaryDirectory() as home:
        environment = minimal_env(
            home,
            PYTHONPATH=str(SRC),
            OBJC_DISABLE_INITIALIZE_FORK_SAFETY="YES",
            **env,
        )
        done = subprocess.run(
            [sys.executable, "-c", textwrap.dedent(code)],
            env=environment,
            capture_output=True,
            text=True,
            timeout=60,
        )
    assert done.returncode == 0, done.stderr
    return done


RECORD = """
import os, time, vetch
from vetch.context import get_active_context

def call(tag):
    with vetch.wrap(region="DE", tags={"by": tag}):
        get_active_context().capture(
            model="gpt-4o", provider="openai", complete=True,
            usage={"text": {"input_tokens": 10, "output_tokens": 5, "total_tokens": 15}},
        )
"""


def test_a_short_script_delivers_every_event_before_it_exits(collector: Collector) -> None:
    run(RECORD + "for i in range(50): call('script')", VETCH_ENDPOINT=collector.url)
    assert len(collector.events) == 50


@pytest.mark.skipif(not hasattr(os, "fork"), reason="needs fork()")
def test_a_forked_worker_delivers_its_events(collector: Collector) -> None:
    # As gunicorn --preload or Celery: Vetch is set up, and used, before the fork.
    run(
        RECORD
        + """
call("parent")
time.sleep(0.3)
pid = os.fork()
if pid == 0:
    for i in range(20):
        call("child")
    raise SystemExit(0)  # a normal exit, as a worker's
os.waitpid(pid, 0)
""",
        VETCH_ENDPOINT=collector.url,
    )
    by = [event["tags"]["by"] for event in collector.events]
    assert by.count("child") == 20
    assert by.count("parent") == 1


def test_quiet_mode_stays_quiet_when_the_app_configures_logging() -> None:
    done = run(RECORD + "import logging\nlogging.basicConfig(level=logging.INFO)\ncall('x')")
    assert "gpt-4o" not in done.stderr


def test_events_can_go_to_the_apps_logging_on_request() -> None:
    done = run(
        RECORD + "import logging\nlogging.basicConfig(level=logging.INFO)\ncall('x')",
        VETCH_OUTPUT="logging",
    )
    assert '"model":"gpt-4o"' in done.stderr


def test_thread_context_can_be_turned_off() -> None:
    done = run(
        RECORD
        + """
from concurrent.futures import ThreadPoolExecutor
with vetch.Session() as session, ThreadPoolExecutor(2) as pool:
    list(pool.map(lambda _: call("t"), range(4)))
print(session.call_count)
""",
        VETCH_THREAD_CONTEXT="false",
    )
    assert done.stdout.strip() == "0"


def test_a_uuid_tag_does_not_lose_the_call(tmp_path: Path) -> None:
    buffer = BufferedEmitter()
    set_test_emitter(buffer)
    try:
        with vetch.Session() as session:
            record(user_id=uuid.uuid4(), attempt=3)
        assert session.call_count == 1
        assert isinstance(buffer.events[0]["tags"]["user_id"], str)
        assert buffer.events[0]["tags"]["attempt"] == "3"
    finally:
        set_test_emitter(None)


def test_session_tags_reach_each_event() -> None:
    buffer = BufferedEmitter()
    set_test_emitter(buffer)
    try:
        with vetch.Session(tags={"customer": "acme", "feature": "x"}):
            record(feature="rag")
        assert buffer.events[0]["tags"] == {"customer": "acme", "feature": "rag"}
    finally:
        set_test_emitter(None)


def test_calls_from_a_thread_pool_belong_to_the_session() -> None:
    set_test_emitter(BufferedEmitter())
    try:
        with vetch.Session() as session, ThreadPoolExecutor(4) as pool:
            list(pool.map(lambda _: record(), range(8)))
        assert session.call_count == 8
    finally:
        set_test_emitter(None)


def test_a_thread_pool_outside_a_session_is_left_alone() -> None:
    import contextvars

    marker: contextvars.ContextVar[str] = contextvars.ContextVar("marker", default="unset")
    marker.set("caller")
    vetch.wrap  # noqa: B018 - make sure the pool hook could be in place
    with vetch.Session():
        pass
    with ThreadPoolExecutor(1) as pool:
        assert pool.submit(marker.get).result() == "unset"


class TestStorage:
    @pytest.fixture(autouse=True)
    def _db(self, tmp_path: Path) -> Iterator[None]:
        default_path = storage.DB_PATH
        storage.configure_storage(True, tmp_path / "usage.db")
        yield
        storage.configure_storage(False, default_path)

    def _event(self, days_ago: int, cost: float | None = 1.0) -> dict[str, Any]:
        when = datetime.now(timezone.utc) - timedelta(days=days_ago)
        return {
            "event_id": str(uuid.uuid4()),
            "timestamp": when.isoformat(),
            "model": "gpt-4o",
            "provider": "openai",
            "usage": {"text": {"input_tokens": 10, "output_tokens": 5}},
            "estimated_cost_usd": cost,
            "tags": {},
        }

    def test_a_report_longer_than_raw_retention_adds_up(self) -> None:
        for day in range(180):
            storage.store_event(self._event(day))
        storage.compact_storage(90)
        now = datetime.now(timezone.utc)
        assert storage.query_usage(now - timedelta(days=200), now).total_cost_usd == 180

    def test_daily_totals_count_unpriced_calls(self) -> None:
        storage.store_event(self._event(0, cost=None))
        storage.store_event(self._event(0))
        now = datetime.now(timezone.utc)
        daily = storage.query_daily_usage(now - timedelta(days=1), now)
        assert (daily.total_requests, daily.unpriced_requests) == (2, 1)
