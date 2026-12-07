"""Events Vetch cannot save are counted, reported and returned by flush_storage().

A monitoring tool that loses events while its reports look complete undermines
its own purpose. These tests cause each kind of loss and check that the flush
result, the stored totals and the audit all say so.
"""

from __future__ import annotations

import logging
import queue
import sqlite3
import warnings
from collections.abc import Iterator
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest

import vetch
from vetch import record_usage, storage
from vetch.storage import DB_PATH as DEFAULT_DB_PATH
from vetch.storage import (
    StorageFlushResult,
    configure_storage,
    flush_storage,
    query_daily_usage,
    query_usage,
    shutdown_storage,
)


@pytest.fixture
def db(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    monkeypatch.setattr("vetch.storage.DB_PATH", DEFAULT_DB_PATH)
    path = tmp_path / "usage.db"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)  # "experimental", once per process
        configure_storage(True, path)
    yield path
    configure_storage(False)


def record() -> Any:
    return record_usage("gpt-4o", 1000, 1000, region="DE", emit=False)


def window() -> tuple[datetime, datetime]:
    now = datetime.now(timezone.utc)
    return now - timedelta(hours=1), now + timedelta(hours=1)


def test_a_clean_flush_is_ok(db: Path) -> None:
    record()
    result = flush_storage()
    assert isinstance(result, StorageFlushResult)
    assert result.ok and result.drained
    assert (result.pending_events, result.failed_writes, result.dropped_events) == (0, 0, 0)
    assert vetch.flush_storage is flush_storage


def test_a_full_queue_is_counted_and_reported(
    db: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    full: queue.Queue[object] = queue.Queue(maxsize=1)
    full.put_nowait(object())
    real = storage._ensure_writer_running
    monkeypatch.setattr(storage, "_ensure_writer_running", lambda: full)
    with caplog.at_level(logging.WARNING, logger="vetch.storage"):
        record()
        record()
    assert caplog.text.count("queue is full") == 1, "warn once, not per event"

    result = flush_storage(timeout=0)
    assert result.dropped_events == 2 and not result.ok

    # The next successful write records the loss, so reports can show it.
    monkeypatch.setattr(storage, "_ensure_writer_running", real)
    record()
    start, end = window()
    summary = query_usage(start, end)
    assert summary.total_requests == 1
    assert summary.lost_events == {"queue_full": 2}
    assert query_daily_usage(start, end).lost_events == {"queue_full": 2}
    assert summary.to_dict()["totals"]["lost_events"] == {"queue_full": 2}


def test_a_failed_write_is_counted_not_hidden(
    db: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    def broken(cursor: sqlite3.Cursor, stored: Any) -> None:
        raise sqlite3.IntegrityError("boom")

    real_insert = storage._insert_stored_event
    monkeypatch.setattr(storage, "_insert_stored_event", broken)
    with caplog.at_level(logging.WARNING, logger="vetch.storage"):
        record()
        result = flush_storage()
    assert result.drained, "the queue empties even when the write fails"
    assert result.failed_writes == 1 and not result.ok
    assert result.last_error is not None and "boom" in result.last_error
    assert "could not write" in caplog.text

    monkeypatch.setattr(storage, "_insert_stored_event", real_insert)
    record()
    start, end = window()
    assert query_usage(start, end).lost_events == {"write_error": 1}


def test_a_busy_database_gets_one_more_try(db: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    real_insert = storage._insert_stored_event
    calls = {"n": 0}

    def busy_once(cursor: sqlite3.Cursor, stored: Any) -> None:
        calls["n"] += 1
        if calls["n"] == 1:
            raise sqlite3.OperationalError("database is locked")
        real_insert(cursor, stored)

    monkeypatch.setattr(storage, "_WRITE_RETRY_DELAY_S", 0)
    monkeypatch.setattr(storage, "_insert_stored_event", busy_once)
    record()
    result = flush_storage()
    assert result.ok
    start, end = window()
    summary = query_usage(start, end)
    assert summary.total_requests == 1
    assert query_daily_usage(start, end).total_requests == 1, "counted once after the retry"


def test_a_database_that_stays_busy_loses_the_batch(
    db: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def always_busy(cursor: sqlite3.Cursor, stored: Any) -> None:
        raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr(storage, "_WRITE_RETRY_DELAY_S", 0)
    monkeypatch.setattr(storage, "_insert_stored_event", always_busy)
    record()
    assert flush_storage().failed_writes == 1


def test_shutdown_records_losses_no_later_write_carried(
    db: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    record()
    flush_storage()
    full: queue.Queue[object] = queue.Queue(maxsize=1)
    full.put_nowait(object())
    real = storage._ensure_writer_running
    monkeypatch.setattr(storage, "_ensure_writer_running", lambda: full)
    record()
    monkeypatch.setattr(storage, "_ensure_writer_running", real)
    shutdown_storage()
    start, end = window()
    assert query_usage(start, end).lost_events == {"queue_full": 1}


def test_the_audit_warns_about_unsaved_calls(db: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from vetch.audit_report import build_audit_report, format_audit_report

    storage._record_loss("queue_full", 3, datetime.now(timezone.utc).date().isoformat())
    record()
    start, end = window()
    report = build_audit_report(start, end)
    assert report.data_quality.unsaved_events == {"queue_full": 3}
    assert any("At least 3 calls" in w for w in report.data_quality.warnings)
    assert "At least 3 calls" in format_audit_report(report)


def test_a_database_from_before_the_losses_table_still_reads(db: Path) -> None:
    record()
    flush_storage()
    with sqlite3.connect(db) as conn:
        conn.execute("DROP TABLE lost_events")
    start, end = window()
    assert query_usage(start, end).lost_events == {}


def test_a_forked_child_starts_with_no_losses() -> None:
    storage._record_loss("write_error", 2, "2026-12-05", error="x")
    assert flush_storage().failed_writes == 2
    storage._reset_loss_state()  # what the fork handler calls
    result = flush_storage()
    assert (result.failed_writes, result.last_error) == (0, None)


def test_counting_losses_survives_a_missing_losses_table(db: Path) -> None:
    record()
    flush_storage()
    with sqlite3.connect(db) as conn:
        conn.execute("DROP TABLE lost_events")
    storage._record_loss("queue_full", 1, datetime.now(timezone.utc).date().isoformat())
    record()
    assert flush_storage().failed_writes == 0, "the batch is not lost with the counts"
    start, end = window()
    summary = query_usage(start, end)
    assert summary.total_requests == 2
    assert summary.lost_events == {"queue_full": 1}
