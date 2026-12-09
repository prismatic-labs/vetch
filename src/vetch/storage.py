"""Local persistent storage for Vetch events.

Uses SQLite to store inference history locally, enabling:
- Historical reporting ('vetch report')
- Trend analysis
- Pattern detection

Privacy: Database is stored in user's home directory (~/.vetch/usage.db)
and is never uploaded unless explicitly configured via sync (future).
"""

from __future__ import annotations

import atexit
import json
import logging
import os
import queue
import sqlite3
import threading
import time
import warnings
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, cast

from vetch._security import _ensure_owner_dir, _restrict_owner_only, describe_error
from vetch.schema import InferenceEvent

logger = logging.getLogger(__name__)

# Track if warning has been issued (to avoid spam on repeated imports)
_EXPERIMENTAL_WARNING_ISSUED = False

DB_PATH = Path.home() / ".vetch" / "usage.db"
_STORAGE_ENABLED = False

# Events Vetch saw but could not save, per day and reason (see _record_loss).
_LOST_EVENTS_DDL = """
    CREATE TABLE IF NOT EXISTS lost_events (
        day TEXT NOT NULL,
        reason TEXT NOT NULL,
        events INTEGER NOT NULL DEFAULT 0,
        PRIMARY KEY (day, reason)
    )
"""

# Connection pool for efficient SQLite access
_connection_pool: sqlite3.Connection | None = None
_connection_lock = threading.Lock()

_WRITE_BATCH_SIZE = 100
_WRITE_BATCH_TIMEOUT_S = 0.25
_WRITE_QUEUE_MAXSIZE = 10_000
_AUTO_COMPACT_EVERY_WRITES = 100
_DEFAULT_RAW_RETENTION_DAYS = 90


@dataclass(frozen=True)
class _StoredEvent:
    event_row: tuple[Any, ...]
    aggregate_rows: tuple[
        tuple[str, str, str, int, int, int, float, float, float, float, float, float, int, int],
        ...,
    ]
    day: str = ""


_STOP_WRITER = object()
_write_queue: queue.Queue[_StoredEvent | object] | None = None
_writer_thread: threading.Thread | None = None
_writer_lock = threading.Lock()
_atexit_registered = False
_writes_since_maintenance = 0


_inherited_connections: list[sqlite3.Connection] = []

# Events this process could not save, by reason. The counts are cumulative for
# the process. ``_unrecorded_losses`` holds the ones not yet written to the
# lost_events table, keyed by (day, reason); a later successful write records
# them, so a report can say what it is missing.
_LOSS_REASONS = ("queue_full", "enqueue_error", "write_error")
_loss_lock = threading.Lock()
_loss_counts: dict[str, int] = dict.fromkeys(_LOSS_REASONS, 0)
_unrecorded_losses: dict[tuple[str, str], int] = {}
_loss_warned: set[str] = set()
_last_storage_error: str | None = None


@dataclass(frozen=True)
class StorageFlushResult:
    """What :func:`flush_storage` found.

    ``failed_writes`` and ``dropped_events`` count every event this process has
    lost since it started (or forked), not only during this flush.

    An in-memory queue cannot report events lost when the process is killed or
    the machine stops before they are written; these counts cover the losses
    Vetch can see.
    """

    drained: bool
    """Every queued event was handled before the timeout."""
    pending_events: int
    """Events still queued when the flush returned."""
    failed_writes: int
    """Events this process could not write to the database."""
    dropped_events: int
    """Events this process dropped before queueing them (queue full or an error)."""
    last_error: str | None = None
    """The most recent storage error, if any."""

    @property
    def ok(self) -> bool:
        """True when the queue drained and this process has lost no events."""
        return self.drained and self.failed_writes == 0 and self.dropped_events == 0


def _reset_loss_state() -> None:
    """Forget every loss count (a forked child, and tests)."""
    global _loss_lock, _loss_counts, _unrecorded_losses, _loss_warned, _last_storage_error
    _loss_lock = threading.Lock()
    _loss_counts = dict.fromkeys(_LOSS_REASONS, 0)
    _unrecorded_losses = {}
    _loss_warned = set()
    _last_storage_error = None


def _record_loss(reason: str, count: int, day: str, error: str | None = None) -> None:
    """Count lost events, and warn the first time each kind of loss happens."""
    global _last_storage_error
    if count <= 0:
        return
    with _loss_lock:
        _loss_counts[reason] = _loss_counts.get(reason, 0) + count
        key = (day, reason)
        _unrecorded_losses[key] = _unrecorded_losses.get(key, 0) + count
        if error is not None:
            _last_storage_error = error
        first = reason not in _loss_warned
        _loss_warned.add(reason)
    messages = {
        "queue_full": "Vetch storage queue is full; dropping local usage events",
        "enqueue_error": "Vetch could not queue a usage event for local storage",
        "write_error": "Vetch could not write usage events to local storage",
    }
    detail = f": {error}" if error else ""
    if first:
        logger.warning(
            "%s%s. Reports will say how many are missing; "
            "vetch.flush_storage() returns the counts.",
            messages.get(reason, "Vetch lost usage events"),
            detail,
        )
    else:
        logger.debug("%s%s", messages.get(reason, "Vetch lost usage events"), detail)


def _storage_counts() -> tuple[int, int, str | None]:
    with _loss_lock:
        failed = _loss_counts.get("write_error", 0)
        dropped = _loss_counts.get("queue_full", 0) + _loss_counts.get("enqueue_error", 0)
        return failed, dropped, _last_storage_error


def _take_unrecorded_losses() -> dict[tuple[str, str], int]:
    with _loss_lock:
        return dict(_unrecorded_losses)


def _mark_losses_recorded(recorded: dict[tuple[str, str], int]) -> None:
    with _loss_lock:
        for key, count in recorded.items():
            left = _unrecorded_losses.get(key, 0) - count
            if left > 0:
                _unrecorded_losses[key] = left
            else:
                _unrecorded_losses.pop(key, None)


def _insert_losses(cursor: sqlite3.Cursor, losses: dict[tuple[str, str], int]) -> None:
    if not losses:
        return
    # The table is created here too, so a database whose migration failed cannot
    # make the batch carrying these counts fail, and lose its events as well.
    cursor.execute(_LOST_EVENTS_DDL)
    cursor.executemany(
        """
        INSERT INTO lost_events (day, reason, events) VALUES (?, ?, ?)
        ON CONFLICT(day, reason) DO UPDATE SET events = events + excluded.events
        """,
        [(day, reason, count) for (day, reason), count in sorted(losses.items())],
    )


def _after_fork_in_child() -> None:
    """Give a forked child its own connection, queue, thread and locks.

    SQLite forbids using a connection across fork(), and a thread or a held lock
    does not come along either. The parent's connection is kept, unused, so that
    closing it here cannot disturb the parent's.
    """
    global _connection_pool, _connection_lock, _write_queue, _writer_thread, _writer_lock
    if _connection_pool is not None:
        _inherited_connections.append(_connection_pool)
    _connection_pool = None
    _connection_lock = threading.Lock()
    _write_queue = None
    _writer_thread = None
    _writer_lock = threading.Lock()
    # The parent's losses are the parent's to report.
    _reset_loss_state()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_after_fork_in_child)


def _restrict_db_files(db_path: Path) -> None:
    """Tighten the database and its WAL sidecars to mode 0600 when they exist."""
    base = os.fspath(db_path)
    for path in (db_path, Path(base + "-wal"), Path(base + "-shm")):
        if path.exists():
            _restrict_owner_only(path, 0o600)


def _tighten_existing_store(db_path: Path) -> None:
    """Tighten a store that is already on disk. Missing paths are left for creation."""
    parent = db_path.parent
    if parent.exists():
        _restrict_owner_only(parent, 0o700)
    _restrict_db_files(db_path)


def _create_private_db(db_path: Path) -> bool:
    """Create a missing database at mode 0600. Return False when it is not a file."""
    if not db_path.exists():
        try:
            fd = os.open(os.fspath(db_path), os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        except FileExistsError:
            pass
        except OSError as exc:
            logger.warning("Could not create %s: %s", db_path, describe_error(exc))
            return False
        else:
            os.close(fd)
    if not db_path.is_file():
        logger.warning("Could not create %s: not a file", db_path)
        return False
    _restrict_db_files(db_path)
    return True


def _commit_private(conn: sqlite3.Connection) -> None:
    """Commit, then tighten files created by the transaction (the WAL in particular)."""
    conn.commit()
    _restrict_db_files(DB_PATH)


def _get_connection() -> sqlite3.Connection:
    """Get or create a reusable SQLite connection (thread-safe).

    Maintains a single connection per process to avoid repeated open/close overhead.
    Connection is automatically closed on process exit.
    """
    global _connection_pool
    with _connection_lock:
        if _connection_pool is None:
            # Lazy init database if needed
            if not DB_PATH.exists():
                _init_db()
            else:
                _tighten_existing_store(DB_PATH)
                _migrate_db()
            if not DB_PATH.is_file():
                raise sqlite3.OperationalError("unable to open database file")
            _connection_pool = sqlite3.connect(DB_PATH, check_same_thread=False)
            _configure_connection(_connection_pool)
            _connection_pool.row_factory = sqlite3.Row
            _restrict_db_files(DB_PATH)
            _register_atexit()
        return _connection_pool


def _configure_connection(conn: sqlite3.Connection) -> None:
    """Apply SQLite pragmas used by both writer and reader connections."""
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA synchronous=NORMAL")
    conn.execute("PRAGMA busy_timeout=5000")


def _register_atexit() -> None:
    global _atexit_registered
    if not _atexit_registered:
        atexit.register(shutdown_storage)
        _atexit_registered = True


def _close_connection() -> None:
    """Close the pooled connection on shutdown."""
    global _connection_pool
    if _connection_pool is not None:
        try:
            _connection_pool.close()
        except sqlite3.Error as exc:
            logger.debug("Failed to close Vetch storage connection: %s", describe_error(exc))
        _connection_pool = None


def _close_connection_locked() -> None:
    """Close the pooled connection while the caller holds ``_connection_lock``."""
    global _connection_pool
    if _connection_pool is not None:
        try:
            _connection_pool.close()
        except sqlite3.Error as exc:
            logger.debug("Failed to close Vetch storage connection: %s", describe_error(exc))
        _connection_pool = None


def configure_storage(enabled: bool = True, path: Path | None = None) -> None:
    """Enable or disable local storage."""
    global _STORAGE_ENABLED, DB_PATH, _EXPERIMENTAL_WARNING_ISSUED

    # Issue warning only once when storage is first enabled
    if enabled and not _EXPERIMENTAL_WARNING_ISSUED:
        _EXPERIMENTAL_WARNING_ISSUED = True
        warnings.warn(
            "vetch.storage is experimental. API may change in future versions.",
            FutureWarning,
            stacklevel=2,
        )

    if path and path != DB_PATH:
        shutdown_storage()
        DB_PATH = path
    elif not enabled:
        shutdown_storage()

    _STORAGE_ENABLED = enabled
    if enabled and DB_PATH.parent.exists():
        _tighten_existing_store(DB_PATH)


def is_storage_enabled() -> bool:
    return _STORAGE_ENABLED


def _init_db() -> None:
    """Initialize the SQLite database schema."""
    try:
        _ensure_owner_dir(DB_PATH.parent)
    except OSError:
        return  # Fail safe if readonly fs
    if not _create_private_db(DB_PATH):
        return

    conn = sqlite3.connect(DB_PATH)
    _configure_connection(conn)
    _restrict_db_files(DB_PATH)
    try:
        cursor = conn.cursor()

        # Events table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS events (
                event_id TEXT PRIMARY KEY,
                timestamp TEXT NOT NULL,
                model TEXT,
                provider TEXT,
                input_tokens INTEGER,
                output_tokens INTEGER,
                energy_wh REAL,
                carbon_g REAL,
                cost_usd REAL,
                cache_cost_saving_usd REAL,
                cache_energy_saving_wh REAL,
                cache_carbon_saving_g REAL,
                tags_json TEXT,
                raw_json TEXT
            )
        """)

        # Index for reporting
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_timestamp ON events(timestamp)")
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_model ON events(model)")

        # Interventions table: durable record of circuit breaker fires
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS interventions (
                intervention_id TEXT PRIMARY KEY,
                timestamp TEXT NOT NULL,
                session_id TEXT,
                model TEXT,
                tags_json TEXT,
                cost_at_risk_usd REAL,
                advisory_code TEXT
            )
        """)
        cursor.execute(
            "CREATE INDEX IF NOT EXISTS idx_interventions_timestamp ON interventions(timestamp)"
        )

        # Durable daily aggregates. These keep consulting/audit totals available
        # after raw_json rows have been compacted.
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS daily_usage (
                day TEXT NOT NULL,
                dimension TEXT NOT NULL,
                value TEXT NOT NULL,
                requests INTEGER NOT NULL DEFAULT 0,
                input_tokens INTEGER NOT NULL DEFAULT 0,
                output_tokens INTEGER NOT NULL DEFAULT 0,
                energy_wh REAL NOT NULL DEFAULT 0.0,
                carbon_g REAL NOT NULL DEFAULT 0.0,
                cost_usd REAL NOT NULL DEFAULT 0.0,
                cache_cost_saving_usd REAL NOT NULL DEFAULT 0.0,
                cache_energy_saving_wh REAL NOT NULL DEFAULT 0.0,
                cache_carbon_saving_g REAL NOT NULL DEFAULT 0.0,
                unpriced_requests INTEGER NOT NULL DEFAULT 0,
                carbon_unknown_requests INTEGER NOT NULL DEFAULT 0,
                PRIMARY KEY (day, dimension, value)
            )
        """)
        cursor.execute(_LOST_EVENTS_DDL)
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_daily_usage_day ON daily_usage(day)")
        cursor.execute(
            "CREATE INDEX IF NOT EXISTS idx_daily_usage_dimension "
            "ON daily_usage(dimension, value, day)"
        )

        _commit_private(conn)
    finally:
        conn.close()


def _migrate_db() -> None:
    """Add tables and columns introduced after v0.4.0 to an existing database."""
    try:
        conn = sqlite3.connect(DB_PATH)
        _configure_connection(conn)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS daily_usage (
                day TEXT NOT NULL,
                dimension TEXT NOT NULL,
                value TEXT NOT NULL,
                requests INTEGER NOT NULL DEFAULT 0,
                input_tokens INTEGER NOT NULL DEFAULT 0,
                output_tokens INTEGER NOT NULL DEFAULT 0,
                energy_wh REAL NOT NULL DEFAULT 0.0,
                carbon_g REAL NOT NULL DEFAULT 0.0,
                cost_usd REAL NOT NULL DEFAULT 0.0,
                PRIMARY KEY (day, dimension, value)
            )
        """)
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_daily_usage_day ON daily_usage(day)"
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_daily_usage_dimension "
            "ON daily_usage(dimension, value, day)"
        )

        # v0.7.0: new columns on events table
        existing_cols = {
            row[1]
            for row in conn.execute("PRAGMA table_info(events)").fetchall()
        }
        if "cache_cost_saving_usd" not in existing_cols:
            conn.execute("ALTER TABLE events ADD COLUMN cache_cost_saving_usd REAL")
        if "cache_energy_saving_wh" not in existing_cols:
            conn.execute("ALTER TABLE events ADD COLUMN cache_energy_saving_wh REAL")
        if "cache_carbon_saving_g" not in existing_cols:
            conn.execute("ALTER TABLE events ADD COLUMN cache_carbon_saving_g REAL")

        # v0.7.0: savings columns on daily_usage (survive compaction)
        daily_cols = {
            row[1]
            for row in conn.execute("PRAGMA table_info(daily_usage)").fetchall()
        }
        if "cache_cost_saving_usd" not in daily_cols:
            conn.execute(
                "ALTER TABLE daily_usage ADD COLUMN cache_cost_saving_usd REAL NOT NULL DEFAULT 0.0"
            )
        if "cache_energy_saving_wh" not in daily_cols:
            conn.execute(
                "ALTER TABLE daily_usage ADD COLUMN "
                "cache_energy_saving_wh REAL NOT NULL DEFAULT 0.0"
            )
        if "cache_carbon_saving_g" not in daily_cols:
            conn.execute(
                "ALTER TABLE daily_usage ADD COLUMN "
                "cache_carbon_saving_g REAL NOT NULL DEFAULT 0.0"
            )
        # v0.13.0: calls with no known price, so totals can say what they leave out
        if "unpriced_requests" not in daily_cols:
            conn.execute(
                "ALTER TABLE daily_usage ADD COLUMN "
                "unpriced_requests INTEGER NOT NULL DEFAULT 0"
            )
        # v0.13.1: calls with no carbon figure, and events that were never saved
        if "carbon_unknown_requests" not in daily_cols:
            conn.execute(
                "ALTER TABLE daily_usage ADD COLUMN "
                "carbon_unknown_requests INTEGER NOT NULL DEFAULT 0"
            )
        conn.execute(_LOST_EVENTS_DDL)

        # v0.7.0: interventions table
        conn.execute("""
            CREATE TABLE IF NOT EXISTS interventions (
                intervention_id TEXT PRIMARY KEY,
                timestamp TEXT NOT NULL,
                session_id TEXT,
                model TEXT,
                tags_json TEXT,
                cost_at_risk_usd REAL,
                advisory_code TEXT
            )
        """)
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_interventions_timestamp ON interventions(timestamp)"
        )
        intv_cols = {
            row[1]
            for row in conn.execute("PRAGMA table_info(interventions)").fetchall()
        }
        if "model" not in intv_cols:
            conn.execute("ALTER TABLE interventions ADD COLUMN model TEXT")
        if "tags_json" not in intv_cols:
            conn.execute("ALTER TABLE interventions ADD COLUMN tags_json TEXT")

        _commit_private(conn)
        conn.close()
    except Exception as exc:
        logger.debug("Vetch DB migration skipped: %s", describe_error(exc))


def store_event(event: InferenceEvent) -> None:
    """Store an event in the local database without blocking the caller on disk I/O."""
    if not _STORAGE_ENABLED:
        return

    day = _event_day(event)
    try:
        stored = _prepare_stored_event(event)
        writer_queue = _ensure_writer_running()
        writer_queue.put_nowait(stored)
    except queue.Full:
        _record_loss("queue_full", 1, day)
    except Exception as exc:
        _record_loss("enqueue_error", 1, day, error=f"{type(exc).__name__}: {describe_error(exc)}")


def store_intervention(
    session_id: str | None,
    cost_at_risk_usd: float,
    advisory_code: str = "STALL-001",
    model: str | None = None,
    tags: dict[str, str] | None = None,
) -> None:
    """Durably record a circuit breaker intervention.

    Written synchronously (not batched) so the record survives even if the
    session is killed mid-flight before normal event storage completes.
    """
    if not _STORAGE_ENABLED:
        return
    try:
        import uuid

        conn = _get_connection()
        tags_json = json.dumps(tags or {})
        with _connection_lock:
            conn.execute(
                """
                INSERT OR IGNORE INTO interventions
                    (intervention_id, timestamp, session_id, model, tags_json,
                     cost_at_risk_usd, advisory_code)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    str(uuid.uuid4()),
                    datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
                    session_id,
                    model,
                    tags_json,
                    cost_at_risk_usd,
                    advisory_code,
                ),
            )
            _commit_private(conn)
    except Exception as exc:
        logger.debug("Failed to store intervention: %s", describe_error(exc))


def flush_storage(timeout: float | None = 5.0) -> StorageFlushResult:
    """Wait until queued events are written, and say what could not be saved.

    Reads call this automatically so reports remain deterministic even though
    writes are asynchronous.

    Returns:
        A :class:`StorageFlushResult`: whether the queue drained, how many
        events are still pending, and how many this process has lost so far.
    """
    from vetch._streams import drain_abandoned_streams

    drain_abandoned_streams()
    writer_queue = _write_queue
    writer = _writer_thread

    def result(pending: int) -> StorageFlushResult:
        failed, dropped, last_error = _storage_counts()
        return StorageFlushResult(
            drained=pending == 0,
            pending_events=pending,
            failed_writes=failed,
            dropped_events=dropped,
            last_error=last_error,
        )

    if writer_queue is None:
        return result(0)
    if writer is not None and not writer.is_alive() and not writer_queue.empty():
        logger.debug("Vetch storage writer is not running; pending events may be delayed")
        return result(writer_queue.unfinished_tasks)

    if timeout is None:
        writer_queue.join()
        return result(0)

    deadline = time.monotonic() + timeout
    while writer_queue.unfinished_tasks and time.monotonic() < deadline:
        time.sleep(0.01)
    if writer_queue.unfinished_tasks:
        logger.warning("Timed out waiting for Vetch storage queue to flush")
    return result(writer_queue.unfinished_tasks)


def shutdown_storage() -> None:
    """Flush queued events and stop the background writer."""
    global _write_queue, _writer_thread

    from vetch._streams import drain_abandoned_streams

    drain_abandoned_streams()
    writer_queue = _write_queue
    writer = _writer_thread
    if writer_queue is not None and writer is not None and writer.is_alive():
        flush_storage(timeout=None)
        writer_queue.put(_STOP_WRITER)
        writer.join(timeout=2.0)
    _write_pending_losses()

    _write_queue = None
    _writer_thread = None
    with _connection_lock:
        _close_connection_locked()


def _ensure_writer_running() -> queue.Queue[_StoredEvent | object]:
    """Start the background storage writer if needed."""
    global _write_queue, _writer_thread

    with _writer_lock:
        if _write_queue is None:
            _write_queue = queue.Queue(maxsize=_WRITE_QUEUE_MAXSIZE)
        if _writer_thread is None or not _writer_thread.is_alive():
            if not DB_PATH.exists():
                _init_db()
            else:
                _migrate_db()
            _register_atexit()
            _writer_thread = threading.Thread(
                target=_writer_loop,
                name="vetch-storage-writer",
                daemon=True,
            )
            _writer_thread.start()
        return _write_queue


def _writer_loop() -> None:
    """Batch queued event writes into SQLite commits."""
    writer_queue = _write_queue
    if writer_queue is None:
        return

    while True:
        item = writer_queue.get()
        if item is _STOP_WRITER:
            writer_queue.task_done()
            return

        batch: list[_StoredEvent] = [cast(_StoredEvent, item)]
        deadline = time.monotonic() + _WRITE_BATCH_TIMEOUT_S
        while len(batch) < _WRITE_BATCH_SIZE:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            try:
                next_item = writer_queue.get(timeout=remaining)
            except queue.Empty:
                break
            if next_item is _STOP_WRITER:
                writer_queue.task_done()
                # Put the sentinel back so the outer loop can shut down cleanly
                # after the current batch is durable.
                writer_queue.put(_STOP_WRITER)
                break
            batch.append(cast(_StoredEvent, next_item))

        try:
            _write_batch(batch)
        finally:
            for _ in batch:
                writer_queue.task_done()


# A busy or locked database is the one failure worth a second try: another
# process held the write lock for longer than busy_timeout.
_WRITE_RETRY_DELAY_S = 0.2


def _write_batch(batch: list[_StoredEvent]) -> None:
    """Write one batch in one transaction, retrying once if the database is busy.

    Event inserts are keyed by event_id and the daily totals only move when the
    event row is new, so a retry after a rollback cannot count an event twice.
    Events that still fail are counted as lost (see :func:`flush_storage`).
    """
    for attempt in (1, 2):
        losses = _take_unrecorded_losses()
        try:
            conn = _get_connection()
            with _connection_lock:
                try:
                    cursor = conn.cursor()
                    for stored in batch:
                        _insert_stored_event(cursor, stored)
                    _insert_losses(cursor, losses)
                    _maybe_auto_compact_locked(cursor, len(batch))
                    _commit_private(conn)
                except BaseException:
                    _rollback_quietly(conn)
                    raise
            _mark_losses_recorded(losses)
            return
        except sqlite3.OperationalError as exc:
            if attempt == 1:
                time.sleep(_WRITE_RETRY_DELAY_S)
                continue
            _record_batch_failure(batch, exc)
        except Exception as exc:
            _record_batch_failure(batch, exc)
            return


def _record_batch_failure(batch: list[_StoredEvent], exc: Exception) -> None:
    by_day: dict[str, int] = {}
    for stored in batch:
        by_day[stored.day] = by_day.get(stored.day, 0) + 1
    for day, count in by_day.items():
        _record_loss(
            "write_error", count, day, error=f"{type(exc).__name__}: {describe_error(exc)}"
        )


def _rollback_quietly(conn: sqlite3.Connection) -> None:
    try:
        conn.rollback()
    except sqlite3.Error as exc:
        logger.debug("Vetch storage rollback failed: %s", describe_error(exc))


def _write_pending_losses() -> None:
    """Record losses that no later write carried to the database (at shutdown)."""
    losses = _take_unrecorded_losses()
    if not losses or not _STORAGE_ENABLED:
        return
    try:
        conn = _get_connection()
        with _connection_lock:
            try:
                _insert_losses(conn.cursor(), losses)
                _commit_private(conn)
            except BaseException:
                _rollback_quietly(conn)
                raise
        _mark_losses_recorded(losses)
    except Exception as exc:
        logger.debug("Vetch could not record its lost-event counts: %s", describe_error(exc))


def _prepare_stored_event(event: InferenceEvent) -> _StoredEvent:
    usage: dict[str, Any] = cast(dict[str, Any], event.get("usage", {}) or {})
    text_usage = usage.get("text", {}) or {}
    input_tokens = int(text_usage.get("input_tokens") or 0)
    output_tokens = int(text_usage.get("output_tokens") or 0)
    energy_wh = _float_or_zero(event.get("estimated_energy_wh"))
    carbon_g = _float_or_zero(event.get("estimated_carbon_g"))
    cost_usd = _float_or_zero(event.get("estimated_cost_usd"))
    tags = event.get("tags") if isinstance(event.get("tags"), dict) else {}
    tags_dict = cast(dict[str, Any], tags or {})
    timestamp = str(event.get("timestamp") or datetime.now(timezone.utc).isoformat())
    # Normalise to Z suffix so SQLite BETWEEN string comparisons are consistent.
    # Z (ASCII 90) > + (ASCII 43), so mixing formats causes boundary-second misses.
    if timestamp.endswith("+00:00"):
        timestamp = timestamp[:-6] + "Z"
    day = _day_from_timestamp(timestamp)
    model = str(event.get("model") or "unknown")
    provider = str(event.get("provider") or "unknown")

    cache_cost_saving = _float_or_zero(event.get("cache_cost_saving_usd"))
    cache_energy_saving = _float_or_zero(event.get("cache_energy_saving_wh"))
    cache_carbon_saving = _float_or_zero(event.get("cache_carbon_saving_g"))
    from vetch.schema import is_carbon_unknown, is_unpriced

    unpriced = 1 if is_unpriced(event) else 0
    carbon_unknown = 1 if is_carbon_unknown(event) else 0

    aggregate_rows: list[
        tuple[str, str, str, int, int, int, float, float, float, float, float, float, int, int]
    ] = [
        (
            day, "all", "all", 1, input_tokens, output_tokens, energy_wh, carbon_g,
            cost_usd, cache_cost_saving, cache_energy_saving, cache_carbon_saving,
            unpriced, carbon_unknown,
        ),
        (
            day, "model", model, 1, input_tokens, output_tokens, energy_wh, carbon_g,
            cost_usd, cache_cost_saving, cache_energy_saving, cache_carbon_saving,
            unpriced, carbon_unknown,
        ),
        (
            day, "provider", provider, 1, input_tokens, output_tokens, energy_wh,
            carbon_g, cost_usd, cache_cost_saving, cache_energy_saving,
            cache_carbon_saving, unpriced, carbon_unknown,
        ),
    ]
    for key, value in tags_dict.items():
        if value is not None and value != "":
            aggregate_rows.append(
                (
                    day,
                    str(key),
                    str(value),
                    1,
                    input_tokens,
                    output_tokens,
                    energy_wh,
                    carbon_g,
                    cost_usd,
                    cache_cost_saving,
                    cache_energy_saving,
                    cache_carbon_saving,
                    unpriced,
                    carbon_unknown,
                )
            )

    return _StoredEvent(
        event_row=(
            event.get("event_id"),
            timestamp,
            event.get("model"),
            event.get("provider"),
            input_tokens,
            output_tokens,
            event.get("estimated_energy_wh"),
            event.get("estimated_carbon_g"),
            event.get("estimated_cost_usd"),
            event.get("cache_cost_saving_usd"),
            event.get("cache_energy_saving_wh"),
            event.get("cache_carbon_saving_g"),
            json.dumps(tags_dict),
            json.dumps(event),
        ),
        aggregate_rows=tuple(aggregate_rows),
        day=day,
    )


def _event_day(event: Any) -> str:
    """The UTC day an event belongs to, for counting it when it can't be saved."""
    try:
        timestamp = str(event.get("timestamp") or "")
    except Exception:
        timestamp = ""
    if len(timestamp) >= 10 and timestamp[4] == "-" and timestamp[7] == "-":
        return timestamp[:10]
    return datetime.now(timezone.utc).date().isoformat()


def _insert_stored_event(cursor: sqlite3.Cursor, stored: _StoredEvent) -> None:
    cursor.execute(
        """
        INSERT OR IGNORE INTO events (
            event_id, timestamp, model, provider,
            input_tokens, output_tokens,
            energy_wh, carbon_g, cost_usd,
            cache_cost_saving_usd, cache_energy_saving_wh, cache_carbon_saving_g,
            tags_json, raw_json
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        stored.event_row,
    )
    if cursor.rowcount == 0:
        return
    cursor.executemany(
        """
        INSERT INTO daily_usage (
            day, dimension, value, requests, input_tokens, output_tokens,
            energy_wh, carbon_g, cost_usd,
            cache_cost_saving_usd, cache_energy_saving_wh, cache_carbon_saving_g,
            unpriced_requests, carbon_unknown_requests
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(day, dimension, value) DO UPDATE SET
            requests = requests + excluded.requests,
            input_tokens = input_tokens + excluded.input_tokens,
            output_tokens = output_tokens + excluded.output_tokens,
            energy_wh = energy_wh + excluded.energy_wh,
            carbon_g = carbon_g + excluded.carbon_g,
            cost_usd = cost_usd + excluded.cost_usd,
            cache_cost_saving_usd = cache_cost_saving_usd + excluded.cache_cost_saving_usd,
            cache_energy_saving_wh = cache_energy_saving_wh + excluded.cache_energy_saving_wh,
            cache_carbon_saving_g = cache_carbon_saving_g + excluded.cache_carbon_saving_g,
            unpriced_requests = unpriced_requests + excluded.unpriced_requests,
            carbon_unknown_requests = carbon_unknown_requests + excluded.carbon_unknown_requests
        """,
        stored.aggregate_rows,
    )


def _maybe_auto_compact_locked(cursor: sqlite3.Cursor, writes: int) -> None:
    global _writes_since_maintenance
    _writes_since_maintenance += writes
    if _writes_since_maintenance < _AUTO_COMPACT_EVERY_WRITES:
        return
    _writes_since_maintenance = 0
    cutoff = (datetime.now(timezone.utc) - timedelta(days=_DEFAULT_RAW_RETENTION_DAYS)).date()
    cursor.execute("DELETE FROM events WHERE substr(timestamp, 1, 10) < ?", (cutoff.isoformat(),))


def _lost_events_locked(cursor: sqlite3.Cursor, day_start: str, day_end: str) -> dict[str, int]:
    """Events lost per reason between two UTC days, inclusive.

    The losses are not split by model or tag, so they are reported whatever
    filter a query uses.
    """
    try:
        cursor.execute(
            "SELECT reason, SUM(events) AS events FROM lost_events "
            "WHERE day BETWEEN ? AND ? GROUP BY reason ORDER BY reason",
            (day_start, day_end),
        )
    except sqlite3.OperationalError:
        return {}  # a database from before 0.13.1 that no writer has migrated yet
    return {str(row[0]): int(row[1]) for row in cursor.fetchall() if row[1]}


def _float_or_zero(value: Any) -> float:
    if value is None:
        return 0.0
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def _day_from_timestamp(timestamp: str) -> str:
    if len(timestamp) >= 10:
        return timestamp[:10]
    fallback = datetime.now(timezone.utc).date().isoformat()
    logger.warning("Malformed event timestamp %r — bucketing into %s", timestamp, fallback)
    return fallback


# Reporting Queries

class UsageSummary:
    def __init__(self, start: datetime, end: datetime):
        self.start_time = start
        self.end_time = end
        self.total_requests = 0
        self.total_input_tokens = 0
        self.total_output_tokens = 0
        self.total_energy_wh = 0.0
        self.total_carbon_g = 0.0
        self.total_cost_usd = 0.0
        # Requests to models with no known price; total_cost_usd omits them.
        self.unpriced_requests = 0
        # Requests with no carbon figure; total_carbon_g omits them.
        self.carbon_unknown_requests = 0
        # Events Vetch saw but could not save, by reason; no total includes them.
        self.lost_events: dict[str, int] = {}
        self.total_cache_cost_saving_usd = 0.0
        self.total_cache_energy_saving_wh = 0.0
        self.total_cache_carbon_saving_g = 0.0
        self.total_intervention_cost_at_risk_usd = 0.0
        self.total_circuit_breaker_interventions = 0
        self.by_model: dict[str, Any] = {}
        self.by_tag: dict[str, Any] = {}

    def to_dict(self) -> dict[str, Any]:
        return {
            "period": {
                "start": self.start_time.isoformat(),
                "end": self.end_time.isoformat()
            },
            "totals": {
                "requests": self.total_requests,
                "tokens": self.total_input_tokens + self.total_output_tokens,
                "energy_wh": self.total_energy_wh,
                "carbon_g": self.total_carbon_g,
                "cost_usd": self.total_cost_usd,
                "unpriced_requests": self.unpriced_requests,
                "carbon_unknown_requests": self.carbon_unknown_requests,
                "lost_events": dict(self.lost_events),
                "cache_cost_saving_usd": self.total_cache_cost_saving_usd,
                "cache_energy_saving_wh": self.total_cache_energy_saving_wh,
                "cache_carbon_saving_g": self.total_cache_carbon_saving_g,
                "circuit_breaker_interventions": self.total_circuit_breaker_interventions,
                "intervention_cost_at_risk_usd": self.total_intervention_cost_at_risk_usd,
            },
            "breakdown": {
                "model": self.by_model,
                "tags": self.by_tag
            }
        }


def query_usage(
    start: datetime,
    end: datetime,
    model: str | None = None,
    tags: dict[str, str] | None = None
) -> UsageSummary:
    """Query usage stats for a time period."""
    flush_storage()
    if not DB_PATH.exists():
        return UsageSummary(start, end)

    # Use connection pool for efficiency (avoids repeated open/close overhead)
    # Note: We don't close the pooled connection - it's managed by _close_connection() at exit
    conn = _get_connection()

    # Thread-safety: Use lock for query execution since connection has check_same_thread=False
    # While SQLite allows concurrent reads, we use the lock for simplicity and safety
    with _connection_lock:
        cursor = conn.cursor()

        # Build SQL query with filters pushed down to database
        query = "SELECT * FROM events WHERE timestamp BETWEEN ? AND ?"
        params = [start.isoformat(), end.isoformat()]

        # Add model filter at SQL level
        if model:
            query += " AND model = ?"
            params.append(model)

        # Add tag filters at SQL level using JSON1 functions
        if tags:
            for key, value in tags.items():
                # Use json_extract to check tag value at database level
                # This avoids loading all rows into Python memory
                query += " AND json_extract(tags_json, ?) = ?"
                params.append(f"$.{key}")
                params.append(value)

        summary = UsageSummary(start, end)

        # Query 1: Compute totals using SQL aggregation (not Python loops)
        totals_query = """
            SELECT
                COUNT(*) as total_requests,
                COALESCE(SUM(input_tokens), 0) as total_input_tokens,
                COALESCE(SUM(output_tokens), 0) as total_output_tokens,
                COALESCE(SUM(energy_wh), 0.0) as total_energy_wh,
                COALESCE(SUM(carbon_g), 0.0) as total_carbon_g,
                COALESCE(SUM(cost_usd), 0.0) as total_cost_usd,
                COALESCE(SUM(cost_usd IS NULL AND input_tokens + output_tokens > 0), 0)
                    as unpriced_requests,
                COALESCE(SUM(carbon_g IS NULL AND input_tokens + output_tokens > 0), 0)
                    as carbon_unknown_requests,
                COALESCE(SUM(cache_cost_saving_usd), 0.0) as total_cache_cost_saving_usd,
                COALESCE(SUM(cache_energy_saving_wh), 0.0) as total_cache_energy_saving_wh,
                COALESCE(SUM(cache_carbon_saving_g), 0.0) as total_cache_carbon_saving_g
            FROM events
            WHERE timestamp BETWEEN ? AND ?
        """
        totals_params = [start.isoformat(), end.isoformat()]

        if model:
            totals_query += " AND model = ?"
            totals_params.append(model)

        if tags:
            for key, value in tags.items():
                totals_query += " AND json_extract(tags_json, ?) = ?"
                totals_params.append(f"$.{key}")
                totals_params.append(value)

        cursor.execute(totals_query, totals_params)
        totals_row = cursor.fetchone()
        if totals_row:
            summary.total_requests = totals_row['total_requests']
            summary.total_input_tokens = totals_row['total_input_tokens']
            summary.total_output_tokens = totals_row['total_output_tokens']
            summary.total_energy_wh = totals_row['total_energy_wh']
            summary.total_carbon_g = totals_row['total_carbon_g']
            summary.total_cost_usd = totals_row['total_cost_usd']
            summary.unpriced_requests = totals_row['unpriced_requests']
            summary.carbon_unknown_requests = totals_row['carbon_unknown_requests']
            summary.total_cache_cost_saving_usd = totals_row['total_cache_cost_saving_usd']
            summary.total_cache_energy_saving_wh = totals_row['total_cache_energy_saving_wh']
            summary.total_cache_carbon_saving_g = totals_row['total_cache_carbon_saving_g']

        summary.lost_events = _lost_events_locked(
            cursor, start.date().isoformat(), end.date().isoformat()
        )

        # Query 1b: Intervention totals from the dedicated table.
        intv_query = """
            SELECT
                COUNT(*) as total_interventions,
                COALESCE(SUM(cost_at_risk_usd), 0.0) as total_cost_at_risk_usd
            FROM interventions
            WHERE timestamp BETWEEN ? AND ?
        """
        intv_params: list[Any] = [start.isoformat(), end.isoformat()]
        if model:
            intv_query += " AND model = ?"
            intv_params.append(model)
        if tags:
            for key, value in tags.items():
                intv_query += " AND json_extract(tags_json, ?) = ?"
                intv_params.append(f"$.{key}")
                intv_params.append(value)
        cursor.execute(intv_query, intv_params)
        intv_row = cursor.fetchone()
        if intv_row:
            summary.total_circuit_breaker_interventions = intv_row['total_interventions']
            summary.total_intervention_cost_at_risk_usd = intv_row['total_cost_at_risk_usd']

        # Query 2: Group by model using SQL aggregation
        by_model_query = """
            SELECT
                COALESCE(model, 'unknown') as model,
                COUNT(*) as requests,
                COALESCE(SUM(cost_usd), 0.0) as cost_usd,
                COALESCE(SUM(energy_wh), 0.0) as energy_wh
            FROM events
            WHERE timestamp BETWEEN ? AND ?
        """
        by_model_params = [start.isoformat(), end.isoformat()]

        if model:
            by_model_query += " AND model = ?"
            by_model_params.append(model)

        if tags:
            for key, value in tags.items():
                by_model_query += " AND json_extract(tags_json, ?) = ?"
                by_model_params.append(f"$.{key}")
                by_model_params.append(value)

        by_model_query += " GROUP BY model"

        cursor.execute(by_model_query, by_model_params)
        for row in cursor:
            summary.by_model[row['model']] = {
                'requests': row['requests'],
                'cost_usd': row['cost_usd'],
                'energy_wh': row['energy_wh']
            }

        # Query 3: Group by tags (fetch tags_json + metrics and aggregate
        # in Python for tag breakdown)
        # Note: SQL can't efficiently GROUP BY arbitrary JSON keys,
        # so we fetch tags and aggregate
        tags_query = (
            "SELECT tags_json, "
            "COALESCE(cost_usd, 0.0) as cost_usd, "
            "COALESCE(energy_wh, 0.0) as energy_wh, "
            "COALESCE(carbon_g, 0.0) as carbon_g "
            "FROM events WHERE timestamp BETWEEN ? AND ?"
        )
        tags_params = [start.isoformat(), end.isoformat()]

        if model:
            tags_query += " AND model = ?"
            tags_params.append(model)

        if tags:
            for key, value in tags.items():
                tags_query += " AND json_extract(tags_json, ?) = ?"
                tags_params.append(f"$.{key}")
                tags_params.append(value)

        cursor.execute(tags_query, tags_params)

        # Build a map of tag combinations to count/cost for aggregation
        tag_stats: dict[str, dict[str, dict[str, int | float]]] = {}
        for row in cursor:
            row_tags = json.loads(row['tags_json'])
            row_cost = row['cost_usd']
            row_energy = row['energy_wh']
            row_carbon = row['carbon_g']
            for k, v in row_tags.items():
                if k not in tag_stats:
                    tag_stats[k] = {}
                if v not in tag_stats[k]:
                    tag_stats[k][v] = {
                        'requests': 0,
                        'cost_usd': 0.0,
                        'energy_wh': 0.0,
                        'carbon_g': 0.0,
                    }
                tag_stats[k][v]['requests'] += 1
                tag_stats[k][v]['cost_usd'] += row_cost
                tag_stats[k][v]['energy_wh'] += row_energy
                tag_stats[k][v]['carbon_g'] += row_carbon

        summary.by_tag = tag_stats

    # Raw events are kept for 90 days by default; the daily aggregates keep the
    # totals for good. If the window reaches back past the oldest raw event and the
    # aggregates have calls there, they are the complete answer. This must run
    # outside _connection_lock because query_daily_usage() also acquires it.
    if summary.total_requests == 0 or _compacted_within(start, end):
        daily = query_daily_usage(start=start, end=end, model=model, tag_filter=tags)
        if daily.total_requests > 0:
            return daily

    return summary


def _compacted_within(start: datetime, end: datetime) -> bool:
    """True if some of this window's calls survive only as daily aggregates."""
    conn = _get_connection()
    with _connection_lock:
        oldest = conn.execute("SELECT MIN(timestamp) FROM events").fetchone()[0]
        if not oldest:
            return False
        oldest_day = str(oldest)[:10]
        start_day = start.date().isoformat()
        if start_day >= oldest_day:
            return False
        row = conn.execute(
            "SELECT 1 FROM daily_usage WHERE dimension = 'all' AND day >= ? AND day < ? "
            "AND day <= ? LIMIT 1",
            (start_day, oldest_day, end.date().isoformat()),
        ).fetchone()
        return row is not None


def query_events(
    start: datetime,
    end: datetime,
    model: str | None = None,
    tags: dict[str, str] | None = None,
) -> list[dict[str, Any]]:
    """Return stored raw events for a time window.

    This is used by deterministic audit reports. It returns metadata-only
    events from ``raw_json`` and applies model/tag filters in SQLite before
    deserializing rows.
    """
    flush_storage()
    if not DB_PATH.exists():
        return []

    conn = _get_connection()
    with _connection_lock:
        cursor = conn.cursor()
        query = "SELECT raw_json FROM events WHERE timestamp BETWEEN ? AND ?"
        # Normalise to Z so queries match both Z and +00:00-stored timestamps
        # (Z > + lexicographically, so mixing formats causes boundary misses).
        params: list[Any] = [
            start.isoformat().replace("+00:00", "Z"),
            end.isoformat().replace("+00:00", "Z"),
        ]

        if model:
            query += " AND model = ?"
            params.append(model)

        if tags:
            for key, value in tags.items():
                query += " AND json_extract(tags_json, ?) = ?"
                params.append(f"$.{key}")
                params.append(value)

        query += " ORDER BY timestamp ASC"
        cursor.execute(query, params)

        events: list[dict[str, Any]] = []
        for row in cursor:
            raw_json = row["raw_json"]
            if not raw_json:
                continue
            try:
                raw = json.loads(raw_json)
            except json.JSONDecodeError:
                logger.debug("Skipping stored event with invalid raw_json")
                continue
            if isinstance(raw, dict):
                events.append(raw)
        return events


def query_daily_usage(
    start: datetime,
    end: datetime,
    dimensions: tuple[str, ...] | None = None,
    model: str | None = None,
    tag_filter: dict[str, str] | None = None,
) -> UsageSummary:
    """Query durable daily aggregates for a time period.

    Daily aggregates are less precise than raw events for sub-day windows, but
    they remain available after raw event compaction and are suitable for
    executive totals over longer audit windows.

    ``model`` filtering and single-key ``tag_filter`` values are supported.
    Cross-dimension intersections, such as model+tag or multi-key tags, are
    not available from daily aggregates because joint distributions are not
    stored. Unsupported filters return an empty summary instead of unfiltered
    totals.
    """
    flush_storage()
    summary = UsageSummary(start, end)
    if not DB_PATH.exists():
        return summary

    day_start = start.date().isoformat()
    day_end = end.date().isoformat()
    dimension_filter = dimensions or ()

    # Resolve whether we can do a filter on daily_usage. Only one stored
    # dimension can be filtered safely; cross-dimension intersections are not
    # stored as joint distributions.
    filter_dim: str | None = None
    filter_val: str | None = None
    unsupported_filter = False
    if model and tag_filter:
        unsupported_filter = True
    elif model:
        filter_dim = "model"
        filter_val = model
    elif tag_filter:
        if len(tag_filter) == 1:
            filter_dim, filter_val = next(iter(tag_filter.items()))
        else:
            unsupported_filter = True

    conn = _get_connection()
    with _connection_lock:
        summary.lost_events = _lost_events_locked(conn.cursor(), day_start, day_end)
    if unsupported_filter:
        return summary

    with _connection_lock:
        cursor = conn.cursor()

        if filter_dim is not None:
            # Derive totals from the matching dimension-value row rather than 'all'.
            cursor.execute(
                """
                SELECT
                    COALESCE(SUM(requests), 0) as total_requests,
                    COALESCE(SUM(input_tokens), 0) as total_input_tokens,
                    COALESCE(SUM(output_tokens), 0) as total_output_tokens,
                    COALESCE(SUM(energy_wh), 0.0) as total_energy_wh,
                    COALESCE(SUM(carbon_g), 0.0) as total_carbon_g,
                    COALESCE(SUM(cost_usd), 0.0) as total_cost_usd,
                    COALESCE(SUM(cache_cost_saving_usd), 0.0) as total_cache_cost_saving_usd,
                    COALESCE(SUM(cache_energy_saving_wh), 0.0) as total_cache_energy_saving_wh,
                    COALESCE(SUM(cache_carbon_saving_g), 0.0) as total_cache_carbon_saving_g,
                    COALESCE(SUM(unpriced_requests), 0) as unpriced_requests,
                    COALESCE(SUM(carbon_unknown_requests), 0) as carbon_unknown_requests
                FROM daily_usage
                WHERE day BETWEEN ? AND ?
                  AND dimension = ?
                  AND value = ?
                """,
                (day_start, day_end, filter_dim, filter_val),
            )
        else:
            cursor.execute(
                """
                SELECT
                    COALESCE(SUM(requests), 0) as total_requests,
                    COALESCE(SUM(input_tokens), 0) as total_input_tokens,
                    COALESCE(SUM(output_tokens), 0) as total_output_tokens,
                    COALESCE(SUM(energy_wh), 0.0) as total_energy_wh,
                    COALESCE(SUM(carbon_g), 0.0) as total_carbon_g,
                    COALESCE(SUM(cost_usd), 0.0) as total_cost_usd,
                    COALESCE(SUM(cache_cost_saving_usd), 0.0) as total_cache_cost_saving_usd,
                    COALESCE(SUM(cache_energy_saving_wh), 0.0) as total_cache_energy_saving_wh,
                    COALESCE(SUM(cache_carbon_saving_g), 0.0) as total_cache_carbon_saving_g,
                    COALESCE(SUM(unpriced_requests), 0) as unpriced_requests,
                    COALESCE(SUM(carbon_unknown_requests), 0) as carbon_unknown_requests
                FROM daily_usage
                WHERE day BETWEEN ? AND ?
                  AND dimension = 'all'
                  AND value = 'all'
                """,
                (day_start, day_end),
            )
        totals_row = cursor.fetchone()
        if totals_row:
            summary.total_requests = int(totals_row["total_requests"])
            summary.total_input_tokens = int(totals_row["total_input_tokens"])
            summary.total_output_tokens = int(totals_row["total_output_tokens"])
            summary.total_energy_wh = float(totals_row["total_energy_wh"])
            summary.total_carbon_g = float(totals_row["total_carbon_g"])
            summary.total_cost_usd = float(totals_row["total_cost_usd"])
            summary.total_cache_cost_saving_usd = float(totals_row["total_cache_cost_saving_usd"])
            summary.total_cache_energy_saving_wh = float(totals_row["total_cache_energy_saving_wh"])
            summary.total_cache_carbon_saving_g = float(totals_row["total_cache_carbon_saving_g"])
            summary.unpriced_requests = int(totals_row["unpriced_requests"])
            summary.carbon_unknown_requests = int(totals_row["carbon_unknown_requests"])

        if filter_dim == "model" and filter_val is not None:
            summary.by_model[filter_val] = {
                "requests": summary.total_requests,
                "input_tokens": summary.total_input_tokens,
                "output_tokens": summary.total_output_tokens,
                "cost_usd": summary.total_cost_usd,
                "energy_wh": summary.total_energy_wh,
                "carbon_g": summary.total_carbon_g,
            }
        elif filter_dim is None:
            cursor.execute(
                """
                SELECT
                    value as model,
                    COALESCE(SUM(requests), 0) as requests,
                    COALESCE(SUM(input_tokens), 0) as input_tokens,
                    COALESCE(SUM(output_tokens), 0) as output_tokens,
                    COALESCE(SUM(cost_usd), 0.0) as cost_usd,
                    COALESCE(SUM(energy_wh), 0.0) as energy_wh,
                    COALESCE(SUM(carbon_g), 0.0) as carbon_g
                FROM daily_usage
                WHERE day BETWEEN ? AND ?
                  AND dimension = 'model'
                GROUP BY value
                """,
                (day_start, day_end),
            )
            for row in cursor:
                summary.by_model[row["model"]] = {
                    "requests": int(row["requests"]),
                    "input_tokens": int(row["input_tokens"]),
                    "output_tokens": int(row["output_tokens"]),
                    "cost_usd": float(row["cost_usd"]),
                    "energy_wh": float(row["energy_wh"]),
                    "carbon_g": float(row["carbon_g"]),
                }

        if filter_dim is not None:
            if (
                filter_dim not in {"all", "model", "provider"}
                and filter_val is not None
                and summary.total_requests > 0
                and (not dimension_filter or filter_dim in dimension_filter)
            ):
                summary.by_tag.setdefault(filter_dim, {})[filter_val] = {
                    "requests": summary.total_requests,
                    "input_tokens": summary.total_input_tokens,
                    "output_tokens": summary.total_output_tokens,
                    "cost_usd": summary.total_cost_usd,
                    "energy_wh": summary.total_energy_wh,
                    "carbon_g": summary.total_carbon_g,
                }
            return summary

        tag_query = """
            SELECT
                dimension,
                value,
                COALESCE(SUM(requests), 0) as requests,
                COALESCE(SUM(input_tokens), 0) as input_tokens,
                COALESCE(SUM(output_tokens), 0) as output_tokens,
                COALESCE(SUM(cost_usd), 0.0) as cost_usd,
                COALESCE(SUM(energy_wh), 0.0) as energy_wh,
                COALESCE(SUM(carbon_g), 0.0) as carbon_g
            FROM daily_usage
            WHERE day BETWEEN ? AND ?
              AND dimension NOT IN ('all', 'model', 'provider')
        """
        params: list[Any] = [day_start, day_end]
        if dimension_filter:
            placeholders = ", ".join("?" for _ in dimension_filter)
            tag_query += f" AND dimension IN ({placeholders})"
            params.extend(dimension_filter)
        tag_query += " GROUP BY dimension, value"

        cursor.execute(tag_query, params)
        for row in cursor:
            dimension = row["dimension"]
            value = row["value"]
            summary.by_tag.setdefault(dimension, {})[value] = {
                "requests": int(row["requests"]),
                "input_tokens": int(row["input_tokens"]),
                "output_tokens": int(row["output_tokens"]),
                "cost_usd": float(row["cost_usd"]),
                "energy_wh": float(row["energy_wh"]),
                "carbon_g": float(row["carbon_g"]),
            }

    return summary


def compact_storage(raw_retention_days: int = _DEFAULT_RAW_RETENTION_DAYS) -> int:
    """Delete old raw events while preserving daily aggregates.

    Returns the number of raw rows removed. ``raw_retention_days=0`` removes
    rows older than the current UTC day.
    """
    flush_storage()
    if not DB_PATH.exists():
        return 0

    cutoff = (datetime.now(timezone.utc) - timedelta(days=raw_retention_days)).date()
    conn = _get_connection()
    with _connection_lock:
        cursor = conn.cursor()
        cursor.execute(
            "DELETE FROM events WHERE substr(timestamp, 1, 10) < ?",
            (cutoff.isoformat(),),
        )
        deleted = cursor.rowcount
        _commit_private(conn)
        conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        _restrict_db_files(DB_PATH)
    return int(deleted)


def get_db_path() -> Path:
    return DB_PATH


def get_top_consumers(
    metric: str = "cost",
    tag_key: str = "team",
    days: int = 7,
    limit: int = 5
) -> list[dict[str, Any]]:
    """Get top consumers by a specific tag."""
    end = datetime.now(timezone.utc)
    start = end - timedelta(days=days)
    summary = query_usage(start, end)

    if tag_key not in summary.by_tag:
        return []

    # Flatten
    items = []
    for tag_val, data in summary.by_tag[tag_key].items():
        items.append({
            "tag_value": tag_val,
            "requests": data['requests'],
            "cost": data['cost_usd'],
            "energy": data.get('energy_wh', 0.0),
            "carbon": data.get('carbon_g', 0.0),
        })

    items.sort(key=lambda x: x.get(metric, 0), reverse=True)
    return items[:limit]
