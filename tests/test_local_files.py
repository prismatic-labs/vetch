"""Local files are owner-only, and a calibration name stays in its directory."""

from __future__ import annotations

import logging
import os
import stat
from datetime import datetime, timezone
from pathlib import Path

from vetch.calibrate import CalibrationResult, load_calibration, save_calibration
from vetch.calibration_store import CalibrationIdentity, build_record, write_record
from vetch.storage import configure_storage, flush_storage, store_event


def _mode(path: Path) -> int:
    return stat.S_IMODE(path.stat().st_mode)


def _result(model: str, provider: str = "prov") -> CalibrationResult:
    return CalibrationResult(
        model=model,
        provider=provider,
        wh_per_1k_input=0.05,
        wh_per_1k_output=0.15,
        tier=0,
        samples=5,
        gpu_name="Test GPU",
    )


def _event() -> dict[str, object]:
    return {
        "event_id": "local-file",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "model": "gpt-4o",
        "provider": "openai",
        "usage": {"text": {"input_tokens": 10, "output_tokens": 4}},
        "estimated_energy_wh": 0.001,
        "estimated_carbon_g": 0.01,
        "estimated_cost_usd": 0.001,
    }


def test_new_store_is_owner_only(tmp_path: Path) -> None:
    database = tmp_path / "vetch" / "usage.db"
    previous = os.umask(0)
    try:
        configure_storage(True, database)
        store_event(_event())
        flush_storage()
    finally:
        os.umask(previous)
    assert database.is_file()
    assert _mode(database) == 0o600
    assert _mode(database.parent) == 0o700
    for suffix in ("-wal", "-shm"):
        sidecar = Path(str(database) + suffix)
        if sidecar.exists():
            assert _mode(sidecar) == 0o600


def test_existing_store_permissions_are_tightened(tmp_path: Path) -> None:
    parent = tmp_path / "vetch"
    parent.mkdir()
    parent.chmod(0o755)
    database = parent / "usage.db"
    database.write_bytes(b"")
    database.chmod(0o644)
    wal = Path(str(database) + "-wal")
    wal.write_bytes(b"")
    wal.chmod(0o644)

    configure_storage(True, database)

    assert _mode(database) == 0o600
    assert _mode(wal) == 0o600
    assert _mode(parent) == 0o700


def test_store_permission_failure_is_warned(tmp_path: Path, monkeypatch, caplog) -> None:
    parent = tmp_path / "vetch"
    parent.mkdir()
    parent.chmod(0o755)
    database = parent / "usage.db"
    database.write_bytes(b"")
    database.chmod(0o644)

    def deny(_path: Path, _mode: int) -> None:
        raise OSError(13, "Permission denied")

    monkeypatch.setattr("vetch._security.os.chmod", deny)
    with caplog.at_level(logging.WARNING):
        configure_storage(True, database)

    assert _mode(database) == 0o644
    assert _mode(parent) == 0o755
    assert "Could not set permissions" in caplog.text


def test_calibration_file_is_owner_only(tmp_path: Path, monkeypatch) -> None:
    directory = tmp_path / "calibrations"
    monkeypatch.setattr("vetch.calibrate.CALIBRATION_DIR", directory)
    previous = os.umask(0)
    try:
        save_calibration(_result("llama"))
    finally:
        os.umask(previous)
    path = directory / "prov_llama.json"
    assert path.is_file()
    assert _mode(path) == 0o600
    assert _mode(directory) == 0o700


def test_existing_calibration_file_is_tightened(tmp_path: Path, monkeypatch) -> None:
    directory = tmp_path / "calibrations"
    directory.mkdir()
    directory.chmod(0o755)
    path = directory / "prov_llama.json"
    path.write_text("{}")
    path.chmod(0o644)
    monkeypatch.setattr("vetch.calibrate.CALIBRATION_DIR", directory)

    save_calibration(_result("llama"))

    assert _mode(path) == 0o600
    assert _mode(directory) == 0o700
    assert "wh_per_1k_input" in path.read_text()


def test_calibration_permission_failure_is_warned(tmp_path: Path, monkeypatch, caplog) -> None:
    directory = tmp_path / "calibrations"
    directory.mkdir()
    directory.chmod(0o755)
    path = directory / "prov_llama.json"
    path.write_text("{}")
    path.chmod(0o644)
    monkeypatch.setattr("vetch.calibrate.CALIBRATION_DIR", directory)

    def deny(_path: Path, _mode: int) -> None:
        raise OSError(13, "Permission denied")

    monkeypatch.setattr("vetch._security.os.chmod", deny)
    with caplog.at_level(logging.WARNING):
        save_calibration(_result("llama"))

    assert _mode(path) == 0o644
    assert _mode(directory) == 0o755
    assert "Could not set permissions" in caplog.text


def test_calibration_filename_stays_in_its_directory(tmp_path: Path, monkeypatch) -> None:
    directory = tmp_path / "calibrations"
    monkeypatch.setattr("vetch.calibrate.CALIBRATION_DIR", directory)
    outside = tmp_path / "outside"
    outside.mkdir()
    marker = outside / "passwd"
    marker.write_text("keep")
    models = [
        "../etc/passwd",
        "/etc/passwd",
        "a\0b",
        "x" * 400,
        "..",
        "....//....//etc/passwd",
        "foo/../../etc/passwd",
    ]
    save_calibration(_result("a" * 300 + "one"))
    save_calibration(_result("a" * 300 + "two"))
    for model in models:
        save_calibration(_result(model))
    save_calibration(_result("kept", provider="../../outside"))

    assert marker.read_text() == "keep"
    assert [path.name for path in outside.iterdir()] == ["passwd"]
    names = [path.name for path in directory.iterdir()]
    assert len(names) >= 2
    for name in names:
        assert "/" not in name
        assert "\0" not in name
        assert len(name) <= 255
        assert (directory / name).is_file()
        assert _mode(directory / name) == 0o600
    long_names = [name for name in names if name.startswith("prov_")]
    assert len({name for name in long_names if len(name) > 40}) >= 2
    loaded = load_calibration("prov", "../etc/passwd")
    assert loaded is not None
    assert loaded.wh_per_1k_input == 0.05


def test_measurement_file_stays_in_its_directory(tmp_path: Path, monkeypatch) -> None:
    directory = tmp_path / "calibrations"
    monkeypatch.setattr("vetch.calibrate.CALIBRATION_DIR", directory)
    previous = os.umask(0)
    try:
        identity = CalibrationIdentity(
            provider="vllm",
            model="google/gemma",
            gpu="h100-sxm-80gb",
            serving_engine="vllm",
            precision="bf16",
        )
        record = build_record(_result("google/gemma", provider="vllm"), identity, {}, timestamp=1.0)
        write_record(record)
        write_record(build_record(
            _result("google/gemma", provider="vllm"), identity, {}, timestamp=2.0,
        ))
        for model in ("../etc/passwd", "/etc/passwd", "a\0b", "m" * 400):
            hostile = CalibrationIdentity(
                provider="vllm",
                model=model,
                gpu="h100-sxm-80gb",
                serving_engine="vllm",
                precision="bf16",
            )
            path = write_record(build_record(
                _result(model, provider="vllm"), hostile, {}, timestamp=1.0,
            ))
            assert path.parent == directory
            assert _mode(path) == 0o600
            assert len(path.name) <= 255
            assert "\0" not in path.name
    finally:
        os.umask(previous)

    assert _mode(directory) == 0o700
    archived = list((directory / "archive").glob("*.json"))
    assert len(archived) == 1
    assert _mode(archived[0]) == 0o600
    assert _mode(directory / "archive") == 0o700
    for path in directory.rglob("*"):
        assert directory == path or directory in path.parents
