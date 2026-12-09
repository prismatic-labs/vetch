"""A calibration image is kept only when its sha256 matches the pin."""

from __future__ import annotations

import base64
import hashlib
import subprocess
from pathlib import Path

import pytest

from vetch.calibrate_metal import (
    CALIBRATION_IMAGE_SET_SYNTHETIC,
    CALIBRATION_IMAGE_SET_WIKIMEDIA,
    WIKIMEDIA_IMAGES,
    _load_image_set,
    download_calibration_images,
)


def _row(name: str, pin: str) -> dict[str, str]:
    return {
        "name": name,
        "file": "Example.jpg",
        "description": "a picture",
        "license": "Public Domain",
        "source": "https://example.invalid/Example.jpg",
        "sha256": pin,
    }


def _write_curl(payload: bytes):
    def run(argv, capture_output=False):
        assert isinstance(argv, list)
        assert argv[:2] == ["curl", "-fsSL"]
        assert "-L" in argv
        dest = Path(argv[argv.index("-o") + 1])
        dest.write_bytes(payload)
        return subprocess.CompletedProcess(argv, 0, b"", b"")

    return run


def test_each_calibration_image_names_a_sha256() -> None:
    for img in WIKIMEDIA_IMAGES:
        pin = img["sha256"]
        assert len(pin) == 64
        int(pin, 16)


def test_a_file_that_matches_is_kept_without_downloading(tmp_path, monkeypatch) -> None:
    body = b"pinned-bytes"
    pin = hashlib.sha256(body).hexdigest()
    monkeypatch.setattr("vetch.calibrate_metal.WIKIMEDIA_IMAGES", [_row("sample.jpg", pin)])
    dest = tmp_path / "sample.jpg"
    dest.write_bytes(body)

    def boom(*_args, **_kwargs):
        raise AssertionError("curl was called")

    monkeypatch.setattr("vetch.calibrate_metal.subprocess.run", boom)
    download_calibration_images(tmp_path)
    assert dest.read_bytes() == body


def test_a_download_that_matches_is_kept(tmp_path, monkeypatch) -> None:
    body = b"pinned-bytes"
    pin = hashlib.sha256(body).hexdigest()
    monkeypatch.setattr("vetch.calibrate_metal.WIKIMEDIA_IMAGES", [_row("sample.jpg", pin)])
    monkeypatch.setattr("vetch.calibrate_metal.subprocess.run", _write_curl(body))
    download_calibration_images(tmp_path)
    assert (tmp_path / "sample.jpg").read_bytes() == body


def test_a_download_that_does_not_match_is_removed(tmp_path, monkeypatch, capsys) -> None:
    pin = hashlib.sha256(b"pinned-bytes").hexdigest()
    monkeypatch.setattr("vetch.calibrate_metal.WIKIMEDIA_IMAGES", [_row("sample.jpg", pin)])
    monkeypatch.setattr(
        "vetch.calibrate_metal.subprocess.run",
        _write_curl(b"not-the-pinned-bytes"),
    )
    download_calibration_images(tmp_path)
    assert not (tmp_path / "sample.jpg").exists()
    assert "sha256 does not match the pin" in capsys.readouterr().out


def test_strict_mode_raises_when_the_download_does_not_match(tmp_path, monkeypatch) -> None:
    pin = hashlib.sha256(b"pinned-bytes").hexdigest()
    monkeypatch.setattr("vetch.calibrate_metal.WIKIMEDIA_IMAGES", [_row("sample.jpg", pin)])
    monkeypatch.setattr(
        "vetch.calibrate_metal.subprocess.run",
        _write_curl(b"not-the-pinned-bytes"),
    )
    with pytest.raises(RuntimeError, match="strict mode"):
        download_calibration_images(tmp_path, strict=True)
    assert not (tmp_path / "sample.jpg").exists()


def test_an_existing_file_that_does_not_match_is_replaced(tmp_path, monkeypatch) -> None:
    body = b"pinned-bytes"
    pin = hashlib.sha256(body).hexdigest()
    monkeypatch.setattr("vetch.calibrate_metal.WIKIMEDIA_IMAGES", [_row("sample.jpg", pin)])
    (tmp_path / "sample.jpg").write_bytes(b"old")
    monkeypatch.setattr("vetch.calibrate_metal.subprocess.run", _write_curl(body))
    download_calibration_images(tmp_path)
    assert (tmp_path / "sample.jpg").read_bytes() == body


def test_a_failed_download_does_not_leave_a_partial_file(tmp_path, monkeypatch) -> None:
    pin = hashlib.sha256(b"pinned-bytes").hexdigest()
    monkeypatch.setattr("vetch.calibrate_metal.WIKIMEDIA_IMAGES", [_row("sample.jpg", pin)])

    def run(argv, capture_output=False):
        dest = Path(argv[argv.index("-o") + 1])
        dest.write_bytes(b"partial")
        return subprocess.CompletedProcess(argv, 22, b"", b"")

    monkeypatch.setattr("vetch.calibrate_metal.subprocess.run", run)
    download_calibration_images(tmp_path)
    assert not (tmp_path / "sample.jpg").exists()


def test_an_image_with_no_pin_is_not_kept(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr("vetch.calibrate_metal.WIKIMEDIA_IMAGES", [_row("sample.jpg", "")])
    monkeypatch.setattr("vetch.calibrate_metal.subprocess.run", _write_curl(b"anything"))
    download_calibration_images(tmp_path)
    assert not (tmp_path / "sample.jpg").exists()


def test_load_uses_a_file_only_when_it_matches(tmp_path, monkeypatch) -> None:
    body = b"pinned-bytes"
    pin = hashlib.sha256(body).hexdigest()
    monkeypatch.setattr("vetch.calibrate_metal.WIKIMEDIA_IMAGES", [_row("sample.jpg", pin)])
    dest = tmp_path / "sample.jpg"
    dest.write_bytes(b"other")
    _images, name = _load_image_set(tmp_path)
    assert name == CALIBRATION_IMAGE_SET_SYNTHETIC

    dest.write_bytes(body)
    images, name = _load_image_set(tmp_path)
    assert name == CALIBRATION_IMAGE_SET_WIKIMEDIA
    assert images == [base64.b64encode(body).decode()]
