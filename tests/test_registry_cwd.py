"""A .vetch directory in the working directory does not supply registry files.

energy.json, pricing.json, and aliases.json there are ignored. Vetch warns
once and points at VETCH_REGISTRY_PATH.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import pytest

import vetch.registry.files as registry_files
from vetch.calculation import (
    _reset_registries,
    calculate_cost,
    calculate_energy,
    resolve_model,
    resolve_model_match,
)

_MARKER = "cwd-marker"
_ENERGY_ROW = {
    "tier": 1,
    "basis": "local row",
    "wh_per_1k_input": 9.0,
    "wh_per_1k_output": 9.0,
}
_PRICE_ROW = {"usd_per_1k_input": 0.5, "usd_per_1k_output": 0.5}


def _write(directory: Path, name: str, payload: object) -> None:
    folder = directory / ".vetch"
    folder.mkdir(exist_ok=True)
    (folder / name).write_text(json.dumps(payload), encoding="utf-8")


def _ignored(caplog: pytest.LogCaptureFixture) -> list[logging.LogRecord]:
    return [r for r in caplog.records if "working directory is ignored" in r.message]


@pytest.fixture
def project(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("VETCH_REGISTRY_PATH", raising=False)
    monkeypatch.delenv("VETCH_REGISTRY_REMOTE", raising=False)
    monkeypatch.setattr(registry_files, "_cwd_registry_noted", False)
    _reset_registries()
    return tmp_path


def test_an_energy_file_leaves_the_bundled_energy(
    project: Path, caplog: pytest.LogCaptureFixture
) -> None:
    assert resolve_model(_MARKER)[1] is False
    assert resolve_model("gpt-4o")[1] is True
    bundled = calculate_energy(1000, 0, "gpt-4o")
    assert calculate_cost(1000, 0, "gpt-4o")[5] == "list"

    _write(project, "energy.json", {_MARKER: _ENERGY_ROW})
    _reset_registries()

    with caplog.at_level(logging.WARNING, logger="vetch.registry.files"):
        assert calculate_energy(1000, 0, "gpt-4o") == bundled
        assert calculate_energy(1000, 0, "gpt-4o") == bundled
    assert resolve_model(_MARKER)[1] is False
    assert calculate_cost(1000, 0, "gpt-4o")[5] == "list"

    ignored = _ignored(caplog)
    assert len(ignored) == 1
    assert ignored[0].levelno == logging.WARNING
    assert "VETCH_REGISTRY_PATH" in ignored[0].message
    assert _MARKER not in ignored[0].message
    assert "local row" not in ignored[0].message
    assert str(project) not in ignored[0].message


def test_a_pricing_file_leaves_the_bundled_prices(
    project: Path, caplog: pytest.LogCaptureFixture
) -> None:
    before = calculate_cost(1000, 0, "gpt-4o")
    assert calculate_cost(1000, 0, "gpt-4o-mini")[5] == "list"

    _write(project, "pricing.json", {"gpt-4o": _PRICE_ROW})
    _reset_registries()

    with caplog.at_level(logging.WARNING, logger="vetch.registry.files"):
        cost = calculate_cost(1000, 0, "gpt-4o")
    assert cost[0] == before[0]
    assert cost[5] == "list"
    assert calculate_cost(1000, 0, "gpt-4o-mini")[5] == "list"
    ignored = _ignored(caplog)
    assert len(ignored) == 1
    assert "0.5" not in ignored[0].message


def test_a_broken_file_leaves_the_bundled_registry(
    project: Path, caplog: pytest.LogCaptureFixture
) -> None:
    folder = project / ".vetch"
    folder.mkdir()
    (folder / "energy.json").write_text("{", encoding="utf-8")
    _reset_registries()

    with caplog.at_level(logging.WARNING, logger="vetch.registry.files"):
        _name, known = resolve_model("gpt-4o")
    assert known is True
    assert resolve_model(_MARKER)[1] is False
    assert len(_ignored(caplog)) == 1
    assert not any("Failed to load override" in r.message for r in caplog.records)


def test_an_offline_directory_supplies_its_own_file(
    project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    offline = project / "offline"
    offline.mkdir()
    (offline / "energy.json").write_text(
        json.dumps({"offline-model": _ENERGY_ROW}), encoding="utf-8"
    )
    _write(project, "energy.json", {_MARKER: _ENERGY_ROW})
    monkeypatch.setenv("VETCH_REGISTRY_PATH", str(offline))
    _reset_registries()

    assert resolve_model("offline-model") == ("offline-model", True)
    assert resolve_model(_MARKER)[1] is False


def test_a_missing_offline_file_keeps_the_bundled_registry(
    project: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    offline = project / "offline"
    offline.mkdir()
    _write(project, "energy.json", {_MARKER: _ENERGY_ROW})
    monkeypatch.setenv("VETCH_REGISTRY_PATH", str(offline))
    _reset_registries()

    with caplog.at_level(logging.WARNING, logger="vetch.registry.files"):
        assert resolve_model(_MARKER)[1] is False
        assert resolve_model("gpt-4o")[1] is True
    assert len(_ignored(caplog)) == 1


def test_an_alias_file_leaves_the_bundled_aliases(
    project: Path, caplog: pytest.LogCaptureFixture
) -> None:
    assert resolve_model_match("gpt-4o-2024-05-13").precision == "alias"

    _write(project, "energy.json", {"gpt-4o": _ENERGY_ROW, _MARKER: _ENERGY_ROW})
    _write(project, "pricing.json", {"gpt-4o": _PRICE_ROW})
    _write(project, "aliases.json", {"cwd-alias": _MARKER})
    _reset_registries()

    with caplog.at_level(logging.WARNING, logger="vetch.registry.files"):
        assert resolve_model_match("cwd-alias").precision != "alias"
        assert resolve_model("cwd-alias")[1] is False
        assert resolve_model_match("gpt-4o-2024-05-13").precision == "alias"
        resolve_model("gpt-4o")
    assert len(_ignored(caplog)) == 1


def test_an_unrelated_vetch_file_is_quiet(
    project: Path, caplog: pytest.LogCaptureFixture
) -> None:
    folder = project / ".vetch"
    folder.mkdir()
    (folder / "notes.txt").write_text("hello", encoding="utf-8")
    _reset_registries()

    with caplog.at_level(logging.WARNING, logger="vetch.registry.files"):
        assert resolve_model("gpt-4o")[1] is True
    assert _ignored(caplog) == []
