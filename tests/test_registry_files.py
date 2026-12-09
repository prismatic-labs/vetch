"""Registry files come from the package or from VETCH_REGISTRY_PATH."""

from __future__ import annotations

import json
import logging
import tempfile
from pathlib import Path

import pytest

from vetch.registry.document import document_ok
from vetch.registry.files import load_offline_registry, note_retired_remote_switch

_REGISTRY = Path(__file__).resolve().parents[1] / "src" / "vetch" / "registry"


def _energy(name: str, **extra: object) -> dict[str, object]:
    row: dict[str, object] = {
        "tier": 1,
        "basis": "measured",
        "wh_per_1k_input": 0.1,
        "wh_per_1k_output": 0.2,
    }
    row.update(extra)
    return {name: row}


def test_shipped_registries_match_the_shape() -> None:
    for name in ("energy.json", "pricing.json", "aliases.json"):
        data = json.loads((_REGISTRY / name).read_text(encoding="utf-8"))
        assert document_ok(name, data), name


def test_refuses_a_number_that_is_not_a_finite_price_or_energy() -> None:
    base = _energy("demo")["demo"]
    assert isinstance(base, dict)
    assert not document_ok("energy.json", {"demo": {**base, "wh_per_1k_input": -1}})
    assert not document_ok("energy.json", {"demo": {**base, "wh_per_1k_output": float("nan")}})
    assert not document_ok("energy.json", {"demo": {**base, "wh_per_1k_input": float("inf")}})
    assert not document_ok("energy.json", {"demo": {**base, "tier": True}})
    assert not document_ok(
        "pricing.json",
        {"demo": {"usd_per_1k_input": -0.01, "usd_per_1k_output": 0.02}},
    )


def test_refuses_an_unknown_field() -> None:
    row = _energy("demo")["demo"]
    assert isinstance(row, dict)
    assert not document_ok("energy.json", {"demo": {**row, "note": "extra"}})
    assert not document_ok("energy.json", ["demo"])


def test_load_from_directory() -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
        Path(tmpdir, "energy.json").write_text(json.dumps(_energy("test-model")), encoding="utf-8")
        result = load_offline_registry(tmpdir, "energy.json")
        assert result is not None
        assert "test-model" in result


def test_returns_none_for_missing_file() -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
        result = load_offline_registry(tmpdir, "nonexistent.json")
        assert result is None


def test_returns_none_for_invalid_json() -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
        Path(tmpdir, "bad.json").write_text("not json{{{", encoding="utf-8")
        result = load_offline_registry(tmpdir, "bad.json")
        assert result is None


def test_returns_none_when_the_document_does_not_match(caplog: pytest.LogCaptureFixture) -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
        Path(tmpdir, "energy.json").write_text(
            json.dumps({"test-model": {"wh_per_1k_input": 0.5}}),
            encoding="utf-8",
        )
        with caplog.at_level(logging.WARNING, logger="vetch.registry.files"):
            result = load_offline_registry(tmpdir, "energy.json")
        assert result is None
        assert any("energy.json" in record.message for record in caplog.records)
        assert "0.5" not in " ".join(record.message for record in caplog.records)


def test_offline_path_supplies_a_model(monkeypatch: pytest.MonkeyPatch) -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
        Path(tmpdir, "energy.json").write_text(
            json.dumps(_energy("offline-model")),
            encoding="utf-8",
        )
        monkeypatch.setenv("VETCH_REGISTRY_PATH", tmpdir)
        monkeypatch.delenv("VETCH_REGISTRY_REMOTE", raising=False)
        from vetch.calculation import _reset_registries, resolve_model

        _reset_registries()
        try:
            resolved, known = resolve_model("offline-model")
            assert known is True
            assert resolved == "offline-model"
        finally:
            _reset_registries()


def test_a_rejected_file_leaves_the_bundled_model(monkeypatch: pytest.MonkeyPatch) -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
        Path(tmpdir, "energy.json").write_text(
            json.dumps({"not-a-model": {"note": "extra"}}),
            encoding="utf-8",
        )
        monkeypatch.setenv("VETCH_REGISTRY_PATH", tmpdir)
        from vetch.calculation import _reset_registries, resolve_model

        _reset_registries()
        try:
            _resolved, known = resolve_model("not-a-model")
            assert known is False
            bundled, bundled_known = resolve_model("gpt-4o")
            assert bundled_known is True
            assert bundled == "gpt-4o"
        finally:
            _reset_registries()


def test_retired_remote_switch_warns_once(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    import vetch.registry.files as files

    monkeypatch.setattr(files, "_remote_switch_noted", False)
    monkeypatch.setenv("VETCH_REGISTRY_REMOTE", "true")
    with caplog.at_level(logging.WARNING, logger="vetch.registry.files"):
        note_retired_remote_switch()
        note_retired_remote_switch()
    matches = [r for r in caplog.records if "no longer supported" in r.message]
    assert len(matches) == 1
    assert "VETCH_REGISTRY_PATH" in matches[0].message


def test_an_unset_remote_switch_is_quiet(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    import vetch.registry.files as files

    monkeypatch.setattr(files, "_remote_switch_noted", False)
    monkeypatch.delenv("VETCH_REGISTRY_REMOTE", raising=False)
    with caplog.at_level(logging.WARNING, logger="vetch.registry.files"):
        note_retired_remote_switch()
    assert not [r for r in caplog.records if "no longer supported" in r.message]

