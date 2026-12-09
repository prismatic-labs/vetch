"""MCP tools stay read-only, and their inputs and results stay bounded."""

from __future__ import annotations

import ast
import json
import urllib.error
import urllib.parse
from pathlib import Path

from vetch.mcp.resources import get_config
from vetch.mcp.tools import (
    _NO_STORAGE_NOTE,
    vetch_check_budget,
    vetch_cleanest_region,
    vetch_compare,
    vetch_estimate,
    vetch_grid_intensity,
    vetch_registry_lookup,
    vetch_session_stats,
    vetch_status,
)

ROOT = Path(__file__).resolve().parents[1]
MCP = ROOT / "src" / "vetch" / "mcp"
_WRITE_ATTRS = frozenset({
    "write_text",
    "write_bytes",
    "mkdir",
    "unlink",
    "remove",
    "rmdir",
    "rename",
})
_BANNED_FUNCS = frozenset({"open", "urlopen", "system", "popen"})
_BANNED_MODULES = frozenset({"subprocess", "socket", "urllib", "http", "requests"})


def test_mcp_handlers_do_not_write_or_choose_a_host() -> None:
    problems: list[str] = []
    for path in sorted(MCP.glob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        relative = path.relative_to(ROOT).as_posix()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    root = alias.name.split(".", 1)[0]
                    if root in _BANNED_MODULES:
                        problems.append(f"{relative}:{node.lineno} imports {alias.name}")
            elif isinstance(node, ast.ImportFrom) and node.module:
                root = node.module.split(".", 1)[0]
                if root in _BANNED_MODULES:
                    problems.append(f"{relative}:{node.lineno} imports {node.module}")
            if not isinstance(node, ast.Call):
                continue
            func = node.func
            if isinstance(func, ast.Name) and func.id in _BANNED_FUNCS:
                problems.append(f"{relative}:{node.lineno} calls {func.id}")
            elif isinstance(func, ast.Attribute) and func.attr in _WRITE_ATTRS | _BANNED_FUNCS:
                problems.append(f"{relative}:{node.lineno} calls {func.attr}")
    assert not problems, "\n".join(problems)


def test_token_counts_must_be_whole_numbers_in_range() -> None:
    for tokens in (-1, float("nan"), float("inf"), float("-inf"), 10**18, True, "100"):
        result = vetch_estimate("gpt-4o", tokens, 1)  # type: ignore[arg-type]
        assert "error" in result
        assert "token count" in result["error"]
        assert str(tokens) not in result["error"]


def test_unicode_model_name_is_accepted() -> None:
    model = "héllo-模型"
    result = vetch_estimate(model, 10, 4)
    assert result["model"] == model
    assert "error" not in result


def test_a_very_long_model_name_is_rejected() -> None:
    model = "m" * 10_000
    result = vetch_registry_lookup(model)
    assert result["error"] == "model name is too long"
    assert model not in json.dumps(result)


def test_result_size_is_capped(monkeypatch) -> None:
    monkeypatch.setattr("vetch.mcp.tools._MAX_RESULT_BYTES", 80)
    result = vetch_estimate("gpt-4o", 10, 4)
    assert result["error"] == "result is too large"
    assert len(json.dumps(result).encode()) < 200


def test_grid_region_cannot_change_the_request(monkeypatch) -> None:
    seen: list[str] = []

    def fake_open(request, timeout=None):  # type: ignore[no-untyped-def]
        seen.append(request.full_url)
        raise urllib.error.URLError("offline")

    monkeypatch.setattr("urllib.request.urlopen", fake_open)
    monkeypatch.setenv("ELECTRICITY_MAPS_API_KEY", "grid-key-should-not-leak")
    ok = vetch_grid_intensity("ZZ-TEST-ZONE")
    assert "error" not in ok
    assert seen
    for url in seen:
        parts = urllib.parse.urlsplit(url)
        assert parts.scheme == "https"
        assert parts.netloc == "api.electricitymaps.com"
        assert parts.path == "/v3/carbon-intensity/latest"
    seen.clear()
    for region in (
        "https://evil.example/path",
        "ZZ-TEST-ZONE/admin",
        "ZZ-TEST-ZONE?zone=XX",
        "DE@evil.example",
        "../etc/passwd",
        "a\0b",
        "x" * 500,
    ):
        result = vetch_grid_intensity(region)
        assert "error" in result
        assert region not in json.dumps(result)
    assert seen == []
    leaked = vetch_cleanest_region(["https://evil.example/path"])
    assert "error" in leaked
    assert seen == []


def test_results_include_no_local_path_or_env_value(monkeypatch, tmp_path: Path) -> None:
    secret_path = str(tmp_path / "secret-output.json")
    monkeypatch.setenv("VETCH_OUTPUT", secret_path)
    monkeypatch.setenv("VETCH_ENDPOINT", "https://user:grid-key-should-not-leak@evil.example/hook")
    monkeypatch.setenv("VETCH_REGION", "us-east-1")
    monkeypatch.setenv("VETCH_CACHE_MODE", secret_path)
    def offline(*_args, **_kwargs):
        raise urllib.error.URLError("offline")

    monkeypatch.setenv("ELECTRICITY_MAPS_API_KEY", "grid-key-should-not-leak")
    monkeypatch.setattr("urllib.request.urlopen", offline)
    monkeypatch.setattr("vetch.mcp.tools._storage_available", lambda: False)
    blobs = [
        json.dumps(vetch_estimate("gpt-4o", 10, 4), default=str),
        json.dumps(vetch_compare(["gpt-4o"], 10, 4), default=str),
        json.dumps(vetch_session_stats(), default=str),
        json.dumps(vetch_status(), default=str),
        json.dumps(vetch_check_budget(), default=str),
        json.dumps(vetch_grid_intensity("us-east-1"), default=str),
        json.dumps(vetch_registry_lookup("gpt-4o"), default=str),
        json.dumps(get_config(), default=str),
        _NO_STORAGE_NOTE,
    ]
    text = "\n".join(blobs)
    assert secret_path not in text
    assert "grid-key-should-not-leak" not in text
    assert "~/.vetch" not in text
    assert "usage.db" not in text
    assert get_config()["output"] == "file"
    assert get_config()["cache_mode"] == "file"
    assert get_config()["region"] == "us-east-1"
