"""Public names and the imports in the docs and examples actually import.

Import paths are collected by parsing README.md, QUICKSTART*.md, docs/*.md
and examples/*.py. A private module is an import path with a segment that
starts with ``_``.
"""

from __future__ import annotations

import ast
import importlib
import re
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"

# The one private import the docs and examples use today.
KNOWN_PRIVATE_IMPORTS: frozenset[tuple[str, str]] = frozenset(
    {
        ("examples/runaway_inference_circuit_breaker.py", "vetch._stall"),
    }
)

_FENCE_OPEN = re.compile(r"^( {0,3})```([^`\n]*)$")
_FENCE_CLOSE = re.compile(r"^ {0,3}```\s*$")
_IMPORT_START = re.compile(r"^\s*(import |from )")
_PYTHON_LANGS = {"python", "py", "python3"}


@dataclass(frozen=True)
class _Use:
    path: str
    module: str
    names: tuple[str, ...]


def _documented_files() -> list[Path]:
    files = [ROOT / "README.md"]
    files.extend(sorted(ROOT.glob("QUICKSTART*.md")))
    files.extend(sorted((ROOT / "docs").glob("*.md")))
    files.extend(sorted((ROOT / "examples").glob("*.py")))
    return files


def _uses_from_tree(path: str, tree: ast.AST) -> list[_Use]:
    found: list[_Use] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "vetch" or alias.name.startswith("vetch."):
                    found.append(_Use(path, alias.name, ()))
            continue
        if not isinstance(node, ast.ImportFrom) or node.level:
            continue
        module = node.module or ""
        if module != "vetch" and not module.startswith("vetch."):
            continue
        names = tuple(alias.name for alias in node.names if alias.name != "*")
        found.append(_Use(path, module, names))
    return found


def _uses_from_source(path: str, source: str) -> list[_Use]:
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return _uses_from_statements(path, source)
    return _uses_from_tree(path, tree)


def _uses_from_statements(path: str, source: str) -> list[_Use]:
    """Import statements from a snippet that is not a whole module."""
    found: list[_Use] = []
    lines = source.splitlines()
    index = 0
    while index < len(lines):
        if not _IMPORT_START.match(lines[index]) or lines[index].strip().startswith("#"):
            index += 1
            continue
        chunk = [lines[index]]
        index += 1
        while _statement_is_open(chunk) and index < len(lines):
            chunk.append(lines[index])
            index += 1
        try:
            tree = ast.parse("\n".join(chunk))
        except SyntaxError:
            continue
        found.extend(_uses_from_tree(path, tree))
    return found


def _statement_is_open(lines: list[str]) -> bool:
    text = "\n".join(lines)
    if text.rstrip().endswith("\\"):
        return True
    return text.count("(") > text.count(")")


def _python_fences(text: str) -> list[str]:
    lines = text.splitlines()
    fences: list[str] = []
    index = 0
    while index < len(lines):
        opened = _FENCE_OPEN.match(lines[index])
        if opened is None:
            index += 1
            continue
        indent = len(opened.group(1))
        lang = opened.group(2).strip().split()
        language = lang[0].lower() if lang else ""
        index += 1
        body: list[str] = []
        while index < len(lines) and _FENCE_CLOSE.match(lines[index]) is None:
            line = lines[index]
            if line.startswith(" " * indent):
                line = line[indent:]
            body.append(line)
            index += 1
        if language in _PYTHON_LANGS:
            fences.append("\n".join(body))
        index += 1
    return fences


def _documented_imports() -> list[_Use]:
    found: list[_Use] = []
    for path in _documented_files():
        relative = path.relative_to(ROOT).as_posix()
        text = path.read_text()
        if path.suffix == ".py":
            found.extend(_uses_from_tree(relative, ast.parse(text)))
            continue
        for fence in _python_fences(text):
            found.extend(_uses_from_source(relative, fence))
    return found


def _is_private(module: str) -> bool:
    return any(part.startswith("_") for part in module.split("."))


def _private_modules(use: _Use) -> list[str]:
    found: list[str] = []
    if _is_private(use.module):
        found.append(use.module)
    for name in use.names:
        if not name.startswith("_"):
            continue
        candidate = f"{use.module}.{name}"
        parts = candidate.split(".")
        base = SRC.joinpath(*parts)
        if base.with_suffix(".py").is_file() or (base / "__init__.py").is_file():
            found.append(candidate)
    return found


def _import_use(use: _Use) -> None:
    imported = importlib.import_module(use.module)
    for name in use.names:
        if hasattr(imported, name):
            getattr(imported, name)
            continue
        importlib.import_module(f"{use.module}.{name}")


def test_every_public_name_imports() -> None:
    import vetch

    missing: list[str] = []
    for name in vetch.__all__:
        try:
            getattr(vetch, name)
        except Exception as exc:
            missing.append(f"{name}: {type(exc).__name__}: {exc}")
    assert not missing, "\n".join(missing)


def test_documented_import_paths_import() -> None:
    uses = _documented_imports()
    assert any(use.path == "README.md" for use in uses), "README.md yielded no imports"
    failures: list[str] = []
    seen: set[tuple[str, tuple[str, ...]]] = set()
    for use in uses:
        key = (use.module, use.names)
        if key in seen:
            continue
        seen.add(key)
        try:
            _import_use(use)
        except Exception as exc:
            failures.append(f"{use.path}: import {use.module} {use.names}: {exc}")
    assert not failures, "\n".join(failures)


def test_docs_and_examples_do_not_import_private_modules() -> None:
    found: set[tuple[str, str]] = set()
    for use in _documented_imports():
        if not (use.path.startswith("docs/") or use.path.startswith("examples/")):
            continue
        for module in _private_modules(use):
            found.add((use.path, module))
    extra = sorted(found - KNOWN_PRIVATE_IMPORTS)
    stale = sorted(KNOWN_PRIVATE_IMPORTS - found)
    assert not extra and not stale, (
        "private imports that are not listed:\n"
        + "\n".join(f"{path} imports {module}" for path, module in extra)
        + "\nlisted private imports that are no longer in the source:\n"
        + "\n".join(f"{path} imports {module}" for path, module in stale)
    )
