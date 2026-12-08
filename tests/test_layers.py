"""The import rule in docs/architecture.md.

Reads source with the ast module. Nothing under src/vetch is imported here,
except the subprocess checks, which import one module at a time in a fresh
interpreter and look at sys.modules.
"""

from __future__ import annotations

import ast
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
ARCHITECTURE = ROOT / "docs" / "architecture.md"

_HEADINGS = {
    "Measurement": "measurement",
    "Diagnosis": "diagnosis",
    "Intervention": "intervention",
    "Shared": "shared",
}

# Imports outside the rule, counted per file and imported module. Each one is a
# real import in the source, including imports inside functions and inside
# TYPE_CHECKING. Counts, not line numbers, so an edit elsewhere in the file does
# not fail this test. The table can only shrink: a new import outside the rule
# fails until it is listed, and a listed one that is gone fails until it is
# removed from here.
KNOWN_VIOLATIONS: dict[tuple[str, str], int] = {
    # check_budgets after the event exists; session counters; the CI summary.
    ("src/vetch/wrapper.py", "vetch.budget"): 1,
    ("src/vetch/wrapper.py", "vetch.stats"): 1,
    ("src/vetch/wrapper.py", "vetch.ci"): 1,
    # The session summary type and its window.
    ("src/vetch/session.py", "vetch.stats"): 1,
    # One inside if TYPE_CHECKING, one for advisories when a session ends.
    ("src/vetch/session.py", "vetch.advisory"): 2,
    # A capability rollup reads session stats.
    ("src/vetch/capabilities.py", "vetch.stats"): 1,
    # The stall check, copied into each provider wrapper (0.14 step 1 removes these).
    ("src/vetch/providers/anthropic.py", "vetch._stall"): 1,
    ("src/vetch/providers/vertexai.py", "vetch._stall"): 1,
    ("src/vetch/providers/genai.py", "vetch._stall"): 1,
    ("src/vetch/providers/openai.py", "vetch._stall"): 1,
}

# Top-level distributions. import vetch must not load any of these.
_IMPORT_VETCH_BLOCKED = (
    "openai",
    "anthropic",
    "google",
    "ollama",
    "numpy",
    "opentelemetry",
)

# Provider SDKs. A provider module may load its own, not another's.
_SDK_ROOTS = ("openai", "anthropic", "google", "ollama", "vertexai")

# Own SDK, if that module ever imported one. None of them do today.
_OWN_SDK: dict[str, frozenset[str]] = {
    "vetch.providers": frozenset(),
    "vetch.providers._google_usage": frozenset({"google"}),
    "vetch.providers.anthropic": frozenset({"anthropic"}),
    "vetch.providers.azure_openai": frozenset({"openai"}),
    "vetch.providers.genai": frozenset({"google"}),
    "vetch.providers.ollama": frozenset({"ollama"}),
    "vetch.providers.openai": frozenset({"openai"}),
    "vetch.providers.vertexai": frozenset({"google", "vertexai"}),
}

# Empty on purpose. If a fresh import starts loading one of the blocked
# distributions, record the module here. Do not change src/ to hide it.
KNOWN_EAGER_IMPORTS: dict[str, frozenset[str]] = {}


def _module_name(path: Path) -> str:
    relative = path.relative_to(SRC) if path.is_absolute() else Path(*path.parts[1:])
    parts = list(relative.with_suffix("").parts)
    if parts[-1] == "__init__":
        parts.pop()
    return ".".join(parts)


def _python_files() -> dict[str, Path]:
    return {_module_name(path): path for path in (SRC / "vetch").rglob("*.py")}


def _layers_from_doc() -> dict[str, str]:
    current: str | None = None
    layers: dict[str, str] = {}
    for line in ARCHITECTURE.read_text().splitlines():
        if line.startswith("## "):
            current = _HEADINGS.get(line[3:].strip())
            continue
        if current is None or not line.startswith("| `src/vetch/"):
            continue
        cell = line.split("`")[1]
        layers[_module_name(Path(cell))] = current
    return layers


def _is_entrypoint(module: str) -> bool:
    return module in {"vetch", "vetch.cli", "vetch.mcp"} or module.startswith("vetch.mcp.")


def _breaks(source: str, target: str, layers: dict[str, str]) -> bool:
    if _is_entrypoint(source):
        return False
    source_layer = layers[source]
    target_layer = layers[target]
    if source_layer == "measurement":
        return target_layer in {"diagnosis", "intervention"}
    if source_layer == "diagnosis":
        return target_layer == "intervention"
    if source_layer == "shared":
        return target_layer not in {"shared", "measurement"}
    if source_layer == "intervention":
        return False
    raise AssertionError(source_layer)


def _relative_base(current: str, is_package: bool, level: int, module: str | None) -> str:
    if level == 0:
        return module or ""
    parts = current.split(".")
    if not is_package:
        parts = parts[:-1]
    keep = len(parts) - (level - 1)
    if keep < 0:
        raise AssertionError(f"{current} has a relative import that climbs out of the package")
    parts = parts[:keep]
    if module:
        parts.extend(module.split("."))
    return ".".join(parts)


def _imports_of(current: str, path: Path, modules: set[str]) -> list[tuple[int, str]]:
    tree = ast.parse(path.read_text())
    is_package = path.name == "__init__.py"
    found: list[tuple[int, str]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                name = alias.name
                if name in modules:
                    found.append((node.lineno, name))
            continue
        if not isinstance(node, ast.ImportFrom):
            continue
        if node.level == 0 and not (
            node.module == "vetch" or (node.module or "").startswith("vetch.")
        ):
            continue
        base = _relative_base(current, is_package, node.level, node.module)
        if base != "vetch" and not base.startswith("vetch."):
            continue
        for alias in node.names:
            candidate = f"{base}.{alias.name}"
            target = candidate if candidate in modules else base
            if target in modules:
                found.append((node.lineno, target))
    return found


def _violations(
    layers: dict[str, str], files: dict[str, Path]
) -> dict[tuple[str, str], list[int]]:
    """Imports outside the rule: (file, imported module) to the lines of the statements.

    One statement that names two things from a module counts once.
    """
    modules = set(files)
    found: dict[tuple[str, str], list[int]] = {}
    for module, path in files.items():
        relative = path.relative_to(ROOT).as_posix()
        for line, target in _imports_of(module, path, modules):
            if _breaks(module, target, layers):
                lines = found.setdefault((relative, target), [])
                if line not in lines:
                    lines.append(line)
    return found


def _format(rows: list[str]) -> str:
    return "\n".join(rows) or "(none)"


def test_layer_table_matches_the_tree() -> None:
    files = set(_python_files())
    documented = set(_layers_from_doc())
    missing = sorted(files - documented)
    extra = sorted(documented - files)
    assert not missing and not extra, (
        f"modules not in docs/architecture.md: {missing}\n"
        f"table rows with no file: {extra}"
    )


def test_imports_outside_the_rule_are_the_allowlist() -> None:
    layers = _layers_from_doc()
    files = _python_files()
    found = _violations(layers, files)
    more: list[str] = []
    fewer: list[str] = []
    for key in sorted(set(found) | set(KNOWN_VIOLATIONS)):
        path, module = key
        lines = sorted(found.get(key, []))
        listed = KNOWN_VIOLATIONS.get(key, 0)
        if len(lines) > listed:
            more.append(
                f"{path} imports {module} {len(lines)} times (lines {lines}), listed {listed}"
            )
        elif len(lines) < listed:
            fewer.append(f"{path} imports {module} {len(lines)} times, listed {listed}")
    assert not more and not fewer, (
        "imports outside the rule that are not listed:\n"
        f"{_format(more)}\n"
        "listed imports that are no longer in the source (lower the count):\n"
        f"{_format(fewer)}"
    )


def _roots_after(statement: str, roots: tuple[str, ...]) -> set[str]:
    script = f"import sys\n{statement}\nprint('\\n'.join(sorted(sys.modules)))\n"
    with tempfile.TemporaryDirectory() as home:
        env = os.environ.copy()
        env["HOME"] = home
        env["VETCH_HOME"] = home
        result = subprocess.run(
            [sys.executable, "-c", script],
            check=False,
            capture_output=True,
            text=True,
            env=env,
            cwd=ROOT,
            timeout=60,
        )
    assert result.returncode == 0, result.stderr
    loaded: set[str] = set()
    for name in result.stdout.splitlines():
        for root in roots:
            if name == root or name.startswith(root + "."):
                loaded.add(root)
    return loaded


def test_import_vetch_does_not_load_sdks_or_heavy_libraries() -> None:
    loaded = _roots_after("import vetch", _IMPORT_VETCH_BLOCKED)
    assert loaded == KNOWN_EAGER_IMPORTS.get("vetch", frozenset())


def test_every_provider_module_names_its_sdk() -> None:
    modules = {
        module
        for module in _python_files()
        if module == "vetch.providers" or module.startswith("vetch.providers.")
    }
    assert modules == set(_OWN_SDK)


@pytest.mark.parametrize("module", sorted(_OWN_SDK))
def test_a_provider_module_does_not_import_another_sdk(module: str) -> None:
    loaded = _roots_after(f"import {module}", _SDK_ROOTS)
    foreign = loaded - _OWN_SDK[module]
    assert foreign == KNOWN_EAGER_IMPORTS.get(module, frozenset())
