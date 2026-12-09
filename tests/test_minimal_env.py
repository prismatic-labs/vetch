"""A process started by a test gets PATH, a home, and the variables it needs."""

from __future__ import annotations

import ast
from pathlib import Path

TESTS = Path(__file__).resolve().parent
_SPAWN = frozenset({"run", "Popen", "check_call", "check_output", "call"})
_ENVIRON_METHODS = frozenset({"copy", "items", "keys", "values"})


def _environ_attr(node: ast.AST) -> str | None:
    """``os.environ`` is ``""``. ``os.environ.copy`` is ``"copy"``."""
    if not isinstance(node, ast.Attribute):
        return None
    if (
        isinstance(node.value, ast.Attribute)
        and node.value.attr == "environ"
        and isinstance(node.value.value, ast.Name)
        and node.value.value.id == "os"
    ):
        return node.attr
    if node.attr == "environ" and isinstance(node.value, ast.Name) and node.value.id == "os":
        return ""
    return None


def _dumps_parent_environment(node: ast.AST) -> bool:
    if _environ_attr(node) == "":
        return True
    if not isinstance(node, ast.Call):
        return False
    method = _environ_attr(node.func)
    if method in _ENVIRON_METHODS:
        return True
    return (
        isinstance(node.func, ast.Name)
        and node.func.id == "dict"
        and bool(node.args)
        and _environ_attr(node.args[0]) == ""
    )


def _is_spawn(node: ast.Call) -> bool:
    func = node.func
    return (
        isinstance(func, ast.Attribute)
        and func.attr in _SPAWN
        and isinstance(func.value, ast.Name)
        and func.value.id == "subprocess"
    )


def test_a_spawned_process_gets_its_own_environment() -> None:
    problems: list[str] = []
    for path in sorted(TESTS.glob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and _dumps_parent_environment(node):
                problems.append(f"{path.name}:{node.lineno} reads the parent environment")
            if not isinstance(node, ast.Call) or not _is_spawn(node):
                continue
            env = next((kw.value for kw in node.keywords if kw.arg == "env"), None)
            if env is None:
                problems.append(f"{path.name}:{node.lineno} starts a process without env=")
            elif _dumps_parent_environment(env):
                problems.append(f"{path.name}:{node.lineno} passes the parent environment")
    assert not problems, (
        "start the process with tests.minimal_env.minimal_env "
        "(PATH, a temporary HOME, and the variables that child needs):\n" + "\n".join(problems)
    )
