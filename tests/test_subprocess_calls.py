"""A subprocess call under src/ passes a list of arguments and does not use a shell."""

from __future__ import annotations

import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
_SPAWN = frozenset(
    {"run", "Popen", "call", "check_call", "check_output", "getoutput", "getstatusoutput"}
)
_SHELL_HELPERS = frozenset({"getoutput", "getstatusoutput"})


def _bindings(tree: ast.AST) -> tuple[set[str], set[str]]:
    modules = {"subprocess"}
    functions: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "subprocess":
                    modules.add(alias.asname or alias.name)
        elif isinstance(node, ast.ImportFrom) and node.module == "subprocess":
            for alias in node.names:
                if alias.name in _SPAWN:
                    functions.add(alias.asname or alias.name)
    return modules, functions


def _spawn_name(func: ast.AST, modules: set[str], functions: set[str]) -> str | None:
    if isinstance(func, ast.Name) and func.id in functions:
        return func.id
    if (
        isinstance(func, ast.Attribute)
        and func.attr in _SPAWN
        and isinstance(func.value, ast.Name)
        and func.value.id in modules
    ):
        return func.attr
    return None


def _shell_true(node: ast.Call) -> bool:
    for keyword in node.keywords:
        if (
            keyword.arg == "shell"
            and isinstance(keyword.value, ast.Constant)
            and keyword.value.value is True
        ):
            return True
    return False


def _string_command(node: ast.Call) -> bool:
    if not node.args:
        return False
    arg = node.args[0]
    if isinstance(arg, ast.JoinedStr):
        return True
    return isinstance(arg, ast.Constant) and isinstance(arg.value, str)


def test_subprocess_calls_use_an_argument_list() -> None:
    problems: list[str] = []
    for path in sorted(SRC.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        modules, functions = _bindings(tree)
        relative = path.relative_to(ROOT).as_posix()
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            name = _spawn_name(node.func, modules, functions)
            if name is None:
                continue
            if _shell_true(node) or name in _SHELL_HELPERS or _string_command(node):
                problems.append(f"{relative}:{node.lineno} passes a shell command")
    assert not problems, (
        "pass the command as a list of arguments, and do not set shell=True:\n"
        + "\n".join(problems)
    )
