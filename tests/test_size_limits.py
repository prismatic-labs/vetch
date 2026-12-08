"""Modules and functions stay within a size the next reader can hold.

A module over 800 lines, or a function over 100, is listed here with its
current length. The recorded number is a ratchet: the test fails when one
grows, and when one shrinks it asks for the number to be lowered, so a
function cannot creep back up. It also fails when a new module or function
crosses the limit, and when a listed one falls to the limit or under and is
still listed. The lists can only shrink.
"""

from __future__ import annotations

import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src" / "vetch"

MODULE_LIMIT = 800
FUNCTION_LIMIT = 100

# Physical lines, from the measurement on the day the list was written.
MODULE_LINES: dict[str, int] = {
    "src/vetch/__init__.py": 971,
    "src/vetch/advisory.py": 1069,
    "src/vetch/audit_report.py": 1224,
    "src/vetch/calculation.py": 2749,
    "src/vetch/calibrate_cuda.py": 1823,
    "src/vetch/calibrate_metal.py": 1983,
    "src/vetch/calibrate_v2.py": 1567,
    "src/vetch/calibration_store.py": 1615,
    "src/vetch/capabilities.py": 905,
    "src/vetch/cli.py": 1824,
    "src/vetch/providers/anthropic.py": 865,
    "src/vetch/providers/openai.py": 1479,
    "src/vetch/stats.py": 929,
    "src/vetch/storage.py": 1532,
    "src/vetch/wrapper.py": 1546,
}

# Lines from the def through the last line of the function, nested defs included.
FUNCTION_LINES: dict[tuple[str, str], int] = {
    ("src/vetch/__init__.py", "__getattr__"): 140,
    ("src/vetch/__init__.py", "instrument"): 180,
    ("src/vetch/__init__.py", "uninstrument"): 125,
    ("src/vetch/_stall.py", "apply_stall_action"): 164,
    ("src/vetch/advisory.py", "generate_advisories"): 480,
    ("src/vetch/audit_report.py", "_build_premium_findings"): 135,
    ("src/vetch/audit_report.py", "_format_markdown"): 114,
    ("src/vetch/audit_report.py", "build_audit_report"): 125,
    ("src/vetch/budget.py", "check_budgets"): 131,
    ("src/vetch/calculation.py", "calculate_cost"): 148,
    ("src/vetch/calculation.py", "calculate_energy"): 182,
    ("src/vetch/calculation.py", "calculate_water_with_provenance"): 129,
    ("src/vetch/calculation.py", "prepare_inference_metrics"): 554,
    ("src/vetch/calibrate_cuda.py", "calibrate_cuda"): 673,
    ("src/vetch/calibrate_cuda.py", "calibrate_cuda_batched"): 306,
    ("src/vetch/calibrate_cuda.py", "measure_concurrency_level"): 129,
    ("src/vetch/calibrate_metal.py", "calibrate_apple_silicon"): 540,
    ("src/vetch/calibrate_v2.py", "fit_nested_models"): 500,
    ("src/vetch/calibrate_validate.py", "validate_calibration_record"): 174,
    ("src/vetch/calibration_store.py", "_gather_candidates"): 107,
    ("src/vetch/calibration_store.py", "build_record"): 101,
    ("src/vetch/calibration_store.py", "measurement_provenance_core"): 102,
    ("src/vetch/calibration_store.py", "write_record"): 102,
    ("src/vetch/cli.py", "build_parser"): 375,
    ("src/vetch/cli.py", "calibrate_cuda_cmd"): 150,
    ("src/vetch/cli.py", "report"): 116,
    ("src/vetch/cli.py", "status"): 136,
    ("src/vetch/config.py", "process_tags_single_pass"): 156,
    ("src/vetch/emitter.py", "_configure_logging"): 101,
    ("src/vetch/exporters/opentelemetry.py", "export_event_as_span"): 215,
    ("src/vetch/health.py", "get_health_status"): 160,
    ("src/vetch/integrations/langchain.py", "VetchCallbackHandler.on_llm_end"): 120,
    ("src/vetch/otel.py", "_export_event_sync"): 138,
    ("src/vetch/otel.py", "configure_otlp_export"): 155,
    ("src/vetch/schema.py", "validate_energy_override"): 122,
    ("src/vetch/session.py", "Session.register_event"): 128,
    ("src/vetch/stats.py", "SessionStats._accumulate_capability_fields"): 105,
    ("src/vetch/stats.py", "SessionStats._compute_summary"): 171,
    ("src/vetch/stats.py", "SessionStats._update_locked"): 159,
    ("src/vetch/storage.py", "query_daily_usage"): 202,
    ("src/vetch/storage.py", "query_usage"): 204,
    ("src/vetch/tools/audit.py", "audit_registry"): 107,
    ("src/vetch/tools/calibration.py", "calibrate_from_measurement"): 114,
    ("src/vetch/tools/calibration.py", "explore_scenarios"): 123,
    ("src/vetch/wrapper.py", "VetchContext.__init__"): 161,
    ("src/vetch/wrapper.py", "VetchContext._emit_event"): 515,
    ("src/vetch/wrapper.py", "record_usage"): 165,
}


def _module_lines() -> dict[str, int]:
    found: dict[str, int] = {}
    for path in SRC.rglob("*.py"):
        relative = path.relative_to(ROOT).as_posix()
        found[relative] = len(path.read_text().splitlines())
    return found


def _function_lines() -> dict[tuple[str, str], int]:
    found: dict[tuple[str, str], int] = {}
    for path in SRC.rglob("*.py"):
        relative = path.relative_to(ROOT).as_posix()
        tree = ast.parse(path.read_text())
        for qualname, lines in _functions_in(tree):
            key = (relative, qualname)
            if key in found:
                raise AssertionError(f"{relative} has two functions named {qualname}")
            found[key] = lines
    return found


def _functions_in(tree: ast.AST) -> list[tuple[str, int]]:
    found: list[tuple[str, int]] = []

    class Visitor(ast.NodeVisitor):
        def __init__(self) -> None:
            self.stack: list[str] = []

        def visit_ClassDef(self, node: ast.ClassDef) -> None:
            self.stack.append(node.name)
            self.generic_visit(node)
            self.stack.pop()

        def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
            self._function(node)

        def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
            self._function(node)

        def _function(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
            self.stack.append(node.name)
            end = node.end_lineno if node.end_lineno is not None else node.lineno
            found.append((".".join(self.stack), end - node.lineno + 1))
            self.generic_visit(node)
            self.stack.pop()

    Visitor().visit(tree)
    return found


def _report(problems: list[str]) -> None:
    assert not problems, "\n".join(problems)


def test_modules_stay_within_800_lines() -> None:
    actual = _module_lines()
    problems: list[str] = []
    for path, lines in sorted(actual.items()):
        allowed = MODULE_LINES.get(path)
        if lines > MODULE_LIMIT and allowed is None:
            problems.append(f"{path} has {lines} lines and is not allowlisted")
        elif allowed is not None and lines > allowed:
            problems.append(f"{path} grew from {allowed} to {lines} lines")
        elif allowed is not None and MODULE_LIMIT < lines < allowed:
            problems.append(
                f"{path} shrank from {allowed} to {lines} lines; lower the allowlist to {lines}"
            )
    for path, _allowed in sorted(MODULE_LINES.items()):
        lines = actual.get(path, 0)
        if lines <= MODULE_LIMIT:
            problems.append(
                f"{path} is {lines} lines, at or under {MODULE_LIMIT}; remove it from the allowlist"
            )
    _report(problems)


def test_functions_stay_within_100_lines() -> None:
    actual = _function_lines()
    problems: list[str] = []
    for (path, qualname), lines in sorted(actual.items()):
        allowed = FUNCTION_LINES.get((path, qualname))
        where = f"{path}:{qualname}"
        if lines > FUNCTION_LIMIT and allowed is None:
            problems.append(f"{where} has {lines} lines and is not allowlisted")
        elif allowed is not None and lines > allowed:
            problems.append(f"{where} grew from {allowed} to {lines} lines")
        elif allowed is not None and FUNCTION_LIMIT < lines < allowed:
            problems.append(
                f"{where} shrank from {allowed} to {lines} lines; lower the allowlist to {lines}"
            )
    for (path, qualname), _allowed in sorted(FUNCTION_LINES.items()):
        lines = actual.get((path, qualname), 0)
        if lines <= FUNCTION_LIMIT:
            problems.append(
                f"{path}:{qualname} is {lines} lines, at or under {FUNCTION_LIMIT}; "
                "remove it from the allowlist"
            )
    _report(problems)
