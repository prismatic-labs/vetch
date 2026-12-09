"""Verify docs/calculator loads the compiled TypeScript calculator and live registries.

Numeric parity between Python and TypeScript is covered by
tests/shared/calculation_cases.json and the vitest suite
(packages/vetch-ai-sdk/test/shared-calculation-cases.test.mjs).
These tests verify that the static page wires up that same TypeScript module,
ships the same registry JSON files, and carries a strict hashed CSP.
"""

from __future__ import annotations

import base64
import hashlib
import json
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

import pytest

from tests.minimal_env import minimal_env

REPO_ROOT = Path(__file__).resolve().parent.parent
PY_SRC = REPO_ROOT / "src" / "vetch"
JS_SRC = REPO_ROOT / "packages" / "vetch-ai-sdk" / "src"
JS_DIST = REPO_ROOT / "packages" / "vetch-ai-sdk" / "dist"
CALC_DIR = REPO_ROOT / "docs" / "calculator"
CALCULATOR_HTML = CALC_DIR / "index.html"
CALC_LIB_DIR = CALC_DIR / "calc"

REGISTRY_FILES = (
    "registry/aliases.json",
    "registry/energy.json",
    "registry/pricing.json",
    "registry/wue.json",
    "sensing/global_averages.json",
    "sensing/region_zones.json",
)

REMOVED_HANDWRITTEN_HELPERS = (
    "function getEnergy(",
    "function getCost(",
    "function getPue(",
    "function getWue(",
    "function servedModel(",
    "function modelLabel(",
    "function tieredCost(",
    "function priceToday(",
    "const MODELS =",
    "const CALC_CONSTANTS =",
)

_SOURCEMAP_RE = re.compile(r"\n?//# sourceMappingURL=[^\n]*\n?$")
_STYLE_RE = re.compile(r"<style\b[^>]*>(.*?)</style>", re.DOTALL | re.IGNORECASE)
_SCRIPT_RE = re.compile(r"<script\b([^>]*)>(.*?)</script>", re.DOTALL | re.IGNORECASE)
_CSP_META_RE = re.compile(
    r'<meta\s+http-equiv="Content-Security-Policy"\s+content="([^"]*)"\s*/?>',
    re.IGNORECASE,
)


def _sha256_csp(content: str) -> str:
    digest = hashlib.sha256(content.encode("utf-8")).digest()
    return f"'sha256-{base64.b64encode(digest).decode('ascii')}'"


def test_calculator_html_imports_compiled_ts_module_without_handwritten_math() -> None:
    html = CALCULATOR_HTML.read_text(encoding="utf-8")
    assert 'from "./calc/calculation.js"' in html
    for snippet in REMOVED_HANDWRITTEN_HELPERS:
        assert snippet not in html, f"Hand-written calculator code still present: {snippet}"


@pytest.mark.parametrize("rel_path", REGISTRY_FILES)
def test_calculator_registry_matches_python_and_ts(rel_path: str) -> None:
    calc_bytes = (CALC_LIB_DIR / rel_path).read_bytes()
    py_bytes = (PY_SRC / rel_path).read_bytes()
    ts_bytes = (JS_SRC / rel_path).read_bytes()
    assert calc_bytes == py_bytes, (
        f"docs/calculator/calc/{rel_path} differs from src/vetch/{rel_path}"
    )
    assert json.loads(calc_bytes) == json.loads(ts_bytes), (
        f"docs/calculator/calc/{rel_path} differs from packages/vetch-ai-sdk/src/{rel_path}"
    )


def test_calculator_js_matches_compiled_dist_when_present() -> None:
    for name in ("calculation.js", "node-capability.js"):
        calc_path = CALC_LIB_DIR / name
        assert calc_path.is_file(), f"Missing {calc_path}"
        dist_path = JS_DIST / name
        if dist_path.is_file():
            raw = dist_path.read_text(encoding="utf-8")
            expected = _SOURCEMAP_RE.sub("", raw).rstrip("\n") + "\n"
            assert calc_path.read_text(encoding="utf-8") == expected, (
                f"docs/calculator/calc/{name} differs from packages/vetch-ai-sdk/dist/{name}; "
                "run python scripts/build_calculator.py"
            )


def test_calculator_module_loads_and_computes_in_node() -> None:
    node = shutil.which("node")
    if node is None:
        pytest.skip("node not installed")

    module_url = (CALC_LIB_DIR / "calculation.js").as_uri()
    runner = (
        f"import * as calc from {json.dumps(module_url)};\n"
        "const models = calc.getRegistryModels();\n"
        "const energy = calc.calculateEnergy(1000, 500, 'llama-3.1-70b');\n"
        "const water = calc.calculateWater(energy.energyWh, 'llama-3.1-70b', 'aws', 'us-east-1');\n"
        "console.log(JSON.stringify({ count: models.length, energyWh: energy.energyWh, water }));\n"
    )
    with tempfile.TemporaryDirectory() as home:
        result = subprocess.run(
            [node, "--input-type=module", "-e", runner],
            capture_output=True,
            text=True,
            check=False,
            cwd=str(REPO_ROOT),
            env=minimal_env(home),
        )
    assert result.returncode == 0, f"Node import failed:\n{result.stderr}"
    payload = json.loads(result.stdout.strip())
    py_energy = json.loads((PY_SRC / "registry/energy.json").read_text(encoding="utf-8"))
    assert payload["count"] == len(py_energy)
    assert payload["energyWh"] > 0
    assert payload["water"]["waterL"] > 0
    assert payload["water"]["accounting"] == "withdrawal"


def test_calculator_csp_is_strict_and_hashes_match() -> None:
    html = CALCULATOR_HTML.read_text(encoding="utf-8")
    csp_match = _CSP_META_RE.search(html)
    assert csp_match is not None, "Missing Content-Security-Policy <meta> tag"
    csp = csp_match.group(1)

    assert "default-src 'none'" in csp
    assert "'unsafe-inline'" not in csp
    assert "'unsafe-eval'" not in csp
    assert "http://" not in csp
    assert "https://" not in csp
    assert not re.search(r"\sstyle\s*=", html, re.IGNORECASE), "Inline style= attribute breaks CSP"

    for style_match in _STYLE_RE.finditer(html):
        expected_hash = _sha256_csp(style_match.group(1))
        assert expected_hash in csp, f"Missing style CSP hash {expected_hash}"

    scripts = list(_SCRIPT_RE.finditer(html))
    assert len(scripts) == 1, f"Expected 1 inline module script, found {len(scripts)}"
    for script_match in scripts:
        attrs, body = script_match.group(1), script_match.group(2)
        assert not re.search(r"\bsrc\s*=", attrs, re.IGNORECASE), (
            f"External script tag not allowed: <script {attrs}>"
        )
        expected_hash = _sha256_csp(body)
        assert expected_hash in csp, f"Missing script CSP hash {expected_hash}"
