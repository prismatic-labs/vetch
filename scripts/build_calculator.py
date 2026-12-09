#!/usr/bin/env python3
"""Build the static web calculator in docs/calculator/ from the TypeScript SDK.

Copies the compiled TypeScript calculator modules and the live registry JSON
files into docs/calculator/calc/, and updates the Content-Security-Policy
hashes in docs/calculator/index.html.

Run after any change to packages/vetch-ai-sdk/src/calculation.ts, the registry
JSON files, or docs/calculator/index.html:
    python scripts/build_calculator.py
"""

from __future__ import annotations

import base64
import hashlib
import json
import re
import shutil
import subprocess
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
PY_SRC = REPO_ROOT / "src" / "vetch"
SDK_DIR = REPO_ROOT / "packages" / "vetch-ai-sdk"
SDK_DIST = SDK_DIR / "dist"
CALCULATOR_DIR = REPO_ROOT / "docs" / "calculator"
CALCULATOR_HTML = CALCULATOR_DIR / "index.html"
CALC_OUT_DIR = CALCULATOR_DIR / "calc"

JS_MODULES = (
    "calculation.js",
    "node-capability.js",
)

REGISTRY_FILES = (
    "registry/aliases.json",
    "registry/energy.json",
    "registry/pricing.json",
    "registry/wue.json",
    "sensing/global_averages.json",
    "sensing/region_zones.json",
)

_SOURCEMAP_RE = re.compile(r"\n?//# sourceMappingURL=[^\n]*\n?$")
_STYLE_RE = re.compile(r"<style\b[^>]*>(.*?)</style>", re.DOTALL | re.IGNORECASE)
_SCRIPT_RE = re.compile(r"<script\b([^>]*)>(.*?)</script>", re.DOTALL | re.IGNORECASE)
_SRC_ATTR_RE = re.compile(r"\bsrc\s*=", re.IGNORECASE)
_INLINE_STYLE_ATTR_RE = re.compile(r"\sstyle\s*=", re.IGNORECASE)
_CSP_META_RE = re.compile(
    r'<meta\s+http-equiv="Content-Security-Policy"\s+content="[^"]*"\s*/?>',
    re.IGNORECASE,
)


def strip_sourcemap_comment(js_text: str) -> str:
    """Remove trailing sourceMappingURL comment so browsers do not 404 on .map files."""
    return _SOURCEMAP_RE.sub("", js_text).rstrip("\n") + "\n"


def _sha256_csp(content: str) -> str:
    digest = hashlib.sha256(content.encode("utf-8")).digest()
    return f"'sha256-{base64.b64encode(digest).decode('ascii')}'"


def build_csp(html: str) -> str:
    """Compute a strict Content-Security-Policy with hashes for inline blocks."""
    if _INLINE_STYLE_ATTR_RE.search(html):
        raise ValueError(
            "docs/calculator/index.html contains an inline style= attribute, "
            "which is blocked by the strict style-src CSP."
        )

    style_hashes = [_sha256_csp(m.group(1)) for m in _STYLE_RE.finditer(html)]
    script_hashes: list[str] = []
    for match in _SCRIPT_RE.finditer(html):
        attrs, body = match.group(1), match.group(2)
        if _SRC_ATTR_RE.search(attrs):
            raise ValueError(
                f"docs/calculator/index.html has an external <script {attrs.strip()}> tag; "
                "all scripts must be local ES modules or hashed inline scripts."
            )
        script_hashes.append(_sha256_csp(body))

    script_src = " ".join(["'self'", *script_hashes])
    style_src = " ".join(["'self'", *style_hashes])
    return (
        "default-src 'none'; "
        f"script-src {script_src}; "
        f"style-src {style_src}; "
        "connect-src 'self'; "
        "img-src 'self'; "
        "base-uri 'none'; "
        "form-action 'none'"
    )


def inject_csp(html: str) -> tuple[str, str]:
    """Update the CSP <meta> tag in html and return (updated_html, csp_value)."""
    csp = build_csp(html)
    meta_tag = f'<meta http-equiv="Content-Security-Policy" content="{csp}">'
    if not _CSP_META_RE.search(html):
        raise ValueError(
            "docs/calculator/index.html is missing a "
            '<meta http-equiv="Content-Security-Policy" ...> placeholder.'
        )
    updated = _CSP_META_RE.sub(lambda _: meta_tag, html, count=1)
    return updated, csp


def _compile_typescript_if_available() -> bool:
    """Run local tsc if packages/vetch-ai-sdk/node_modules is installed.

    Never fetches from the network. In CI jobs that do not run npm ci (such as
    the Python-only calculator job), this returns False and leaves the committed
    compiled modules in docs/calculator/calc/ intact; the ai-sdk CI job verifies
    those modules match a fresh tsc build byte-for-byte.
    """
    tsc = SDK_DIR / "node_modules" / ".bin" / "tsc"
    if not tsc.is_file():
        return False
    subprocess.run(
        [str(tsc), "-p", str(SDK_DIR / "tsconfig.json")],
        cwd=str(SDK_DIR),
        check=True,
    )
    return True


def sync_calculator_assets() -> bool:
    """Copy compiled TS modules (when built) and live registry JSON into docs/calculator/calc/."""
    CALC_OUT_DIR.mkdir(parents=True, exist_ok=True)
    compiled = _compile_typescript_if_available()
    if compiled:
        for name in JS_MODULES:
            src = SDK_DIST / name
            dst = CALC_OUT_DIR / name
            cleaned = strip_sourcemap_comment(src.read_text(encoding="utf-8"))
            dst.write_text(cleaned, encoding="utf-8")
    else:
        missing = [name for name in JS_MODULES if not (CALC_OUT_DIR / name).is_file()]
        if missing:
            raise FileNotFoundError(
                f"Missing compiled calculator modules in {CALC_OUT_DIR}: {missing}. "
                "Run `npm ci` in packages/vetch-ai-sdk and re-run scripts/build_calculator.py."
            )

    for rel in REGISTRY_FILES:
        src = PY_SRC / rel
        dst = CALC_OUT_DIR / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dst)

    return compiled


def main() -> None:
    compiled = sync_calculator_assets()
    html = CALCULATOR_HTML.read_text(encoding="utf-8")
    updated, csp = inject_csp(html)
    CALCULATOR_HTML.write_text(updated, encoding="utf-8")

    energy = json.loads((CALC_OUT_DIR / "registry/energy.json").read_text(encoding="utf-8"))
    tier1 = sum(1 for v in energy.values() if isinstance(v, dict) and v.get("tier") == 1)
    tier3 = sum(1 for v in energy.values() if isinstance(v, dict) and v.get("tier") == 3)
    mode = "recompiled TypeScript" if compiled else "kept committed JS (local tsc absent)"
    print(f"Updated {CALCULATOR_HTML.relative_to(REPO_ROOT)} ({mode})")
    print(f"  {len(energy)} models ({tier1} Tier 1, {tier3} Tier 3)")
    print(f"  CSP: {csp}")


if __name__ == "__main__":
    main()
