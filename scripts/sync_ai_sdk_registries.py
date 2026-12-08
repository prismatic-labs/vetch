#!/usr/bin/env python3
"""Check, or with --fix copy, the registry files the AI SDK package ships.

packages/vetch-ai-sdk carries a copy of each Python registry file, so both
packages compute the same numbers. The check compares the parsed JSON, and CI
runs it. --fix copies each Python file that differs over its JS copy, byte for
byte.

    python scripts/sync_ai_sdk_registries.py          # check
    python scripts/sync_ai_sdk_registries.py --fix    # copy what differs
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
PY = REPO / "src" / "vetch"
JS = REPO / "packages" / "vetch-ai-sdk" / "src"
FILES = (
    "registry/energy.json",
    "registry/pricing.json",
    "registry/aliases.json",
    "registry/wue.json",
    "registry/model_capabilities.json",
    "sensing/global_averages.json",
    "sensing/region_zones.json",
)


def out_of_sync() -> list[str]:
    """The registry files whose JS copy is missing or holds different JSON."""
    stale = []
    for name in FILES:
        copy = JS / name
        if not copy.exists() or json.loads((PY / name).read_text()) != json.loads(copy.read_text()):
            stale.append(name)
    return stale


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fix", action="store_true", help="copy the Python files that differ")
    args = parser.parse_args()

    stale = out_of_sync()
    if args.fix:
        for name in stale:
            (JS / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(PY / name, JS / name)
            print(f"  copied {name}")
        print(f"{len(stale)} of {len(FILES)} registry files copied into packages/vetch-ai-sdk/src.")
        return 0
    if stale:
        print("The AI SDK package's registry copies differ from Python's:", file=sys.stderr)
        for name in stale:
            print(f"  - {name}", file=sys.stderr)
        print("Run: python scripts/sync_ai_sdk_registries.py --fix", file=sys.stderr)
        return 1
    print("The AI SDK package's registry copies match the Python registry.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
