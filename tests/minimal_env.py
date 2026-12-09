"""Environment for a process a test starts.

PATH, a home directory, and the variables the caller adds.
"""

from __future__ import annotations

import os
from pathlib import Path


def minimal_env(home: str | Path, **needed: str) -> dict[str, str]:
    env = {
        "PATH": os.environ.get("PATH", os.defpath),
        "HOME": str(home),
    }
    if os.name == "nt":
        env["USERPROFILE"] = str(home)
        for key in ("SYSTEMROOT", "PATHEXT"):
            value = os.environ.get(key)
            if value:
                env[key] = value
    env.update(needed)
    return env
