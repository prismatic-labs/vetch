"""Load energy, price, and alias files from a directory you name."""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Any

from vetch._security import describe_error
from vetch.registry.document import document_ok

logger = logging.getLogger(__name__)

_remote_switch_noted = False
_cwd_registry_noted = False
_REGISTRY_FILES = ("energy.json", "pricing.json", "aliases.json")


def note_retired_remote_switch() -> None:
    """Warn once when ``VETCH_REGISTRY_REMOTE`` is set."""
    global _remote_switch_noted
    if _remote_switch_noted:
        return
    if not os.environ.get("VETCH_REGISTRY_REMOTE", "").strip():
        return
    _remote_switch_noted = True
    logger.warning(
        "VETCH_REGISTRY_REMOTE is no longer supported. "
        "Prices now arrive with each release, and VETCH_REGISTRY_PATH loads your own files."
    )


def note_ignored_cwd_registry() -> None:
    """Warn once when the working directory has a ``.vetch`` registry file."""
    global _cwd_registry_noted
    if _cwd_registry_noted:
        return
    folder = Path.cwd() / ".vetch"
    try:
        present = any((folder / name).is_file() for name in _REGISTRY_FILES)
    except OSError:
        return
    if not present:
        return
    _cwd_registry_noted = True
    logger.warning(
        "A .vetch registry in the working directory is ignored. "
        "Set VETCH_REGISTRY_PATH to a directory of energy.json, pricing.json, and aliases.json."
    )


def load_offline_registry(registry_path: str | Path, filename: str) -> dict[str, Any] | None:
    """Load one registry file, or None when it cannot replace the bundled copy.

    A missing file, a file that is not JSON, and a file ``document_ok`` refuses
    all fall back to the bundled registry. The warning names the file, not its text.
    """
    path = Path(registry_path) / filename
    try:
        if not path.is_file():
            logger.warning(
                "%s is not in VETCH_REGISTRY_PATH. Using the bundled registry.",
                filename,
            )
            return None
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        logger.warning(
            "Could not read %s from VETCH_REGISTRY_PATH: %s. Using the bundled registry.",
            filename,
            describe_error(exc),
        )
        return None
    if not isinstance(data, dict) or not document_ok(filename, data):
        logger.warning(
            "%s from VETCH_REGISTRY_PATH is not usable. Using the bundled registry.",
            filename,
        )
        return None
    return data
