"""The GitHub release notes come from CHANGELOG.md, one line per paragraph or item."""

from __future__ import annotations

import importlib.util
import re
import sys
from pathlib import Path
from types import ModuleType

import pytest

ROOT = Path(__file__).resolve().parent.parent


def load() -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        "release_notes", ROOT / "scripts" / "release_notes.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["release_notes"] = module
    spec.loader.exec_module(module)
    return module


notes = load()

CHANGELOG = """# Changelog

## [Unreleased]

## [1.2.0] - 2026-12-01

### Fixed: a heading

- **A wrapped item** that goes on
  for two more lines and ends
  here.
- A short item.
  - A nested item that
    wraps.

A paragraph that
wraps once.

```python
x = 1
y = 2
```

| a | b |
|---|---|
| 1 | 2 |

## [1.1.0] - 2026-11-01

- Older.
"""


def test_a_section_is_unwrapped_and_keeps_its_blocks() -> None:
    assert notes.section(CHANGELOG, "1.2.0") == (
        "### Fixed: a heading\n"
        "\n"
        "- **A wrapped item** that goes on for two more lines and ends here.\n"
        "- A short item.\n"
        "  - A nested item that wraps.\n"
        "\n"
        "A paragraph that wraps once.\n"
        "\n"
        "```python\n"
        "x = 1\n"
        "y = 2\n"
        "```\n"
        "\n"
        "| a | b |\n"
        "|---|---|\n"
        "| 1 | 2 |\n"
    )


def test_the_last_section_ends_at_the_end_of_the_file() -> None:
    assert notes.section(CHANGELOG, "1.1.0") == "- Older.\n"


@pytest.mark.parametrize("version", ["1.3.0", "Unreleased"])
def test_a_missing_or_empty_section_is_an_error(version: str) -> None:
    with pytest.raises(ValueError, match="no entries"):
        notes.section(CHANGELOG, version)


@pytest.mark.parametrize(
    "subject,expected",
    [
        ("chore(vetch): release v0.13.1 (carbon, storage, AI SDK 7)",
         "v0.13.1: carbon, storage, AI SDK 7"),
        ("chore(vetch): release v0.13.1", "v0.13.1"),
        ("chore(vetch): release v0.13.0 (the wrong tag)", "v0.13.1"),
        ("", "v0.13.1"),
    ],
)
def test_the_title_takes_the_summary_from_the_commit_subject(subject: str, expected: str) -> None:
    assert notes.title("v0.13.1", subject) == expected


def test_unwrapping_loses_no_words() -> None:
    text = (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
    assert re.split(r"\s+", notes.unwrap(text)) == re.split(r"\s+", text)


def test_the_current_version_has_release_notes() -> None:
    """CI builds the release page from this section after publishing; it must exist."""
    match = re.search(r'^version = "([^"]+)"', (ROOT / "pyproject.toml").read_text(), re.M)
    assert match is not None
    version = match.group(1)
    assert notes.section((ROOT / "CHANGELOG.md").read_text(encoding="utf-8"), version).strip()


def test_the_command_rejects_a_non_release_tag(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit):
        notes.main(["main", "notes"])
    assert "not a release tag" in capsys.readouterr().err
