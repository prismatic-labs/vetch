#!/usr/bin/env python3
"""The GitHub release for a tag: its title and its notes, from CHANGELOG.md.

    python3 scripts/release_notes.py v0.13.1 notes
    python3 scripts/release_notes.py v0.13.1 title "chore(vetch): release v0.13.1 (carbon, storage)"

The notes are the version's CHANGELOG section with every paragraph and list item
on one line. The CHANGELOG wraps at about 85 characters, and a release page can
show a line break wherever the text has one. The title is the tag, followed by
the summary in parentheses at the end of the release commit's subject, if any.

CI runs this after PyPI or npm has the version (the github-release job).
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

CHANGELOG = Path(__file__).resolve().parent.parent / "CHANGELOG.md"
TAG = re.compile(r"v(\d+\.\d+\.\d+)")
# A line that starts its own block rather than continuing the one above it.
_BLOCK_START = re.compile(r"\s*(?:[-*+] |\d+[.)] |#|\||>|```)")


def unwrap(text: str) -> str:
    """Join the wrapped lines of each paragraph and list item; leave code blocks alone."""
    out: list[str] = []
    fenced = False
    for line in text.split("\n"):
        if line.lstrip().startswith("```"):
            fenced = not fenced
            out.append(line)
            continue
        previous = out[-1] if out else ""
        continues = (
            not fenced
            and line.strip()
            and previous.strip()
            and not _BLOCK_START.match(line)
            and not previous.lstrip().startswith(("#", "|", "```"))
            and not previous.endswith(("  ", "\\"))  # a deliberate line break
        )
        if continues:
            out[-1] = previous.rstrip() + " " + line.strip()
        else:
            out.append(line)
    return "\n".join(out)


def section(changelog: str, version: str) -> str:
    """The notes for one version: its CHANGELOG section, unwrapped."""
    match = re.search(
        rf"^## \[{re.escape(version)}\][^\n]*\n(.*?)(?=^## \[|\Z)", changelog, re.S | re.M
    )
    if not match or not match.group(1).strip():
        raise ValueError(f"CHANGELOG.md has no entries for {version}")
    return unwrap(match.group(1).strip()) + "\n"


def title(tag: str, subject: str) -> str:
    """'v0.13.1: carbon, storage' from 'chore(vetch): release v0.13.1 (carbon, storage)'."""
    match = re.search(rf"\brelease {re.escape(tag)} \((.+)\)\s*$", subject)
    return f"{tag}: {match.group(1)}" if match else tag


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("tag", help="the release tag, vX.Y.Z")
    parser.add_argument("what", choices=["notes", "title"])
    parser.add_argument("subject", nargs="?", default="", help="the release commit's subject")
    args = parser.parse_args(argv)
    tag = TAG.fullmatch(args.tag)
    if not tag:
        parser.error(f"{args.tag!r} is not a release tag (vX.Y.Z)")
    if args.what == "title":
        print(title(args.tag, args.subject))
        return 0
    try:
        sys.stdout.write(section(CHANGELOG.read_text(encoding="utf-8"), tag.group(1)))
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
