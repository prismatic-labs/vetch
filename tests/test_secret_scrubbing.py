"""Secret-shaped text is removed from messages, tracebacks, and URLs.

Model ids and UUIDs travel in those same strings and have to come through
unchanged. ``get_safe_exception_context`` keeps the exception type and a
scrubbed message.
"""

from __future__ import annotations

import pytest

from vetch._security import (
    get_safe_exception_context,
    sanitize_exception_message,
    sanitize_for_url,
    sanitize_traceback,
)

# (label, secret that must disappear, text the scrubber sees)
_REDACTED = (
    ("openai-sk", "sk-abc123def456xyz", "rejected sk-abc123def456xyz"),
    (
        "openai-sk-proj",
        "sk-proj-abc123def456xyz_MORE",
        "rejected sk-proj-abc123def456xyz_MORE",
    ),
    (
        "anthropic-sk-ant",
        "sk-ant-api03-abc123def456xyz",
        "rejected sk-ant-api03-abc123def456xyz",
    ),
    (
        "google-aiza",
        "AIzaSyA1234567890abcdefghijklmnopqrstuv",
        "rejected AIzaSyA1234567890abcdefghijklmnopqrstuv",
    ),
    ("aws-access-key-id", "AKIAIOSFODNN7EXAMPLE", "rejected AKIAIOSFODNN7EXAMPLE"),
    (
        "aws-secret-access-key",
        "wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY",
        "rejected wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY",
    ),
    (
        "bearer",
        "abcdefghijklmnopqrstuvwxyz012345",
        "Authorization: Bearer abcdefghijklmnopqrstuvwxyz012345",
    ),
    (
        "jwt",
        "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0."
        "dozjgNryP4J3jVmNHl0w5N_XgL0n3I9PlFUP0THsR8U",
        "session eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0."
        "dozjgNryP4J3jVmNHl0w5N_XgL0n3I9PlFUP0THsR8U",
    ),
    ("url-credentials", "s3cret", "fetch https://alice:s3cret@example.com/v1"),
)

_SURVIVES = (
    "gpt-4o",
    "claude-sonnet-4-5",
    "gemini-2.0-flash",
    "550e8400-e29b-41d4-a716-446655440000",
)

_SCRUBBERS = (sanitize_exception_message, sanitize_traceback, sanitize_for_url)


@pytest.mark.parametrize(("label", "secret", "text"), _REDACTED, ids=[row[0] for row in _REDACTED])
def test_secret_text_is_removed(label: str, secret: str, text: str) -> None:
    """Each scrubber drops the secret and keeps the exception type."""
    del label
    for scrub in _SCRUBBERS:
        assert secret not in scrub(text)
    ctx = get_safe_exception_context(RuntimeError(text))
    assert ctx["type"] == "RuntimeError"
    assert secret not in ctx["message"]


@pytest.mark.parametrize("identifier", _SURVIVES)
def test_identifiers_survive_scrubbing(identifier: str) -> None:
    """A model id or UUID beside a key is still intact after the key is gone."""
    mixed = f"model {identifier} key sk-abc123def456xyz"
    for scrub in _SCRUBBERS:
        assert scrub(identifier) == identifier
        cleaned = scrub(mixed)
        assert identifier in cleaned
        assert "sk-abc123def456xyz" not in cleaned
