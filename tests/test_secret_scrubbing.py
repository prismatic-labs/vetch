"""Secret-shaped text is removed from messages, tracebacks, and URLs.

Model ids and UUIDs travel in those same strings and have to come through
unchanged. ``get_safe_exception_context`` keeps the exception type and a
scrubbed message.
"""

from __future__ import annotations

import pytest

from vetch._security import (
    describe_error,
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
    (
        "github-ghp",
        "ghp_vetchcanary7f3aTOKENVALUE",
        "rejected ghp_vetchcanary7f3aTOKENVALUE",
    ),
    (
        "github-pat",
        "github_pat_11vetchcanary7f3a_vetchcanary7f3aEXTRA",
        "rejected github_pat_11vetchcanary7f3a_vetchcanary7f3aEXTRA",
    ),
    (
        "slack-token",
        "xoxb-1000000000000-1000000000000-vetchcanary7f3aSLACK",
        "rejected xoxb-1000000000000-1000000000000-vetchcanary7f3aSLACK",
    ),
    (
        "pem-private-key",
        "MIIEvetchcanary7f3a",
        "-----BEGIN PRIVATE KEY----- MIIEvetchcanary7f3a -----END PRIVATE KEY-----",
    ),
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


def test_lowercase_hex_digests_are_not_eaten() -> None:
    """A digest stays whole. A 40-character mixed secret beside it does not."""
    sha1 = "ab" * 20
    sha256 = "cd" * 32
    secret = "wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY"
    for scrub in (sanitize_exception_message, sanitize_traceback):
        assert scrub(sha1) == sha1
        assert scrub(f"digest {sha256}") == f"digest {sha256}"
        cleaned = scrub(f"digest {sha1} key {secret}")
        assert sha1 in cleaned
        assert secret not in cleaned
        assert "[REDACTED_SECRET]" in cleaned


def test_host_call_error_is_the_class_name() -> None:
    """A provider or framework error contributes its class, not its text."""

    class APIError(Exception):
        pass

    APIError.__module__ = "openai"
    message = "prompt-vetchcanary7f3a sk-abc123def456xyz"
    assert describe_error(RuntimeError(message), host=True) == "RuntimeError"
    assert describe_error(APIError("prompt text")) == "APIError"

    class ValidationError(Exception):
        pass

    ValidationError.__module__ = "pydantic"
    assert describe_error(ValidationError("sent value was hello")) == "ValidationError"
    ValidationError.__module__ = "pydantic_core._pydantic_core"
    assert describe_error(ValidationError("sent value was hello")) == "ValidationError"
    own = describe_error(ValueError("bad key sk-abc123def456xyz"))
    assert "sk-abc123def456xyz" not in own
    assert "bad key" in own


@pytest.mark.parametrize("identifier", _SURVIVES)
def test_identifiers_survive_scrubbing(identifier: str) -> None:
    """A model id or UUID beside a key is still intact after the key is gone."""
    mixed = f"model {identifier} key sk-abc123def456xyz"
    for scrub in _SCRUBBERS:
        assert scrub(identifier) == identifier
        cleaned = scrub(mixed)
        assert identifier in cleaned
        assert "sk-abc123def456xyz" not in cleaned
