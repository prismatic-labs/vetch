"""SDK compatibility and version detection.

This module handles:
- Detection of installed SDK versions
- Compatibility checks against tested versions
- Python version validation
"""

from __future__ import annotations

import logging
import sys
from typing import NamedTuple

logger = logging.getLogger(__name__)

# Minimum Python version
MIN_PYTHON_VERSION = (3, 10)

# SDK versions Vetch is tested with. Outside this range calls are still recorded,
# with one warning per process. Vetch once declined to patch instead, and a new
# OpenAI major then meant that nothing was recorded for months.
TESTED_OPENAI_VERSIONS = ("1.0.0", "4.0.0")  # [min, max)
TESTED_VERTEXAI_VERSIONS = ("1.0.0", "3.0.0")  # [min, max)
TESTED_ANTHROPIC_VERSIONS = ("0.18.0", "3.0.0")  # [min, max)
TESTED_GENAI_VERSIONS = ("0.1.0", "4.0.0")  # [min, max)

_warned_untested: set[str] = set()


class VersionInfo(NamedTuple):
    """SDK version information."""

    name: str
    version: str | None
    installed: bool
    tested: bool


def check_python_version() -> bool:
    """Check if Python version meets minimum requirement.

    Returns:
        True if Python >= 3.10, False otherwise.
    """
    return sys.version_info >= MIN_PYTHON_VERSION


def get_python_version() -> str:
    """Get current Python version string."""
    return f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"


def parse_version(version_str: str) -> tuple[int, ...]:
    """Parse version string into comparable tuple.

    Handles versions like "1.0.0", "1.2.3b1", "2.0.0rc1".
    Returns at least a 3-tuple (major, minor, patch).
    """
    # Strip any pre-release suffix
    clean = version_str.split("a")[0].split("b")[0].split("rc")[0].split("-")[0]
    parts = clean.split(".")
    result: list[int] = []
    for part in parts:
        try:
            result.append(int(part))
        except ValueError:
            break

    # Pad to at least 3 parts
    while len(result) < 3:
        result.append(0)

    return tuple(result)


def version_in_range(version: str, min_version: str, max_version: str) -> bool:
    """Check if version is in [min_version, max_version) range."""
    v = parse_version(version)
    min_v = parse_version(min_version)
    max_v = parse_version(max_version)
    return min_v <= v < max_v


def _distribution_version(dist_name: str) -> str | None:
    """Read an installed distribution version (not ``module.__version__``)."""
    try:
        from importlib.metadata import PackageNotFoundError, version

        return version(dist_name)
    except PackageNotFoundError:
        return None


def _module_installed(module_name: str) -> bool:
    """Return whether ``module_name`` is importable (fail-closed on spec errors)."""
    import importlib.util

    try:
        return importlib.util.find_spec(module_name) is not None
    except (ImportError, ModuleNotFoundError, ValueError):
        return False


def _sdk_version(
    label: str, module_name: str, dist_name: str, tested_range: tuple[str, str]
) -> VersionInfo:
    """Look up an SDK's version without importing it, which can take seconds."""
    module = sys.modules.get(module_name)
    if module is None and (module_name in sys.modules or not _module_installed(module_name)):
        return VersionInfo(label, None, False, False)
    if module is not None:
        version = getattr(module, "__version__", None)
    else:
        version = _distribution_version(dist_name)
    if not isinstance(version, str):
        return VersionInfo(label, None, True, False)
    return VersionInfo(label, version, True, version_in_range(version, *tested_range))


def get_openai_version() -> VersionInfo:
    """Detect OpenAI SDK version."""
    return _sdk_version("openai", "openai", "openai", TESTED_OPENAI_VERSIONS)


def get_vertexai_version() -> VersionInfo:
    """Detect Vertex AI SDK version."""
    return _sdk_version(
        "vertexai",
        "google.cloud.aiplatform",
        "google-cloud-aiplatform",
        TESTED_VERTEXAI_VERSIONS,
    )


def get_anthropic_version() -> VersionInfo:
    """Detect Anthropic SDK version."""
    return _sdk_version("anthropic", "anthropic", "anthropic", TESTED_ANTHROPIC_VERSIONS)


def get_genai_version() -> VersionInfo:
    """Detect Google GenAI SDK version."""
    return _sdk_version("google_genai", "google.genai", "google-genai", TESTED_GENAI_VERSIONS)


def warn_if_untested(info: VersionInfo) -> None:
    """Say once per process that an SDK is outside the tested versions."""
    if not info.version or info.tested or info.name in _warned_untested:
        return
    _warned_untested.add(info.name)
    logger.warning(
        "vetch: %s %s is outside the versions Vetch is tested with. Calls are still "
        "recorded. If figures look wrong, please report it: "
        "https://github.com/prismatic-labs/vetch/issues",
        info.name,
        info.version,
    )


def get_all_sdk_versions() -> dict[str, VersionInfo]:
    """Get version info for all supported SDKs.

    Returns:
        Dict mapping SDK name to VersionInfo.
    """
    return {
        "openai": get_openai_version(),
        "anthropic": get_anthropic_version(),
        "vertexai": get_vertexai_version(),
        "google_genai": get_genai_version(),
    }


def is_datadog_patched(func: object) -> bool:
    """Check if function is patched by Datadog.

    Datadog's ddtrace marks patched functions with _datadog_patch.
    Note: __wrapped__ is too generic (used by functools.wraps).
    """
    return hasattr(func, "_datadog_patch")


def is_opentelemetry_patched(func: object) -> bool:
    """Check if function is patched by OpenTelemetry.

    OpenTelemetry instrumentations typically wrap functions.
    """
    return hasattr(func, "_otel_patched") or hasattr(func, "__otel_original__")


def is_sentry_patched(func: object) -> bool:
    """Check if function is patched by Sentry.

    Sentry SDK wraps functions for tracing.
    """
    return hasattr(func, "_sentry_wrapped")


def detect_existing_patches(func: object) -> list[str]:
    """Detect any existing observability patches on a function.

    Returns:
        List of detected patch sources (e.g., ["datadog", "opentelemetry"]).
    """
    patches: list[str] = []

    if is_datadog_patched(func):
        patches.append("datadog")
    if is_opentelemetry_patched(func):
        patches.append("opentelemetry")
    if is_sentry_patched(func):
        patches.append("sentry")

    # Generic __wrapped__ detection
    if hasattr(func, "__wrapped__") and not patches:
        patches.append("unknown")

    return patches
