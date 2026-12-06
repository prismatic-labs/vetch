"""What Vetch changes in the process, and that uninstrument() puts it all back."""

from __future__ import annotations

import concurrent.futures
import importlib
import os
import sys
from typing import Any

import pytest

import vetch
from vetch import _instrumentation


def _openai() -> Any:
    if os.environ.get("VETCH_REQUIRE_PROVIDER_SDKS") == "1":
        return importlib.import_module("openai")
    return pytest.importorskip("openai")


def _import_hook_installed() -> bool:
    return any(type(finder).__name__ == "_SdkImportHook" for finder in sys.meta_path)


@pytest.mark.parametrize("start", ["instrument", "wrap"])
def test_uninstrument_restores_everything_either_way_installed(start: str) -> None:
    openai = _openai()
    completions = openai.resources.chat.completions.Completions
    vetch.uninstrument()  # an earlier test may have left hooks in place
    original_submit = concurrent.futures.ThreadPoolExecutor.submit
    assert not _instrumentation.is_method_hook(completions.create)
    try:
        if start == "instrument":
            vetch.instrument()
        else:
            with vetch.wrap():
                pass
        assert _instrumentation.is_method_hook(completions.create)
        assert _import_hook_installed()
    finally:
        assert vetch.uninstrument() is True
    assert not _instrumentation.is_method_hook(completions.create)
    assert not _import_hook_installed()
    assert concurrent.futures.ThreadPoolExecutor.submit is original_submit
