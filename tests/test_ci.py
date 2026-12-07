"""Tests for CI mode functionality.

These tests verify:
- CI environment detection
- Stats accumulation
- Summary printing
"""

from __future__ import annotations

import os
from unittest.mock import patch

import pytest


class TestCIDetection:
    """Tests for CI environment detection."""

    def test_detects_github_actions(self) -> None:
        """Detect GitHub Actions environment."""
        # Import fresh to avoid cached state
        with patch.dict(os.environ, {"GITHUB_ACTIONS": "true"}, clear=True):
            # Need to reimport to pick up env var
            import importlib

            import vetch.ci
            importlib.reload(vetch.ci)

            assert vetch.ci.is_ci() is True

    def test_detects_generic_ci(self) -> None:
        """Detect generic CI=true environment."""
        with patch.dict(os.environ, {"CI": "true"}, clear=True):
            import importlib

            import vetch.ci
            importlib.reload(vetch.ci)

            assert vetch.ci.is_ci() is True

    def test_not_ci_when_unset(self) -> None:
        """Not CI when env vars unset."""
        with patch.dict(os.environ, {}, clear=True):
            import importlib

            import vetch.ci
            importlib.reload(vetch.ci)

            assert vetch.ci.is_ci() is False


class TestCIStatsTracking:
    """Tests for CI stats accumulation."""

    @pytest.fixture(autouse=True)
    def reset_stats(self) -> None:
        """Reset stats between tests."""
        import vetch.ci
        vetch.ci._CI_STATS = {
            "count": 0,
            "energy_wh": 0.0,
            "carbon_g": 0.0,
            "cost_usd": 0.0,
        }
        yield

    def test_track_event_accumulates(self) -> None:
        """track_ci_event accumulates stats."""
        import vetch.ci

        with patch.object(vetch.ci, "summary_enabled", return_value=True):
            vetch.ci.track_ci_event({
                "estimated_energy_wh": 0.001,
                "estimated_carbon_g": 0.05,
                "estimated_cost_usd": 0.01,
            })

            assert vetch.ci._CI_STATS["count"] == 1
            assert vetch.ci._CI_STATS["energy_wh"] == 0.001
            assert vetch.ci._CI_STATS["carbon_g"] == 0.05
            assert vetch.ci._CI_STATS["cost_usd"] == 0.01

    def test_track_multiple_events(self) -> None:
        """Multiple events accumulate correctly."""
        import vetch.ci

        with patch.object(vetch.ci, "summary_enabled", return_value=True):
            for _ in range(3):
                vetch.ci.track_ci_event({
                    "estimated_energy_wh": 0.001,
                    "estimated_carbon_g": 0.05,
                    "estimated_cost_usd": 0.01,
                })

            assert vetch.ci._CI_STATS["count"] == 3
            assert abs(vetch.ci._CI_STATS["energy_wh"] - 0.003) < 1e-9
            assert abs(vetch.ci._CI_STATS["carbon_g"] - 0.15) < 1e-9
            assert abs(vetch.ci._CI_STATS["cost_usd"] - 0.03) < 1e-9

    def test_track_skipped_when_not_asked_for(self) -> None:
        """Tracking is skipped unless VETCH_CI_SUMMARY is set."""
        import vetch.ci

        with patch.object(vetch.ci, "summary_enabled", return_value=False):
            vetch.ci.track_ci_event({
                "estimated_energy_wh": 0.001,
                "estimated_carbon_g": 0.05,
                "estimated_cost_usd": 0.01,
            })

            assert vetch.ci._CI_STATS["count"] == 0

    def test_handles_missing_fields(self) -> None:
        """Missing fields default to 0."""
        import vetch.ci

        with patch.object(vetch.ci, "summary_enabled", return_value=True):
            vetch.ci.track_ci_event({})

            assert vetch.ci._CI_STATS["count"] == 1
            assert vetch.ci._CI_STATS["energy_wh"] == 0.0

    def test_handles_none_fields(self) -> None:
        """None fields default to 0."""
        import vetch.ci

        with patch.object(vetch.ci, "summary_enabled", return_value=True):
            vetch.ci.track_ci_event({
                "estimated_energy_wh": None,
                "estimated_carbon_g": None,
                "estimated_cost_usd": None,
            })

            assert vetch.ci._CI_STATS["count"] == 1
            assert vetch.ci._CI_STATS["energy_wh"] == 0.0


class TestCISummaryPrinting:
    """Tests for CI summary output."""

    def test_summary_not_printed_when_empty(self, capsys) -> None:
        """No summary when no events tracked."""
        import vetch.ci

        vetch.ci._CI_STATS = {
            "count": 0,
            "energy_wh": 0.0,
            "carbon_g": 0.0,
            "cost_usd": 0.0,
        }

        vetch.ci._print_ci_summary()

        captured = capsys.readouterr()
        assert captured.out == ""

    def test_summary_format(self, capsys) -> None:
        """Summary has expected format."""
        import vetch.ci

        vetch.ci._CI_STATS = {
            "count": 10,
            "energy_wh": 0.123,
            "carbon_g": 5.678,
            "cost_usd": 0.4567,
        }

        vetch.ci._print_ci_summary()

        captured = capsys.readouterr()
        assert "VETCH CI SUMMARY" in captured.out
        assert "Total Inferences: 10" in captured.out
        assert "0.123 Wh" in captured.out
        assert "5.678 g CO2e" in captured.out
        assert "$0.4567" in captured.out
        assert "Efficiency Check Complete" in captured.out


class TestCISummaryIsOptIn:
    """CI alone prints nothing; VETCH_CI_SUMMARY=1 asks for the summary."""

    @pytest.fixture(autouse=True)
    def fresh_module(self, monkeypatch: pytest.MonkeyPatch) -> None:
        import vetch.ci

        monkeypatch.setattr(vetch.ci, "_SUMMARY_REGISTERED", False)
        monkeypatch.setattr(vetch.ci, "_EXPERIMENTAL_WARNING_ISSUED", True)

    @pytest.mark.parametrize(
        "env,expected",
        [
            ({"CI": "true", "GITHUB_ACTIONS": "true"}, False),
            ({"VETCH_CI_SUMMARY": "1"}, True),
            ({"VETCH_CI_SUMMARY": "True"}, True),
            ({"VETCH_CI_SUMMARY": "0"}, False),
            ({"VETCH_CI_SUMMARY": "false"}, False),
            ({}, False),
        ],
    )
    def test_summary_enabled(self, env: dict[str, str], expected: bool) -> None:
        import vetch.ci

        with patch.dict(os.environ, env, clear=True):
            assert vetch.ci.summary_enabled() is expected

    def test_ci_alone_tracks_and_prints_nothing(self, capsys: pytest.CaptureFixture[str]) -> None:
        import vetch.ci

        with patch.dict(os.environ, {"CI": "true", "GITHUB_ACTIONS": "true"}, clear=True), \
                patch.object(vetch.ci.atexit, "register") as register:
            vetch.ci.track_ci_event({"estimated_energy_wh": 0.001})
        assert vetch.ci._CI_STATS["count"] == 0
        register.assert_not_called()
        vetch.ci._print_ci_summary()
        assert capsys.readouterr().out == ""

    def test_asking_for_it_registers_the_summary_once(self) -> None:
        import vetch.ci

        with patch.dict(os.environ, {"VETCH_CI_SUMMARY": "1"}, clear=True), \
                patch.object(vetch.ci.atexit, "register") as register:
            vetch.ci.track_ci_event({"estimated_energy_wh": 0.001})
            vetch.ci.track_ci_event({"estimated_energy_wh": 0.001})
        assert vetch.ci._CI_STATS["count"] == 2
        register.assert_called_once_with(vetch.ci._print_ci_summary)

    def test_importing_in_ci_registers_nothing(self) -> None:
        import importlib

        import vetch.ci

        with patch.dict(os.environ, {"CI": "true"}, clear=True), \
                patch("atexit.register") as register:
            importlib.reload(vetch.ci)
        register.assert_not_called()
