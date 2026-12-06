"""Tests for energy, carbon, water, and cost calculation.

These tests verify:
- Model alias resolution
- Energy calculation (Wh)
- Carbon calculation (gCO2e)
- Cost calculation (USD)
- Conservative fallbacks for unknown models
- Energy overrides
- Token estimation (with and without tiktoken)
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from vetch.calculation import (
    _infer_provider_from_model,
    calculate_carbon,
    calculate_cost,
    calculate_energy,
    estimate_tokens,
    resolve_model,
)


class TestModelResolution:
    """Tests for model name resolution and aliases."""

    def test_resolve_exact_match(self) -> None:
        """Resolve model when it exists exactly in registry."""
        resolved, known = resolve_model("gpt-4o")
        assert resolved == "gpt-4o"
        assert known is True

    def test_resolve_alias(self) -> None:
        """Resolve model via explicit alias."""
        resolved, known = resolve_model("gpt-4-0613")
        assert resolved == "gpt-4"
        assert known is True

    def test_resolve_prefix(self) -> None:
        """Resolve model via prefix matching."""
        resolved, known = resolve_model("gpt-4o-2024-05-13")
        assert resolved == "gpt-4o"
        assert known is True

    def test_resolve_unknown(self) -> None:
        """Handle completely unknown model."""
        resolved, known = resolve_model("mysterious-llm-v1")
        assert resolved == "mysterious-llm-v1"
        assert known is False


class TestEnergyCalculation:
    """Tests for energy consumption calculation."""

    def test_calculate_energy_known_model(self) -> None:
        """Calculate energy for a known model (gpt-4o with prompt-length-aware coefficients)."""
        # gpt-4o now uses Tier 1 data from Jegham et al. (2025)
        # With 1500 total tokens (1000 in + 500 out), uses "medium" category
        # Medium: 0.271 Wh/1k input, 0.813 Wh/1k output (pre-PUE, ÷1.12 from Jegham)
        # Energy = (1000 * 0.271 + 500 * 0.813) / 1000 = (271 + 406.5) / 1000 = 0.6775 Wh
        energy, tier, uncertainty_pct, source, basis, known = calculate_energy(
            1000, 500, "gpt-4o"
        )

        assert energy == pytest.approx(0.6775)
        assert tier == 1
        assert uncertainty_pct == 50  # Tier 1 = ±50%
        assert source == "registry"
        assert known is True
        assert "Jegham" in basis

    def test_calculate_energy_unknown_model(self) -> None:
        """Calculate energy for unknown model using conservative fallback."""
        energy, tier, uncertainty_pct, source, basis, known = calculate_energy(
            1000, 500, "unknown-model"
        )

        # Fallback uses 1.4 in, 4.2 out
        # (1000 * 1.4 + 500 * 4.2) / 1000 = (1400 + 2100) / 1000 = 3.5 Wh
        assert energy == 3.5
        assert tier == 3
        assert uncertainty_pct == 1000
        assert source == "fallback"
        assert known is False

    def test_calculate_energy_override(self) -> None:
        """Use user-provided energy values."""
        override = {
            "wh_per_1k_input": 2.0,
            "wh_per_1k_output": 6.0,
            "tier": 2,
            "source": "benchmarks",
            "basis": "Custom measurement",
        }
        # (1000 * 2.0 + 500 * 6.0) / 1000 = (2000 + 3000) / 1000 = 5.0 Wh
        energy, tier, uncertainty_pct, source, basis, known = calculate_energy(
            1000, 500, "gpt-4o", override
        )

        assert energy == 5.0
        assert tier == 2
        assert uncertainty_pct == 100  # Tier 2 = ±100%
        assert source == "benchmarks"  # source field from override is returned as-is
        assert basis == "Custom measurement"


class TestPromptLengthFallback:
    """Tests for prompt-length category fallback when a category is missing."""

    def test_gpt4_long_prompt_falls_back_to_medium(self) -> None:
        """GPT-4 has no 'long' measurement — should fall back to medium."""
        # GPT-4 medium: 1.454 Wh/1k input, 4.361 Wh/1k output (pre-PUE, ÷1.12 from Jegham)
        # 6000 input tokens → would be "long" but GPT-4 only has short/medium
        energy, tier, _, _, _, known = calculate_energy(6000, 500, "gpt-4")
        expected = (6000 * 1.454 + 500 * 4.361) / 1000  # Uses medium coefficients
        assert energy == pytest.approx(expected)
        assert tier == 1
        assert known is True


class TestCarbonCalculation:
    """Tests for carbon emissions calculation."""

    def test_calculate_carbon(self) -> None:
        """Calculate carbon from energy and grid intensity."""
        # energy_wh * pue * grid_intensity / 1000
        # 2.0 Wh * 1.1 PUE * 400 gCO2e/kWh / 1000 = 0.88g
        carbon, pue, pue_tier, pue_source = calculate_carbon(2.0, 400.0, pue=1.1)
        assert carbon == pytest.approx(0.88)
        assert pue == 1.1
        assert pue_tier == 1
        assert pue_source == "explicit override"


class TestProviderDetection:
    """Tests for provider inference from model names."""

    @pytest.mark.parametrize(
        "model, expected",
        [
            ("gpt-4o", "openai"),
            ("gpt-5.4-mini", "openai"),
            ("o1-mini", "openai"),
            ("o3", "openai"),
            ("o4-mini", "openai"),
            ("claude-3.7-sonnet", "anthropic"),
            ("gemini-2.5-pro", "google"),
            ("llama-3.1-70b", "aws"),
            ("deepseek-r1", "deepseek"),
        ],
    )
    def test_infer_provider(self, model: str, expected: str | None) -> None:
        assert _infer_provider_from_model(model) == expected


class TestCostCalculation:
    """Tests for cost estimation."""

    def test_calculate_cost_known_model(self) -> None:
        """Calculate cost for a known model (gpt-4o: $0.0025 in, $0.010 out)."""
        # (1000 * 0.0025 + 500 * 0.010) / 1000 = (2.5 + 5.0) / 1000 = $0.0075
        total, cost_in, cost_out, cache_write, cache_read, tier = calculate_cost(
            1000, 500, "gpt-4o"
        )

        assert total == pytest.approx(0.0075)
        assert cost_in == pytest.approx(0.0025)
        assert cost_out == pytest.approx(0.005)
        assert cache_write == 0.0
        assert cache_read == 0.0
        assert tier == "list"

    def test_calculate_cost_unknown_model(self) -> None:
        """Return zero cost for unknown models."""
        total, cost_in, cost_out, cache_write, cache_read, tier = calculate_cost(
            1000, 500, "unknown-model"
        )

        assert total == 0.0
        assert cache_write == 0.0
        assert cache_read == 0.0
        assert tier == "none"


def tiktoken_vocabulary_loads() -> bool:
    """True when tiktoken is installed and its vocabulary is cached.

    tiktoken downloads the vocabulary on first use, and the tests run offline,
    so an installed tiktoken can still fall back to character counts. CI fetches
    the vocabularies first and sets VETCH_TEST_REQUIRE_TIKTOKEN=1, so a missing
    vocabulary there fails the tests instead of quietly testing the fallback.
    """
    try:
        import tiktoken

        tiktoken.get_encoding("cl100k_base")
    except Exception:
        if os.environ.get("VETCH_TEST_REQUIRE_TIKTOKEN") == "1":
            raise
        return False
    return True


class TestTokenEstimation:
    """Tests for heuristic token estimation."""

    def test_estimate_tokens_english(self) -> None:
        """English prose uses ~4 chars/token heuristic."""
        text = "Hello world!"  # 12 chars
        # 12 // 4 = 3 tokens
        assert estimate_tokens(text) == 3

    def test_estimate_tokens_cjk(self) -> None:
        """CJK text uses ~1.5 chars/token ratio or tiktoken."""
        text = "你好世界，很高兴见到你。"  # 12 chars (including punctuation)

        # tiktoken returns 15 tokens for this string; the heuristic 12 / 1.5 = 8.
        expected = 15 if tiktoken_vocabulary_loads() else 8
        assert estimate_tokens(text) == expected

    def test_estimate_tokens_code(self) -> None:
        """Code text uses ~3 chars/token ratio or tiktoken."""
        text = "def hello():\n    print('world')"  # High punctuation

        # tiktoken returns 8 tokens for this string; the heuristic 32 // 3 = 10.
        expected = 8 if tiktoken_vocabulary_loads() else 10
        assert estimate_tokens(text) == expected

    def test_estimate_tokens_empty(self) -> None:
        """Empty or None text returns 0."""
        assert estimate_tokens("") == 0
        assert estimate_tokens(None) == 0


class TestTokenEstimationWithTiktoken:
    """Tests specifically for tiktoken integration."""

    def test_tiktoken_available(self) -> None:
        """Check if tiktoken is available (informational)."""
        try:
            import tiktoken  # noqa: F401

            available = True
        except ImportError:
            available = False
        assert isinstance(available, bool)

    def test_tiktoken_usage_if_installed(self) -> None:
        """If tiktoken can load its vocabulary, estimate_tokens should use it."""
        if not tiktoken_vocabulary_loads():
            pytest.skip("tiktoken or its vocabulary is not available offline")
        # "Hello world" is 2 tokens for tiktoken, and 11 // 4 = 2 for the heuristic
        # too, so check a string where the two differ.
        assert estimate_tokens("def hello():\n    print('world')") == 8


class TestWaterCalculation:
    """Provenance-gated water: sourced WUE or None, never a default guess."""

    def test_unsourced_provider_returns_none(self) -> None:
        from vetch.calculation import calculate_water, calculate_water_with_provenance

        for provider in ("openai", "anthropic"):
            water_l = calculate_water(
                energy_wh=1.0,
                model="gpt-4o" if provider == "openai" else "claude-3.7-sonnet",
                provider_hint=provider,
            )
            assert water_l is None
            details = calculate_water_with_provenance(
                energy_wh=1.0,
                model="gpt-4o" if provider == "openai" else "claude-3.7-sonnet",
                provider_hint=provider,
            )
            assert details.tier is None
            assert details.basis is None

    def test_sourced_region_matches_registry(self) -> None:
        from vetch.calculation import (
            _load_wue_registry,
            calculate_water_with_provenance,
        )

        registry = _load_wue_registry()
        entry = registry["aws-us-east-1"]
        water = calculate_water_with_provenance(
            energy_wh=1000.0,
            provider_hint="aws",
            region="us-east-1",
        )
        assert water.water_l == pytest.approx(entry["value"])
        assert water.tier == entry["tier"]
        assert water.basis == entry["basis"]
        assert water.accounting == "withdrawal"

    def test_wue_override_always_returns_value(self) -> None:
        from vetch.calculation import calculate_water_with_provenance

        water = calculate_water_with_provenance(
            energy_wh=1000.0,
            model="gpt-4o",
            provider_hint="openai",
            wue_override=2.0,
            wue_boundary="onsite",
            water_accounting_kind="consumption",
            wue_uncertainty_pct=20,
        )
        assert water.water_l == pytest.approx(2.0)
        assert water.tier == 1
        assert water.basis == "explicit override"
        assert water.boundary == "onsite"
        assert water.accounting == "consumption"
        assert water.uncertainty_pct == 20

    def test_unclassified_override_is_not_given_invented_semantics(self) -> None:
        from vetch.calculation import calculate_water_with_provenance

        water = calculate_water_with_provenance(
            energy_wh=1000.0,
            wue_override=2.0,
        )

        assert water.water_l == pytest.approx(2.0)
        assert water.boundary is None
        assert water.accounting is None
        assert any("definition is incomplete" in warning for warning in water.warnings)

    def test_override_does_not_require_registry(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        import vetch.calculation as calc

        monkeypatch.setattr(calc, "_REGISTRY_DIR", tmp_path)
        monkeypatch.setattr(calc, "_WUE_REGISTRY", None)
        monkeypatch.setattr(calc, "_WUE_REGISTRY_WARNINGS", ())

        water = calc.calculate_water_with_provenance(
            energy_wh=1000.0,
            wue_override=0.5,
            wue_boundary="onsite",
            water_accounting_kind="consumption",
        )

        assert water.water_l == pytest.approx(0.5)
        assert not any("registry unavailable" in warning for warning in water.warnings)

    def test_water_scales_with_energy(self) -> None:
        """Water consumption scales linearly with energy when WUE is sourced."""
        from vetch.calculation import calculate_water

        water_1wh = calculate_water(
            energy_wh=1.0, provider_hint="aws", region="us-west-2"
        )
        water_10wh = calculate_water(
            energy_wh=10.0, provider_hint="aws", region="us-west-2"
        )
        assert water_1wh is not None
        assert water_10wh is not None
        ratio = water_10wh / water_1wh
        assert 8.0 < ratio < 12.0

    def test_google_fleet_without_region(self) -> None:
        from vetch.calculation import _load_wue_registry, calculate_water_with_provenance

        registry = _load_wue_registry()
        water = calculate_water_with_provenance(
            energy_wh=1000.0, model="gemini-2.5-pro"
        )
        assert water.water_l == pytest.approx(registry["google"]["value"])
        assert water.tier == 3

    @pytest.mark.parametrize("model", ["llama-3.1-70b", "gemma-3-27b", "mixtral-8x7b"])
    def test_open_weight_model_does_not_imply_host(self, model: str) -> None:
        from vetch.calculation import calculate_water

        assert calculate_water(1000.0, model=model) is None

    @pytest.mark.parametrize("provider", ["bedrock", "amazon-bedrock"])
    def test_bedrock_alias_uses_aws_region(self, provider: str) -> None:
        from vetch.calculation import calculate_water

        assert calculate_water(
            1000.0,
            provider_hint=provider,
            region="us-east-1",
        ) == pytest.approx(0.06)

    def test_registry_failure_is_reported(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        import vetch.calculation as calc

        monkeypatch.setattr(calc, "_REGISTRY_DIR", tmp_path)
        monkeypatch.setattr(calc, "_WUE_REGISTRY", None)
        monkeypatch.setattr(calc, "_WUE_REGISTRY_WARNINGS", ())

        water = calc.calculate_water_with_provenance(
            1000.0,
            provider_hint="google",
        )

        assert water.water_l is None
        assert any("registry unavailable" in warning for warning in water.warnings)


class TestWueRegistry:
    """Every registry entry must be sourced; no unsourced defaults."""

    def test_entries_have_required_fields(self) -> None:
        from vetch.calculation import _load_wue_registry

        registry = _load_wue_registry()
        assert registry, "wue.json produced an empty registry"
        required = {
            "value",
            "tier",
            "boundary",
            "accounting",
            "basis",
        }
        for key, entry in registry.items():
            missing = required - set(entry)
            assert not missing, f"{key} missing {missing}"
            assert isinstance(entry["value"], float)
            assert entry["tier"] in (1, 2, 3)
            assert entry["boundary"] in ("onsite", "source")
            assert entry["accounting"] in {
                "consumption",
                "withdrawal",
                "cooling_and_humidification_water",
            }
            assert isinstance(entry["basis"], str) and entry["basis"].strip()
            assert "http" in entry["basis"].lower()
            # The registry carries no uncertainty band. Publishers report a WUE,
            # not a band around it; a field that is null on every row reads as an
            # unanswered question and invites someone to fill it with a guess.
            assert "uncertainty_pct" not in entry

    def test_tier_fields_are_consistent(self) -> None:
        from vetch.calculation import _load_wue_registry

        registry = _load_wue_registry()
        for key, entry in registry.items():
            if entry["tier"] == 1:
                assert "published directly" in entry["basis"].lower(), key
            if entry["tier"] == 2:
                assert "derived" in entry["basis"].lower(), key
            if entry["tier"] == 3:
                basis_l = entry["basis"].lower()
                assert "average" in basis_l or "applied" in basis_l, key

    def test_no_openai_or_anthropic_keys(self) -> None:
        from vetch.calculation import _load_wue_registry

        registry = _load_wue_registry()
        assert "openai" not in registry
        assert "anthropic" not in registry

    def test_default_wue_removed(self) -> None:
        import vetch.calculation as calc

        assert not hasattr(calc, "DEFAULT_WUE")
        assert not hasattr(calc, "PROVIDER_WUE")


class TestEmbodiedCarbonCalculation:
    """Test embodied carbon calculations for lifecycle assessment."""

    def test_calculate_embodied_carbon_for_inference(self) -> None:
        """Embodied carbon calculation accounts for hardware manufacturing."""
        from vetch.calculation import calculate_embodied_carbon

        # Calculate embodied carbon for standard inference (1K input, 100 output tokens)
        embodied_gco2e = calculate_embodied_carbon(
            input_tokens=1000, output_tokens=100, model="gpt-4o"
        )

        # Embodied carbon should be non-zero and reasonable
        # Typical values: 0.01-1.0 gCO2e per 1K tokens
        assert embodied_gco2e > 0.0
        assert embodied_gco2e < 10.0  # Sanity check

    def test_embodied_carbon_scales_with_tokens(self) -> None:
        """Embodied carbon scales with token count."""
        from vetch.calculation import calculate_embodied_carbon

        embodied_small = calculate_embodied_carbon(
            input_tokens=100, output_tokens=10, model="gpt-3.5-turbo"
        )

        embodied_large = calculate_embodied_carbon(
            input_tokens=10000, output_tokens=1000, model="gpt-4"
        )

        # More tokens should have higher embodied carbon
        assert embodied_large > embodied_small

    def test_full_lifecycle_assessment(self) -> None:
        """Complete lifecycle: operational carbon + embodied carbon + water."""
        from vetch.calculation import calculate_carbon, calculate_embodied_carbon, calculate_water

        # Standard inference scenario
        energy_wh = 1.0
        grid_intensity = 400.0  # gCO2e/kWh (typical US average)
        model = "gpt-4o"
        provider = "openai"
        input_tokens = 1000
        output_tokens = 500

        # Operational carbon (grid electricity)
        operational_gco2e, _, _, _ = calculate_carbon(
            energy_wh=energy_wh,
            grid_intensity_gco2e_kwh=grid_intensity,
            model=model,
            provider_hint=provider,
            pue=1.2,
        )

        # Embodied carbon (hardware manufacturing)
        embodied_gco2e = calculate_embodied_carbon(
            input_tokens=input_tokens, output_tokens=output_tokens, model=model
        )

        # Water usage (cooling) — unsourced providers return None
        water_liters = calculate_water(
            energy_wh=energy_wh, model=model, provider_hint=provider, region="us-east-1"
        )

        # Operational and embodied carbon still contribute; water may be unpublished
        assert operational_gco2e > 0
        assert embodied_gco2e > 0
        assert water_liters is None

        # Total carbon = operational + embodied
        total_gco2e = operational_gco2e + embodied_gco2e
        # Total should be dominated by operational (typically 80-95%)
        assert operational_gco2e > embodied_gco2e


class TestTieredPricing:
    """Test tiered pricing functionality."""

    def test_calculate_tiered_cost_no_tiers(self) -> None:
        """Test tiered cost calculation without tiers (standard pricing)."""
        from vetch.calculation import _calculate_tiered_cost

        # 100k tokens @ $1.25/M = $0.125
        cost = _calculate_tiered_cost(
            tokens=100000, base_rate_per_1k=0.00125, tier_threshold=None, tier_multiplier=None
        )
        assert abs(cost - 0.125) < 0.0001

    def test_calculate_tiered_cost_under_threshold(self) -> None:
        """Test tiered cost when under threshold (no tier applies)."""
        from vetch.calculation import _calculate_tiered_cost

        # 100k tokens @ $1.25/M, threshold 128k, multiplier 2x
        # Should use base rate only
        cost = _calculate_tiered_cost(
            tokens=100000, base_rate_per_1k=0.00125, tier_threshold=128000, tier_multiplier=2.0
        )
        assert abs(cost - 0.125) < 0.0001

    def test_calculate_tiered_cost_at_threshold(self) -> None:
        """Test tiered cost exactly at threshold."""
        from vetch.calculation import _calculate_tiered_cost

        # 128k tokens @ $1.25/M = $0.16
        cost = _calculate_tiered_cost(
            tokens=128000, base_rate_per_1k=0.00125, tier_threshold=128000, tier_multiplier=2.0
        )
        assert abs(cost - 0.16) < 0.0001

    def test_calculate_tiered_cost_over_threshold(self) -> None:
        """Test tiered cost when over threshold (split calculation)."""
        from vetch.calculation import _calculate_tiered_cost

        # 200k tokens @ $1.25/M base, 2x over 128k (THRESHOLD pricing)
        # Since 200k > 128k threshold: ALL 200k @ $2.50/M (base * multiplier)
        # Total: 200k * $0.0025/1k = $0.50
        cost = _calculate_tiered_cost(
            tokens=200000, base_rate_per_1k=0.00125, tier_threshold=128000, tier_multiplier=2.0
        )
        assert abs(cost - 0.50) < 0.0001

    def test_tiered_pricing_with_output_tokens(self) -> None:
        """Test tiered pricing applies to both input and output tokens."""
        from vetch.calculation import _calculate_tiered_cost

        # Output tokens should also use threshold-based tiered pricing
        # 200k output @ $10/M base, 2x over 128k (THRESHOLD pricing)
        # Since 200k > 128k threshold: ALL 200k @ $20/M (base * multiplier)
        # Total: 200k * $0.020/1k = $4.00
        cost = _calculate_tiered_cost(
            tokens=200000, base_rate_per_1k=0.010, tier_threshold=128000, tier_multiplier=2.0
        )
        assert abs(cost - 4.00) < 0.01

    def test_output_tier_can_be_selected_by_prompt_length(self) -> None:
        """A short output uses the long-context rate when the prompt crosses the tier."""
        from vetch.calculation import _calculate_tiered_cost

        cost = _calculate_tiered_cost(
            tokens=1000,
            base_rate_per_1k=0.010,
            tier_threshold=128000,
            tier_multiplier=1.5,
            threshold_tokens=200000,
        )
        assert cost == pytest.approx(0.015)

    def test_calculate_tiered_cost_zero_tokens(self) -> None:
        """Test tiered cost with zero tokens."""
        from vetch.calculation import _calculate_tiered_cost

        # Zero tokens should cost $0
        cost = _calculate_tiered_cost(
            tokens=0, base_rate_per_1k=0.00125, tier_threshold=128000, tier_multiplier=2.0
        )
        assert cost == 0.0

    def test_calculate_tiered_cost_with_none_threshold_only(self) -> None:
        """Test tiered cost when only threshold is None."""
        from vetch.calculation import _calculate_tiered_cost

        # None threshold but non-None multiplier should use flat rate
        cost = _calculate_tiered_cost(
            tokens=100000, base_rate_per_1k=0.00125, tier_threshold=None, tier_multiplier=2.0
        )
        assert abs(cost - 0.125) < 0.0001


class TestV024RegistryUpdates:
    """Tests for v0.2.4 energy registry upgrades and new entries."""

    def test_claude_37_sonnet_prompt_length_aware(self) -> None:
        """claude-3.7-sonnet should have different energy per token at short vs long prompts."""
        short_e, _, _, _, _, _ = calculate_energy(100, 300, "claude-3.7-sonnet")
        long_e, _, _, _, _, _ = calculate_energy(10000, 1500, "claude-3.7-sonnet")
        assert short_e is not None and long_e is not None
        # short per-token cost should be higher than long per-token cost
        short_per_token = short_e / (100 + 300)
        long_per_token = long_e / (10000 + 1500)
        assert short_per_token > long_per_token

    def test_claude_37_sonnet_thinking_higher_energy(self) -> None:
        """Extended Thinking variant should consume more energy than standard."""
        standard_e, _, _, _, _, known_s = calculate_energy(1000, 1000, "claude-3.7-sonnet")
        thinking_e, _, _, _, _, known_t = calculate_energy(
            1000, 1000, "claude-3.7-sonnet-thinking"
        )
        assert known_s is True
        assert known_t is True
        assert standard_e is not None and thinking_e is not None
        assert thinking_e > standard_e

    def test_o3_mini_tier1(self) -> None:
        """o3-mini should be a Tier 1 entry with reasonable energy."""
        energy, tier, _, _, _, known = calculate_energy(1000, 1000, "o3-mini")
        assert known is True
        assert tier == 1
        assert energy is not None and energy > 0

    def test_gpt41_prompt_length_aware(self) -> None:
        """gpt-4.1 should be prompt-length-aware (short != long)."""
        short_e, _, _, _, _, _ = calculate_energy(100, 300, "gpt-4.1")
        long_e, _, _, _, _, _ = calculate_energy(10000, 1500, "gpt-4.1")
        assert short_e is not None and long_e is not None
        assert short_e != long_e

    def test_deepseek_v3_tier1(self) -> None:
        """deepseek-v3 should be a Tier 1 entry."""
        energy, tier, _, _, _, known = calculate_energy(1000, 1000, "deepseek-v3")
        assert known is True
        assert tier == 1
        assert energy is not None and energy > 0

    def test_llama_33_more_efficient_than_31(self) -> None:
        """llama-3.3-70b should be significantly more efficient than llama-3.1-70b."""
        e31, _, _, _, _, _ = calculate_energy(1000, 1000, "llama-3.1-70b")
        e33, _, _, _, _, _ = calculate_energy(1000, 1000, "llama-3.3-70b")
        assert e31 is not None and e33 is not None
        # Jegham: 3.3 is ~4x more efficient
        assert e33 < e31 * 0.5

    def test_claude_35_haiku_separate_from_claude_3_haiku(self) -> None:
        """claude-3-5-haiku alias should resolve to claude-3.5-haiku, not claude-3-haiku."""
        model_35, _ = resolve_model("claude-3-5-haiku")
        model_3, _ = resolve_model("claude-3-haiku")
        assert model_35 != model_3
        assert model_35 == "claude-3.5-haiku"

    def test_claude_45_haiku_alias_and_pricing(self) -> None:
        """claude-haiku-4-5-20251001 should resolve to the Haiku 4.5 registry entry."""
        resolved, known = resolve_model("claude-haiku-4-5-20251001")
        cost, input_cost, output_cost, _, _, billing_tier = calculate_cost(
            1000,
            1000,
            "claude-haiku-4-5-20251001",
        )

        assert known is True
        assert resolved == "claude-haiku-4-5"
        assert billing_tier == "list"
        assert input_cost == 0.001
        assert output_cost == 0.005
        assert cost == 0.006

    def test_gpt4_turbo_upgraded_to_tier1(self) -> None:
        """gpt-4-turbo should now be Tier 1 (upgraded from Tier 3)."""
        _, tier, _, _, _, known = calculate_energy(1000, 1000, "gpt-4-turbo")
        assert known is True
        assert tier == 1

    def test_gpt4o_mini_alias_corrected(self) -> None:
        """gpt-4o-mini has its own energy data (no longer aliased to gpt-4o)."""
        mini_e, _, _, _, _, _ = calculate_energy(1000, 1000, "gpt-4o-mini")
        full_e, _, _, _, _, _ = calculate_energy(1000, 1000, "gpt-4o")
        assert mini_e is not None and full_e is not None
        # Jegham (2025): gpt-4o-mini medium 1.418 Wh, gpt-4o medium 1.214 Wh
        # Mini is surprisingly LESS efficient per-token despite smaller model —
        # likely due to different batching/serving infrastructure.
        assert mini_e != full_e  # They have distinct energy profiles

    def test_pricing_backfill_o1(self) -> None:
        """o1 should now have non-null cost estimate."""
        cost, *_ = calculate_cost(1000, 1000, "o1")
        assert cost is not None and cost > 0

    def test_pricing_backfill_o3(self) -> None:
        """o3 should now have non-null cost estimate."""
        cost, *_ = calculate_cost(1000, 1000, "o3")
        assert cost is not None and cost > 0

    def test_pricing_backfill_claude_37_sonnet(self) -> None:
        """claude-3.7-sonnet should now have non-null cost estimate."""
        cost, *_ = calculate_cost(1000, 1000, "claude-3.7-sonnet")
        assert cost is not None and cost > 0

    def test_pricing_backfill_gpt41(self) -> None:
        """gpt-4.1 should have non-null cost estimate."""
        cost, *_ = calculate_cost(1000, 1000, "gpt-4.1")
        assert cost is not None and cost > 0


class TestV024TokenizationFallback:
    """Tests for v0.2.4 script-aware token estimation improvements."""

    def test_prepare_metrics_tiktoken_fallback(self) -> None:
        """When accumulated_tik_tokens > 0 and no usage, use tiktoken count."""
        from vetch.calculation import prepare_inference_metrics

        metrics = prepare_inference_metrics(
            model="gpt-4o",
            provider="openai",
            usage=None,
            accumulated_chars=400,
            region=None,
            price_multiplier=1.0,
            energy_override=None,
            cache_read_tokens=None,
            cache_creation_tokens=None,
            existing_warnings=[],
            accumulated_tik_tokens=100,
            content_type_hint="en",
        )
        assert metrics.usage_estimated is True
        assert metrics.usage_estimation_method == "tiktoken"
        assert metrics.usage is not None
        assert metrics.usage["text"]["output_tokens"] == 100  # type: ignore[index]

    def test_prepare_metrics_cjk_ratio(self) -> None:
        """CJK content_type_hint should use 1.5 chars/token ratio."""
        from vetch.calculation import prepare_inference_metrics

        metrics = prepare_inference_metrics(
            model="gpt-4o",
            provider="openai",
            usage=None,
            accumulated_chars=300,
            region=None,
            price_multiplier=1.0,
            energy_override=None,
            cache_read_tokens=None,
            cache_creation_tokens=None,
            existing_warnings=[],
            accumulated_tik_tokens=0,
            content_type_hint="cjk",
        )
        assert metrics.usage_estimated is True
        assert metrics.usage is not None
        # 300 chars / 1.5 = 200 output tokens
        assert metrics.usage["text"]["output_tokens"] == 200  # type: ignore[index]

    def test_prepare_metrics_japanese_ratio(self) -> None:
        """Japanese content_type_hint should use 1.7 chars/token ratio."""
        from vetch.calculation import prepare_inference_metrics

        metrics = prepare_inference_metrics(
            model="gpt-4o",
            provider="openai",
            usage=None,
            accumulated_chars=170,
            region=None,
            price_multiplier=1.0,
            energy_override=None,
            cache_read_tokens=None,
            cache_creation_tokens=None,
            existing_warnings=[],
            accumulated_tik_tokens=0,
            content_type_hint="ja",
        )
        assert metrics.usage_estimated is True
        assert metrics.usage is not None
        # 170 chars / 1.7 = 100 output tokens
        assert metrics.usage["text"]["output_tokens"] == 100  # type: ignore[index]

    def test_uncertainty_floor_when_usage_estimated(self) -> None:
        """When token counts are estimated, uncertainty should be floored at 50%."""
        from vetch.calculation import prepare_inference_metrics

        metrics = prepare_inference_metrics(
            model="gpt-4o",  # Tier 1 = 50% normally
            provider="openai",
            usage=None,
            accumulated_chars=400,
            region=None,
            price_multiplier=1.0,
            energy_override=None,
            cache_read_tokens=None,
            cache_creation_tokens=None,
            existing_warnings=[],
            accumulated_tik_tokens=0,
            content_type_hint="en",
        )
        assert metrics.usage_estimated is True
        assert metrics.energy_uncertainty_pct is not None
        assert metrics.energy_uncertainty_pct >= 50

    def test_reasoning_model_without_reasoning_tokens_gets_warning(self) -> None:
        """Reasoning models should not look precise when hidden compute is missing."""
        from vetch.calculation import prepare_inference_metrics

        metrics = prepare_inference_metrics(
            model="o3-mini",
            provider="openai",
            usage={"text": {"input_tokens": 200, "output_tokens": 10, "total_tokens": 210}},
            accumulated_chars=0,
            region=None,
            price_multiplier=1.0,
            energy_override=None,
            cache_read_tokens=None,
            cache_creation_tokens=None,
            existing_warnings=[],
        )

        assert any("did not expose reasoning/thinking tokens" in w for w in metrics.warnings)

    def test_blank_reasoning_token_count_does_not_raise(self) -> None:
        """Provider oddities like blank reasoning token fields should coerce to zero."""
        from vetch.calculation import prepare_inference_metrics

        metrics = prepare_inference_metrics(
            model="gpt-4o",
            provider="openai",
            usage={
                "text": {"input_tokens": 200, "output_tokens": 10, "total_tokens": 210},
                "reasoning": {"input_tokens": 0, "output_tokens": "", "total_tokens": 0},
            },
            accumulated_chars=0,
            region=None,
            price_multiplier=1.0,
            energy_override=None,
            cache_read_tokens=None,
            cache_creation_tokens=None,
            existing_warnings=[],
        )

        assert metrics.energy_wh is not None

    def test_gemini_20_flash_vendor_anchor_is_not_tier1(self) -> None:
        """Google's median prompt anchor is not a per-token Gemini measurement."""
        energy, tier, uncertainty_pct, _, basis, known = calculate_energy(
            800,
            800,
            "gemini-2.0-flash",
        )

        assert energy is not None
        assert known is True
        assert tier == 3
        assert uncertainty_pct == 1000
        assert "median Gemini Apps text-prompt anchor" in basis


class TestV024CacheEnergyDiscount:
    """Tests for v0.2.4 cache-hit energy discounting."""

    def test_cache_read_tokens_reduce_energy(self) -> None:
        """cache_read_tokens should reduce energy vs. uncached baseline."""
        full_energy, *_ = calculate_energy(1000, 500, "gpt-4o")
        cached_energy, *_ = calculate_energy(1000, 500, "gpt-4o", cache_read_tokens=800)
        assert full_energy is not None
        assert cached_energy is not None
        assert cached_energy < full_energy

    def test_cache_discount_factor_approx_15pct(self) -> None:
        """Cache reads should cost ~15% of normal prefill energy."""
        # 1000 input tokens, all from cache, no output
        full_energy, *_ = calculate_energy(1000, 0, "gpt-4o")
        cached_energy, *_ = calculate_energy(1000, 0, "gpt-4o", cache_read_tokens=1000)
        assert full_energy is not None and full_energy > 0
        assert cached_energy is not None and cached_energy > 0
        # Cached should be ~15% of full prefill
        ratio = cached_energy / full_energy
        assert 0.10 <= ratio <= 0.25, f"Expected ~0.15, got {ratio:.3f}"

    def test_zero_cache_tokens_no_discount(self) -> None:
        """cache_read_tokens=0 should give same result as no cache arg."""
        energy_no_arg, *_ = calculate_energy(1000, 500, "gpt-4o")
        energy_zero, *_ = calculate_energy(1000, 500, "gpt-4o", cache_read_tokens=0)
        assert energy_no_arg == energy_zero

    def test_cache_tokens_capped_at_input_tokens(self) -> None:
        """cache_read_tokens exceeding in_tokens should be clamped."""
        normal, *_ = calculate_energy(500, 200, "gpt-4o", cache_read_tokens=500)
        excess, *_ = calculate_energy(500, 200, "gpt-4o", cache_read_tokens=9999)
        assert normal == excess

    def test_prepare_metrics_cache_saving_populated(self) -> None:
        """prepare_inference_metrics should populate cache_energy_saving_wh."""
        from vetch.calculation import prepare_inference_metrics

        usage = {"text": {"input_tokens": 1000, "output_tokens": 500, "total_tokens": 1500}}
        metrics = prepare_inference_metrics(
            model="gpt-4o",
            provider="openai",
            usage=usage,
            accumulated_chars=0,
            region=None,
            price_multiplier=1.0,
            energy_override=None,
            cache_read_tokens=800,
            cache_creation_tokens=None,
            existing_warnings=[],
        )
        assert metrics.cache_energy_saving_wh is not None
        assert metrics.cache_energy_saving_wh > 0

    def test_prepare_metrics_no_cache_saving_when_no_cache(self) -> None:
        """With no cache_read_tokens, cache_energy_saving_wh should be None."""
        from vetch.calculation import prepare_inference_metrics

        usage = {"text": {"input_tokens": 1000, "output_tokens": 500, "total_tokens": 1500}}
        metrics = prepare_inference_metrics(
            model="gpt-4o",
            provider="openai",
            usage=usage,
            accumulated_chars=0,
            region=None,
            price_multiplier=1.0,
            energy_override=None,
            cache_read_tokens=None,
            cache_creation_tokens=None,
            existing_warnings=[],
        )
        assert metrics.cache_energy_saving_wh is None



class TestPartialOverrideIsALowerBound:
    """A null axis on an explicit override is the same fact as one on a
    calibration: that part of the call was never priced.

    Previously only the auto-loaded calibration branch marked the axis, so an
    explicit partial override produced a `point` estimate with a warning string
    and nothing machine-readable. The TS SDK marked both.
    """

    @staticmethod
    def _metrics(override: dict) -> object:
        from vetch.calculation import prepare_inference_metrics

        return prepare_inference_metrics(
            model="gpt-4o", provider="openai",
            usage={"text": {"input_tokens": 1000, "output_tokens": 500}},
            accumulated_chars=0, region=None, price_multiplier=1.0,
            energy_override=override, cache_read_tokens=None,
            cache_creation_tokens=None, existing_warnings=[],
            accumulated_tik_tokens=0, content_type_hint="en",
        )

    def test_null_input_axis_is_marked(self) -> None:
        m = self._metrics({"wh_per_1k_input": None, "wh_per_1k_output": 0.5})
        assert m.energy_axes_unattributed == ["wh_per_1k_input"]  # type: ignore[attr-defined]
        assert any(
            "wh_per_1k_input is null" in w for w in m.warnings  # type: ignore[attr-defined]
        )

    def test_null_output_axis_is_marked(self) -> None:
        m = self._metrics({"wh_per_1k_input": 0.004, "wh_per_1k_output": None})
        assert m.energy_axes_unattributed == ["wh_per_1k_output"]  # type: ignore[attr-defined]

    def test_omitted_axis_is_marked(self) -> None:
        m = self._metrics({"wh_per_1k_output": 0.5})
        assert m.energy_axes_unattributed == ["wh_per_1k_input"]  # type: ignore[attr-defined]

    def test_complete_override_marks_nothing(self) -> None:
        m = self._metrics({"wh_per_1k_input": 0.004, "wh_per_1k_output": 0.5})
        assert m.energy_axes_unattributed == []  # type: ignore[attr-defined]
