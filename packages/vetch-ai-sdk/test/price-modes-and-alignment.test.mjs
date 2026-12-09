import { describe, expect, it } from "vitest";

import {
  enrichVetchEvent,
  getProviderPue,
  priceModeAdjustment,
} from "../dist/calculation.js";
import { createVetchEvent } from "../dist/event.js";

function generateResult({ usage, providerMetadata } = {}) {
  return {
    content: [{ type: "text", text: "OK" }],
    finishReason: { unified: "stop", raw: "stop" },
    usage: usage ?? {
      inputTokens: { total: 1000, noCache: 1000, cacheRead: 0, cacheWrite: 0 },
      outputTokens: { total: 500, text: 500, reasoning: 0 },
    },
    ...(providerMetadata !== undefined ? { providerMetadata } : {}),
    warnings: [],
  };
}

describe("priceModeAdjustment (parity with Python test_prices_and_providers.py)", () => {
  it.each([
    ["gpt-5.5", { service_tier: "default" }, 1.0],
    ["gpt-5.5", { service_tier: "flex" }, 0.5],
    ["gpt-5.5", { service_tier: "priority" }, 2.5],
    ["gpt-6.2-sol", { service_tier: "fast" }, 2.0],
    ["gpt-6.2-sol", { service_tier: "flex" }, null],
    ["gpt-4o", { service_tier: "flex" }, null],
    ["claude-opus-5", { speed: "fast" }, 2.0],
    ["claude-opus-5", { speed: "fast", inference_geo: "us" }, 2.2],
    ["claude-sonnet-4-5", { service_tier: "batch" }, 0.5],
    ["claude-sonnet-4-5", { inference_geo: "us" }, null],
  ])("computes %s %j -> %s", (model, mode, expectedFactor) => {
    const got = priceModeAdjustment(model, "x", mode);
    if (expectedFactor === null) {
      expect(got.factor).toBeNull();
      expect(got.warnings.length).toBeGreaterThan(0);
    } else {
      expect(got.factor).toBeCloseTo(expectedFactor, 10);
    }
  });

  it("charges Anthropic server-side web search fees", () => {
    const got = priceModeAdjustment("claude-opus-5", "anthropic", { web_search_requests: 3 });
    expect(got.toolFees).toBeCloseTo(0.03, 10);
  });
});

describe("price_modes on createVetchEvent (without model-name batch guessing)", () => {
  it("does not discount or mark is_batch based solely on a -batch model name", async () => {
    const full = await createVetchEvent({
      operation: "generate",
      model: { provider: "openai", modelId: "gpt-4o" },
      params: {},
      result: generateResult(),
      startTimeMs: Date.now(),
      options: {},
    });
    const namedBatch = await createVetchEvent({
      operation: "generate",
      model: { provider: "openai", modelId: "gpt-4o-batch" },
      params: {},
      result: generateResult(),
      startTimeMs: Date.now(),
      options: {},
    });

    expect(namedBatch.is_batch).toBe(false);
    expect(namedBatch.billing_tier).toBe("list");
    expect(namedBatch.estimated_cost_usd).toBeCloseTo(full.estimated_cost_usd, 12);
  });

  it("discounts a provider-reported batch service_tier once via price_modes", async () => {
    const full = await createVetchEvent({
      operation: "generate",
      model: { provider: "anthropic", modelId: "claude-sonnet-4-6" },
      params: {},
      result: generateResult(),
      startTimeMs: Date.now(),
      options: {},
    });
    const batch = await createVetchEvent({
      operation: "generate",
      model: { provider: "anthropic", modelId: "claude-sonnet-4-6" },
      params: {},
      result: generateResult({
        providerMetadata: { anthropic: { service_tier: "batch" } },
      }),
      startTimeMs: Date.now(),
      options: {},
    });

    expect(batch.is_batch).toBe(true);
    expect(batch.service_tier).toBe("batch");
    expect(batch.billing_tier).toBe("list (batch tier ×0.5)");
    expect(batch.estimated_cost_usd).toBeCloseTo(full.estimated_cost_usd * 0.5, 12);
  });

  it("applies OpenAI flex and priority tiers from providerMetadata", async () => {
    const flex = await createVetchEvent({
      operation: "generate",
      model: { provider: "openai", modelId: "gpt-5.5" },
      params: {},
      result: generateResult({
        providerMetadata: { openai: { serviceTier: "flex" } },
      }),
      startTimeMs: Date.now(),
      options: {},
    });
    expect(flex.service_tier).toBe("flex");
    expect(flex.billing_tier).toBe("list (flex tier ×0.5)");
    // $5/M in + $30/M out -> $0.005 + $0.015 = $0.02, halved to $0.01
    expect(flex.estimated_cost_usd).toBeCloseTo(0.01, 10);
  });

  it("blanks cost and warns when a price mode has no published price", async () => {
    const event = await createVetchEvent({
      operation: "generate",
      model: { provider: "openai", modelId: "gpt-4o" },
      params: {},
      result: generateResult({
        providerMetadata: { openai: { serviceTier: "flex" } },
      }),
      startTimeMs: Date.now(),
      options: {},
    });
    expect(event.estimated_cost_usd).toBeNull();
    expect(event.billing_tier).toBe("none");
    expect(event.vetch_warnings.some((w) => w.includes("No published price for flex tier"))).toBe(true);
  });

  it("adds Anthropic fast mode and web search tool fees", async () => {
    const event = await createVetchEvent({
      operation: "generate",
      model: { provider: "anthropic", modelId: "claude-opus-5" },
      params: {},
      result: generateResult({
        providerMetadata: {
          anthropic: {
            speed: "fast",
            usage: { server_tool_use: { web_search_requests: 2 } },
          },
        },
      }),
      startTimeMs: Date.now(),
      options: {},
    });
    // $5/$25 per M -> $0.0175 doubled = $0.035, plus 2 web searches @ $10/1k = $0.02
    expect(event.estimated_cost_tools_usd).toBeCloseTo(0.02, 10);
    expect(event.estimated_cost_usd).toBeCloseTo(0.055, 10);
  });
});

describe("PUE inference, zero cache costs, grid warnings, and reasoning warnings", () => {
  it("uses default PUE (1.2, tier 3) for unknown or self-hosted hosts instead of guessing from model names", () => {
    for (const [model, provider] of [
      ["llama-3.1-70b", ""],
      ["mixtral-8x7b", ""],
      ["deepseek-v3", ""],
      ["llama-3.1-70b", "self-hosted"],
      ["llama-3.1-70b", "ollama"],
      ["gpt-4o", "self-hosted"],
    ]) {
      const [pue, tier] = getProviderPue(model, provider);
      expect(pue, `${model} (${provider})`).toBe(1.2);
      expect(tier, `${model} (${provider})`).toBe(3);
    }
    expect(getProviderPue("llama-3.1-70b", "aws")[0]).toBe(1.14);
    expect(getProviderPue("deepseek-v3", "deepseek")[0]).toBe(1.27);
  });

  it("emits null for zero cache read/write costs on priced and self-hosted calls", async () => {
    const priced = await createVetchEvent({
      operation: "generate",
      model: { provider: "openai", modelId: "gpt-4o" },
      params: {},
      result: generateResult(),
      startTimeMs: Date.now(),
      options: {},
    });
    expect(priced.estimated_cost_cache_read_usd).toBeNull();
    expect(priced.estimated_cost_cache_write_usd).toBeNull();

    const local = await createVetchEvent({
      operation: "generate",
      model: { provider: "openai", modelId: "llama-3.1-70b", baseURL: "http://localhost:8000/v1" },
      params: {},
      result: generateResult(),
      startTimeMs: Date.now(),
      options: {},
    });
    expect(local.estimated_cost_cache_read_usd).toBeNull();
    expect(local.estimated_cost_cache_write_usd).toBeNull();
    expect(local.pue).toBe(1.2);
    expect(local.pue_tier).toBe(3);
  });

  it("warns on unusable and capped grid intensities", async () => {
    const base = await createVetchEvent({
      operation: "generate",
      model: { provider: "openai", modelId: "gpt-4o" },
      params: {},
      result: generateResult(),
      startTimeMs: Date.now(),
      options: {},
    });
    const nanEvent = await enrichVetchEvent(
      { ...base, vetch_warnings: [] },
      { provider: "openai", gridIntensityGco2eKwh: Number.NaN, energyOverride: null },
    );
    expect(nanEvent.estimated_carbon_g).toBeNull();
    expect(nanEvent.grid_intensity_gco2e_kwh).toBeNull();
    expect(nanEvent.signal_quality).toBe("unknown");
    expect(nanEvent.vetch_warnings).toContain(
      "Grid intensity nan is not a usable number, so this call's carbon is unknown.",
    );

    const cappedEvent = await enrichVetchEvent(
      { ...base, vetch_warnings: [] },
      { provider: "openai", gridIntensityGco2eKwh: 3000, energyOverride: null },
    );
    expect(cappedEvent.grid_intensity_gco2e_kwh).toBe(2000);
    expect(cappedEvent.vetch_warnings).toContain(
      "Grid intensity 3000 gCO2e/kWh is above the 2000 ceiling, so carbon uses 2000. The reading is probably faulty.",
    );
  });

  it("warns when a reasoning model omits reasoning tokens, but not when it reports 0 or > 0", async () => {
    const omitted = await createVetchEvent({
      operation: "generate",
      model: { provider: "openai", modelId: "o3-mini" },
      params: {},
      result: generateResult({
        usage: {
          inputTokens: { total: 1000, noCache: 1000, cacheRead: 0, cacheWrite: 0 },
          outputTokens: { total: 500, text: 500 },
        },
      }),
      startTimeMs: Date.now(),
      options: {},
    });
    expect(
      omitted.vetch_warnings.some((w) => w.includes("Reasoning-capable model did not expose")),
    ).toBe(true);

    const reportedZero = await createVetchEvent({
      operation: "generate",
      model: { provider: "openai", modelId: "o3-mini" },
      params: {},
      result: generateResult({
        usage: {
          inputTokens: { total: 1000, noCache: 1000, cacheRead: 0, cacheWrite: 0 },
          outputTokens: { total: 500, text: 500, reasoning: 0 },
        },
      }),
      startTimeMs: Date.now(),
      options: {},
    });
    expect(
      reportedZero.vetch_warnings.some((w) => w.includes("Reasoning-capable model did not expose")),
    ).toBe(false);

    const exposed = await createVetchEvent({
      operation: "generate",
      model: { provider: "openai", modelId: "o3-mini" },
      params: {},
      result: generateResult({
        usage: {
          inputTokens: { total: 1000, noCache: 1000, cacheRead: 0, cacheWrite: 0 },
          outputTokens: { total: 500, text: 200, reasoning: 300 },
        },
      }),
      startTimeMs: Date.now(),
      options: {},
    });
    expect(
      exposed.vetch_warnings.some((w) => w.includes("Reasoning-capable model did not expose")),
    ).toBe(false);
  });
});
