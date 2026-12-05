import { describe, expect, it } from "vitest";

import { resolveModelMatch } from "../dist/calculation.js";
import { createVetchEvent } from "../dist/event.js";

// Mirrors Python tests/test_resolver_precision.py
const GOLDEN_PRECISION = {
  "gpt-4o": "exact",
  "gemini-3.1-pro": "exact",
  "claude-sonnet-4-6": "exact",
  "gpt-4o-2024-05-13": "alias",
  "gemini-3-flash-preview": "alias",
  "claude-sonnet-4-6-experimental": "prefix",
  "gemini-9-ultra": "family",
  "gemma-4-31b-it": "exact",
  "gemma-9-31b-it": "family",
  "totally-unknown-model-xyz": "fallback",
};

function generateResult(usage) {
  return {
    content: [{ type: "text", text: "OK" }],
    finishReason: { unified: "stop", raw: "stop" },
    usage: usage ?? {
      inputTokens: { total: 1000, noCache: 1000, cacheRead: 0, cacheWrite: 0 },
      outputTokens: { total: 500, text: 500, reasoning: 0 },
    },
    warnings: [],
  };
}

describe("resolveModelMatch precision (parity with Python)", () => {
  for (const [model, expected] of Object.entries(GOLDEN_PRECISION)) {
    it(`classifies ${model} as ${expected}`, () => {
      expect(resolveModelMatch(model).precision).toBe(expected);
    });
  }

  it("known flag is false only for fallback", () => {
    for (const [model, expected] of Object.entries(GOLDEN_PRECISION)) {
      expect(resolveModelMatch(model).known).toBe(expected !== "fallback");
    }
  });
});

describe("case-insensitivity", () => {
  for (const model of ["GPT-4O", "Gpt-4O", "gPt-4o"]) {
    it(`${model} resolves like lowercase`, () => {
      const m = resolveModelMatch(model);
      expect(m.resolvedModel).toBe("gpt-4o");
      expect(m.precision).toBe("exact");
    });
  }

  it("'31b' does not match the '1b' small hint; mid-size biases large", () => {
    const m = resolveModelMatch("Gemma-9-31b-it");
    expect(m.precision).toBe("family");
    expect(m.resolvedModel).toBe("gemini-3.1-pro");
  });
});

describe("dotted-version degrade (parity with Python)", () => {
  for (const [model, expected] of [
    ["gpt-5.9-experimental", "gpt-5"],
    ["gpt-5.8", "gpt-5"],
    ["claude-sonnet-4.7-experimental", "claude-sonnet-4"],
    ["deepseek-r1.5", "deepseek-r1"],
  ]) {
    it(`${model} degrades to ${expected}`, () => {
      const match = resolveModelMatch(model);
      expect(match.resolvedModel).toBe(expected);
      expect(match.precision).toBe("prefix");
    });
  }

  it("the public gpt-5.6 alias resolves to Sol", () => {
    const match = resolveModelMatch("gpt-5.6");
    expect(match.resolvedModel).toBe("gpt-5.6-sol");
    expect(match.precision).toBe("alias");
  });
});

describe("long-context pricing (parity with Python)", () => {
  it("prompt length selects output and cache rates for the full request", async () => {
    const event = await createVetchEvent({
      operation: "generate",
      model: { provider: "openai", modelId: "gpt-5.6-sol" },
      params: {},
      result: generateResult({
        inputTokens: {
          total: 300000,
          noCache: 200000,
          cacheRead: 100000,
          cacheWrite: 100000,
        },
        outputTokens: { total: 1000, text: 1000, reasoning: 0 },
      }),
      startTimeMs: Date.now(),
      options: {},
    });

    expect(event.estimated_cost_output_usd).toBeCloseTo(0.045);
    expect(event.estimated_cost_cache_read_usd).toBeCloseTo(0.1);
    expect(event.estimated_cost_cache_write_usd).toBeCloseTo(1.25);
  });
});

async function costOf(modelId, inputTokens, output = 1000) {
  return createVetchEvent({
    operation: "generate",
    model: { provider: modelId.startsWith("claude") ? "anthropic" : "openai", modelId },
    params: {},
    result: generateResult({
      inputTokens,
      outputTokens: { total: output, text: output, reasoning: 0 },
    }),
    startTimeMs: Date.now(),
    options: {},
  });
}
const plain = { total: 1000, noCache: 1000, cacheRead: 0, cacheWrite: 0 };

describe("a price is never borrowed from another model (parity with Python)", () => {
  it("prices exact rows and dated snapshots of them", async () => {
    expect((await costOf("claude-opus-5-5", plain)).estimated_cost_usd).toBeCloseTo(0.024);
    expect((await costOf("o3-2025-04-16", plain)).estimated_cost_usd).toBeGreaterThan(0);
    expect((await costOf("claude-sonnet-4-5-20250929", plain)).estimated_cost_usd).toBeCloseTo(0.018);
  });
  it.each(["gpt-7-nova", "claude-opus-9", "gpt-5.5-ultra", "totally-unknown"])(
    "leaves %s blank but still estimates energy",
    async (modelId) => {
      const event = await costOf(modelId, plain);
      expect(event.estimated_cost_usd).toBeNull();
      expect(event.estimated_cost_input_usd).toBeNull();
      expect(event.billing_tier).toBe("none");
      expect(event.estimated_energy_wh).toBeGreaterThan(0);
      expect(event.vetch_warnings.some((w) => w.includes("No list price"))).toBe(true);
    },
  );
});

describe("cache writes are billed once", () => {
  it("does not charge the plain input rate on top of the write rate", async () => {
    // total includes writes: 10k fresh + 90k written, all under every price tier.
    const event = await costOf(
      "claude-sonnet-4-6",
      { total: 100000, noCache: 10000, cacheRead: 0, cacheWrite: 90000 },
      0,
    );
    expect(event.estimated_cost_usd).toBeCloseTo(10 * 0.003 + 90 * 0.003 * 1.25);
  });
  it("counts writes towards the long-prompt price tier", async () => {
    const event = await costOf(
      "claude-haiku-5-5",
      { total: 150000, noCache: 10000, cacheRead: 0, cacheWrite: 140000 },
      0,
    );
    expect(event.estimated_cost_usd).toBeCloseTo((10 * 0.0001 + 140 * 0.0001 * 1.25) * 5);
  });
});

describe("conservative family fallback", () => {
  it("large hint picks frontier", () => {
    expect(resolveModelMatch("gemini-9-pro").resolvedModel).toBe("gemini-3.1-pro");
  });
  it("small hint picks small", () => {
    expect(resolveModelMatch("gemini-9-flash-lite").resolvedModel).toBe("gemini-3-flash");
  });
  it("ambiguous biases large (default == frontier)", () => {
    expect(resolveModelMatch("claude-9").resolvedModel).toBe("claude-sonnet-4-6");
  });
  it("unknown family is fallback", () => {
    expect(resolveModelMatch("qwen-72b").precision).toBe("fallback");
  });
});

describe("prefix/family tier floor", () => {
  it("an exact match keeps its measured tier", async () => {
    const event = await createVetchEvent({
      operation: "generate",
      model: { provider: "openai", modelId: "gpt-4o" },
      params: {},
      result: generateResult(),
      startTimeMs: Date.now(),
      options: {},
    });
    expect(event.energy_tier).toBe(1);
    expect(event.model_match).toBe("exact");
  });

  it("a prefix proxy into a Tier-1 row is floored to Tier 3", async () => {
    const event = await createVetchEvent({
      operation: "generate",
      model: { provider: "openai", modelId: "gpt-4o-frontier-2099" },
      params: {},
      result: generateResult(),
      startTimeMs: Date.now(),
      options: {},
    });
    expect(event.model_match).toBe("prefix");
    expect(event.energy_tier).toBe(3);
    expect(event.energy_uncertainty_pct).toBe(1000);
  });

  it("a family proxy is Tier 3 and flagged family", async () => {
    const event = await createVetchEvent({
      operation: "generate",
      model: { provider: "google", modelId: "gemini-9-ultra" },
      params: {},
      result: generateResult(),
      startTimeMs: Date.now(),
      options: {},
    });
    expect(event.model_match).toBe("family");
    expect(event.energy_tier).toBe(3);
    expect(event.model_known).toBe(true);
  });
});

describe("tracking_degraded recalibration (parity with Python)", () => {
  async function eventFor(provider, modelId) {
    return createVetchEvent({
      operation: "generate",
      model: { provider, modelId },
      params: {},
      result: generateResult(),
      startTimeMs: Date.now(),
      options: {},
    });
  }

  it("a healthy exact call is not degraded", async () => {
    expect((await eventFor("openai", "gpt-4o")).tracking_degraded).toBe(false);
  });

  it("an honest Tier-3 known model is not degraded", async () => {
    expect((await eventFor("google", "gemini-2.5-pro")).tracking_degraded).toBe(false);
  });

  it("a family proxy is degraded", async () => {
    expect((await eventFor("google", "gemini-9-ultra")).tracking_degraded).toBe(true);
  });

  it("an unknown model is degraded", async () => {
    expect((await eventFor("openai", "totally-unknown-xyz")).tracking_degraded).toBe(true);
  });
});
