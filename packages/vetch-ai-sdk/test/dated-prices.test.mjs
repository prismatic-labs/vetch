import { afterEach, describe, expect, it, vi } from "vitest";

import { effectivePrice } from "../dist/calculation.js";
import { createVetchEvent } from "../dist/event.js";

// Mirrors Python tests/test_prices_and_providers.py (dated prices) so the two
// packages price a call on a given day the same way.

function generateResult(cacheRead = 0) {
  return {
    content: [{ type: "text", text: "OK" }],
    finishReason: { unified: "stop", raw: "stop" },
    usage: {
      inputTokens: { total: 1000, noCache: 1000 - cacheRead, cacheRead, cacheWrite: 0 },
      outputTokens: { total: 500, text: 500, reasoning: 0 },
    },
    warnings: [],
  };
}

async function eventFor(modelId, provider, cacheRead = 0) {
  return createVetchEvent({
    operation: "generate",
    model: { provider, modelId },
    params: {},
    result: generateResult(cacheRead),
    startTimeMs: Date.now(),
    options: {},
  });
}

describe("dated prices", () => {
  afterEach(() => {
    vi.useRealTimers();
  });

  const row = {
    usd_per_1k_input: 0.0015,
    usd_per_1k_output: 0.0075,
    cache_read_discount: 0.1,
    price_periods: [
      { effective_until: "2027-01-01", usd_per_1k_input: 0.00075, usd_per_1k_output: 0.00375 },
    ],
  };

  it("applies a period up to the day before it ends, in UTC", () => {
    const last = effectivePrice(row, new Date("2026-12-31T23:59:59Z"));
    expect(last.usd_per_1k_input).toBe(0.00075);
    expect(last.usd_per_1k_output).toBe(0.00375);
    const first = effectivePrice(row, new Date("2027-01-01T00:00:00Z"));
    expect(first.usd_per_1k_input).toBe(0.0015);
    expect(first.cache_read_discount).toBe(0.1);
  });

  it("leaves a row without periods alone", () => {
    const plain = { usd_per_1k_input: 0.0025, usd_per_1k_output: 0.01 };
    expect(effectivePrice(plain, new Date("2026-06-01T00:00:00Z"))).toBe(plain);
  });

  it("prices Gemini 3.8 Flash at the introductory rate in December 2026", async () => {
    vi.useFakeTimers({ toFake: ["Date"] });
    vi.setSystemTime(new Date("2026-12-15T12:00:00Z"));
    const december = await eventFor("gemini-3.8-flash", "google");
    expect(december.estimated_cost_usd).toBeCloseTo(1000 * 0.00075 / 1000 + 500 * 0.00375 / 1000, 10);
    vi.setSystemTime(new Date("2027-01-02T12:00:00Z"));
    const january = await eventFor("gemini-3.8-flash", "google");
    expect(january.estimated_cost_usd).toBeCloseTo(2 * december.estimated_cost_usd, 10);
  });
});

describe("cached input without a published price", () => {
  it("is charged at the full input rate, with a warning", async () => {
    // gemini-2.5-pro has no cached-input price in the registry.
    const cached = await eventFor("gemini-2.5-pro", "google", 900);
    const uncached = await eventFor("gemini-2.5-pro", "google", 0);
    expect(cached.estimated_cost_usd).toBeCloseTo(uncached.estimated_cost_usd, 10);
    expect(cached.vetch_warnings.some((w) => w.includes("upper bound"))).toBe(true);
  });
});
