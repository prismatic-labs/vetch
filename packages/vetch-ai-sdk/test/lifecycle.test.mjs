import { afterEach, describe, expect, it, vi } from "vitest";

import { lifecycleWarning, resolveModelMatch } from "../dist/calculation.js";
import { createVetchEvent } from "../dist/event.js";

// Mirrors Python tests/test_model_lifecycle.py: a shutdown date turns into a
// warning, and after it a rerouted model is estimated as the model that answers.

const BEFORE = new Date("2026-11-30T12:00:00Z");
const AFTER = new Date("2027-01-15T12:00:00Z");

afterEach(() => {
  vi.useRealTimers();
});

describe("model lifecycle", () => {
  it("resolves a rerouted model to the model that answers, keeping the precision", () => {
    expect(resolveModelMatch("gemini-2.5-pro", BEFORE).resolvedModel).toBe("gemini-2.5-pro");
    const after = resolveModelMatch("gemini-2.5-pro", AFTER);
    expect(after.resolvedModel).toBe("gemini-3.8-flash");
    expect(after.precision).toBe("exact");
    expect(resolveModelMatch("gpt-5", AFTER).resolvedModel).toBe("gpt-5");
  });

  it.each([
    ["gpt-5", BEFORE, "'gpt-5' shuts down on 2026-12-11, according to its provider."],
    ["gpt-5", AFTER, "'gpt-5' was shut down on 2026-12-11, so its cost uses the last published price."],
    [
      "gemini-2.5-pro",
      BEFORE,
      "'gemini-2.5-pro' shuts down on 2026-12-01. From then its provider answers its requests with "
        + "'gemini-3.8-flash' and bills that model's rates.",
    ],
    [
      "gemini-2.5-pro",
      AFTER,
      "Since 2026-12-01 its provider answers 'gemini-2.5-pro' requests with 'gemini-3.8-flash' and "
        + "bills that model's rates, so this call is estimated as 'gemini-3.8-flash'.",
    ],
    ["o3-2025-04-16", AFTER, "'o3' was shut down on 2026-12-11, so its cost uses the last published price."],
    [
      "claude-sonnet-4-5-20250929",
      AFTER,
      "'claude-sonnet-4-5' was shut down on 2026-11-30, so its cost uses the last published price.",
    ],
    ["claude-opus-4-5", BEFORE, "'claude-opus-4-5' shuts down on 2027-01-22, according to its provider."],
    ["gpt-4", AFTER, "'gpt-4' was shut down on 2026-10-23, so its cost uses the last published price."],
    [
      "gemini-3.5-flash",
      AFTER,
      "Its provider answers 'gemini-3.5-flash' requests with 'gemini-3.6-flash' and does not publish "
        + "the rates for them, so the cost uses the last published price of 'gemini-3.5-flash'.",
    ],
    ["gpt-4o", AFTER, null],
    ["not-a-published-model", AFTER, null],
  ])("warns for %s", (model, at, expected) => {
    expect(lifecycleWarning(model, at)).toBe(expected);
  });

  it("prices a rerouted call as the answering model and says so on the event", async () => {
    vi.useFakeTimers({ toFake: ["Date"] });
    vi.setSystemTime(AFTER);
    const event = (modelId) => createVetchEvent({
      operation: "generate",
      model: { provider: "google", modelId },
      params: {},
      result: {
        content: [{ type: "text", text: "OK" }],
        finishReason: { unified: "stop", raw: "stop" },
        usage: {
          inputTokens: { total: 1000, noCache: 1000, cacheRead: 0, cacheWrite: 0 },
          outputTokens: { total: 500, text: 500, reasoning: 0 },
        },
        warnings: [],
      },
      startTimeMs: Date.now(),
      options: {},
    });
    const routed = await event("gemini-2.5-pro");
    const answering = await event("gemini-3.8-flash");
    expect(routed.model).toBe("gemini-2.5-pro");
    expect(routed.estimated_cost_usd).toBeCloseTo(answering.estimated_cost_usd, 12);
    expect(routed.estimated_energy_wh).toBeCloseTo(answering.estimated_energy_wh, 12);
    expect(routed.vetch_warnings.some((w) => w.includes("requests with 'gemini-3.8-flash'"))).toBe(true);
    expect(routed.vetch_warnings.some((w) => w.includes("no longer on its provider's pricing page"))).toBe(false);
  });
});
