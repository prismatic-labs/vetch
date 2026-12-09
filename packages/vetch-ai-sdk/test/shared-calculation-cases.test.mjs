import { readFileSync } from "node:fs";

import { afterEach, describe, expect, it, vi } from "vitest";

import { enrichVetchEvent, resolveModelMatch } from "../dist/calculation.js";

const SHARED_CASES_URL = new URL("../../../tests/shared/calculation_cases.json", import.meta.url);
const FIXTURE = JSON.parse(readFileSync(SHARED_CASES_URL, "utf8"));

const REL_TOL = 1e-9;

const EXACT_FIELDS = ["resolved_model", "model_match", "billing_tier"];
const NUMERIC_FIELDS = [
  "energy_wh",
  "cost_usd",
  "cost_input_usd",
  "cost_output_usd",
  "cost_cache_write_usd",
  "cost_cache_read_usd",
  "carbon_g",
  "water_l",
];

const OPEN_WEIGHT_MODELS = new Set([
  "gemma-4-31b-it",
  "llama-3-70b",
  "llama-3.1-8b",
  "llama-3.1-70b",
  "llama-3.1-405b",
  "llama-3.3-70b",
  "mixtral-8x7b",
  "mixtral-8x22b",
]);

const PYTHON_AWS_GUESSED_OPEN_WEIGHT_MODELS = new Set([
  "llama-3-70b",
  "llama-3.1-8b",
  "llama-3.1-70b",
  "llama-3.1-405b",
  "llama-3.3-70b",
  "mixtral-8x7b",
  "mixtral-8x22b",
]);

const REASONING_MODELS = new Set([
  "claude-3.7-sonnet-thinking",
  "deepseek-r1",
  "gpt-5-pro",
  "gpt-5.2-pro",
  "gpt-5.4-pro",
  "gpt-5.5",
  "gpt-5.5-pro",
  "gpt-5.6-luna",
  "gpt-5.6-sol",
  "gpt-5.6-terra",
  "gpt-6-astra",
  "gpt-6-luna",
  "gpt-6-sol",
  "gpt-6.1-sol",
  "gpt-6.1-terra",
  "gpt-6.2-astra",
  "gpt-6.2-sol",
  "o1",
  "o1-mini",
  "o1-pro",
  "o3",
  "o3-2025-04-16",
  "o3-mini",
  "o3-pro",
  "o4-mini",
]);

/**
 * Known differences between TypeScript and the Python reference that are
 * waiting on a Python-side fix or are scoped out of the AI SDK middleware.
 *
 * Every unmarked field on a listed case is still asserted strictly, and the
 * test fails if a listed difference disappears so entries cannot go stale.
 */
export const KNOWN_DIFFERENCES = [
  {
    id: "open_weights_pue_host_guess",
    fields: ["carbon_g"],
    matches: (c) =>
      PYTHON_AWS_GUESSED_OPEN_WEIGHT_MODELS.has(c.inputs.model)
      && (c.inputs.provider === null || c.inputs.provider === "self-hosted"),
    cause: "Python guesses the host from the model name; Cursor removes that.",
  },
  {
    id: "batch_model_name_detection",
    fields: ["billing_tier", "cost_usd", "cost_input_usd", "cost_output_usd"],
    matches: (c) => c.id === "batch/gpt-4o-batch/name",
    cause:
      "AI SDK batch jobs run through a separate experimental API the middleware "
      + "does not see, and a model name containing 'batch' is not evidence of "
      + "batch billing; only provider-reported price_modes apply.",
  },
  {
    id: "reasoning_reported_zero_warning",
    fields: ["warnings"],
    matches: (c) => REASONING_MODELS.has(c.inputs.model),
    cause: "Python warns on a reported 0 until Cursor fixes it.",
  },
];

/**
 * Deliberate differences between the two SDKs (not bugs).
 */
export const INTENDED_DIFFERENCES = [
  {
    id: "open_weights_warning_wording",
    fields: ["warnings"],
    matches: (c) =>
      OPEN_WEIGHT_MODELS.has(c.inputs.model) && c.expected.billing_tier === "none",
    cause:
      "Each SDK names its own remediation: Python advises "
      + "\"Pass provider_hint='self-hosted' when you run it yourself.\" while TypeScript "
      + "advises \"Route it as self-hosted when you run it yourself.\"",
  },
];

function makeBaseEvent(inputs, tsInputTokens) {
  return {
    schema_version: "2",
    vetch_version: "0.0.0",
    event_id: "shared-case",
    timestamp: inputs.at,
    model: inputs.model,
    provider: inputs.provider ?? "unknown",
    model_known: false,
    model_match: "fallback",
    multimodal: false,
    usage: {
      text: {
        input_tokens: tsInputTokens,
        output_tokens: inputs.output_tokens,
        total_tokens: tsInputTokens + inputs.output_tokens,
      },
      image: null,
      audio: null,
      video: null,
      reasoning: null,
    },
    accumulated_chars: null,
    estimated_energy_wh: null,
    estimated_facility_energy_wh: null,
    estimated_carbon_g: null,
    estimated_water_l: null,
    estimated_cost_usd: null,
    estimated_cost_input_usd: null,
    estimated_cost_output_usd: null,
    estimated_cost_cache_write_usd: null,
    estimated_cost_cache_read_usd: null,
    estimated_cost_tools_usd: null,
    billing_tier: "unknown",
    service_tier: null,
    signal_quality: "live",
    energy_tier: null,
    energy_uncertainty_pct: null,
    energy_p5_wh: null,
    energy_p95_wh: null,
    carbon_p5_g: null,
    carbon_p95_g: null,
    energy_source: "not_calculated",
    energy_override_source: null,
    energy_axes_unattributed: [],
    energy_estimate_kind: "point",
    energy_completeness: "complete",
    energy_basis: null,
    grid_intensity_gco2e_kwh: null,
    grid_intensity_timestamp: null,
    grid_intensity_time_of_day: false,
    region: inputs.region ?? null,
    embodied_carbon_g: null,
    pue: null,
    pue_tier: null,
    pue_source: null,
    water_tier: null,
    water_basis: null,
    water_boundary: null,
    water_accounting_kind: null,
    water_uncertainty_pct: null,
    is_stream: false,
    is_batch: inputs.batch,
    is_embedding: false,
    complete: true,
    latency_ms: 0,
    visible_output_chars: 0,
    finish_reason: "stop",
    requested_max_tokens: null,
    tags: null,
    error: false,
    error_type: null,
    retry_count: null,
    tracking_disabled: false,
    tracking_degraded: false,
    vetch_warnings: [],
    usage_estimated: false,
    usage_estimation_method: null,
    budget_energy_wh: null,
    budget_carbon_g: null,
    budget_cost_usd: null,
    budget_exceeded: null,
    cache_read_tokens: inputs.cache_read_tokens || null,
    cache_creation_tokens: inputs.cache_creation_tokens || null,
    cache_hit: inputs.cache_read_tokens > 0,
    cache_energy_saving_wh: null,
    cache_cost_saving_usd: null,
    cache_carbon_saving_g: null,
    session_id: null,
    trace_id: null,
    span_id: null,
    parent_span_id: null,
    request_fingerprint: null,
    tools_offered: null,
    tools_invoked: [],
    tool_schema_tokens: null,
    capabilities_invoked: [],
    ai_sdk_operation: "generate",
    tool_call_count: 0,
    tool_result_count: 0,
    advisories: [],
  };
}

function numbersMatch(actual, expected) {
  if (expected === null) {
    return actual === null;
  }
  if (typeof actual !== "number" || typeof expected !== "number") {
    return false;
  }
  if (expected === 0) {
    return actual === 0;
  }
  return Math.abs(actual - expected) / Math.abs(expected) <= REL_TOL;
}

function fieldMatches(field, actual, expected) {
  if (field === "warnings") {
    return JSON.stringify(actual) === JSON.stringify(expected);
  }
  if (EXACT_FIELDS.includes(field)) {
    return actual === expected;
  }
  return numbersMatch(actual, expected);
}

async function evaluateInTypeScript(inputs) {
  vi.useFakeTimers({ toFake: ["Date"] });
  vi.setSystemTime(new Date(inputs.at));
  const grid =
    inputs.grid_intensity_gco2e_kwh === "NaN"
      ? Number.NaN
      : inputs.grid_intensity_gco2e_kwh;

  // Raw Anthropic usage (Python's input) reports fresh input_tokens disjoint
  // from cache read and cache write tokens; the Vercel AI SDK reports total
  // inclusive input tokens. Convert the Anthropic input to the AI SDK
  // convention so both sides price the exact same call.
  const tsInputTokens = inputs.provider === "anthropic"
    ? inputs.input_tokens + inputs.cache_read_tokens + inputs.cache_creation_tokens
    : inputs.input_tokens;

  const priceMode = inputs.batch && !inputs.model.toLowerCase().includes("batch")
    ? { service_tier: "batch" }
    : null;

  const match = resolveModelMatch(inputs.model);
  const event = await enrichVetchEvent(makeBaseEvent(inputs, tsInputTokens), {
    provider: inputs.provider ?? "",
    region: inputs.region ?? null,
    gridIntensityGco2eKwh: grid,
    priceMode,
    reasoningTokensReported: true,
    energyOverride: null,
  });
  return {
    resolved_model: match.resolvedModel,
    model_match: match.precision,
    energy_wh: event.estimated_energy_wh,
    cost_usd: event.estimated_cost_usd,
    cost_input_usd: event.estimated_cost_input_usd,
    cost_output_usd: event.estimated_cost_output_usd,
    cost_cache_write_usd: event.estimated_cost_cache_write_usd,
    cost_cache_read_usd: event.estimated_cost_cache_read_usd,
    billing_tier: event.billing_tier,
    carbon_g: event.estimated_carbon_g,
    water_l: event.estimated_water_l,
    warnings: event.vetch_warnings,
  };
}

describe("shared calculation cases (TypeScript vs Python reference)", () => {
  afterEach(() => {
    vi.useRealTimers();
  });

  const allDiffEntries = [...KNOWN_DIFFERENCES, ...INTENDED_DIFFERENCES];
  const hitCounts = new Map(allDiffEntries.map((entry) => [entry.id, 0]));

  for (const testCase of FIXTURE.cases) {
    it(testCase.id, async () => {
      const actual = await evaluateInTypeScript(testCase.inputs);
      const expected = testCase.expected;

      const allowedDiffFields = new Map();
      for (const entry of allDiffEntries) {
        if (entry.matches(testCase)) {
          hitCounts.set(entry.id, (hitCounts.get(entry.id) ?? 0) + 1);
          for (const field of entry.fields) {
            allowedDiffFields.set(field, entry.id);
          }
        }
      }

      for (const field of [...EXACT_FIELDS, ...NUMERIC_FIELDS, "warnings"]) {
        const matches = fieldMatches(field, actual[field], expected[field]);
        const diffId = allowedDiffFields.get(field);
        if (diffId) {
          expect(
            matches,
            `${testCase.id}.${field} is listed as a difference (${diffId}) `
              + "but now matches Python; remove it from the list.",
          ).toBe(false);
        } else {
          expect(
            matches,
            `${testCase.id}.${field}: expected ${JSON.stringify(expected[field])}, `
              + `got ${JSON.stringify(actual[field])}`,
          ).toBe(true);
        }
      }
    });
  }

  it("has no stale entries in KNOWN_DIFFERENCES or INTENDED_DIFFERENCES", () => {
    for (const entry of allDiffEntries) {
      expect(hitCounts.get(entry.id), `difference entry ${entry.id} matched 0 cases`).toBeGreaterThan(0);
    }
  });
});
