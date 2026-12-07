# @prismatic-labs/vetch-ai-sdk

First-party Vetch middleware for observing Vercel AI SDK 6 and 7 calls with Vetch schema v2 events, local energy/carbon/water/cost estimates, usage/cache/reasoning telemetry, app-protocol advisories, and Edge-compatible emission.

**Quickstart (install, Next.js, Edge):** [`QUICKSTART-VERCEL.md`](../../QUICKSTART-VERCEL.md) in the repo root.

The adapter wraps any AI SDK language model with `wrapLanguageModel`, records privacy-preserving usage metadata, and emits one Vetch event per model `generate` or consumed model `stream` call. Multi-step `generateText` tool loops produce one event per internal model step.

This package lives in the Vetch repo and follows the Vetch release train, but it is distributed as an npm package because Vercel AI SDK applications run in the JavaScript ecosystem and often in Edge/serverless runtimes.

```ts
import { gateway, generateText } from "ai";
import { createFetchEmitter, withVetch } from "@prismatic-labs/vetch-ai-sdk";

const model = withVetch(gateway("openai/gpt-4.1-mini"), {
  emitter: createFetchEmitter({ endpoint: "https://example.com/vetch/events" }),
});

await generateText({
  model,
  prompt: "Say hello in one sentence.",
});
```

## What This Provides

- **Vetch schema v2 events** compatible with Python Vetch tooling (field names and nested usage)
- **Usage, cache, reasoning, and tool telemetry** from AI SDK 6 (`LanguageModelV3`) and AI SDK 7 (`LanguageModelV4`) responses and stream `finish` parts. A call AI SDK 7 reports as `interrupted` is recorded as incomplete, with the warning `output_interrupted_partial`
- **Local estimates** for energy, carbon, water, cost, cache savings, uncertainty bounds, tiers, and tracking quality using bundled Vetch registries
- **Python-aligned and app-protocol advisories** (stall/cache/error/stream/reasoning/truncation plus tool/protocol workflow signals)
- **Edge-compatible emission** - no filesystem I/O on Edge; `loadLocalCalibration` is dynamically imported on Node only; fail-open by default; optional `waitUntil` for serverless

## Install

**npm:**

```bash
npm install @prismatic-labs/vetch-ai-sdk ai @ai-sdk/openai
```

**Monorepo path (before or without npm):**

```bash
cd packages/vetch-ai-sdk && npm ci && npm run build
npm install /absolute/path/to/vetch/packages/vetch-ai-sdk
```

Publish: [`docs/NPM_PUBLISH.md`](../../docs/NPM_PUBLISH.md). Next.js reference: [`examples/nextjs-app-router`](examples/nextjs-app-router/README.md).

`enrichVetchEvent` auto-loads Tier-0 coefficients from `~/.vetch/calibrations/` on Node.js (not Edge). Pass `energyOverride` explicitly on Edge or when you need custom coefficients. Pass `wueOverride` in liters per kWh when you have a facility-specific WUE; include `wueBoundary` and `waterAccountingKind` to make that estimate eligible for aggregation or comparison. Otherwise water remains `null` unless the hosting provider has a sourced registry entry.

## Current Limits

This package is a Vercel AI SDK adapter that shares Python Vetch's event schema,
registry and method. It is not a JavaScript copy of the Python SDK. The two are
released together under one version number, and CI checks that their registries
match (`python scripts/sync_ai_sdk_registries.py`).

| | Python (`vetch`) | JS (`@prismatic-labs/vetch-ai-sdk`) |
|---|---|---|
| How calls are observed | Hooks on the OpenAI, Anthropic, Google GenAI, Vertex AI, Azure OpenAI and Ollama SDKs; LangChain and LlamaIndex handlers; `wrap()` and `record_usage()` | Vercel AI SDK 6 and 7 middleware (`withVetch`, `createVetchMiddleware`) |
| Cost, energy, carbon, water | Yes | Yes, from the same registry |
| Live grid data | Electricity Maps with an API key, refreshed in the background | No. Annual averages from `global_averages.json`, with `signal_quality: "blind"` when a region is given and `"unknown"` without one |
| Local history and `vetch audit` | Yes (`configure_storage()`) | No. Send events to a collector with `createFetchEmitter` or a custom emitter |
| Advisories | Session advisories (STALL, ZOMBIE, CTX, RAG and others) | Per-call and session advisories, including application-protocol ones (PROTO, TOOL-SPIN, TOOL-TREADMILL) |
| Stopping or rerouting a stalled loop | Yes (`set_stall_action`) | No. Advisories and callbacks only |
| OpenTelemetry export | Yes | No |
| Local GPU calibration (Tier 0) | Creates and uses it (`vetch calibrate`) | Uses it on Node.js, not on Edge |
| CLI and MCP server | Yes | No |

Without a configured emitter (the default is `noopEmitter`), events go nowhere.
Delivery runs in the background and fails open, so on Edge and serverless
platforms pass `waitUntil`, or set `emissionMode: "await"`, or the function may
end before the event is sent.

## Why this belongs in the AI SDK layer

Provider wrappers can see provider responses, but they usually cannot see the application protocol. AI SDK middleware can also observe request-level metadata from `providerOptions`, which means an app can tell Vetch when a workflow expected tool progress, retrieval progress, or a terminal tool call.

That closes a gap: calls can spend plenty of output tokens while failing to make protocol progress, yet look normal from a raw provider response alone.

## API

```ts
const model = withVetch(model, {
  tags: { app: "docs-agent" },
  attribution: { sessionId: "request-123" },
  region: "US-CA",
  protocol: { expectedToolUse: true },
  emitter: async (event) => sendToYourCollector(event),
  failOpen: true,
  onAdvisory: (advisories, event) => console.warn(advisories, event.event_id),
});
```

Per-request metadata can be passed through AI SDK `providerOptions`:

```ts
await generateText({
  model,
  prompt,
  providerOptions: {
    vetch: {
      tags: { route: "retrieval" },
      attribution: {
        sessionId: "request-123",
        traceId: "trace-abc",
      },
      protocol: {
        expectedToolUse: true,
        stepCount: 3,
      },
    },
  },
});
```

## Advisories

- `TRUNC-001`: one generation ended at the token limit. (In Python, half of a window of calls.)
- `EMPTY-001`: provider reported output tokens but app-visible output was empty.
- `BABBLE-001`: high decode volume in one call. (In Python, the average over a window of calls.)
- `TOOL-SPIN-001`: many tool calls in a single response.
- `PROTO-001`: app expected tool progress, but recent calls spent output tokens without valid tool calls.
- `VOID-001`: app reported repeated invalid tool calls.
- `TOOL-TREADMILL-001`: app reported repeated tool failures.
- `STRUCT-REPAIR-001`: app reported repeated schema or JSON repair attempts.
- `POSTDONE-DECODE-001`: app reported that calls continued after terminal progress.
- `EXPECTED-LENGTH-001`: a short, JSON, or tool-oriented step produced a long decode.
- `ERROR-001`: repeated model-call errors in a rolling window.
- `STREAM-001`: repeated incomplete or cancelled streams.
- `REASONING-001`: reasoning-capable models returning no reasoning-token telemetry.
- `STALL-001`: more than 10 calls, at least 80% of the last 20 with 5 or fewer generated tokens (reasoning included), and at least half with the same input length. Same rule as Python.
- `CACHE-001`, `CACHE-002`: rolling session advisories for cache opportunities.
- `BUDGET-001`: configured per-request budget threshold exceeded (`budget_exceeded: true`).

Rolling advisories (STALL, CACHE, ERROR, STREAM, REASONING, PROTO-001) require `attribution.sessionId`. Without it, only **per-call** advisories run so unrelated traffic cannot share one rolling window. Reuse one `withVetch` model across requests when each call sets `sessionId`.

## Model coverage and self-hosted cost

Every event carries `model_match`, recording how the model name resolved against the bundled registry: `exact`, `alias` (curated dated/`-latest`/`-preview` equivalence), `prefix` (algorithmic shorten), `family` (conservative same-family proxy), or `fallback` (unknown). Matching is case-insensitive. `prefix` and `family` are proxies, so their `energy_tier` is floored to 3 (order-of-magnitude) and their cost is `null` unless only a date or a suffix such as `-latest` was dropped. A current-gen model the registry hasn't caught up to is flagged low-confidence rather than presented as exact. This mirrors the Python SDK.

Cost is routed by the endpoint, so a non-OpenAI endpoint is never billed OpenAI's per-token rates. Vetch classifies the model's `baseURL`:

- **Official OpenAI / Azure** → list pricing (`billing_tier: "list"`).
- **Self-hosted / Ollama** (loopback, RFC-1918 private hosts, `:11434`, `OLLAMA_HOST`, or `VETCH_SELF_HOSTED=true`) → `estimated_cost_usd: 0`, `billing_tier: "self-hosted"` (you pay for hardware, captured as energy).
- **Other OpenAI-compatible hosts** (vLLM/TGI on a public host, OpenRouter, Together, …) → `estimated_cost_usd: null`, `billing_tier: "unknown"` (energy is still estimated from the model registry).

A non-OpenAI AI-SDK provider (Google, Anthropic) is not reclassified from its `baseURL` alone, so its pricing is preserved. Use `providerOverride` to force a label.

## Streaming behavior

- Events emit **once** when a stream is consumed to completion (`TransformStream.flush`), including full usage from the v6 `finish` part (cache, reasoning, and text totals).
- If the consumer **cancels** the stream (`reader.cancel()`), a **partial** event emits once via the transform `cancel` hook with `complete: false` and a `stream_cancelled_partial` warning.
- Visible output counts **text deltas only**; reasoning and tool payloads are not counted as visible assistant output.

## Privacy and reliability

- No SQLite or local filesystem storage, so the adapter can run in Edge runtimes.
- No prompt, response text, tool arguments, or plaintext provider error messages are stored. It counts visible characters and tool events only.
- Treat tags and attribution as metadata: pass non-sensitive values, or hash user/session identifiers before sending them.
- `VETCH_DISABLED=true` or `VETCH_ENABLED=false` disables the middleware where `process.env` is available. You can also pass `disabled: true`.
- `VETCH_BUDGET_COST_USD`, `VETCH_BUDGET_ENERGY_WH`, and `VETCH_BUDGET_CARBON_G` set per-call budget thresholds (Node). Use `onBudgetExceeded` for warn-only callbacks.
- `VETCH_EASTER_EGGS=true` or `easterEggs: true` opts in to release Easter eggs; they are off by default.
- Ollama OpenAI-compat endpoints (`localhost:11434`, `OLLAMA_HOST`) are labeled `provider: ollama` so Tier-0 calibrations match Python. Override with `providerOverride` or `providerOptions.vetch.providerOverride`.
- Middleware telemetry fails open silently by default, so Vetch should not break or clutter a successful model call if an emitter fails. Use `debug: true` or `onEmitterError` while developing.
- Emission runs in the background by default with a timeout. Use `emissionMode: "await"` when tests or local scripts need deterministic delivery, or pass `waitUntil` in Edge/serverless runtimes.
