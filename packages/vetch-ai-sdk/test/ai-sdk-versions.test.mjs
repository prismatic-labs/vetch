import { generateText, streamText } from "ai";
import * as aiTest from "ai/test";
import { describe, expect, it } from "vitest";

import { createStreamObservation, observeStreamPart } from "../dist/event.js";
import { withVetch } from "../dist/index.js";

// Runs on AI SDK 6 and 7 (CI installs each). AI SDK 7 adds the "interrupted"
// finish reason and "ping" stream parts.
const MockLanguageModel = aiTest.MockLanguageModelV4 ?? aiTest.MockLanguageModelV3;
const { simulateReadableStream } = aiTest;

const usage = {
  inputTokens: { total: 10, noCache: 10, cacheRead: 0, cacheWrite: 0 },
  outputTokens: { total: 2, text: 2, reasoning: 0 },
};

function capture() {
  const events = [];
  return { events, emitter: (event) => events.push(event) };
}

describe("an interrupted call", () => {
  it("is recorded as incomplete when generating", async () => {
    const { events, emitter } = capture();
    const model = new MockLanguageModel({
      doGenerate: async () => ({
        content: [{ type: "text", text: "Hal" }],
        finishReason: { unified: "interrupted", raw: undefined },
        usage,
        warnings: [],
      }),
    });
    await generateText({ model: withVetch(model, { emitter, emissionMode: "await" }), prompt: "hi" });
    expect(events).toHaveLength(1);
    expect(events[0].complete).toBe(false);
    expect(events[0].finish_reason).toBe("interrupted");
    expect(events[0].vetch_warnings).toContain("output_interrupted_partial");
  });

  it("is recorded as incomplete when streaming", async () => {
    const { events, emitter } = capture();
    const model = new MockLanguageModel({
      doStream: async () => ({
        stream: simulateReadableStream({
          chunks: [
            { type: "text-start", id: "t" },
            { type: "text-delta", id: "t", delta: "Hal" },
            { type: "text-end", id: "t" },
            { type: "finish", finishReason: { unified: "interrupted", raw: undefined }, usage },
          ],
        }),
      }),
    });
    const result = streamText({ model: withVetch(model, { emitter, emissionMode: "await" }), prompt: "hi" });
    await result.consumeStream();
    expect(events).toHaveLength(1);
    expect(events[0].complete).toBe(false);
    expect(events[0].visible_output_chars).toBe(3);
    expect(events[0].vetch_warnings).toContain("output_interrupted_partial");
    expect(events[0].vetch_warnings).not.toContain("stream_incomplete_no_finish");
  });
});

describe("a ping part", () => {
  it("counts no output and does not end the stream", () => {
    const observation = createStreamObservation();
    observeStreamPart({ type: "ping" }, observation);
    expect(observation.visibleOutputChars).toBe(0);
    expect(observation.finished).not.toBe(true);
  });
});
