// Compiles a small app against the built types with whichever AI SDK is installed
// (CI runs it on AI SDK 6 and 7). Type checking only; nothing here runs.
import { generateText, streamText, wrapLanguageModel } from "ai";
import {
  createVetchMiddleware,
  withVetch,
  type VetchLanguageModel,
  type VetchWrappedModel,
} from "@prismatic-labs/vetch-ai-sdk";

// The model type the installed AI SDK's providers return: V3 on AI SDK 6, V4 on 7.
declare const model: ReturnType<typeof wrapLanguageModel>;

const wrapped: VetchWrappedModel = withVetch(model, { tags: { team: "search" } });
const viaMiddleware = wrapLanguageModel({ model, middleware: createVetchMiddleware() });
const stacked = wrapLanguageModel({ model, middleware: [createVetchMiddleware()] });
const accepted: VetchLanguageModel = model;

void generateText({ model: wrapped, prompt: "hi" });
void streamText({ model: viaMiddleware, prompt: "hi" });
void generateText({ model: withVetch(stacked), prompt: "hi" });
void accepted;

// If the declarations ever resolved to `any`, these would compile and the check would fail.
// @ts-expect-error a model id string is not a model object
withVetch("openai/gpt-5");
// @ts-expect-error the wrapped model has the installed AI SDK's own version
const wrongVersion: { specificationVersion: "v1" } = wrapped;
void wrongVersion;
