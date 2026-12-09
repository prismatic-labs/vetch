# The three layers

Vetch is moving to three layers.

- **Measurement** turns a call into a finished event. It does not change the call.
- **Diagnosis** reads events and raises flags: stats, advisories, budget alerts, and the audit report. It does not change a call either.
- **Intervention** is the only code allowed to stop or change a call. Today that is `src/vetch/_stall.py`.

Everything else is **shared**: config, the event shape, exceptions, reference data, and the entrypoints that wire the layers together.

The import rule:

- Measurement may import shared code and other measurement modules. It may not import diagnosis or intervention.
- Diagnosis may import measurement and shared code. It may not import intervention.
- Intervention may import the other layers. It has to see the session it might stop.
- Shared modules other than the entrypoints may import only shared and measurement code. The entrypoints are `src/vetch/__init__.py`, `src/vetch/cli.py`, and `src/vetch/mcp/`. They may import any layer, because their job is to offer all three.

`tests/test_layers.py` fails on any import outside this rule that it does not list, and on any listed import that is no longer in the source.

## Measurement

These modules produce the event, or produce a number the event carries. The calibration programs and the grid client never see a live SDK call. They are here because their output is the energy or the carbon on that event.

| Module | Why |
| --- | --- |
| `src/vetch/_instrumentation.py` | Installs the hooks that observe a call, whatever order the host imports its SDKs. |
| `src/vetch/_streams.py` | Counts a stream as the chunks pass through, and does not keep the text. |
| `src/vetch/calculation.py` | Turns token counts into the energy, carbon, and cost fields on the event. |
| `src/vetch/calibrate.py` | Measures local GPU energy into a record the calculator can load for an event. |
| `src/vetch/calibrate_cuda.py` | Runs that measurement on NVIDIA hardware. |
| `src/vetch/calibrate_metal.py` | Runs that measurement on Apple Silicon. |
| `src/vetch/calibrate_v2.py` | Fits a calibration run into the coefficient model the event uses. |
| `src/vetch/calibrate_validate.py` | Checks a calibration record before the calculator will trust it. |
| `src/vetch/calibration_invariants.py` | The consistency checks that validator applies to a record. |
| `src/vetch/calibration_store.py` | Stores a calibration record where the calculator looks it up. |
| `src/vetch/capabilities.py` | Records which tools a call offered and used, as fields on the event. |
| `src/vetch/community_calibrations.py` | Ships published calibration records the calculator can apply. |
| `src/vetch/context.py` | Holds the in-flight call until its event is emitted. |
| `src/vetch/emitter.py` | Sends the finished event to the configured output. |
| `src/vetch/exporters/__init__.py` | Marks the exporter package. |
| `src/vetch/exporters/opentelemetry.py` | Writes the finished event out as an OpenTelemetry span. |
| `src/vetch/integrations/__init__.py` | Marks the framework-hook package. |
| `src/vetch/integrations/_langchain_base.py` | Finds LangChain's callback base class when that package is installed. |
| `src/vetch/integrations/langchain.py` | Turns a LangChain callback into the same event a direct call gets. |
| `src/vetch/integrations/llamaindex.py` | Turns a LlamaIndex callback into the same event a direct call gets. |
| `src/vetch/otel.py` | Attaches the finished event to an OpenTelemetry span or an OTLP export. |
| `src/vetch/providers/__init__.py` | Marks the SDK-hook package. |
| `src/vetch/providers/_google_usage.py` | Reads Gemini usage metadata into the event's usage block. |
| `src/vetch/providers/anthropic.py` | Meters an Anthropic messages call onto an event. |
| `src/vetch/providers/azure_openai.py` | Meters an Azure OpenAI call by reusing the OpenAI hook. |
| `src/vetch/providers/genai.py` | Meters a Google GenAI call onto an event. |
| `src/vetch/providers/ollama.py` | Meters an Ollama chat or generate call onto an event. |
| `src/vetch/providers/openai.py` | Meters an OpenAI chat or responses call onto an event. |
| `src/vetch/providers/vertexai.py` | Meters a Vertex generateContent call onto an event. |
| `src/vetch/proxy.py` | Forwards a patched method so metering can see the call without replacing its behaviour. |
| `src/vetch/sensing/__init__.py` | Re-exports the grid reading the event's carbon number uses. |
| `src/vetch/sensing/cache.py` | Remembers a grid reading on disk so later events in the process agree. |
| `src/vetch/sensing/grid.py` | Fetches the grid intensity that becomes the event's carbon. |
| `src/vetch/sensing/memory_cache.py` | Remembers a grid reading in the process for the same reason. |
| `src/vetch/session.py` | Groups the calls in one scope and emits the session event. |
| `src/vetch/tools/calibration.py` | Derives per-token coefficients from a published aggregate measurement. |
| `src/vetch/wrapper.py` | Builds one finished event from a wrapped call and emits it. |

## Diagnosis

These modules read events, or the counters folded from events, and raise a flag or a report.

| Module | Why |
| --- | --- |
| `src/vetch/advisory.py` | Reads session stats and raises the inefficiency flags. |
| `src/vetch/audit_report.py` | Reads stored events and writes the waste report. |
| `src/vetch/budget.py` | Compares an event with a budget and warns. The call still runs. |
| `src/vetch/ci.py` | Sums the process's events and prints that summary at exit. |
| `src/vetch/stats.py` | Folds events into the counters the advisories read. |

## Intervention

| Module | Why |
| --- | --- |
| `src/vetch/_stall.py` | The only module that may refuse a call or replace its model. |

## Shared

| Module | Why |
| --- | --- |
| `src/vetch/__init__.py` | Public entry. It re-exports all three layers and does not implement one. |
| `src/vetch/_security.py` | Strips secrets from URLs and tracebacks before anything is logged. |
| `src/vetch/cli.py` | Command entry. It calls measurement and diagnosis to print an answer. |
| `src/vetch/compat.py` | Reports which SDK versions and foreign patches are present. |
| `src/vetch/config.py` | Process-wide settings, including the stall action and the advisory thresholds. |
| `src/vetch/data/__init__.py` | Marks the bundled data directory. |
| `src/vetch/exceptions.py` | Error types. `StallDetected` lives here; intervention is what raises it. |
| `src/vetch/health.py` | Reports whether the exporter and the counters are up. |
| `src/vetch/mcp/__init__.py` | Marks the MCP package. |
| `src/vetch/mcp/__main__.py` | Starts the MCP server. |
| `src/vetch/mcp/resources.py` | Serves registry and version data over MCP. |
| `src/vetch/mcp/server.py` | Speaks MCP and dispatches to the tools. |
| `src/vetch/mcp/tools.py` | Answers MCP questions from stats, budgets, and the calculator. |
| `src/vetch/registry/__init__.py` | Marks the energy, price, and alias data. |
| `src/vetch/registry/document.py` | Checks an energy, price, or alias document before it is used. |
| `src/vetch/registry/files.py` | Loads those files from a directory you name with `VETCH_REGISTRY_PATH`. |
| `src/vetch/schema.py` | The event shape. Measurement fills it and diagnosis reads it. |
| `src/vetch/storage.py` | Stores events and intervention rows for the other layers to read back. |
| `src/vetch/tools/__init__.py` | Package marker. The two tools under it are classified on their own. |
| `src/vetch/tools/audit.py` | Lints the registry files for broken aliases and inconsistent rows. |
| `src/vetch/training.py` | Published training-emission figures a comparison can quote. |
