# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Removed

- Remote registry updates. `VETCH_REGISTRY_REMOTE`, `VETCH_REGISTRY_URL`, `VETCH_REGISTRY_REFRESH_HOURS`, and `vetch registry freeze` are gone. Prices and energy ship with each release. `VETCH_REGISTRY_PATH` still loads your own energy, pricing, and alias files. A file that does not match the bundled shape is ignored, and the bundled registry is used instead.
- A `.vetch` directory in the working directory no longer supplies energy, pricing, or alias data. When one of those files is present, Vetch warns once and keeps the bundled registry, or the files in `VETCH_REGISTRY_PATH`.

## [0.13.3] - 2026-12-08

### Added: shutdown dates for Anthropic models and older OpenAI and Gemini models

- **Four Claude models were retired without a warning in Vetch:**
  claude-sonnet-4-5 (30 November 2026), claude-opus-4-1 (5 August 2026), and
  claude-opus-4 and claude-sonnet-4 (15 June 2026). Anthropic does not answer a
  retired model with another one, its requests fail, so their events now say the
  model was shut down and that the cost uses its last published price.
  **claude-opus-4-5 retires on 22 January 2027**, and its events say so until
  then. These are the dates of Anthropic's own API: Amazon Bedrock and Google
  Cloud set their own, and claude-sonnet-4-5 still runs on Bedrock as a
  deprecated model.
- **Rows that only said "no longer on its provider's pricing page" now carry
  the shutdown date from the provider's deprecations page:** the Claude 3, 3.5
  and 3.7 models, gpt-4, gpt-4-turbo, gpt-4.1-nano, gpt-4.5 (published as
  gpt-4.5-preview), gpt-3.5-turbo, o1, o1-mini, o1-pro, o3-mini, o4-mini and
  gemini-2.0-flash. Each row keeps its last price, so stored events and
  `record_usage` for past calls still get a cost. gemini-1.5-pro,
  gemini-1.5-flash and the two DeepSeek rows are not on their provider's
  deprecations page and keep the earlier note.
- **Google answers gemini-3.5-flash with gemini-3.6-flash but does not say at
  whose rates.** Vetch keeps gemini-3.5-flash's last published price, and each
  event says which model answers and that the rates are not published. A
  pricing row says this with `answered_by` (and the page in `lifecycle_source`),
  and the calculator's model list shows it.

### Deprecated

- **`vetch.calculation.get_default_pue`** has said "deprecated" in its docstring
  for a while; it now warns, and it goes in 0.14. Use `get_provider_pue`.

### Removed

- **`scripts/migrate_calibration_records_v1_to_v2.py`.** Vetch reads v1
  calibration records as they are, and nothing used the script.
- **An unused list of "popular" models** in the calculator page's script.

## [0.13.2] - 2026-12-08

### Fixed: calls to retired Gemini models were priced as the old model

- **Google has answered gemini-2.5-pro and gemini-2.5-flash with other models
  since 1 December.** Calls to them still succeed, and Google bills them at the
  rates of gemini-3.8-flash and gemini-3.5-flash-lite. Wherever Vetch knew only
  the name you asked for (Vertex AI, `record_usage`, the AI SDK package, and
  google-genai when the response did not name the model that answered), it kept
  pricing them as the old models: a typical gemini-2.5-pro call came out 2.4
  times too high at December's rates, and a long prompt 3.3 times.
- **A pricing row can now say when its provider shuts the model down**
  (`shutdown_on`, with the page that announces it in `lifecycle_source`) and
  which model answers after that (`routes_to`). From that date Vetch estimates
  the call as the model that answers, price and energy both. The event keeps
  the model name you asked for, with a warning that names the model that
  answered. The Python package, the AI SDK package and the web calculator all
  do this, and the calculator's model list shows each shutdown date.

### Added: warnings for announced shutdowns

- **gpt-5, gpt-5-mini, gpt-5-nano, gpt-5-pro, o3 and o3-pro shut down on 11
  December 2026**, and gpt-5.1 and gpt-5.4-nano on 1 April 2027 (OpenAI's
  deprecations page). **gemini-4-argon shuts down on 15 December 2026**, after
  which Google answers it with gemini-4-carbon at the same price. Every event
  for these models says so before the date. After it, a model with no successor
  keeps its last published price and the warning says that instead.
- `scripts/check_registry_freshness.py` checks the new fields: a shutdown date
  written YYYY-MM-DD with an https source, and a successor that has its own
  pricing and energy rows and is not rerouted itself.

### Changed: wording that claimed more than Vetch knows

- **RAG-001 is now "Long Inputs for Short Outputs".** It fires on a high
  input:output ratio, and Vetch sees token counts only, so it cannot tell
  whether the context came from retrieval. The code stays `RAG-001`.
- **Audit reports label each finding's "Signal strength"**, which is what the
  old "Confidence" label meant. The JSON field is still `confidence`.
- **QUICKSTART-LOCAL said Vetch "measures your actual local energy
  consumption".** Vetch estimates it. A calibration fits per-token rates to your
  own hardware's readings: the card's energy counter on an NVIDIA GPU, or
  Apple's own power estimates on Apple Silicon. The page now says so.
- **The methodology said Tier 0 calibration works on AMD GPUs through
  rocm-smi.** Nothing in Vetch reads rocm-smi, so that claim is gone: Tier 0
  needs an NVIDIA GPU or Apple Silicon.
- **docs/audit-report.md said the full audit report was planned.** It now lists
  what `vetch audit` prints today and marks which planned sections are partly
  built.
- **The README says what else Vetch is:** LLM observability that never stores a
  prompt, exported to the tracing backend you already use. It also says that the
  stall actions do not reach calls made through the native `ollama` package yet.
- **The OpenTelemetry guide installs `vetch[otel]`**, which already bundles the
  SDK and the OTLP exporter that the guide listed by hand.

### Removed

- **One script copies the registry into the AI SDK package:**
  `scripts/sync_ai_sdk_registries.py` checks, and with `--fix` it copies.
  `scripts/sync_js_registry.py` is gone. It skipped `model_capabilities.json`,
  although CI's check told you to fix that file with it.
- **Seven functions that nothing called:** an older copy of tag redaction, the
  tag allowlist and cardinality tracking in `vetch.config` (`redact_tags`,
  `filter_tags_by_allowlist`, `check_tag_cardinality`), two unused Vertex AI
  wrappers and two private helpers. The tag settings work as before: the code
  that applies them is `process_tags_single_pass`.

### Release process

- **Every release gets a GitHub release page**, with the version's CHANGELOG
  section as its notes. CI creates it once PyPI or npm has the version
  (`scripts/release_notes.py`). The pages for 0.12.0, 0.13.0 and 0.13.1, which
  were never made, were added on 7 December 2026.
- **`scripts/preflight.py` runs CI's jobs on your machine before a release.** It
  reads the commit's own workflow and runs each job the way CI does: in a fresh
  clone of the commit, a fresh environment for the job's Python version, an
  empty home directory with no downloaded files or API keys, and `CI=true`.
  Replayed on the commits behind the last two failed release runs, it fails on
  the same tests CI did. The `dev` extra adds PyYAML, which it needs.

## [0.13.1] - 2026-12-06

### Fixed: figures that looked complete but were not

- **A broken grid reading gave zero carbon.** A grid intensity that is not a
  number (NaN) became 0 gCO2e/kWh, so the call looked carbon-free; infinity became
  2,000. Both now give unknown carbon with a warning on the event, and a bad value
  from Electricity Maps or the cache file falls back to the annual average. A
  finite reading above 2,000 gCO2e/kWh is still capped, and the event says so.
- **Calls without a carbon figure were added as zero.** Session, `wrap()`, stats,
  storage, `vetch report`, the audit, the CI summary and the MCP tools now leave
  them out of the carbon total and count them (`carbon_unknown_calls`,
  `carbon_unknown_requests`), as they already did for calls without a price.
- **Storage could lose events while the flush said it was done.** A failed batch
  was logged at debug level and marked as written. Vetch now rolls the batch
  back, retries once when the database is busy, warns the first time each kind of
  loss happens, and records the counts in the database at the next successful
  write. `vetch.flush_storage()` returns them (`StorageFlushResult`), and
  `vetch audit` and `vetch report` say how many calls in the period were never
  saved.
- **Batch calls were discounted twice** when the model name contained "batch" and
  the provider also reported the batch tier. The reported tier now wins.
- **Gemini 3.6 and 3.8 Flash were priced at the 2027 rate.** Pricing rows can now
  carry dated `price_periods`, and these two charge the introductory $0.75/$3.75
  per million tokens through 31 December 2026 and $1.50/$7.50 from 1 January 2027,
  by the date of the call. The JS package and the calculator page choose the same
  price. A Vertex AI call priced from a Gemini Developer API row carries a warning.
- **The MCP compare tool named a greenest model from guesses.** It now names one
  only when every model's energy is measured or benchmark-derived (tiers 0 to 2),
  and says why when it can't.
- **JS package:** cached input on a model with no published cached price was
  charged at a 90% discount. It is now charged at the full input rate with a
  warning, as in Python.
- **The test suite posted events to example.com.** One test left an HTTP exporter
  attached for the rest of the run. Tests now cannot reach the network.
- **OpenTelemetry exported unknown carbon and energy as 0**, and the LangChain and
  LlamaIndex handlers added a missing cost or carbon figure as zero. Spans now
  leave an unknown figure off, and the handlers count `unpriced_calls` and
  `carbon_unknown_calls` and average cost over the calls with a price.
- **`uninstrument()` after `wrap()` alone** returned `True` and left the SDK
  hooks, the import hook and the thread-pool wrapper in place. It now removes
  them however they were installed.
- **Open-weight models were priced at $0.** The Llama, Mixtral and Gemma rows
  carried a $0 list price, so a Llama call was reported as free on AWS, where
  Bedrock charges for it. Their cost is now blank unless the call is self-hosted
  (then $0), and the warning says why. The calculator page shows "no list price".
- **gpt-5.4 and gpt-5.4-pro had no long-context price.** Above 272K input tokens
  OpenAI charges twice the input price and one and a half times the output
  price; Vetch charged the short-context rate.

### Changed

- **The CI summary is opt-in.** Vetch used to print it to stdout in any job with
  `CI=true` or `GITHUB_ACTIONS=true`, which can break a job that reads its own
  output. Set `VETCH_CI_SUMMARY=1` to get it.

- **Live grid data never delays a call.** With `ELECTRICITY_MAPS_API_KEY` set and
  an empty cache, the lookup ran inside the LLM call, for up to 1.5 seconds.
  Calls now use the cached or annual value at once and refresh it on a background
  thread, one lookup per region at a time. An event keeps the value it was
  computed with. `vetch estimate`, `vetch compare` and the MCP tools still wait
  for the live value.
- **"Input similarity" is now "repeated input length"**, which is what it
  measures: the share of recent calls with the same input token count. It does
  not compare content. `stats.summary()` reports `recent_repeated_input_length`;
  `recent_input_similarity` is the same value under its old name and will be
  removed in a later release. The ZOMBIE-001 threshold key is
  `repeated_input_length`, and `input_similarity` still works. JS advisory
  evidence gains `repeatedInputLength`.

- **Grid averages are Ember's figures for 2025** (lifecycle gCO2e per kWh
  generated, CC BY 4.0), in place of round numbers from January 2024 with no
  stated source. Every value names its area and year, and
  `scripts/build_grid_averages.py` rebuilds the file. The world average moves
  from 436 to 459 gCO2e/kWh, and some regions move a lot: the Netherlands from
  410 to 254, Oregon from 120 to 200, and Montréal from 40 to 192, the national
  figure, because Ember has no provincial data (this overstates Québec's mostly
  hydro grid; see docs/region-config.md).
- **Every price is dated and sourced.** Each row says when its price was checked
  against the provider's page (`as_of`), or since when the provider no longer
  lists it (`unlisted_since`), and gives that page's URL (`source`). Every Gemini
  row also says which billing surface its price is for (`billing_route`), so a
  Vertex AI call priced from a Gemini API row carries a warning. All 61 listed
  prices were checked on 2026-12-06 or the day before. The 25 rows for models
  no longer listed, including Gemini 2.5 Flash and 3.5 Flash, keep their last
  published price, and each call to one carries a warning. CI fails a row
  without a date or a source.

### Added

- **AI SDK 7.** `@prismatic-labs/vetch-ai-sdk` accepts `ai` 6 or 7. Its types now
  come from the installed `ai`, so `withVetch` and `createVetchMiddleware` compile
  with AI SDK 7's `LanguageModelV4` models and are unchanged on AI SDK 6. A call
  AI SDK 7 reports as `interrupted` (the provider's stream ended early) is recorded
  as incomplete, with the warning `output_interrupted_partial`. CI runs the JS tests
  and a TypeScript compile check on both versions. The package no longer lists
  `@ai-sdk/provider` as a peer, because nothing in it imports that package.

- **`estimated_facility_energy_wh`** on every event, in Python and JS: the IT
  energy in `estimated_energy_wh` times the PUE, so cooling and power losses are
  included. It is null when either is unknown.

### Release process

- **PyPI releases use Trusted Publishing.** The release job authenticates to PyPI
  through GitHub's OIDC token instead of a stored API token, and each upload
  carries signed attestations of where it was built, as npm releases already do.

### Documentation

- The Quickstart installs `vetch[openai]`, which its example needs, and says to
  set `OPENAI_API_KEY`. A test now checks that the install line matches the
  example.
- The sample `vetch audit` output in the Quickstart and the audit guide was made
  up. It is now real output.
- The privacy wording said Vetch "never reads" prompts or completions. It now
  says what happens: Vetch never stores or sends prompt or response text, and
  counts the characters of each response to estimate usage and spot empty
  answers.
- How Vetch changes the process (SDK methods, an import hook, thread pools), how
  `uninstrument()` undoes it, how to carry a session into a thread you start
  yourself, and that the stall action does not yet stop Ollama calls.
- What each energy and carbon figure covers, and that `embodied_carbon_g` is
  experimental and in no total.
- The JS package README replaces stale version notes with a Python and JS
  comparison.

## [0.13.0] - 2026-12-05

### Removed

- **Python 3.9**, which reached end of life in October 2025. Vetch needs Python
  3.10 or newer. On 3.9, pip keeps installing 0.12.0.

### Fixed: following the docs recorded nothing

`tests/test_first_use.py` now runs the README and Quickstart snippets as written,
in a fresh process, against the real SDKs.

- **`openai` 3.x** (August 2026) was refused, so nothing was recorded. Vetch now
  records calls through any SDK version and warns once when a version is outside
  the tested range (`openai` 1.x to 3.x, `anthropic` 0.18 to 2.x, `google-genai` up
  to 3.x). `VETCH_FORCE_PATCH` is no longer needed. `vetch[openai]` no longer caps
  the version.
- **`wrap()` without `instrument()`** recorded no model, tokens or cost, for any
  client, since 0.1.1. It now works on its own.
- **Import order.** `instrument()` covered only clients created after it, from SDKs
  imported before it, and calling it again did not help. The Quickstart's first
  block recorded nothing. Vetch now hooks the SDKs' methods on their classes, so
  clients that already exist are covered, and an SDK imported later is hooked when
  it is imported. This also covers the module-level client
  (`openai.chat.completions.create`).
- **Vertex AI:** every `GenerativeModel` call raised `TypeError` once
  `instrument()` had run.
- **The README's headline example** never stopped a loop: the circuit breaker needs
  a `Session`, which the example now has.
- **`vetch audit`** reads local storage, which is off by default, and no guide said
  so. The README, Quickstart and audit guide now call `vetch.configure_storage()`,
  and `audit`, `report` and `savings` say how to turn it on when there is nothing
  to read.
- **The README's "hourly" budget** used the default per-request window.
- **Documented commands that do not exist:** `vetch compare --tokens` and
  `vetch registry lookup`. A test now parses every `vetch` command in the docs.
- **LangChain:** with `instrument()` or inside `wrap()`, a call through
  `VetchCallbackHandler` was recorded twice, by the SDK hook and by the handler.
  The handler now leaves calls that Vetch records itself, so each gets one event.
  Its own totals cover the calls only it can see.
- `instrument()` no longer imports every installed SDK. `import vetch` plus
  `instrument()` took about 670 ms with several SDKs installed, now about 40 ms.

### Fixed: crashes in the host application

Found by running the real OpenAI and Anthropic SDKs over a mock transport. CI had
only tested mocked clients.

- **OpenAI streaming.** Vetch asks for the final usage chunk, which has no
  `choices`, and passed it on, so `chunk.choices[0]` raised `IndexError`. The chunk
  is now hidden unless the caller asked for it. `stream_options=None` and
  `client.chat.completions.stream()` raised `AttributeError`, and the caller's
  `stream_options` dict was modified.
- **Async clients.** The SDKs decorate `create`, which hid that it is async.
  Streaming with `AsyncOpenAI` or `AsyncAnthropic` raised `TypeError`; other async
  calls were recorded as model `unknown` with no tokens and no cost.
- **tiktoken.** A stream crashed if the model wrote `<|endoftext|>` or another
  special token, or if the host could not download the tokenizer.
- **Wrapped streams** had no `close()` or `response`, and leaving `async with stream`
  early never closed the connection.
- **Anthropic, Vertex AI, Google GenAI, Ollama:** an error in Vetch's own metering
  reached the caller after a successful call.
- **`with_raw_response` with `stream=True`** returned an object without `parse()`.
- **`vetch.uninstrument()`** left existing Anthropic clients unusable, and repeated
  `instrument()` / `uninstrument()` could make new clients recurse forever (fixed for
  OpenAI in 0.10.0, now for every provider).

### Fixed: wrong or missing figures

- **Several calls in one `wrap()`** produced one event, for the last call. Each call
  now gets its own event.
- **Prices were borrowed from other models.** A model missing from the registry was
  billed at a neighbour's list price: GPT-6 Luna at 25 times its own, GPT-5.5 Pro at
  1/24. See "Changed" below.
- **Live grid data was fetched once and never refreshed**, and a value of any age
  was labelled `live` after a restart.
- **Cloud region names were sent to Electricity Maps**, which does not know them, so
  they never got live data. They are now translated to zones. Regions without an
  average of their own use their country's average, not the global one.
- **A failing grid API** added up to 4.8 seconds to every call. It now costs one
  timeout, then is left alone for five minutes.
- **Anthropic cache writes** carried no energy and did not count towards
  prompt-length price tiers. **OpenAI cache writes** were not read. The JS package
  charged cache writes twice.
- **`latency_ms` in `instrument()` mode** measured Vetch's own work (under 1 ms), not
  the call. In `wrap()` it measured the whole block.
- **Streams left with `break`** were not recorded. They are now, marked
  `complete: false`.
- **`STALL-001`, `RAG-001`, `EMPTY-001`** ignored OpenAI and Google reasoning tokens,
  so `stall_action="kill"` could stop an agent that thinks long and answers briefly.
- **JS `STALL-001`** fired on any five short answers. It now uses the Python rule.
- **The timezone guess** put London on Frankfurt's grid all year.
- **Budgets:** the early warning silenced the "exceeded" alert for a minute.
- **Not metered before:** Anthropic `messages.stream()` and `messages.parse()`, OpenAI
  `chat.completions.parse()`, and calls through `with_raw_response` or
  `with_streaming_response`.
- Anthropic streams that report usage more than once had their output tokens added
  up. The counts are cumulative.
- OpenAI streams did not separate reasoning tokens. The batch discount skipped the
  cache components. Video calls were not marked `multimodal`.
- A loop that swallows `StallDetected` exported the advisory once per refused call.

### Fixed: events lost on the way

- **`VETCH_ENDPOINT`:** a short script delivered 1 of its last 50 events, and a
  forked worker (gunicorn `--preload`, Celery) none. Queued events are now sent
  at exit, for up to 5 seconds, and a forked process starts its own sender. A fork
  at the wrong moment could also deadlock the child.
- **OTLP export** no longer sets the global tracer and meter providers, which took
  tracing over from the host application and made its own setup fail. Its worker
  also survives a fork.
- **Local storage** gives a forked process its own SQLite connection. `vetch
  report` over more than the 90 days of raw events read only the last 90; it now
  uses the daily totals, which also count calls with no known price.
- **"Quiet" mode** printed every event into the application's logs when it
  configured the root logger (`logging.basicConfig()`). Vetch's event logger no
  longer passes events on, and a reconfigure removes only its own handlers.
- **A UUID or number as a tag value** made the event impossible to write, and the
  call was then also missing from the session and its circuit breaker. Tag values
  are now text, and a failure to emit no longer stops the rest.
- **Calls from a `ThreadPoolExecutor`** inside a `Session` or `wrap()` belong to
  it. A plain `threading.Thread` still does not.
- **Session tags** now reach each event, as the docs said.

### Fixed: calls missed or mispriced

- **Gemini:** non-streaming calls were recorded as model `unknown` with no cost.
  Cached tokens (`cached_content_token_count`) are now read, for Vertex AI too.
- **Ollama:** streams recorded 0 tokens, `AsyncClient` was not metered, and neither
  were the module functions `ollama.chat()` and `ollama.generate()`.
- **Price modes:** OpenAI Flex and Fast (Priority), and Anthropic Batch, fast mode,
  US-only inference and web search fees, are applied when the provider reports
  them, from the multipliers on the providers' pricing pages. A mode with no
  published price for that model leaves the cost blank. New event fields:
  `service_tier` and `estimated_cost_tools_usd`.
- **Cached tokens on a model with no published cached price** were priced at an
  assumed 10% of input. They are now priced at the full input rate, an upper
  bound, with a warning.

### Fixed: integrations

- **LlamaIndex:** the handler raised `AttributeError` on every call, in every
  LlamaIndex version, because it did not inherit LlamaIndex's base class. It also
  no longer records zero tokens for a stream, reads Anthropic-style usage, and
  prices cached tokens.
- **LangChain:** cached tokens were billed at the full input price (2.3 to 2.8x
  too high in a cached agent loop).
- **MCP:** every resource failed with `'AnyUrl' object has no attribute
  'startswith'`. `vetch_session_stats` and `vetch_check_budget` reported the
  server's own empty process; they now read the application's stored calls and
  say so when there are none. The server reports Vetch's version, not the MCP
  SDK's.

### Changed: energy figures

- Claude 3.5 Sonnet, Claude 3.5 Haiku and Llama 3 70B now use the benchmark-derived
  figures in Jegham et al. v6 (Tier 1). The registry had them 6 to 28 times lower,
  outside its own uncertainty band. Claude 3.7 Sonnet is updated to v6.
- Every estimated (Tier 3) Claude row now takes the benchmark-derived values of its
  nearest sibling with a Jegham figure, so Claude energy figures rise several-fold.
  The Haiku proxies follow 3.5 Haiku, which the paper puts above 3.5 Sonnet.
- `vetch compare` shows each row's tier, and neither it nor the MCP
  `vetch_compare` names a greenest model across benchmark-derived and estimated
  figures.
  Small costs show their digits (`$0.00027`, not `$0.00`).
- registry/PROVENANCE.md said Jegham's figures exclude datacenter overhead. They
  include it; the registry has always divided it out.

### Changed

- **`estimated_cost_usd` is `None` when the price is not known**, with
  `billing_tier: "none"` and a warning. It used to be a neighbour's price, or 0.0 for
  an unknown model. Code that formats or compares it must handle `None`. Dated
  snapshots and `-latest` or `-preview` names keep their model's price.
- **`wrap()` emits one event per call**, so a block with several calls now produces
  several events. `ctx.event` is still the last one.

### Added

- `ctx.call_count`, `ctx.total_cost_usd`, `ctx.total_energy_wh`, `ctx.total_carbon_g`
  and `ctx.unpriced_calls` on `wrap()`.
- `unpriced_calls` on sessions, stats and budget details; `unpriced_requests` in
  stored usage and `vetch report`.
- `StallDetected.blocked_calls` and `Session.stall_blocked_calls`, with an error log at
  10, 100, 1,000... refused calls.
- 29 registry rows: current Claude, GPT-5.5 to 6.2 and Gemini models. Corrected
  `gemini-2.5-flash`. Sources and check date are in
  `src/vetch/registry/PROVENANCE.md`.
- CI runs the real provider SDKs at both ends of the supported range, and the test
  suite no longer writes to the developer's `~/.vetch`.
- `VETCH_OUTPUT=logging` sends events to the application's own logging setup.
  `VETCH_THREAD_CONTEXT=false` stops thread-pool work inside a `Session` or `wrap()`
  from belonging to it.
- Event fields `service_tier` and `estimated_cost_tools_usd`.

### Security

- Error messages and pre-filled issue links now redact current API key formats
  (`sk-proj-`, `sk-svcacct-`, `sk-ant-`, Google `AIza`, and others), not only the
  old `sk-` keys.

## [0.12.0] - 2026-09-08

### Added — calibration protocol v2

Adds per-coefficient identifiability to hardware calibration records.

- Schema 2 records carry `host` (infrastructure owner, site, tenancy, form
  factor, facility), `serving_config`, `measurement_conditions` (including
  `enforced_power_limit_w` in the storage key), `energy_basis` (marginal plus
  attributed at 20/50/80% utilisation), and `node_power`. Resolve identity is
  unchanged; two hosts or two power caps never overwrite each other.
  `identity.provider` stays `self-hosted` for local inference.
- Null coefficients mean "do not attribute on this axis". Partial energy
  overrides attach. v1 files in `~/.vetch/calibrations/` still resolve with
  clamp-to-zero semantics, behind a warning.
- Nested-model status: decode can be identified while input is null. Gemma 4
  31B fp8 input stays `not_identified` despite a positive v1 interval because
  the design lacks a prefill isolation arm. `residuals_structured` is a flag, not a
  whole-record reject. No 30% idle gate and no 2 second energy-counter floor.
- `vetch validate-calibration` runs on a laptop with no GPU. Published JSON
  Schema checks types/required fields; identifiability lives on the
  `calibrate` extra (NumPy).
- Protocol: `docs/calibration-protocol-v2.md`. `--batched` is already shipped;
  phase separation applies only at concurrency 1.
- Batch-1 H100 records migrated and re-fit offline. They stay hardware-local
  and are not copied into the community set.

### Fixed — calibration protocol v2 review

- Published coefficients now come from the published nested rung. Pairing an
  identified intercept with a through-origin slope double-counted per-request
  fixed cost.
- `vetch validate-calibration` treats `--batched` records as amortization
  points instead of failing nested OLS on a one-row table.
- `residuals_structured=true` is a misspecification flag in
  `aggregate_calibrations.py`, not a whole-record reject.
- Serving-path pin is recorded as requested-not-confirmed. Per-request
  `extra_body` keys are not a measured engine-start state; `prefix_caching`
  and `speculative_decoding` stay null unless confirmed.

### Changed — provenance-gated water estimates

- `estimated_water_l` is now `null` unless a registry-backed WUE or an explicit
  `wue_override` is present. Unsourced defaults (`DEFAULT_WUE` 1.8 and guessed
  OpenAI/Anthropic/provider coefficients) are removed. Google, AWS, and Azure
  keep sourced fleet or region figures with `tier`, `boundary`, `accounting`,
  and a `basis` citation; OpenAI and Anthropic do not publish facility WUE.
- Session stats distinguish "0 mL of water" from "water not available" via
  `water_attributed_calls` / `water_unattributed_calls`, and split incompatible
  definitions into `water_totals_ml_by_definition` instead of emitting or
  retaining a mixed scalar total.
- Python and TypeScript instrumentation accept explicit `wue_override` /
  `wueOverride` values. Overrides require boundary and accounting metadata for
  aggregation/comparison. Open-weight model names no longer imply a datacenter
  operator, and Bedrock regional lookups resolve through AWS registry keys.
- Methodology version bumped to 1.4.

### Changed — PUE attribution is provenance-tiered

PUE values now carry provenance for the infrastructure assumption behind their
application to a call.

- `pue_tier` gains tier 2: an operator-published PUE applied through an
  undisclosed-hosting assumption. OpenAI (Microsoft's Azure figure) and
  Anthropic (AWS's figure) move from tier 1 to tier 2 — neither vendor
  discloses where it serves. PUE *values* are unchanged.
- Open-weight model names (`llama-*`, `mixtral-*`, `gemma-*`) no longer imply a
  datacenter operator for PUE. A checkpoint name identifies a model, not a
  facility, and it can be served anywhere. Water already refused this
  inference; carbon now matches.
- `pue_source` states the assumption inline, so it travels with the number into
  events, dashboards, and OTLP spans. The CLI renders `PUE ~1.12` rather than
  `PUE 1.12` for anything above tier 1 (existing behaviour, newly reached).
- `DEFAULT_PUE` is retained and documented: a default is permitted only where
  the published spread keeps a wrong pick inside the metric's stated
  uncertainty (PUE spans 1.09–1.27, ~15%; WUE spans 0.02–2.85, ~140x).
- JS SDK PUE values resynced to Python. They had drifted (`google` 1.10 vs
  1.09, `aws` 1.15 vs 1.14) and `deepseek` was missing entirely, so the two
  SDKs reported different carbon for the same call.
- New `scripts/check_registry_provenance.py`, wired into CI: fails the build on
  an unsourced WUE entry, an unclassified or self-contradicting PUE
  attribution, or a new undocumented `DEFAULT_*` coefficient.
- Methodology version bumped to 1.5.

### Removed — `uncertainty_pct` from the WUE registry

- `wue.json` no longer carries `uncertainty_pct`; it was null on all 35
  entries. Publishers report WUE values, not uncertainty bands. `tier` remains
  the registry's confidence signal.
- `water_uncertainty_pct` remains available on events and spans when a caller
  supplies `wue_uncertainty_pct` with `wue_override`. The override API is
  unchanged.
- `scripts/check_registry_provenance.py` fails the build if the field returns
  to the registry.

### Added — prefill isolation and per-axis publication

- The v2 workload includes a prefill isolation arm. The first batch-2 H100
  record identifies `wh_per_1k_input` to ±3.1%; batch-1 designs did not have
  enough input span to identify that axis.
- The record's decode coefficient agrees with the earlier measurement within
  1.1%, but the hosts, power caps, and designs differ. This is not a
  replication, and cap sensitivity remains unmeasured.
- The record discloses that chunked prefill was not confirmed disabled, so the
  coefficient describes prefill as served by vLLM 0.28.

### Changed — one fitting path for every accelerator

- CUDA and Apple Silicon share the nested fit, per-axis status, workload design,
  and published-rung semantics. The energy sampler and hardware domain remain
  accelerator-specific.
- Apple Silicon now filters workload points to the available context budget,
  sizes prefill repeats from a measured rate, corrects prompt lengths against
  the model tokenizer, and records per-request normalisation.
- Decode output length is controlled where the backend supports it. Ollama
  uses prompt shaping and a neutral repeat penalty because it ignores
  `ignore_eos`.
- Idle drift remains visible and can prevent active installation, but does not
  discard a completed run. The writer now stores the fit verdict and energy
  basis on the record.
- The `--quick` option is intended for smoke testing; its reduced grid is not
  sufficient to publish a coefficient.
- **Validated on one machine and one model.** The Apple Silicon path has been
  run end to end on an M5 (16 GB) against `llama3.2:3b`, where decode is
  identified at +/-2.0% and reproduces to 0.55% across three runs. No other
  chip, memory size or model has been measured. Six of the defects fixed above
  were invisible to the test suite and surfaced only by running it, so treat a
  first run on different hardware as an experiment rather than a measurement.
  Prefill remains unidentified there at about 13.6%, against a 10% publication
  target.

### Known limitations

- The idle-uncertainty gate has been validated by replaying every shipped
  record, where H100 records score 0.32-2.13% against a 10% limit. It has not
  yet run inside a live CUDA calibration.
- The eight shipped H100 records were judged under the previous idle-drift rule.
  They pass the new gate, and `gate_parameters` records which rule judged each
  one, so nothing is misreported; they have simply not been re-attested.
- `wh_per_1k_input` is identified on H100 (batch 2, +/-3.1%) and not yet on
  Apple Silicon.

### Added — provenance and self-consistency

- Records store the identifiability thresholds used for their verdict.
- `vetch.calibration_invariants` checks records when they are written, validated,
  and scanned in CI.
- Events distinguish complete estimates from lower bounds and identify which
  coefficient axes were not priced. Percentile upper bounds are omitted for
  lower-bound estimates.

### Fixed

- `vetch[calibrate]` now depends on the maintained NVML bindings. The fallback
  notice identifies the missing counter support and the installation command.
- Calibration aborts before the grid when the idle baseline is not idle.
  Utilization is the decisive signal: a container cannot see a co-tenant's
  processes, so the process count reads 1 while a neighbour saturates the card.
- Prefill-isolation rows may aggregate several requests into one timing window,
  so a design point that is short by construction still clears the sampling
  duration floor. Rows are normalised per request, and the request count is
  recorded.
- `measurement_basis` is derived from `energy_source` rather than asserted
  beside it, so a record cannot claim a counter basis for sampled numbers.
- The workload grid respects the server's context window, so a long prefill
  point is not rejected outright.
- `achieved_concurrency` is sampled while requests are in flight. It was read
  before the block began and after it ended, so it was structurally always ~0.

## [0.11.1] - 2026-08-10

### Added — multimodal media split + record_usage visuals

- Non-text modalities (`image` / `audio` / `video`) share one media sub-total for
  the visual energy coefficient: tokens and units are summed, subtracted from the
  text total (no double-count), and drive `energy_completeness` when no
  coefficient is present.
- `record_usage(..., visual_input_tokens=, visual_units=, visual_modality=)` meters
  self-hosted vision/video/audio calls over raw HTTP through the same split.
- Session confidence rollup surfaces `below_min_confidence_*` when
  `set_min_match_confidence` / `VETCH_MIN_MATCH_CONFIDENCE` is set (fail-open at
  emit; quarantine is explicit in the summary).
- `vetch calibrate-cuda --modality {image,audio,video}`: **experimental preview**
  for audio/video. It prepares per-request synthetic payloads, but probe/warmup
  and the record identity remain image-keyed, so audio/video runs are not attested
  Tier-0. Use it for plumbing, not published coefficients.
- Accuracy: fractional media units are no longer inflated by an integer ceiling;
  per-bucket unit count takes the max of `image_count` / `visual_units`; a bare
  `visual_modality` no longer creates an empty bucket; the below-min confidence
  rollup also tracks carbon.

## [0.11.0] - 2026-08-10

### Fixed — pre-release hardening

- **Cloud-provider calibration refusal now covers all hosted vendors**, not just
  `openai`: calibration entrypoints and the resolver cap key on a cloud blocklist
  (anthropic/azure/bedrock/vertexai/…), so local coefficients can never resolve as
  an `exact` Tier-0 measurement for metered cloud traffic.
- **Asserted serving hints no longer silently fall back to a community prior.** If
  `VETCH_CALIB_*` hints match nothing, resolve stays fail-loud (registry, not a
  borrowed community record); community priors are capped at `proxy`.
- **`calibrate-cuda --batched` generates a unique prompt (and image) per request**,
  so vLLM prefix caching / vision-encoder caching cannot skip prefill/encode and
  understate energy. Marked an explicit experimental preview (not Tier-0).
- **Fit coefficients whose bootstrap 95% CI straddles zero are floored to 0** (CI
  kept in provenance) instead of reported as false precision; a small ε-band stops
  a benign near-zero negative intercept from rejecting a fit.
- **Batched mode carries the whole-device contamination / multi-GPU guards** and a
  real before/after idle-drift sample; the tautological achieved-concurrency
  estimate was removed (reports `null` when metrics are unavailable).
- Legacy Apple calibration filenames are sanitized against path traversal.
- `VETCH_CALIB_CONCURRENCY=1` now matches a batch=1 grid record (`concurrency=null`).
- Methodology doc corrected: batching stated as saturating `a/C + b` (not pure
  `1/C`); the Jegham cross-comparison reframed as suggestive (precision-confounded),
  not a validation; prefill figure corrected; scale constant marked GPU-dependent.

### Added — NVIDIA CUDA Tier-0 calibration store (v1)

- `vetch calibrate-cuda`: NVML energy-counter (or power-sampling fallback) path
  that reuses the Apple Silicon grid/fit and writes a **versioned identity-keyed
  record** under `~/.vetch/calibrations/` (`schema_version: 1`).
- Identity is `(provider, model, gpu, backend, precision)` — coefficients for the
  same model on different GPUs / stacks / quantizations no longer collide.
- Resolver (`calibration_store.resolve`): same-provider unambiguous → Tier 0
  `exact` / `energy_source=local_calibration`; multi-identity ambiguity →
  tier-capped `proxy`; cross-provider reuse only among self-hosted labels
  (`ollama`/`vllm`/`self-hosted`/…) and always tier-capped as
  `reused_calibration`. Bare `openai` events never cross-match a local file.
- `--precision` is **required**; `--serving-engine` is required when
  `--backend openai`. Default `--provider` is `self-hosted` so it lines up with
  `instrument(provider_hint="self-hosted")`.
- Provenance includes energy domain (gpu_board), idle baselines, power limit,
  clocks, grid design id, and a privacy-safe `raw_run_table`.
- Store ops: in-process index by dir mtime (skips `archive/`); overwrite archives
  prior file to `archive/<slug>.<UTC>.json`; `profile_hash` (identity+coeffs) and
  run-noise-stable `content_hash`; unknown/heuristic GPUs never stay exact Tier 0.
- First-class `calibration_match` on events + `vetch.calibration_match` on OTel;
  confidence rollups / strict mode floor on `min(model_match, calibration_match)`.
- Apple Silicon (`calibrate-apple-silicon`) writes the same v1 store; `--precision`
  required (same honesty as CUDA). Shared `commit_calibration` /
  `measurement_provenance_core` write API; identity field is `serving_engine`
  (legacy `backend` key still readable). Optional `ResolveHints` /
  `VETCH_CALIB_{GPU,SERVING_ENGINE,PRECISION}` disambiguate multi-identity hosts.
- GPU aliases and self-hosted provider equivalence are data files under
  `vetch.data` (`VETCH_SELF_HOSTED_PROVIDERS` extends the class; cloud vendors
  including `openai` never cross-reuse).
- Honesty hardening: ambiguity includes model + forward-compat dims; hint miss
  refuses attach; untrusted env hints max out at `curated` unless
  `VETCH_CALIB_HINTS_TRUSTED`; missing `gpu_known` / stringy bools fail closed;
  `provider=openai` refused at calibrate write and never `exact` at resolve;
  same-provider legacy no longer globally suppressed by unrelated v1 records.
- Batched calibration (`vetch calibrate-cuda --batched`): concurrency sweep
  measuring Wh/1k_output(C), amortization fit `a/C+b`, concurrency-keyed
  identity + `VETCH_CALIB_CONCURRENCY` hint; batch=1 path unchanged.

### Added — multimodal energy accounting

- Responses API usage extraction now surfaces visual input as a first-class
  quantity (`usage["image"]`) when the provider itemizes it under
  `input_tokens_details`, degrading cleanly to text-only when it does not.
- Registry VLM rows may declare `wh_per_visual_unit` / `visual_tokens_per_unit`;
  when present, `calculate_energy` prices the visual portion separately and
  removes its tokens from the text total (mirrors the calibration `wh_per_image`
  path). No shipped row declares one yet — populate only from a live-verified
  measurement or Tier-0 calibration.
- New `energy_completeness` event field ("complete" / "text_only"). A call with
  visual input but no visual coefficient is flagged `text_only` and warns,
  rather than emitting a partial energy figure as if it were the whole.
- `ImageUsage` gained `visual_units` and `tiling_class` for resolution-aware
  normalized visual counts. Methodology bumped to 1.3.

### Added — confidence-aware resolution + strict reporting

- Match-confidence taxonomy (`schema.confidence_class` / `meets_min_confidence`)
  collapsing `model_match` onto exact / curated / proxy / none.
- Session and events-based confidence roll-up: `SessionStats.summary()`
  gains a `confidence` block; `rollup_confidence_from_events` mirrors it for a
  list of events. Reports high-confidence energy/cost fractions and text-only
  energy fraction.
- Opt-in strict mode: `set_min_match_confidence()` /
  `VETCH_MIN_MATCH_CONFIDENCE`, with `filter_events_by_confidence` (quarantine)
  and `require_confidence` (fail-loud via new `ConfidenceError`).
- `energy_completeness` and confidence classes exported to OpenTelemetry spans.

## [0.10.5] - 2026-08-08

Registry + resolver update: new model rows and a dotted-version-aware resolver,
with the JS SDK registry regenerated to match.

### Added — new registry rows (energy + pricing, live-verified prices)

- OpenAI GPT-5.6 Sol / Terra / Luna: context-tier pricing (2× input / 1.5× output
  above the 272k-token threshold), reasoning architecture, 1.25× cache-write.
- Gemini 3.6 Flash: $1.50 / $7.50 per 1M input/output, plus `preview`/`latest`
  aliases.
- Gemma 4 31B Instruct (`gemma-4-31b-it`): self-hosted 30.7B dense — its own
  energy row (no longer the `gemini-3.1-pro` large-cloud proxy) and a $0 list
  price (cost is zeroed via `provider_hint="self-hosted"`).

### Changed — dotted-version-aware resolver

- A dotted minor-version bump with no exact/alias entry now degrades to its
  major-version sibling (e.g. `gpt-5.6-sol` → `gpt-5`, `gpt-5.7` → `gpt-5`)
  instead of hyphen-shortening to the generic family default, which could be a
  whole generation behind (e.g. `gpt-4o`). Applies across vendors.

### Changed — vetch-ai-sdk (JS)

- Registry (energy / pricing / aliases) and resolver regenerated to stay in
  lockstep with the Python registry.

## [0.10.4] - 2026-08-07

Minor release: a public API for metering calls Vetch does not intercept, and an
explicit provider override — together these enable metering a self-hosted model
reached over raw HTTP (energy/carbon with cost correctly zeroed).

### Added — `vetch.record_usage(...)`

- Meter a call from usage you already have (e.g. a self-hosted model called with
  `requests`): `record_usage(model, input_tokens, output_tokens, *, region,
  provider_hint, tags, energy_override, price_multiplier, reasoning_tokens,
  cache_read_tokens, cache_creation_tokens, duration_ms, emit)`. It runs the same
  calculation and emit path as an instrumented call, so events are
  schema-identical (test-pinned) and flow into aggregation, budgets, sessions,
  and exporters. Each call emits exactly one event and returns it, independent of
  any active `wrap()`. Latency is the caller-supplied `duration_ms` or `None` —
  never a fabricated value.

### Added — `provider_hint`

- `wrap()`, `awrap()`, `instrument()`, and `record_usage()` accept
  `provider_hint` to override the provider inferred from the model name / SDK
  client. `provider_hint="self-hosted"` yields cost 0 with energy and carbon
  still computed; `"openai-compatible"` leaves cost unknown rather than wrong.
  `instrument(provider_hint=...)` sets a deployment-wide default. Values are
  normalised and validated — an unrecognised hint (e.g. a typo) is used but
  flagged in `vetch_warnings` (fail-loud) rather than silently mis-billed.

## [0.10.3] - 2026-08-06

Patch release: instrument the OpenAI Responses API, plus two fail-open fixes to
the OpenAI provider surfaced while building it.

### Added — OpenAI Responses API metering

- `client.responses.create` and `client.responses.parse` are now metered (sync
  and async). The Responses endpoint is separate from chat completions and
  `parse()` posts directly rather than routing through `create()`, so both
  methods are patched independently. Usage is read from the Responses shape
  (`input_tokens` / `output_tokens` / `output_tokens_details.reasoning_tokens` /
  `input_tokens_details.cached_tokens`); reasoning tokens are subtracted from
  visible output and surfaced separately for energy, consistent with chat.
- Streaming is covered, including the higher-level `client.responses.stream()`
  manager: stream events aggregate into a single event with final usage.
- `is_client_instrumented()` now probes `responses.create` / `.parse`.

### Fixed — bound-method dispatch restored on unpatch

- `unpatch_openai_client` / `uninstrument` previously restored the stored unbound
  function as an instance attribute, leaving `self` unbound so the next real call
  mapped its first keyword (e.g. `model=`) onto `self` and broke the client. A
  shared `_restore_instance_method` now removes the instance shadow (or rebinds)
  for chat completions, embeddings, and responses.

### Fixed — metering stays fail-open

- A raising capture hook (e.g. `response.output_text`, a computed SDK property
  that can throw on tool-call-only / refusal responses) previously propagated and
  crashed the host call. The `_after_*_create` hooks and stream captures are now
  guarded so a metering failure never breaks the host call. Visible-output tokens
  are clamped to `>= 0` for malformed usage where reasoning exceeds output.

## [0.10.2] - 2026-08-06

Patch release: correct Anthropic prompt-cache cost accounting and add TTL-tiered
cache-write pricing. Surfaced by a Claude Code token audit where cache reads were
~99% of token volume and ~85% of cost.

### Fixed — Anthropic cache-read cost/energy accounting

- The cost and energy math assumed the OpenAI convention where ``input_tokens``
  already includes cache-read tokens. Anthropic reports them disjoint
  (``usage.input_tokens`` is the fresh, uncached count; ``cache_read_input_tokens``
  is separate), so ``input_tokens - cache_read`` zeroed out the fresh-input charge
  whenever cache reads exceeded fresh input — the norm for agentic traffic. Cost
  and energy are now normalized to a billable input for providers that report cache
  reads disjointly (``_CACHE_READ_DISJOINT_PROVIDERS``). The emitted
  ``usage.input_tokens`` is unchanged and still reconciles with the provider's
  own dashboard.

### Added — TTL-tiered cache-write pricing

- ``calculate_cost`` now prices 1-hour-TTL cache writes at 2.0× input (vs 1.25×
  for 5-minute), via a new ``cache_creation_premium_1h`` registry field on all
  Claude entries. ``cache_creation_1h_tokens`` is extracted from Anthropic usage
  and plumbed provider → context → wrapper → calculation. Backward compatible:
  absent 1h data prices all writes at the 5-minute premium.

## [0.10.1] - 2026-07-04

Patch release: LangChain callback capability capture, redaction semantics, and
instrumentation-status accuracy.

### Fixed — LangChain callback (`VetchCallbackHandler`)

- Capture ``tools_offered`` from ``on_chat_model_start`` / ``on_llm_start``
  (``invocation_params.tools``) and ``tools_invoked`` / ``tool_call_count`` from
  response message ``tool_calls`` on ``on_llm_end``. Restores TOOL-DEAD-001 and
  related capability fields on the recommended LangChain integration path.
- ``on_llm_error`` now discards the offered-tools stash for the failed
  ``run_id`` so errored/cancelled runs no longer leak entries in the pending
  dicts.

### Fixed — Spurious "outside tested version range" warning

- Added tested version ranges for Anthropic and Google GenAI, so
  ``instrument()`` no longer warns that these supported SDKs are "outside the
  tested version range" (previously they reported ``tested=False`` and tripped
  the warning for every user).

### Added — Sensitive-data privacy regression suite

- ``tests/test_privacy_sensitive_data.py`` plants synthetic PHI, financial, and
  PII across prompt, completion, tool-call arguments, and tags, asserting none
  appear in emitted events (Vetch stays metadata-only).

### Fixed — Capability name redaction

- ``VETCH_REDACTION_KEY`` no longer blanket-hashes every function-tool name.
  Names are redacted only when explicitly opted in via
  ``set_redacted_capability_names`` or ``configure_capabilities(redact_names=True)``.
  The key still drives HMAC for opted-in names and tag hashing.

### Fixed — Double instrumentation

- One-time warning when ``VetchCallbackHandler`` is used alongside
  ``vetch.instrument()`` on the same provider (duplicate events possible).

### Fixed — `instrumentation_status()`

- Report ``anthropic`` and ``google_genai`` distribution versions via
  ``importlib.metadata`` (not ``module.__version__``).
- Docstring clarifies ``instrumented`` is module-level patch state; add
  ``is_client_instrumented(client)`` for instance-level checks.

## [0.10.0] - 2026-07-03

Capability observability: function tools offered vs invoked, cache-aware wasted
schema cost, Kind C model routes via registry map, TOOL-DEAD-001 / CAP-001.

### Changed — Datacenter PUE refresh (vendor reports)

- **Google / Vertex AI: 1.10 → 1.09** (Google 2026 Environmental Report, FY2025
  fleet-wide PUE).
- **AWS / Anthropic / Bedrock: 1.15 → 1.14** (AWS 2025 Sustainability Report,
  global average).
- **Azure / OpenAI: 1.12 unchanged**; source refreshed to the Microsoft 2025
  Environmental Sustainability Report (`as_of` 2025-05-29). Microsoft publishes
  no clean operational fleet average, so this remains a newest-generation
  figure — a slightly more favorable basis than the Google/AWS fleet averages
  (documented in METHODOLOGY.md).
- **Impact:** estimated energy and carbon shift for Google and AWS/Anthropic
  workloads (roughly −1% PUE overhead each). Re-baseline dashboards/budgets that
  track absolute carbon for these providers.

### Fixed — LangChain integration (`VetchCallbackHandler`)

- Subclass the real `BaseCallbackHandler`, so chat-model dispatch no longer
  escapes with `AttributeError('raise_error')` (the handler now inherits
  `ignore_chat_model` / `raise_error` and the default `on_chat_model_start`).
- Extract usage from the message `usage_metadata` (Gemini and the standardized
  LangChain shape) in addition to legacy `llm_output["token_usage"]`;
  Gemini-shaped results are captured instead of silently dropped.
- Map `gemini*` models to the `google_genai` provider key (was `vertexai`).

### Added — OpenAI SDK 2.x support

- Support `openai >= 2.0` (verified against 2.44.0): `TESTED_OPENAI_VERSIONS`
  is now `[1.0.0, 3.0.0)`, so `instrument()` covers 2.x without
  `VETCH_FORCE_PATCH`.

### Fixed — OpenAI module double-instrumentation recursion

- `instrument()` / `uninstrument()` cycles could leave `openai.OpenAI.__init__`
  wrapping itself, so the next real client construction raised
  `RecursionError`. Module instrumentation is now idempotent (a sentinel guard
  never re-wraps an already-patched `__init__`) and closure-safe (the original
  `__init__` is captured in a local, not a mutable global).

### Added — `instrumentation_status()` and import-order visibility

- New `vetch.instrumentation_status()` reports, per provider (openai, anthropic,
  azure_openai, vertexai, google_genai, ollama):
  `installed` / `imported` / `instrumented` / `version` / `tested`.
- `instrument()` now warns when an SDK is installed but was not imported before
  the call (the `sys.modules` gate means it is silently not instrumented), and
  the docstring documents the import-order requirement.

### Fixed — Tag allowlist no longer leaks rejected keys

- Allowlist-filtered tags previously echoed the rejected key name into the
  event's `vetch_warnings` (a fail-closed control re-leaking what it blocked).
  The event-bound warning is now key-free (`"Tag not in allowlist, filtered
  out."`); full detail (key + remediation) goes to the local log only. The
  filtered-tag counter (`get_tracking_stats()["allowlist_filtered"]`) is
  preserved.

### Added — Capability fields on `InferenceEvent` (schema v2, additive)

- `tools_offered`, `tools_invoked`, `tool_call_count`, `capabilities_invoked`,
  `tool_schema_tokens` on Python events and `CapturedCall` / `capture()`.
- `SessionStats.summary()` rollups: `function_tools_never_called`,
  `wasted_tool_schema_tokens`, `wasted_tool_schema_cost_per_request_usd`,
  `wasted_tool_schema_session_cost_usd`, `wasted_tool_schema_cost_usd` (session
  headline = per-request × `dead_tool_offer_request_count`), `dead_tool_offer_request_count`,
  `declared_capabilities_silent`, `capability_invocation_counts`,
  `tool_call_event_rate`.
- New module `vetch.capabilities` with OpenAI, Anthropic, GenAI, Vertex, and
  Ollama extraction; streaming accumulators for OpenAI + Anthropic.
- Registry `model_capabilities.json` with freshness CI; `configure_capabilities()`.
- Advisories: **TOOL-DEAD-001** (per-session dead tools + wasted cost);
  **CAP-001** (audit-only, windowed declared-route silence).
- OTel: `gen_ai.tool.*` array attributes + `vetch.tools_never_called` +
  `vetch.wasted_tool_schema_tokens` (per-request dead-schema footprint).
- CLI: `vetch audit --expected-capabilities` for CAP-001 manifest.
- `rollup_capability_summary_from_events()` for stored-event rollups.
- Per-event `vetch_warnings` when dead tools ride on fully cached requests.
- JS SDK: stream `tools_invoked` via `toolNamesInvoked`; Kind C derivation +
  `tool_schema_tokens`; exports `extractToolsOffered` / `extractToolsInvoked`;
  `redactCapabilityName` when `VETCH_REDACTION_KEY` is set.
- `Session(expected_capabilities=[...])` scopes CAP-001 / declared-route silence.
- `function_tools_never_called` excludes events where `tools_invoked` was unknown.
- `wasted_tool_schema_session_tokens` aligns token headline with session cost math.
- `_offered_memo` bounded (LRU 256); audit CAP-001 no longer mutates global manifest.

## [0.9.0] - 2026-06-23

Registry freshness, honest match precision, and correct self-hosted cost
accounting. `METHODOLOGY_VERSION` → `1.3`. Schema stays v2 (the new field is
additive). Pre-1.0: the uncertainty change below can widen reported bounds for
models that previously prefix-matched a measured row — review dashboards/alerts.

### Added — Registry rows for current-generation models

- **Gemini 3.x**: `gemini-3-flash`, `gemini-3.5-flash`, `gemini-3.1-flash-lite`,
  `gemini-3.1-pro` (tiered >200k), with `-preview`/`-latest` aliases. Energy is
  Tier-3, proxied from the nearest 2.5-class sibling (no empirical measurement
  exists); **pricing is verified** against the official Google pricing page.
- **Current Claude**: `claude-sonnet-4-5`, `claude-sonnet-4-6`,
  `claude-opus-4-5/4-6/4-7/4-8`, with dated/`-latest` aliases. Energy proxied
  from `claude-sonnet-4` / `claude-3-opus`; pricing verified against the official
  Anthropic pricing page. Each new pricing row carries an `as_of` date.
- Ships via the remote registry, so existing installs gain coverage without an
  upgrade. New `scripts/check_registry_freshness.py` (in CI) enforces
  energy↔pricing parity and flags pricing rows older than a year.

### Added — `model_match` on `InferenceEvent` (schema v2, additive)

- New field: `"exact" | "alias" | "prefix" | "family" | "fallback"`, exported as
  the `vetch.model_match` OpenTelemetry attribute. Lets downstream tell an exact
  hit from a proxy.

### Changed — Resolver hardening (`resolve_model_match`)

- **Case-insensitive** matching (e.g. `GPT-4O`, `Gemma-4-31b-it` now resolve).
- **Deterministic, conservative family fallback**: an unknown model in a known
  provider family is proxied to a representative same-family row, biased to the
  larger (higher-energy) sibling so it never silently undercounts.
- **Proxy matches no longer masquerade as exact**: `prefix`/`family` matches are
  floored to Tier 3 uncertainty even when the matched row is Tier 1.
- `resolve_model()` is retained as a thin `(name, known)` back-compat wrapper.

### Changed — Self-hosted / OpenAI-compatible cost accounting

- The OpenAI provider classifies `base_url` into `openai` / `ollama` /
  `self-hosted` / `openai-compatible`. A non-OpenAI endpoint is **no longer
  billed OpenAI's per-token rates**: self-hosted/local reports cost `0` (you pay
  for hardware, captured as energy); other compatible hosts report cost
  `unknown`. `VETCH_SELF_HOSTED=true` forces the self-hosted label.

### Fixed — `tracking_degraded` now actually fires

The degradation-score threshold was `2.5`, but the score maxes at `2.0`, so
`tracking_degraded` was always `false` (dead). Recalibrated the threshold to
`1.0` (both SDKs) so the flag means what it says: it fires for unknown models,
prefix/family proxies, estimated usage, and missing usage, while a healthy call
(exact match, real usage, even an honest Tier-3 model) stays clean. The Python
proxy weight added above feeds this. **Behavioral**: events that were silently
`false` will now correctly report `true`; downstream filters/alerts on
`tracking_degraded` should expect to see it populated.

### Packaging

- Description/README precision corrected: distinguishes **measured** (Tier 0 GPU
  telemetry) from **inferred** (hosted-API, including Jegham Tier 1) from
  **fallback**; the "measured in Azure/AWS datacenters" wording is fixed (Jegham
  is infrastructure-aware modeling, not power metering).
- Keywords expanded (google, gemini, opentelemetry, ollama, self-hosted, vllm,
  cost, gpu, finops, sustainability). `anthropic` and `ollama` are now first-class
  install extras. New README sections: Capabilities, Self-hosted and raw HTTP,
  Model coverage and resolution.

### JS/TS SDK (`@prismatic-labs/vetch-ai-sdk` 0.9.0)

Ported to parity with the Python SDK:

- `resolveModelMatch()` with the same precision tiers, case-insensitive matching,
  conservative family fallback (same current-gen targets), and the prefix/family
  Tier-3 energy floor. `resolveModel()` kept as a back-compat wrapper.
- `model_match` added to `VetchEvent` and populated on every event.
- Cost routing: a `base_url`-classified self-hosted/Ollama endpoint reports cost 0
  (`billing_tier: "self-hosted"`); an OpenAI-compatible third-party host reports
  cost `null` (`billing_tier: "unknown"`); official OpenAI/Azure keeps list pricing.
  `provider-label` classification mirrors Python, with a guard so a Google/Anthropic
  AI-SDK provider is not reclassified from its own `baseURL` alone.
- Registry rows (Gemini 3.x, current Claude) ship via the synced TS registry copy.

## [0.7.0] - 2026-05-28

### Added — Savings & Intervention Accounting

The headline feature of v0.7.0: Vetch now tracks and surfaces what it has
actually saved, in dollars, Wh, and carbon. Two strictly separate buckets
are reported — realized cache savings (genuine, measurable) and circuit
breaker cost-at-risk (waste interrupted, not guaranteed savings) — so the
numbers are always trustworthy enough to show an engineering leader or
FinOps team.

#### Schema (`InferenceEvent`)

- **`cache_cost_saving_usd`** — Realized cost saving vs. uncached baseline:
  full input price minus discounted cache-read price. Distinct from
  `estimated_cost_cache_read_usd`, which is the cost paid. `None` when no
  cache tokens were read.
- **`cache_carbon_saving_g`** — Carbon saving vs. uncached baseline, computed
  from the same grid intensity and provider PUE path as `estimated_carbon_g`.
- `estimated_cost_cache_read_usd` comment updated to clarify it is the
  discounted cost *paid*, not the saving.

#### Session

Five new properties on `Session`:

- `total_cache_cost_saving_usd` — accumulated realized cache savings
- `total_cache_energy_saving_wh` — accumulated energy savings (Wh)
- `total_cache_carbon_saving_g` — accumulated carbon savings (gCO2e)
- `circuit_breaker_interventions` — count of STALL-001 kill/reroute fires
- `circuit_breaker_cost_at_risk_usd` — cost at risk interrupted (not savings)

New method:

- `session.record_circuit_breaker_intervention(cost_at_risk_usd)` — called
  centrally by `_stall.apply_stall_action()` on kill or reroute.

#### Storage (`~/.vetch/usage.db`)

- New columns on `events` table: `cache_cost_saving_usd`,
  `cache_energy_saving_wh`, `cache_carbon_saving_g`
- New `interventions` table: durable record of every circuit breaker fire,
  survives sessions killed mid-flight.
- `UsageSummary` carries five new fields: `total_cache_cost_saving_usd`,
  `total_cache_energy_saving_wh`, `total_cache_carbon_saving_g`,
  `total_circuit_breaker_interventions`, `total_intervention_cost_at_risk_usd`.
- New `store_intervention()` helper: writes synchronously for durability.
- Migration is automatic and non-destructive on existing databases.

#### Audit Report

`AuditReport` gains six new fields:

- `realized_cache_savings_usd`
- `realized_cache_energy_savings_wh`
- `realized_cache_carbon_savings_g`
- `projected_monthly_cache_savings_usd`
- `circuit_breaker_interventions`
- `intervention_cost_at_risk_usd`

Text and Markdown formats include a new **SAVINGS & INTERVENTIONS** section
above FINDINGS, with the two buckets kept visually distinct.

`PREMIUM-001` is now launched as an audit-only **Large Model Rightsizing
Candidate** finding. It flags stable, tagged workflows that mostly use a
large/premium model and have cheaper same-provider candidates worth testing.
It does not claim avoidable cost and does not recommend automatic downgrade;
it queues the workflow for offline or shadow eval.

#### CLI: `vetch savings`

New command: `vetch savings [--days N] [--format text|json]`

```
SAVINGS SUMMARY  (last 30 days)
════════════════════════════════════════════════
Requests tracked:              1,204

Realized cache savings
  Cost saved via caching:      $12.40
  Energy saved via caching:    3.20 Wh
  Carbon saved via caching:    1.05 gCO2e

Circuit breaker interventions
  Interventions:               3
  Cost at risk interrupted:    $8.70

Total realized cache savings:  $12.40
Monthly run-rate:              $12.40 / month
════════════════════════════════════════════════
Generated by Vetch v0.7.0
```

#### OpenTelemetry

Both export paths (`otel.py` and `exporters/opentelemetry.py`) now emit
`vetch.cache_cost_saving_usd` and `vetch.cache_carbon_saving_g` as span
attributes alongside the existing `vetch.cache_energy_saving_wh`.

## [0.8.1] - 2026-05-31

### Added — `@prismatic-labs/vetch-ai-sdk` parity patch (081 margherita)

Thin-crust release: same middleware oven, extra toppings aligned with Python.

- **npm** ships as `@prismatic-labs/vetch-ai-sdk` (the `@vetch` scope was unavailable).
- **Session advisories in TS**: ERROR-001, STREAM-001, REASONING-001 (rolling window with `sessionId`).
- **Budget parity**: `retry_count`, per-call `budget_*` fields, `VETCH_BUDGET_COST_USD` / `ENERGY_WH` / `CARBON_G` env vars, `BUDGET-001` advisory (per-request; not Python session rollup), `onBudgetExceeded` callback.
- **Session isolation**: rolling advisories require `attribution.sessionId`; calls without it only emit per-call advisories (no shared `__ephemeral__` bucket).
- **Edge graph**: `loadLocalCalibration` is dynamically imported from `enrichVetchEvent` so the default middleware path does not statically bundle filesystem code.
- **Ollama provider label**: `localhost:11434`, `OLLAMA_HOST`, or `providerOverride` — matches Python OpenAI-compat detection for Tier-0 calibrations.
- **Naples release switch**: opt in with `easterEggs: true` or `VETCH_EASTER_EGGS=true` to emit `NAPLES-081`.
- **Build**: `VETCH_VERSION` generated from `package.json` via `scripts/write-version.mjs`.

### Documentation

- Scope and quickstart tables updated for real TS capabilities (no longer list ERROR/STREAM/REASONING as Python-only).

## [0.8.0] - 2026-05-30

### Added — Apple Silicon Calibration Toolbox

New `vetch calibrate-apple-silicon` command produces Tier 0 hardware-measured
energy coefficients for Ollama models running on Apple Silicon. Uses
`powermetrics` (requires `sudo`) to read Apple PMU counters (CPU+GPU+ANE).

- **VLM energy model**: four-parameter least-squares fit — `β0` (intercept),
  `β_img` (`wh_per_image`), `β_in` (`wh_per_1k_input`), `β_out` (`wh_per_1k_output`)
- **`CalibrationResult`** extended with optional VLM fields: `wh_per_image`,
  `visual_tokens_per_image`, `intercept_wh`, `active`, `rejection_reasons`
- **`save_calibration()`** writes to `~/.vetch/calibrations/` and is picked up
  automatically by `calculate_energy()` at inference time
- **Validation gates**: rejects calibrations with R² < 0.85, negative
  coefficients, condition number > 30, idle power drift > 15%, or missing GPU power
- **Workload grid**: ~22 runs covering `n_images` ∈ {0,1,2}, text tokens ∈
  {20,128,512}, max tokens ∈ {5,32,128,256}; unique images per run to prevent
  Ollama KV-cache contamination
- **Image set**: Wikimedia public-domain images (`vetch calibrate-apple-silicon
  --fetch-images`); falls back to procedurally generated synthetic images
- **`--strict-images`**: fail if any Wikimedia download is missing
- **Detail JSON** (`*_apple_detail.json`): shareable calibration record including
  fit statistics, CI bounds, hardware metadata, and power sampler provenance

Note: measures estimated SoC power (CPU+GPU+ANE), not wall power. Numbers are
internally consistent for relative comparisons on the same hardware; do not
use them directly in $/kWh or gCO2e/kWh narratives without accounting for
the measurement basis (`"not_wall_power": true` in the detail JSON).

### Added — Vercel AI SDK Middleware (`@prismatic-labs/vetch-ai-sdk`)

First-party Vetch middleware for Vercel AI SDK 6.x. Schema v2 events,
local energy/carbon/cost estimates, advisories, and Edge-safe emission.

- **`createVetchMiddleware()` / `withVetch()`**: wraps Vercel AI SDK model
  calls and emits `VetchEvent` objects after each inference
- **`enrichVetchEvent()`**: local energy/cost/carbon calculation from the
  bundled registry; supports `EnergyOverride` for calibration-sourced values
- **`EnergyOverride`**: interface for local calibration values — includes
  `wh_per_image`, `visual_tokens_per_image`, and `intercept_wh` for VLMs
- **`loadLocalCalibration()`**: reads `~/.vetch/calibrations/` on Node.js;
  auto-loaded into `enrichVetchEvent` when present
- **`createVetchSession()` / `detectAdvisories()`**: per-session state and
  protocol advisory detection (VOID, PROTO-001, etc.)
- **Emitters**: `consoleJsonEmitter`, `createFetchEmitter` (with retries and
  bearer token), `noopEmitter`; all throw on timeout (no silent drops)
- **Session LRU**: `onSessionEvicted` callback with debug warning for evicted
  sessions with incomplete state
- **`VETCH_VERSION`**: exported constant, aligned with Python package version
- **Registry sync**: `scripts/sync_ai_sdk_registries.py` + CI step keeps
  energy/pricing/alias/WUE registries in sync between Python and TypeScript

### Added — Native Ollama SDK Instrumentation

`providers/ollama.py` instruments `ollama.Client.generate` and `.chat`
without requiring the OpenAI-compatible endpoint. Captures model, token
counts (from `prompt_eval_count` and `eval_count`), and image count from
request kwargs.

- Auto-enabled when `instrument()` is called and the `ollama` package is imported
- Reversible via `uninstrument()`
- Using Ollama via the OpenAI SDK (`base_url="http://localhost:11434/v1"`) now
  also works: `providers/openai.py` auto-detects localhost:11434 (and the
  `OLLAMA_HOST` env var) and sets `provider="ollama"` so Tier-0 calibrations
  apply. No code change required.

### Added — Session Advisories (Python)

Three new advisories added to `advisory.py` alongside the existing nine:

- **CACHE-002**: High input-token repetition (same signal as CACHE-001) with no
  `cache_read_tokens` observed — caching is available but not yet active.
  Fires when >50% of recent calls share the same input count and none return
  cache reads.
- **STREAM-001**: High incomplete-stream fraction — fires when ≥30% of streaming
  calls over a ≥5-call window complete with `complete=False`. Indicates streams
  being cancelled before finishing.
- **REASONING-001**: Reasoning model called without returning reasoning tokens —
  fires when o1/o3/deepseek-r1-style models have no `usage.reasoning` output
  across ≥5 recent calls, suggesting the reasoning path is not being activated.

`_RecentCall` (internal rolling-window record) extended with five new fields
required by the above: `cache_read_tokens`, `is_stream`, `complete`,
`is_reasoning_model`, `has_reasoning_tokens`.

### Added — Session Advisories (`@prismatic-labs/vetch-ai-sdk`)

`detectAdvisories` in `advisories.ts` now includes three session-level
checks (using the rolling 40-event window alongside existing per-call checks):

- **STALL-001**: last 5 non-error calls each produced ≤5 output tokens.
- **CACHE-001**: >50% of the recent window shares the same input token count
  (≥6-event minimum).
- **CACHE-002**: CACHE-001 conditions met with no `cache_read_tokens > 0`
  anywhere in the window.

7 new vitest tests added; total parity test suite is 14 tests.

### Added — `retry_count` on `InferenceEvent`

`InferenceEvent` (schema v2) now includes `retry_count: int | None`. The
wrapper emits `0` by default (first try, no retries). Applications performing
explicit retry logic can set this field to activate the `PREMIUM-001`
retry-rate gate in the audit engine, which filters stable workflows from
downgrade recommendations. The default of `0` means the gate is inert for
callers that do not set it — this is documented in `audit_report.py` and
`METHODOLOGY.md`.

### Added — Ollama OpenAI-compat provider auto-detection

`providers/openai.py` now calls `_infer_openai_provider()` during
`patch_openai_client()`. When the client's `base_url` contains
`localhost:11434` or `127.0.0.1:11434`, or `OLLAMA_HOST` is set, the
provider label is set to `"ollama"` instead of `"openai"`. This means
Tier-0 Ollama calibrations apply automatically when using Ollama via the
OpenAI-compat API — no code change required.

### Added — Community Calibrations

`src/vetch/community_calibrations.py` + bundled `data/community_calibrations.json`.
Provides a fallback registry of community-contributed hardware-measured
coefficients for models not covered by the vendor-published registry.
Currently empty; populated by `scripts/aggregate_calibrations.py` from
submitted detail JSON files.

### Added — ERROR-001 Advisory

New advisory: fires when ≥3 consecutive API errors are detected, or when
≥40% of recent calls return `error=True`. Covers provider outages, quota
exhaustion, safety filter blocks, and malformed request patterns.

Severity: CRITICAL when ≥5 consecutive errors; WARNING otherwise.
Security signal flagged (OWASP-LLM04, OWASP-LLM10).

### Fixed

- **TRUNC-001**: Python rolling-window detection only checked
  `finish_reason == "max_tokens"` (Anthropic). Now also catches
  `"length"` (OpenAI), so TRUNC-001 fires correctly for all providers.
- **`calculation.py`**: `_effective_text_input_tokens()` correctly subtracts
  visual tokens from text input when `visual_tokens_per_image` is set,
  preventing double-counting in `wh_per_1k_input` when a calibration is
  active for a VLM.
- **`load_calibration()`**: resolves model aliases (`moondream` ↔
  `moondream:latest`) so calibrations are found regardless of tag suffix.

## [0.4.0] - 2026-04-27

### Added — Uncertainty bounds (UACA Phase 1)

`InferenceEvent` now carries explicit absolute lower/upper confidence
bounds on energy and carbon, derived from the existing
`energy_uncertainty_pct`. No new modelling — just exposes the uncertainty
band so downstream tooling (dashboards, compliance reports, audits) can
read absolute numbers without recomputing the math.

- `energy_p5_wh` — lower bound (clamped at 0.0)
- `energy_p95_wh` — upper bound
- `carbon_p5_g` — lower bound (clamped at 0.0)
- `carbon_p95_g` — upper bound

Bands match the per-tier uncertainty already documented:

- Tier 0 (hardware-measured): ±20%
- Tier 1 (vendor-published): ±50%
- Tier 2 (validated): ±100%
- Tier 3 (estimated): ±1000%

Deferred from the UACA proposal to a future release: the latency-based
intensity heuristic (TTFT/TBT-derived energy scaling) and Time-of-Use
carbon factors. Both would need calibration data we don't yet have.

### Added — Circuit Breaker

The headline feature of v0.4.0: STALL-001 detection now stops runaway agent
loops before they burn more money. Configurable per-session, fail-open by
design.

- **`vetch.set_stall_action(action, fallback_model=None)`** — Configure how
  Vetch responds when STALL-001 fires:
  - `"log"` (default — backwards compatible): generate the advisory, take
    no action.
  - `"warn"`: log a stderr WARNING on the next call after detection.
  - `"kill"`: raise `vetch.StallDetected` on the next call, stopping the
    loop.
  - `"reroute"`: transparently substitute the model with `fallback_model`
    on the next call. If the substituted call rejects the parameters
    (param mismatch, missing capability, etc.), Vetch falls back to the
    original model — fail-open.
- **`vetch.StallDetected`** exception. Inherits from a new
  `vetch.VetchInterrupt(RuntimeError)` umbrella class — *not* from
  `VetchError`/`ValueError`. Generic `except ValueError:` handlers in user
  code will not swallow it.
- **`session.clear_stall()`** — re-arms the breaker after a human-in-the-loop
  fix (corrected prompt, fixed retriever, etc.). The next stall will trip
  the breaker again.
- **`Advisory.request_count`** — new field on the advisory namedtuple
  carrying the number of stalled calls (used by the exception payload).
- Lazy STALL-001 detection: the advisory cycle is skipped entirely until a
  session has at least 10 calls. Eliminates per-call overhead in short
  agent runs.

### Changed

- `pyproject.toml` description rewritten to reflect the resource-aware
  framing of v0.4.0.
- README hero rewritten: "The circuit breaker for runaway AI inference."
- Energy and carbon metering remain core. They now travel with a sharper
  cost-savings story.

### Fixed

- `tests/conftest.py` now resets the global `_session_stats` singleton
  between tests, fixing pre-existing test-pollution where a previous test's
  MagicMocks leaked into `vetch_session_stats` MCP tool output.
- `__version__` in `vetch/__init__.py` was out of sync with `pyproject.toml`
  (`0.3.0` vs `0.3.1`). Both now reflect `0.4.0`.

### Provider coverage

The circuit breaker is wired into every provider wrapper:

- OpenAI (sync + async + streaming)
- Anthropic (sync + async + streaming)
- Azure OpenAI (auto — uses the OpenAI patches under the hood)
- Vertex AI (sync + async). Reroute degrades to log-mode here because
  Vertex binds the model to the `GenerativeModel` instance, not kwargs.
  Kill / warn / log all work.
- Google GenAI (sync + async). Reroute is applied to `generate_content*`
  methods only; embedding methods are deliberately left untouched.

### Notes

- **Backwards compatible:** existing users see no behaviour change unless
  they call `set_stall_action(...)`. Default remains `"log"`.
- **In-flight calls are not interrupted.** Streaming calls complete
  naturally; the circuit breaker only intercepts calls that *start* after
  a stall is detected. With `asyncio.gather([...10 calls...])`, all 10
  in-flight calls complete; the 11th onwards is intercepted.
- **What STALL-001 actually detects:** short outputs *and* high input
  similarity. A succinct classifier returning 1-token answers from varied
  inputs is not a stall — input similarity is low. STALL-001 fires only
  when the agent is producing little output AND repeating roughly the
  same input pattern.

### Example

```python
import vetch
from openai import OpenAI

vetch.instrument()
vetch.set_stall_action("kill")

client = OpenAI()
try:
    with vetch.Session() as session:
        for step in agent.run():
            client.chat.completions.create(...)
except vetch.StallDetected as e:
    print(f"Stopped: {e.request_count} calls, ~${e.wasted_cost_usd:.2f} wasted")
```

See `examples/circuit_breaker_demo.py` for a runnable end-to-end demo.

## [0.2.4] - 2026-03-22

### ⚠️ BREAKING BEHAVIOR (data changes — no API changes)

- **`gpt-4o-mini` energy ~3× lower** — `gpt-4o-mini` and `gpt-4o-mini-2024-07-18` were incorrectly aliased to `gpt-4o` since v0.1.0. Both models now resolve to a dedicated `gpt-4o-mini` Tier 3 entry (~0.10/0.30 Wh/1k input/output). Historical data will appear ~3× higher than post-upgrade data. **This was a data error, not a regression.** Re-baseline any dashboards or budgets tracking this model.

- **`claude-3-5-haiku-*` energy ~20% higher** — `claude-3-5-haiku`, `claude-3-5-haiku-20241022`, `claude-3-5-haiku-latest`, and `claude-haiku-3-5` were aliased to `claude-3-haiku` (Claude 3 Haiku, a different model). All aliases now point to `claude-3.5-haiku` with a Tier 3 estimate (~0.035/0.105 Wh/1k). Historical data will appear ~20% lower than post-upgrade data. Re-baseline dashboards tracking this model.

### Added

- **Energy registry: 14 new Tier 1 models** from Jegham et al. (arXiv:2505.09598, 2025) — the same paper underpinning GPT-4o since v0.2.0. All new entries are prompt-length-aware (short/medium/long buckets) with IT-equipment-only basis (pre-PUE):
  - **GPT-4.1**, **GPT-4.5**, **o3-mini**, **o1-mini**, **o4-mini** (medium reasoning effort)
  - **Claude 3.7 Sonnet Extended Thinking** (`claude-3.7-sonnet-thinking`)
  - **DeepSeek V3**, **LLaMA 3.1 8B**, **LLaMA 3.1 70B**, **LLaMA 3.3 70B**
  - **GPT-4o-mini** (Tier 3 — no Jegham figures; own entry fixes alias bug)
  - **Claude 3.5 Haiku** (Tier 3 — Jegham listed but no figures; own entry fixes alias bug)
  - **Gemini 2.5 Flash** and **Gemini 2.5 Pro** (Tier 3 proxy — no published data; closes pricing.json reverse gap)

- **Energy registry: 8 upgrades from flat → prompt-length-aware** (Tier 1, Jegham):
  `gpt-4-turbo` (Tier 3→Tier 1), `gpt-4.1-mini`, `gpt-4.1-nano`, `o1`, `o3`, `deepseek-r1`, `claude-3.7-sonnet`, `llama-3.1-405b`

- **Pricing.json: complete coverage** — 11 new model entries + 6 backfilled energy-only gaps (o1, o3, deepseek-r1, claude-3.7-sonnet, gpt-4.1-mini, gpt-4.1-nano now have non-null cost estimates)

- **Extended Thinking auto-detection** — When `thinking={"type": "enabled"}` is passed to `anthropic.messages.create()`, Vetch automatically uses the `claude-3.7-sonnet-thinking` registry entry, which reflects the higher measured energy of Extended Thinking mode. Requires no user changes.

- **OpenAI streaming: exact token counts** — Vetch now injects `stream_options={"include_usage": True}` before all OpenAI streaming calls. The existing usage-reading code at `StreamWrapper._process_chunk` already handles it. When available, OpenAI returns exact `prompt_tokens` + `completion_tokens` in the final chunk, eliminating estimated tokens for streaming. Prompt cache credits (`prompt_tokens_details.cached_tokens`) are captured automatically.

- **Two-tier streaming token estimation** (for Anthropic, VertexAI, and OpenAI fallback):
  - **Tier 1 (tiktoken installed):** Per-chunk tiktoken encoding gives ~99% accuracy across all scripts and languages. No buffering.
  - **Tier 2 (tiktoken not installed):** Script-aware char ratio: Japanese (hiragana/katakana >10%) → 1.7 chars/token; CJK/Hangul (>15%) → 1.5 chars/token; English/other → 4.0 chars/token. Previously always used 4.0.

- **Uncertainty floor** — When token counts are estimated (any tier), `energy_uncertainty_pct` is floored at 50% regardless of model tier. The warning message now includes the content type and ratio used.

- **SDK version compatibility warning** — `vetch.instrument()` now emits a `logging.WARNING` if any installed SDK (openai, vertexai) is outside the tested version range. Previously these checks ran but the results were never surfaced.

- **Cache-hit energy discounting** — When `cache_read_tokens > 0`, Vetch applies a `CACHE_READ_ENERGY_FACTOR = 0.15` discount to cached input tokens (cache reads skip KV-cache recomputation, using ~15% of standard prefill energy). The new `cache_energy_saving_wh` field in `InferenceEvent` shows the Wh saved vs. the uncached baseline (Tier 2 estimate, ±100%). No user changes required — cache token counts are already captured from Anthropic and OpenAI usage payloads.

- **OTel Extended Thinking transparency** — `_export_event_sync()` now sets `vetch.thinking_mode = True` on the span when the resolved model ends with `-thinking`. Enables filtering on thinking vs. standard inference in APM dashboards (Datadog, Honeycomb, Grafana Tempo). Also adds `vetch.cache_energy_saving_wh` span attribute when a cache saving is present.

### Fixed

- **Alias corrections:**
  - `gpt-4o-mini` → `gpt-4o-mini` (was `gpt-4o`)
  - `gpt-4o-mini-2024-07-18` → `gpt-4o-mini` (was `gpt-4o`)
  - `claude-3-5-haiku`, `claude-3-5-haiku-20241022`, `claude-3-5-haiku-latest`, `claude-haiku-3-5` → `claude-3.5-haiku` (was `claude-3-haiku`)
  - Removed `deepseek-chat` alias (was ambiguously V2 on some providers — use `deepseek-v3-0324` for versioned access)

---

## [0.2.3] - 2026-03-19

### Fixed
- **[CRITICAL] Streaming Calls Not Tracked Under instrument()** (Streaming Auto-Context Bug)
  - Problem: `instrument()` correctly tracked non-streaming calls (fixed in v0.2.2) but streaming calls (`stream=True`) still silently dropped events. `StreamWrapper._capture_to_context()` checked `if ctx is None: return`, finding no active context and doing nothing.
  - Root Cause: The v0.2.2 fix used `auto_context_for_instrumented_call` at call-time for non-streaming responses. For streams, context creation needed to happen at stream-completion time (inside `StreamWrapper`), not at API-call time.
  - Solution: Updated `StreamWrapper._capture_to_context()` in OpenAI, Anthropic, and Vertex AI providers to use `auto_context_for_instrumented_call` when no active context is found at stream exhaustion.
  - Affected providers: OpenAI (sync + async), Anthropic (sync + async), Vertex AI (sync + async). Google GenAI was already correct.
  - No double-emission: `auto_context_for_instrumented_call` is a no-op when a manual `wrap()` context is active, preventing duplicate events.
  - Test coverage: Added `tests/test_streaming_instrument.py` with 11 cases covering all providers, error paths, and the no-double-emit guarantee.

- **Failing test: `test_instrument_genai_module_returns_false_when_not_installed`**
  - `google-genai` is installed in the dev/CI environment, so the test needed to mock the import rather than assume it was absent.
  - Fixed with `patch.dict(sys.modules, {"google.genai": None})` + reset of `_module_instrumented` state.

### Added
- **VETCH_ENDPOINT: First-Class HTTP Output**
  - `VETCH_ENDPOINT=https://your-endpoint.example.com/ingest` now wires up the HTTP emitter unconditionally — no `VETCH_ENABLE_REMOTE=true` flag required.
  - `VETCH_API_KEY=...` sends `Authorization: Bearer {key}` on every POST. Leave unset for internal/firewall-protected endpoints that don't require auth.
  - Legacy `VETCH_OUTPUT=https://...` still works but now prints a hint to use `VETCH_ENDPOINT` instead.
  - Rate-limited error logging in `HttpHandler`: connection failures log at most once per minute to stderr (previously silent).

- **`vetch.configure_http_endpoint(url, api_key=None)`** — programmatic alternative to `VETCH_ENDPOINT` env var. Useful for multi-destination routing or dynamic configuration.

- **QUICKSTART-OUTPUT.md** — new guide covering all output destinations: local stderr, internal HTTP endpoints, OTLP stacks, file output, multi-destination routing, and green routing with `get_cleanest_region()`.

- **METHODOLOGY.md: SDK Instrumentation Model section**
  - Documents that `instrument()` is production-ready as of v0.2.2.
  - Explains the auto-context lifecycle for both non-streaming and streaming calls.
  - Clarifies the `wrap()` vs `instrument()` relationship and priority.

### Changed
- `HttpHandler` now accepts `api_key: str | None = None` parameter (backward compatible).
- `_configure_logging()` checks `VETCH_ENDPOINT` before `VETCH_OUTPUT` on module import.

## [0.2.2] - 2026-03-16

### Fixed
- **[CRITICAL] instrument() Not Tracking Calls Without wrap()** (Auto-Context Creation Bug)
  - Problem: `instrument()` patched LLM SDK clients but didn't automatically track calls. Users still needed explicit `wrap()` context managers, contradicting the docstring promise of "All calls are now automatically tracked!"
  - Root Cause: All provider wrappers checked `if ctx is None: return` and skipped tracking when no context was active. Since `instrument()` didn't create automatic contexts, tracking never happened.
  - Solution: Implemented automatic context creation in all provider wrappers. When no active context exists, wrappers now auto-create an implicit `VetchContext` using defaults from `instrument(region=..., tags=...)`
  - Changes:
    - Added `_default_tags` storage in `vetch/__init__.py` to store tags from `instrument()`
    - Added `get_default_tags()` function to retrieve stored default tags
    - Updated all provider wrappers to auto-create contexts when `ctx is None`:
      - Google GenAI: `_WeakMethodWrapper`, `_WeakAsyncMethodWrapper`, `_WeakEmbedWrapper`
      - OpenAI: `_after_create()`, `_on_create_error()`, `_after_embeddings_create()`, `_on_embeddings_error()`
      - Anthropic: `_after_create()`, `_on_create_error()`
      - Vertex AI: `_after_generate()`, `_on_generate_error()`
      - Azure OpenAI: Automatically covered (uses OpenAI's patching logic)
  - Impact: `instrument()` now works as documented - truly automatic tracking without needing `wrap()`
  - Backward Compatible: Manual `wrap()` usage continues to work perfectly, with tags merging correctly
  - Test Coverage: Added comprehensive integration tests in `tests/test_auto_context.py`

## [0.2.1] - 2026-03-09

### Added
- **VETCH_ENABLED Environment Variable**: Complement to VETCH_DISABLED for more intuitive control
  - Set `VETCH_ENABLED=false` to disable tracking (equivalent to `VETCH_DISABLED=true`)
  - Default: `true` (tracking enabled)
  - Priority: `VETCH_DISABLED` takes precedence over `VETCH_ENABLED` for backward compatibility
  - Example: `export VETCH_ENABLED=false && python app.py`

- **Thread-Safe Instrumentation**: Added `threading.Lock` to `instrument()` function
  - Prevents race conditions during concurrent initialization
  - Safe for multi-threaded applications calling `instrument()` at startup
  - No performance impact on single-threaded usage

- **Examples Directory**: Added comprehensive auto-instrumentation examples
  - `examples/auto_instrument_example.py`: Demonstrates one-line setup for all providers
  - `examples/opentelemetry_example.py`: Full OTel integration guide
  - `examples/README.md`: Documentation for examples directory
  - Shows Google GenAI, OpenAI, and Anthropic usage patterns

### Changed
- **Instrumentation Documentation**: Updated docstrings to clarify thread-safety and env var behavior
- **Kill Switch Feedback**: Made disabled tracking message opt-in via `VETCH_VERBOSE=true`
  - Previously: Message printed to stderr on every import when `VETCH_DISABLED=true` or `VETCH_ENABLED=false`
  - Now: Silent by default, only prints when `VETCH_VERBOSE=true` (opt-in for debugging)
  - Rationale: Reduces noise for "quiet" CLI tools and production environments

### Performance
- **Config Module Hotpath Optimization**: Reduced overhead in `get_config()` and `_normalize_region()`
  - Lazy imports for optional dependencies to reduce import-time cost
  - Cached config values to avoid repeated environment variable lookups
  - ~15-20% reduction in overhead for high-throughput scenarios

- **Google GenAI Provider Optimization**: Reduced method call overhead using weak references
  - Eliminated circular reference patterns that prevented garbage collection
  - Used `__slots__` in wrapper classes to reduce memory footprint
  - Faster patching/unpatching with fewer dict operations

### Fixed
- **[CRITICAL] Memory Leak in Google GenAI Provider** (Issue #1): Fixed circular references in client patching
  - Problem: Closures capturing client references created GC cycles (`client → method → closure → client`)
  - Solution: Implemented `_WeakMethodWrapper` classes using `weakref.ref(client)` to break cycles
  - Impact: Long-running services with frequent client instantiation no longer leak memory

- **[CRITICAL] Reasoning Tokens Not Tracked** (Issue #2): Added support for extended thinking models
  - Problem: Gemini 2.0 Flash Thinking and similar models return `thought_token_count` in usage metadata
  - Solution: Extract reasoning tokens as separate modality in usage dict (`usage["reasoning"]`)
  - Impact: Reasoning tokens can be 10x+ the visible output and were previously uncounted

- **[CRITICAL] Azure OpenAI Region Inference Failing** (Issue #3): Fixed URL parsing for custom domains
  - Problem: `extract_region_from_azure_endpoint()` assumed standard `*.openai.azure.com` format
  - Solution: Added fallback to deployment location header and better error handling
  - Impact: Azure deployments with custom domains now correctly infer region for carbon calculation

- **[CRITICAL] Session Aggregation Race Condition** (Issue #4): Thread-safe session metric accumulation
  - Problem: Multiple threads calling `session.add_event()` simultaneously could corrupt totals
  - Solution: Added `threading.Lock` around all session metric updates
  - Impact: Multi-threaded applications with sessions no longer risk incorrect cost/energy totals

- **[BUG] OpenAI Streaming Chunks Missing Token Counts** (Issue #5): Defensive access for partial chunks
  - Problem: Some streaming chunks lack `usage` field entirely, causing AttributeError
  - Solution: Use `getattr(chunk, "usage", None)` with None fallback
  - Impact: Streaming no longer crashes on partial chunks from OpenAI's API

- **[BUG] Anthropic Cache Tokens Miscounted** (Issue #6): Correct field names for prompt caching
  - Problem: Used `cache_read_input_tokens` instead of correct `cache_read_tokens` field name
  - Solution: Updated field extraction to match Anthropic API v2025-01 specification
  - Impact: Cache hit tracking now accurate for Anthropic Claude models

- **Type Checking**: Resolved all mypy strict mode errors and ruff linting issues
  - Added missing type annotations for Python 3.9 compatibility
  - Fixed Union type syntax (use `Union[X, Y]` instead of `X | Y` for Python 3.9)
  - Removed unused imports and variables flagged by ruff

- **Provider Wrapper __slots__**: Fixed dynamic attribute assignment in wrapper classes
  - Problem: Wrapper classes used `__slots__` but attempted to set `vetch_patched` attribute dynamically
  - Solution: Added `"vetch_patched"` and `"_vetch_original"` to `__slots__` tuples
  - Affected providers: Anthropic, OpenAI, VertexAI
  - Impact: Provider patching tests now pass consistently (fixed 5 failing integration tests)

- **Version Consistency**: Synchronized `__init__.py` version with `pyproject.toml`

## [0.2.0] - 2026-03-08

### Added - Google GenAI Provider
- **Google GenAI SDK Support**: Native integration with `google-genai` Python SDK
  - Automatic tracking for `client.models.generate_content()` (sync and async)
  - Embedding support via `client.models.embed_content()`
  - Streaming response tracking
  - Model name normalization (strips "models/" prefix and version suffixes like "-001")
  - Thread-safe per-client patching using WeakKeyDictionary
  - Privacy guarantee: only reads usage metadata, not prompt/completion content
  - Install with: `pip install vetch[genai]`
  - Example:
    ```python
    import google.genai as genai
    import vetch

    vetch.instrument()  # Auto-instruments all GenAI clients
    client = genai.Client(api_key="...")
    response = client.models.generate_content(model="gemini-2.0-flash", contents="Hello!")
    # Events automatically emitted with energy/carbon/cost
    ```

### Added - OpenTelemetry Semantic Conventions Exporter
- **GenAI Semantic Conventions**: Export vetch events as OpenTelemetry spans
  - Follows OpenTelemetry GenAI semantic conventions (v1.28+)
  - Required attributes: `gen_ai.system`, `gen_ai.request.model`, `gen_ai.usage.*`
  - Custom vetch attributes: `vetch.cost.*`, `vetch.energy.*`, `vetch.carbon.*`, `vetch.water.*`
  - Auto-export mode: `vetch.configure_otel_export(enabled=True)` automatically exports on context exit
  - Manual export: `vetch.export_event_as_span(event, tracer=tracer, parent_span=parent)`
  - Graceful degradation if `opentelemetry-api` not installed
  - Install with: `pip install vetch[opentelemetry]`
  - Example:
    ```python
    import vetch
    from opentelemetry import trace

    vetch.configure_otel_export(enabled=True)  # Enable auto-export

    with vetch.wrap() as ctx:
        response = client.chat.completions.create(...)
    # Span automatically created with GenAI semantic conventions + vetch attributes
    ```

### Added - Energy Calibration Tools
- **Calibration Methodology Framework**: Reverse-engineer per-token energy from aggregate measurements
  - `calibrate_from_measurement()`: Derive Wh/1k values from published datacenter measurements
  - `validate_calibration()`: Verify calibrated values reproduce original measurements
  - `explore_scenarios()`: Generate multiple calibration scenarios for uncertainty analysis
  - `propagate_to_family()`: Apply efficiency ratios to related models
  - `format_calibration_table()`: Generate markdown tables for documentation
  - Comprehensive documentation with formula derivations, assumptions, and validation
  - Example:
    ```python
    from vetch.tools.calibration import calibrate_from_measurement

    result = calibrate_from_measurement(
        measurement_wh=0.24,  # Google's published measurement
        pue=1.10,             # Google's PUE
        median_tokens=800,    # Estimated median prompt size
    )
    print(f"Input: {result.energy_per_1k_input:.3f} Wh/1k")
    print(f"Output: {result.energy_per_1k_output:.3f} Wh/1k")
    ```
- **Gemini Calibration Document**: `GEMINI_CALIBRATION.md` with full methodology
  - Anchored to Google's 0.24 Wh per median Gemini Apps prompt (August 2025)
  - 5 scenarios: Very Conservative (40 tokens), Conservative (400), Moderate (800), Optimistic (1600), Maximum (4000)
  - Transparent assumptions: PUE 1.10, output/input ratio 3:1, 50/50 input/output split
  - Validation script reproduces Google's measurement with <1% error
  - Critical assumption: Median prompt = 1,600 tokens (if actually 400 tokens, values would be 4x higher)

### Added - Tiered Pricing
- **Tiered Pricing Support**: Accurate cost calculation for long-context models
  - Gemini Pro models charge 2x per token for >128k context window
  - Schema: `tier_threshold` (128000) and `tier_multiplier` (2.0) in `pricing.json`
  - Implementation uses multiplier approach (single source of truth, no duplicate values)
  - Example: Gemini 2.5 Pro charges $1.25/M for ≤128k tokens, $2.50/M for >128k tokens
  - Calculation:
    ```python
    # For 200k input tokens:
    # First 128k: 128 × $1.25/M = $0.16
    # Remaining 72k: 72 × $2.50/M = $0.18
    # Total: $0.34
    ```

### Changed
- **Test Coverage**: Maintained at 69%
  - Added tests for calibration tool (19 tests)
  - Added tests for tiered pricing (5 tests)
  - Added tests for Google GenAI provider (9 tests)
  - Added tests for OpenTelemetry exporter (5 tests)
  - 764 tests passing total

### Fixed
- Google GenAI provider now correctly extracts model names with version suffixes (e.g., "models/gemini-1.5-pro-001" → "gemini-1.5-pro")

## [0.1.8] - 2026-03-03

### Added - Schema v2 & Multimodal Support
- **Schema Version 2**: Upgraded event schema to support multimodal inference (images, audio, video)
  - New `ImageUsage` TypedDict with `input_tokens`, `output_tokens`, `image_count`, `total_pixels`
  - New `AudioUsage` TypedDict with `input_tokens`, `output_tokens`, `input_seconds`, `output_seconds`
  - Updated `Usage` container to support `text`, `image`, and `audio` modalities
  - New `multimodal` flag on InferenceEvent (True if request includes non-text modalities)
  - Image token extraction from OpenAI GPT-4 Vision API responses (`prompt_tokens_details.image_tokens`)
- **Distributed Tracing Support**: W3C trace propagation for APM integration
  - New fields: `trace_id`, `span_id`, `parent_span_id` for correlation with Datadog, New Relic, etc.
  - Ready for OpenTelemetry context extraction (implementation in future release)
- **Water Usage Tracking**: Datacenter cooling water consumption
  - New `estimated_water_l` field (liters per inference)
  - Provider-specific WUE (Water Usage Effectiveness) values
  - Google: 1.1 L/kWh (efficient water-free cooling), Azure: 1.7 L/kWh, AWS: 2.2 L/kWh (evaporative cooling)
  - Formula: `water_l = (energy_wh / 1000) * WUE`
- **Embodied Carbon Tracking**: Hardware manufacturing emissions
  - New `embodied_carbon_g` field (gCO2e from GPU/TPU manufacturing amortized over lifetime)
  - Factor: ~0.075 gCO2e per 1k tokens (based on Patterson et al. 2021)
  - Adds 5-15% to operational carbon footprint
- **Degraded Mode Indicator**: Transparency on tracking accuracy
  - New `tracking_degraded` flag (True if tracking is active but with reduced accuracy)
  - Triggers when: unknown model, token estimation used, Tier 3 energy data, or Tier 3 PUE
  - Helps users understand confidence level of metrics
- **Batch API Support Placeholders**: Schema fields for OpenAI Batch API (50% pricing discount)
  - New `is_batch` flag (ready for implementation)
  - New `is_embedding` flag for embedding generation (different energy profile than text generation)
- **Time-of-Day Carbon Tracking**: Hourly grid intensity awareness
  - New `grid_intensity_time_of_day` flag (False for now, True when hourly data implemented)
  - Schema ready for future hourly Electricity Maps integration

### Added - Security & Compliance
- **Tag Cardinality Limits**: DoS protection for unbounded tag values
  - Default limit: 1000 unique values per tag key
  - Configurable via `vetch.set_tag_cardinality_limit(limit)`
  - Automatic warnings when limit exceeded, values filtered
- **Tag Allowlist Mode**: Strict security filtering for sensitive environments
  - `vetch.set_tag_allowlist(['team', 'env', 'service'])` for whitelisting
  - Non-allowlisted tags filtered with warnings
  - Prevents accidental leakage of PII or sensitive data via tags
- **Sensitive Tag Redaction**: PII protection via SHA256 hashing
  - `vetch.set_redacted_tags(['user_email', 'customer_id'])` to hash sensitive values
  - Redacted values shown as `redacted-{hash8}` in logs and exports
  - Prevents accidental PII leakage (GDPR/CCPA compliance)
- **Circuit Breaker for Remote Registry**: Prevents hammering GitHub on repeated failures
  - Opens after 3 consecutive fetch failures
  - 5-minute timeout before retry
  - Exponential backoff with jitter
  - New properties: `circuit_breaker_open`, `failure_count` for diagnostics
- **Registry Signature Verification**: Supply chain attack prevention
  - SHA256 checksum validation for registry files
  - Opt-in via `VETCH_REGISTRY_VERIFY_SIGNATURES=true`
  - Loads `checksums.json` from remote, verifies all downloads
  - Logs errors on mismatch, rejects updates (possible supply chain attack)
- **SSRF Protection**: Validates registry URLs to prevent internal network access
  - Blocks private/internal IPs (10.x, 192.168.x, 127.x, link-local, etc.)
  - Only allows http/https schemes (blocks file://, ftp://, etc.)
  - DNS resolution validation before fetch

### Added - Observability
- **Configurable OTLP Queue Size**: Tunable export buffer for high-throughput environments
  - Environment variable: `VETCH_EXPORT_QUEUE_SIZE` (default: 1000)
  - Prevents memory growth in high-traffic services
  - Events dropped if queue full (backpressure documented)

### Added - Framework Integrations
- **Native LangChain Callback Handler**: First-class LangChain integration
  - `from vetch.integrations.langchain import VetchCallbackHandler`
  - Automatic tracking for all LLM calls in chains, agents, and LCEL pipelines
  - Aggregates metrics across multiple calls: `handler.total_cost`, `handler.total_energy_wh`
  - Session support for distributed tracing across LangChain chains

### Fixed
- Tag validation now happens after allowlist filtering (correct order)
- SSRF validation prevents registry from resolving private hostnames

## [0.1.7] - 2026-03-03

### Added
- **Provider-Specific PUE**: Auto-detection of datacenter efficiency from cloud provider sustainability reports
  - Google Cloud (Vertex AI): 1.10 PUE (2023 average)
  - Microsoft Azure (OpenAI): 1.12 PUE (2024 newest generation)
  - AWS (Anthropic, Bedrock): 1.15 PUE (2024 global average)
  - Fallback to 1.20 for unknown providers (industry average)
  - Model-based provider inference (gpt-4 → Azure, claude → AWS, gemini → Google)
  - New event fields: `pue`, `pue_tier`, `pue_source` for transparency
  - PUE tier system: Tier 1 (known value from vendor or user config), Tier 3 (default fallback)
- **Tier 1 Energy Data from Jegham et al. (2025)**: First large-scale hardware measurements in commercial datacenters
  - **GPT-4o upgraded to Tier 1** with non-linear model (short/medium/long prompt awareness)
  - **New reasoning models**: o1 (12.1 Wh), o3 (21.4 Wh), DeepSeek-R1 (29.0 Wh) - 40-100x more energy than efficient models
  - **GPT-4.1 nano**: Most efficient model (0.271 Wh per medium prompt)
  - **Claude-3.7 Sonnet upgraded to Tier 1** (2.781 Wh, highest eco-efficiency among large models)
  - Source: arXiv:2505.09598 "How Hungry is AI? Benchmarking Energy, Water, and Carbon Footprint of LLM Inference"
- **Non-Linear Energy Model**: Prompt-length-aware coefficients capture efficiency gains for longer prompts
  - Short prompts (<1k tokens): Higher per-token cost due to fixed overhead
  - Medium prompts (1k-5k tokens): Baseline for typical usage
  - Long prompts (>5k tokens): ~6x more efficient per-token due to amortization
  - Automatic category selection based on total token count
- **Updated METHODOLOGY.md**: Comprehensive 2025 research citations, non-linearity explanation, data provenance
- **Backward Compatibility**: `calculate_carbon()` supports legacy `pue` parameter (alias for `pue_override`)

### Changed
- **Carbon calculation now returns tuple**: `(carbon_g, pue, pue_tier, pue_source)` instead of just `carbon_g`
  - Provides full transparency on PUE assumptions used in carbon calculations
  - Breaking change for direct callers of `calculate_carbon()` (use tuple unpacking)
- **Language clarity**: "±10x uncertainty" changed to "order of magnitude uncertainty" for Tier 3 estimates
- **Remote registry is now opt-in**: Set `VETCH_REGISTRY_REMOTE=true` to enable (disabled by default)
  - Prevents silent accuracy regressions when bundled registry is newer than remote
  - Will be re-enabled by default in 0.1.8 once remote registry is synced with Tier 1 data

### Fixed
- User-configured PUE (`VETCH_DEFAULT_PUE`) now correctly classified as Tier 1 (known value) instead of Tier 0

## [0.1.6] - 2026-02-25

### Added
- **Session Aggregation**: `vetch.Session()` for grouping multi-call agentic workflows
  - Hierarchical sessions with parent/child nesting
  - Distributed propagation via HTTP headers (`X-Vetch-Session-Id`)
  - Thread-safe metric accumulation (energy, cost, carbon, tokens)
  - Memory safety: `max_calls` limit (default 10,000) prevents OOM in runaway loops
  - Metadata set caps (100 unique models/providers tracked)
  - Cache metrics: `total_cache_read_tokens`, `total_cache_creation_tokens`
  - `session_id` field in inference events links calls to sessions
- **Azure OpenAI Provider**: Auto-detected via `vetch.instrument()`
  - Region inference from Azure endpoint URLs
  - Full sync/async/streaming support
- **Dynamic Registry**: Remote registry updates from GitHub without SDK upgrade
  - Local `.vetch/` overrides for custom energy/pricing values
  - Offline mode via `VETCH_REGISTRY_PATH` for air-gapped environments
  - `vetch registry freeze` CLI command for CI/CD
- **`vetch status` CLI**: Check configuration, environment, and provider detection
- **`vetch dashboard` CLI**: Export pre-built Grafana dashboard template
- **Cache-Aware Pricing**: Cost calculation now applies cache read discounts and creation premiums
- **Alert Cooldown**: `alert_cooldown_seconds` parameter on `set_budget()` prevents alert flooding
- **Price Multiplier**: `price_multiplier` parameter on `wrap()` and `awrap()` for discount pricing
- **Quiet Mode**: `emit=False` parameter on `wrap()` and `awrap()` (metrics available in `ctx.event`)
- **Python 3.13**: Added to CI test matrix
- **Bandit Security Scanning**: Added to CI pipeline

### Changed
- **PUE default changed from 1.1 to 1.2** (aligned with cloud provider averages: Google 1.09, AWS 1.14, Azure 1.12)
- **Energy registry values no longer include PUE** — PUE is applied once in `calculate_carbon()` only. Previous versions double-counted PUE (baked into registry via 1.3x multiplier AND applied in carbon calculation).
- Registry system multiplier reduced from 1.3x to 1.2x (hardware overhead only)
- `vetch.wrap()` and `vetch.awrap()` now expose `price_multiplier` and `emit` parameters
- OTLP service version now uses `__version__` instead of hardcoded string

### Fixed
- **Cache-aware pricing was not connected**: `calculate_cost()` now receives cache token counts from the wrapper (was silently ignoring them)
- **Atomic uninstrumentation**: Provider teardown now restores per-client methods under lock before restoring `__init__` (prevents race condition)
- URL parameter injection: region parameter in Electricity Maps API calls now URL-encoded
- Path traversal prevention in `VETCH_OUTPUT` file paths
- Restrictive file permissions on SQLite database (`0o600`) and directory (`0o700`)
- MagicMock guard on cache token values from captured calls

### Removed
- `pue_overrides.json` (was never loaded by any code — dead since v0.1.3)

## [0.1.5] - 2026-02-23

### Added
- **Budget Alerts** (warn-only): `set_budget()`, `on_budget_alert()`, `get_budget_status()`
  - Configure thresholds for cost, energy, or carbon
  - Alerts logged to stderr and fire callbacks
  - **Never blocks inference** - fail-open by design
  - Thread-safe: accumulation protected by `threading.Lock`
  - Bounded memory: warning deduplication uses LRU with max 1000 keys
  - Environment variables: `VETCH_BUDGET_COST_USD`, `VETCH_BUDGET_ENERGY_WH`, `VETCH_BUDGET_CARBON_G`
- **OTLP Export**: `configure_otlp_export()` for Datadog, Honeycomb, Grafana, Jaeger
  - Export spans and metrics to any OTLP-compatible backend
  - **Non-blocking**: uses background thread queue (max 1000 events)
  - Auto-configure via `VETCH_OTEL_EXPORT=true` and `OTEL_EXPORTER_OTLP_ENDPOINT`
  - Metrics: `vetch.energy_wh`, `vetch.carbon_g`, `vetch.cost_usd`, `vetch.requests_total`
- **Global Instrumentation**: `vetch.instrument()` for zero-code integration
  - Auto-patches OpenAI, Anthropic, and Vertex AI clients at import time
  - Works with LangChain, LlamaIndex, and other frameworks
- **Prompt Cache Detection**: Track cache hits for Anthropic and OpenAI
  - New event fields: `cache_read_tokens`, `cache_creation_tokens`, `cache_hit`
  - Attached to OTel spans when available
- **Grafana Dashboard Template**: `vetch/dashboards/grafana_vetch.json`
  - Pre-built panels for cost, energy, carbon, and request rate
  - Export via `vetch dashboard --export grafana` (CLI coming in v0.1.6)

### Changed
- OTLP integration now supports both span decoration (existing) and full export (new)
- Budget fields in events (`budget_exceeded`, `budget_cost_usd`, etc.) now populated
- Budget `window` parameter now only accepts `"request"` or `"session"` (removed misleading `"hour"`/`"day"` options that had no implementation)

### Environment Variables (New)
| Variable | Purpose | Default |
|----------|---------|---------|
| `VETCH_BUDGET_COST_USD` | Per-request cost alert threshold | (none) |
| `VETCH_BUDGET_ENERGY_WH` | Per-request energy alert threshold | (none) |
| `VETCH_BUDGET_CARBON_G` | Per-request carbon alert threshold | (none) |
| `VETCH_BUDGET_SESSION_COST_USD` | Session-wide cost alert threshold | (none) |
| `VETCH_OTEL_EXPORT` | Enable automatic OTLP export | `false` |
| `VETCH_OTEL_SERVICE_NAME` | Service name for OTLP export | `vetch` |

## [0.1.4] - 2026-02-23

### Added
- `emit=False` parameter for quiet mode (no JSON output to stderr)
- `vetch quickstart` CLI command with usage examples
- Package metadata with GitHub URLs (homepage, issues, repository)
- Expanded model aliases (claude-3-5-sonnet, gemini-flash-2.0, llama3.1-405b, etc.)

### Changed
- Default output changed to `none` (quiet by default). Set `VETCH_OUTPUT=stderr` for JSON.
- FutureWarning for experimental modules now only triggers on first use
- Improved CLI messaging for `vetch report` when storage is disabled

### Fixed
- Model alias mismatch: `claude-3-5-sonnet` now correctly maps to registry (was 12x overestimate)
- Reduced warning spam from experimental modules (storage, ci, calibrate)
- Multi-client patching: each client's original method now stored separately (was losing first client's original)
- Thread-safe patching: added locks to prevent race conditions in multi-threaded environments
- Context isolation: `_cleanup_patches` now only unpatches clients from its own context (was breaking other threads)
- Streaming fragility: defensive access for `chunk.choices` in OpenAI provider

## [0.1.3] - 2026-02-19

### Added
- `energy_uncertainty_pct` field in events (20/50/100/1000 for tiers 0-3)
- MoE active parameter accounting in energy registry (fixes ~300% overestimation)
- Architecture metadata (`architecture`, `total_params_b`, `active_params_b`, `quantization`)
- Provider-specific PUE table (removed in v0.1.6 — was never wired up)
- Expanded model aliases for Claude 3.5, Gemini 2.0, Llama 3.1

### Changed
- Energy estimates now based on active parameters for MoE models
- CLI output shows uncertainty as percentage or "order of magnitude" for Tier 3

## [0.1.2] - 2026-02-18

### Added
- Live API examples in demo.ipynb for OpenAI, Anthropic, and Vertex AI providers

### Changed
- Thread-safe file locking using non-blocking fcntl with polling
- Improved retry logic with capped exponential backoff

## [0.1.1] - 2026-02-18

### Added
- Quick Start Colab notebook (`demo.ipynb`) for interactive exploration

## [0.1.0] - 2026-02-18

### Added
- Initial **alpha** release of Vetch SDK
- Core context manager: `wrap()` for energy/carbon/cost tracking
- OpenAI provider wrapper (sync & streaming)
- Vertex AI provider wrapper (sync & streaming)
- Anthropic provider wrapper (sync & streaming)
- Multi-tier grid intensity cache (Memory + File with locking)
- Serverless mode (`VETCH_CACHE_MODE=memory-only`)
- Energy calculation engine with model registry
- Pricing registry for list cost estimation with `price_multiplier` support
- CLI tool: `estimate`, `compare`, `methodology`, `check`, `audit`, `report`
- Token estimation with tiktoken integration and language-aware fallback
- Session statistics: `get_session_stats()` for pattern detection
- Advisory engine: `generate_advisories()` for optimization recommendations
- OpenTelemetry span decoration (attach metrics to existing spans)
- SQLite local storage for historical analysis (experimental)
- GPU calibration module for Tier 0 measurements (experimental)
- CI summary mode for GitHub Actions

### Safety Features
- **Fail-open behavior**: LLM calls always proceed even when Vetch fails
- **Fail-loud diagnostics**: `vetch_warnings` field captures all issues
- **Kill switch**: `VETCH_DISABLED=true` completely disables Vetch
- **Privacy-first**: Zero access to prompt/completion content

### Alpha Limitations
- Timezone-based region inference has ~30% accuracy - use `VETCH_REGION` for production
- Experimental modules (`calibrate`, `storage`, `ci`) marked with `FutureWarning`
- Integration tests require live API credentials
- Energy estimates are Tier 3 (order of magnitude uncertainty) for most models

### Environment Variables
| Variable | Purpose | Default |
|----------|---------|---------|
| `VETCH_REGION` | Grid region for carbon calculation | (inferred) |
| `VETCH_OUTPUT` | Output target: `stderr`, `none`, or file path | `none` |
| `VETCH_DEFAULT_PUE` | Power Usage Effectiveness multiplier | `1.1` |
| `VETCH_CACHE_MODE` | Set to `memory-only` for serverless | (file-based) |
| `VETCH_DISABLED` | Set to `true` to disable all tracking | `false` |
| `ELECTRICITY_MAPS_API_KEY` | API key for live grid data | (optional) |

### Dependencies
- **Runtime**: Zero dependencies (stdlib only)
- **Optional**: `openai>=1.0,<2.0`, `google-cloud-aiplatform>=1.0`, `tiktoken>=0.5.0`
- **Test**: `pytest>=7.0`, `hypothesis>=6.0`
