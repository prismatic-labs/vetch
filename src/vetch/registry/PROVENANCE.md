# Vetch Energy Registry Provenance

This document details the methodology and sources used for the Tier 3 (Estimated) values in `energy.json`.

## Methodology Overview

All Tier 3 values are derived using a **Proxy Scaling Model**. Since model providers do not currently publish per-inference energy data, we use three primary signals:

1.  **Parameter Count Proxies**: We map models to their estimated parameter counts (e.g., GPT-4 ~1.8T MoE, Llama-3-70B).
2.  **Hardware Efficiency Baselines**: We assume inference on NVIDIA H100 or A100 GPUs. Efficiency is calculated using a baseline of ~0.2 - 0.5 Joules per parameter per token, adjusted for MoE (Mixture of Experts) activation ratios.
3.  **The 1:3 Input-to-Output Heuristic**:
    *   **Input (Prefill)**: KV-cache population. This is compute-bound but highly parallelizable.
    *   **Output (Decode)**: Autoregressive generation. This is memory-bandwidth bound and requires one full forward pass per token.
    *   *Source*: Based on architectural analysis in *Pope et al. (2022) "Efficiently Scaling Transformer Inference"*.

## Model-Specific Baselines

### GPT-4 Family
*   **Source**: Estimates from *SemiAnalysis* blog and *Luccioni et al. (2023) "Power Hungry Processing"*.
*   **Logic**: Scaled from Bloom (175B) measurements, adjusted for the MoE architecture which reduces active parameters per token while maintaining high memory overhead.

### Claude 3 Family
*   **Source**: Benchmarked latency scaling relative to GPT-4.
*   **Logic**: Energy is correlated with latency under similar load. Claude 3 Opus displays latency patterns consistent with ~1.5x the compute intensity of GPT-4 Turbo.

### Llama 3 Family
*   **Source**: Meta's published training energy, reverse-scaled for inference ratios.
*   **Logic**: Uses official 70B parameter count as the anchor point for the registry's linear scaling.

## Uncertainty Margin
**Confidence Level: Low (order of magnitude)**

### The 1.2x Hardware Overhead Multiplier

Registry values represent **IT equipment energy** (GPU + server overhead), *not* total facility energy. PUE is applied separately in `calculate_carbon()`.

To account for non-GPU server components, we apply a **1.2x Hardware Overhead Multiplier** to raw GPU benchmarks:

*   **Networking, CPU host coordination, and memory-bandwidth idle draw**: 1.2x

This multiplier covers the energy consumed by server components beyond the GPU itself (CPUs, DRAM, NVLink, host networking). It does **not** include data center cooling or power distribution — those are accounted for by the PUE factor applied during carbon calculation.

**PUE (Power Usage Effectiveness)** is applied separately in `calculate_carbon()` with a configurable default of 1.2, based on:
*   Google: 1.09 (fleet average, Google 2026 Environmental Report, FY2025)
*   AWS: 1.14 (AWS 2025 Sustainability Report, global average)
*   Azure: 1.12 (Microsoft 2025 Environmental Sustainability Report, newest-gen)
*   Industry average: ~1.54 (Uptime Institute 2025)

Override via `VETCH_DEFAULT_PUE` environment variable.

### Model Assumptions and Limitations

*   Energy per token is modeled as **independent of context length**. In reality, output token energy increases with KV-cache size (longer inputs → more expensive outputs). This is a known simplification.
*   **Batch size effects** are not modeled. Higher batch sizes improve throughput efficiency but are provider-controlled.

These values are intended for **relative comparison** and **trend analysis**, not audit-grade reporting.

## Tier 1 Entries: Jegham et al. (2025)

As of v0.2.4, most major commercial models are upgraded to **Tier 1** using empirical measurements from:

> Jegham, N. et al. (2025). "How Hungry is AI? Benchmarking Energy, Water, and Carbon Footprint of LLM Inference." arXiv:2505.09598 (current: v6, revised 2025-11-24)

### Coverage (v0.2.4)

**Jegham-measured (Tier 1, prompt-length-aware):**
GPT-4 Turbo, GPT-4o, GPT-4o-mini, GPT-4.1, GPT-4.1-mini, GPT-4.1-nano, GPT-4.5, o1, o3, o3-mini, o4-mini, DeepSeek-R1, DeepSeek-V3, LLaMA 3 70B, LLaMA 3.1 8B/70B/405B, LLaMA 3.3 70B, Claude 3.5 Sonnet, Claude 3.5 Haiku, Claude 3.7 Sonnet, Claude 3.7 Sonnet (Extended Thinking)

**From v6 (read 2026-12-05, arXiv:2505.09598v6 Table 4):** Claude 3.5 Sonnet (0.973 / 3.638 / 7.772 Wh per short / medium / long query), Claude 3.5 Haiku (0.975 / 4.464 / 8.010) and LLaMA 3 70B (0.861 / 2.871; no long figure, so long prompts use the medium one) moved from Tier 3 to Tier 1. Claude 3.7 Sonnet was updated to v6 (0.950 / 2.989 / 5.671; medium was 2.781 in the version first used). The registry had these three at 6 to 28 times below the published figures, outside its own ±1000% band.

**Proxies re-based (2026-12-05):** every Tier 3 Claude row now takes the measured values of its nearest measured sibling instead of a parameter-count guess. Sonnet 4 to 5.5 take Claude 3.7 Sonnet's, the most recent Sonnet measured. Opus 4 to 5.5, Fable and Mythos take the same, as the largest Anthropic model measured, so they are likely low for larger models. Haiku 4.5 and 5.5 and Claude 3 Haiku take Claude 3.5 Haiku's. Claude 3 Sonnet and Claude 3 Opus take Claude 3.5 Sonnet's. One consequence to know: the paper measured 3.5 Haiku above 3.5 Sonnet at every prompt size, so the Haiku proxies now report more energy than the Sonnet and Opus ones. That is what the measurements say, not a known property of the newer models.

**Note on source version:** The other Tier 1 rows were taken from earlier versions of the paper and have not been reconciled with v6. For GPT-4.1 the medium figure moved from about 2.5 to 3.161 Wh. Rows taken from v6 cite it in their `basis`.

**No Jegham coverage (Google models, Tier 3):**
Jegham et al. (2025) does **not** cover any Google/Gemini models. Gemini 2.0 Flash is anchored to Google's published 0.24 Wh median Gemini Apps text prompt, but that source does not publish token counts, input/output split, or per-model coefficients, so it remains Tier 3. Gemini 2.5 Flash and Pro also use Tier 3 proxy estimates only.

### Methodology

Jegham reports per-query energy (Wh) for three prompt scenarios:
- **Short:** 100 input + 300 output tokens
- **Medium:** 1,000 input + 1,000 output tokens
- **Long:** 10,000 input + 1,500 output tokens

Per-token coefficients are derived using the 3:1 output/input ratio:
```
wh_in  = E_wh × 1000 / (in_tokens + 3 × out_tokens)
wh_out = 3 × wh_in
```

**Limitation:** The 3:1 ratio is an architectural assumption from Pope et al. (2022), not a direct per-phase measurement from Jegham's data. Jegham reports per-query totals only; the input/output split is inferred. Phase-aligned benchmarks (e.g. TokenPowerBench, arXiv:2512.03024) provide prefill/decode attribution directly. Future registry entries may adopt per-phase fields (`prefill_wh_per_1k`, `decode_wh_per_1k`) once phase-level measurements are validated against the same infrastructure scope. Existing entries use the 3:1 heuristic for compatibility and should not be compared directly to phase-aligned figures without accounting for this difference.

### PUE Handling (Critical)

Jegham's per-query figures **include** datacenter overhead: Section 4.2 says "PUE factor is also incorporated to account for datacenter-level overheads", and Section 5.3 gives "0.42 Wh (±0.13 Wh) for a short GPT-4o prompt (0.37 Wh without datacenter overhead)". The registry therefore divides each figure by the PUE of the host the paper assumed (AWS 1.14, Azure 1.12) and stores IT-equipment energy only. Vetch applies PUE once, in `calculate_carbon()`. Never apply PUE to registry values directly: that was the v0.1.6 double-counting bug.

### Extended Thinking Auto-Detection (v0.2.4)

When `thinking={"type": "enabled"}` is passed to `anthropic.messages.create()`, Vetch automatically appends `-thinking` to the model name before registry lookup. This resolves to `claude-3.7-sonnet-thinking` which has higher energy coefficients reflecting measured Extended Thinking overhead.

### Known Registry Gaps

**Indic scripts** — Devanagari, Bengali, Tamil, and similar scripts tokenize poorly in all current models (3–8 Unicode code points per token). The char-count fallback will underestimate token counts for Indic text.

## Measurement Kind Taxonomy

Each registry source can be classified by how its energy data was obtained. This is prose-only for now; it is not yet a JSON field in `energy.json`. The taxonomy is intended to guide future provenance documentation and to clarify which sources can support Tier promotion.

| Kind | Definition | Tier eligibility |
|---|---|---|
| `api_observed` | Measured at the provider API boundary in commercial infrastructure | Tier 1 eligible with publication and clear methodology |
| `provider_disclosure` | Vendor-published aggregate or product-level figure; no per-model or per-token breakdown | Sanity anchor only; not Tier 1 |
| `local_measurement` | User-calibrated via GPU sensors (pynvml, rocm-smi) on owned hardware | Tier 0 (user-calibrated) or Tier 2 (crowdsourced via `vetch calibrate --submit`) |
| `proxy` | Derived from parameter counts, architecture class, or similar-model analogy | Always Tier 3 |

**Key distinctions:**

- `api_observed` is the only kind eligible for automatic Tier 1 promotion. It requires a peer-reviewed publication or official provider disclosure with a stated measurement methodology and scope.
- `provider_disclosure` data (Google's 0.24 Wh median Gemini Apps prompt; OpenAI's 0.34 Wh average ChatGPT query) gives a useful sanity anchor against aggregate product behaviour but cannot substitute for per-model, per-token coefficients. These sources stay at Tier 3.
- `local_measurement` via TokenPowerBench (arXiv:2512.03024) or `vetch calibrate` reaches Tier 0 on the user's own hardware. Submitted aggregates reach Tier 2 once sample size and methodology quality thresholds are met.
- `proxy` is always Tier 3 regardless of how carefully the scaling model is constructed.

The existing Jegham-derived entries are `api_observed`. The GPT-5 family entries are `proxy`. All Gemini entries are currently `proxy` with a `provider_disclosure` sanity check noted in GEMINI_CALIBRATION.md.

## Research Context: Cost of Reasoning Strategies

From Aglin et al. (2026), arXiv:2603.20224 — "Beyond Test-Time Compute Strategies: Advocating Energy-per-Token in LLM Inference":

- **Chain-of-thought prompting on smaller models uses 120–150× more energy** than baseline inference for the same task, due to dramatically longer output sequences.
- **Majority voting** adds 72–177% energy with minimal accuracy improvement.
- The paper advocates intelligent query routing — selectively deploying reasoning techniques only where task complexity justifies the cost — rather than applying CoT or extended thinking universally.

**Relationship to vetch's Extended Thinking tracking:** The 2–4× energy overhead vetch measures for `claude-3.7-sonnet-thinking` reflects API-level measurement at medium prompt length. The 120–150× figure is a task-level finding for CoT on small models (LLaMA 1B/8B on MMLU), where reasoning overhead dominates. Both are valid in their context — the Aglin figure illustrates the extreme end of the reasoning cost spectrum.

**Registry implication:** Vetch currently has no mechanism to track whether a reasoning strategy (CoT prompt, extended thinking, majority voting) was used. `vetch.thinking_mode` (added v0.2.4) covers the Extended Thinking case explicitly. General CoT via prompt engineering remains invisible to the SDK.

## Registry freshness process

The registry drifts behind reality every time a provider ships a model. When a new
frontier model appears:

1. **Energy** — add an `energy.json` row. If no direct measurement or Jegham entry
   exists, proxy from the nearest same-class prior-gen sibling (Pro→Pro, Flash→Flash,
   Opus→Opus) at **tier 3**, and say so in the `basis` string ("No published energy
   figures or Jegham measurement... proxied from... Tier 3 ±1000%"). When in doubt,
   proxy from the *higher*-energy sibling — never silently undercount.
2. **Pricing** — add a `pricing.json` row with **verified** numbers from the provider's
   official pricing page, plus an `as_of` date. Never proxy or invent a price.
3. **Aliases** — add the dated / `-preview` / `-latest` forms to `aliases.json`,
   pointing at the canonical (suffix-free) key.

`scripts/check_registry_freshness.py` (run in CI) enforces energy↔pricing parity and
flags priced rows whose `as_of` is over a year old.

**v0.9.0 rows (verified 2026-06-23):** Gemini `3-flash` ($0.50/$3.00), `3.5-flash`
($1.50/$9.00), `3.1-flash-lite` ($0.25/$1.50), `3.1-pro` ($2/$12, 2x input >200k)
from ai.google.dev/gemini-api/docs/pricing; Claude `sonnet-4-5`/`sonnet-4-6`
($3/$15) and `opus-4-5`/`-4-6`/`-4-7`/`-4-8` ($5/$25) from the official Anthropic
pricing page (platform.claude.com), which lists Opus 4.5 through 4.8 at the same
$5/$25 rate. Energy for all is Tier-3 proxy (no measurement exists). Open-weight / self-hosted rows can
be cross-validated against the direct-measurement sources below (ML.ENERGY, Samsi,
TokenPowerBench); closed hosted-API models have no public power telemetry and stay
inferred/Tier 3 by necessity.

**Price modes and tool fees (verified 2026-12-05).** `price_modes` on a pricing row
multiplies its list price when the provider reports that mode for a call. A mode a
row does not list leaves that call's cost blank, never the standard price.
- OpenAI, from https://developers.openai.com/api/docs/pricing: Flex is half the
  standard price where offered (gpt-5.5, gpt-6-sol, gpt-6-astra, gpt-6-luna,
  gpt-6.1-sol, gpt-6.1-terra; none listed for gpt-6.2). Fast, which "Priority
  processing was renamed" on July 30, 2026, is 2x standard for the GPT-6 rows and
  2.5x for gpt-5.5. Ultrafast, regional processing and web search fees are not
  modelled.
- Anthropic, from https://platform.claude.com/docs/en/about-claude/pricing: Batch is
  "a 50 percent discount on both input and output tokens" for every Claude row. Fast
  mode is 2x on Fable 5.2, Mythos 5.2, Opus 5.5 and Opus 5. `inference_geo: "us"` is
  1.1x "for Claude 4.6 and later models". Web search is "$10 USD per 1,000
  searches" (`_tool_fees`).
- Gemini cached input, from https://aistudio.google.com/docs/pricing: 0.1x input for
  2.5 Flash-Lite, 3 Flash, 3.1 Pro, 3.1 Flash-Lite, 3.5 Flash-Lite, 3.6 and 3.8 Flash;
  0.05x for Gemini 4 (implicit caching only). The rows already matched. Gemini 2.5
  Pro, 2.0 Flash and 1.5 are not on the page, so their cached tokens are priced at
  the full input rate, an upper bound, with a warning.

**v0.13.0 rows (verified 2026-12-04):** Claude Opus 4, 4.1, 5 and 5.5, Sonnet 5 and 5.5,
Haiku 5.5, Fable and Mythos 5, 5.1 and 5.2 from platform.claude.com/docs/en/about-claude/pricing
(API ids from the model deprecations page); GPT-5.5, 5.5 Pro, 6 (Astra, Sol, Luna), 6.1 (Sol,
Terra) and 6.2 (Astra, Sol) from developers.openai.com/api/docs/pricing; Gemini 2.5 Flash-Lite,
3.5 Flash-Lite, 3.8 Flash and 4 (Argon, Carbon, Neon, Hydrogen) from
ai.google.dev/gemini-api/docs/pricing. `gemini-2.5-flash` was corrected to $0.30/$2.50 from
cloud.google.com/vertex-ai/generative-ai/pricing, because the Gemini API page no longer lists it.
Gemini 3.6 and 3.8 Flash carried the rate that applies from 2027-01-01, because the registry had
no dated prices; 0.13.1 adds the introductory rate as a dated period (below). Energy for all of
them is a Tier-3 proxy.

**Every price dated and sourced (0.13.1, checked 2026-12-06).** Each priced row now says
when its price was checked (`as_of`) or since when the provider no longer lists it
(`unlisted_since`, the last published price kept, with a warning on each call), and
which page it comes from (`source`). Gemini rows also carry `billing_route`
(`gemini-developer-api` for every current row), so a Vertex AI call priced from one gets
a warning. `scripts/check_registry_freshness.py` fails a row without a date or a source. Open-weight rows have
no list price at all (`cost_scope: model_license_only`): their cost is blank unless the
call is self-hosted, where it is 0, because a host such as Bedrock does charge for them.
- OpenAI, from https://developers.openai.com/api/docs/pricing: gpt-4o, gpt-4o-mini,
  gpt-4.1, gpt-4.1-mini, gpt-5, gpt-5-mini, gpt-5-nano, gpt-5-pro, gpt-5.1, gpt-5.2,
  gpt-5.2-pro, gpt-5.4, gpt-5.4-mini, gpt-5.4-nano, gpt-5.4-pro, o3 and o3-pro match
  the standard rates. gpt-5.4 and gpt-5.4-pro gained their long-context tier: above
  272K input tokens, 2x input and 1.5x output ("Long context: >272K input tokens").
  gpt-4, gpt-4-turbo, gpt-4.1-nano, gpt-3.5-turbo, o1, o1-pro, o3-mini and o4-mini are
  not on the page and were shut down on 2026-10-23 according to
  https://developers.openai.com/api/docs/deprecations; gpt-4.5 and o1-mini are not on
  either page's readable text.
- OpenAI, same page, the twelve rows dated earlier (gpt-5.5, gpt-5.5-pro, gpt-5.6 Sol,
  Terra and Luna, gpt-6 Astra, Sol and Luna, gpt-6.1 Sol and Terra, gpt-6.2 Astra and
  Sol): input, cached input, output and the >272K long-context rates (2x input, 1.5x
  output) all match.
- Anthropic, from https://platform.claude.com/docs/en/about-claude/pricing: Claude
  Haiku 4.5 ($1/$5, cache hit $0.10, 5-minute write $1.25) and Sonnet 4 ($3/$15, marked
  retired except on Google Cloud) match. Claude 3, 3.5 and 3.7 are not on the page.
  The nineteen rows dated earlier (Sonnet 4.5 to 5.5, Opus 4 to 5.5, Haiku 5.5, Fable
  5 to 5.2, Mythos 5 to 5.2) match on input, cache hit and output, including Haiku
  5.5's higher prices above 100,000 prompt tokens (5x). Sonnet 4.5 is marked retired
  except on Amazon Bedrock, Opus 4 except on Google Cloud, and Opus 4.1 except on
  Google Cloud and Bedrock; their rows say so.
- Google, from https://aistudio.google.com/docs/pricing (Paid tier, Standard): Gemini 3
  Flash (listed as gemini-3-flash-preview), 2.5 Flash-Lite, 3.5 Flash-Lite, 3.1
  Flash-Lite, 3.1 Pro (listed as gemini-3.1-pro-preview, with 2x input and 1.5x output
  above 200K prompt tokens) and Gemini 4 Argon, Carbon, Neon and Hydrogen match. Gemini
  1.5 Pro and Flash, 2.0 Flash and 2.5 Pro (2026-12-05), and 2.5 Flash and 3.5 Flash
  (2026-12-06), are not on the page. Vertex AI prices were not checked.
- DeepSeek, from https://api-docs.deepseek.com/quick_start/pricing: the API now offers
  deepseek-flash and deepseek-v4-pro, with peak and off-peak prices; R1 and V3 are not
  listed. Rows for the new models are not added yet.

**Dated prices (0.13.1).** A pricing row may list `price_periods`, each with an
`effective_from` (inclusive) and an `effective_until` (exclusive) ISO date, either of which
may be open, plus the price fields it overrides (`usd_per_1k_input`, `usd_per_1k_output`,
`cache_read_discount`) and its own `as_of`. A call takes the first period that contains its
UTC date; outside every period the row's own price applies. `as_of` is when a price was
checked against the provider's page, which is a different thing from when it applies.
`source` names the page and `billing_route` the way of buying the model the price is for:
the Gemini Developer API and Vertex AI are priced separately, and a Vertex call priced from a
`gemini-developer-api` row carries a warning. `scripts/check_registry_freshness.py` checks the
periods' dates, bounds, prices and overlaps.

- Gemini 3.6 and 3.8 Flash (verified 2026-12-05 at https://aistudio.google.com/docs/pricing,
  where ai.google.dev/gemini-api/docs/pricing now redirects): paid tier "$0.75 through December
  31, 2026. $1.50 starting January 1, 2027" input and "$3.75 through December 31, 2026. $7.50
  starting January 1, 2027" output; context caching is a tenth of input in both periods.
  Gemini 3.7 Flash is not on the page. The Vertex AI pricing page could not be read, so Vertex
  prices for these models are not checked.

## Model capability map (`model_capabilities.json`)

**File:** `src/vetch/registry/model_capabilities.json`

**Purpose:** Kind C capability observability — maps model name prefixes/families to declared capability kinds (e.g. `chat`, `embedding`, `image`) for `capabilities_invoked` derivation when no function tools fire.

**Methodology:**
- Curated from public provider documentation and model cards (OpenAI, Anthropic, Google, Meta, Mistral, etc.)
- Keys are **prefix patterns**; `resolve_model_capability()` picks the **longest matching prefix**
- Overrides at runtime via `vetch.set_model_capability_map()` for private or fine-tuned models

**Confidence:** Medium for major hosted model families; unmapped SKUs remain false negatives (documented).

## WUE registry (`wue.json`)

Water Usage Effectiveness lives in `wue.json` with `tier`, `basis`, `boundary`, and `accounting` provenance. The registry carries no uncertainty band: publishers report a WUE, not a band around it, and `tier` already orders confidence honestly. A band is returned only when a caller supplies one with `wue_override`. There is no unsourced default. A missing key produces `None`.

Sourcing worksheet: `docs/water-sourcing-worksheet.md`. Every surviving value has a publisher, document, year, URL, and section in `basis`.

### Tiers

| Tier | Meaning | What is allowed |
|---|---|---|
| 1 | Publisher-reported WUE for that specific facility or AWS region | The number in the publisher's per-region table |
| 2 | Derived from published water volume and energy for that facility | Both inputs cited; arithmetic in `basis`. Unused in the current registry — Google publishes campus water but not aligned campus IT energy |
| 3 | Publisher fleet, geography, or continental average, including that average applied to a named region | The average is published; applying it to a region is flagged in `basis` |

There is no tier for an estimate. `openai` and `anthropic` are absent: neither publishes a facility WUE.

### Boundary

All entries set `boundary: "onsite"`. The `accounting` field preserves why they are still **not comparable across publishers**:

- AWS: withdrawal (liters withdrawn per kWh of IT load)
- Google: ISO WUE Category 2, consumptive (input minus returned)
- Microsoft: site water used for humidification and cooling / IT kWh

Source-boundary WUE (on-site plus water consumed generating electricity) is not in this registry. Mixing it with site WUE would produce cross-provider comparisons that no uncertainty band can salvage.

### Lookup

`calculate_water()` resolves, in order: explicit `wue_override` → `{provider}-{region}` → provider-level key if that provider publishes a fleet WUE → `None`. `bedrock` and `vertexai` are canonicalized to their physical operators before regional lookup.

`vertexai` aliases Google's published fleet figure (Vertex AI runs on Google Cloud). `bedrock` aliases AWS's published fleet figure. Neither is an independent disclosure.

Model-developer names are not hosting evidence for open-weight models. Gemma, Llama, Mixtral, and similar families do not select a WUE without a known serving provider.

## References

*   Pope, R. et al. (2022). "Efficiently Scaling Transformer Inference." MLSys 2023. arXiv:2211.05102
*   Luccioni, A.S. et al. (2023). "Power Hungry Processing: Watts Driving the Cost of AI Deployment?" FAccT 2024. arXiv:2311.16863
*   Jegham, N. et al. (2025). "How Hungry is AI? Benchmarking Energy, Water, and Carbon Footprint of LLM Inference." arXiv:2505.09598 (current: v6, revised 2025-11-24)
*   Uptime Institute (2023). Global Data Center Survey.
*   Aglin, G. et al. (2026). "Beyond Test-Time Compute Strategies: Advocating Energy-per-Token in LLM Inference." arXiv:2603.20224
*   Samsi, S. et al. (2023). "From Words to Watts: Benchmarking the Energy Costs of Large Language Model Inference." arXiv:2310.03003 (direct GPU power measurement, open models)
*   Chung, J.-W. et al. (2025). "The ML.ENERGY Benchmark: Toward Automated Inference Energy Measurement and Optimization." arXiv:2505.06371 (open data + Zeus toolkit; direct power metering of open-weight models)
*   TokenPowerBench (2025). "Benchmarking the Power Consumption of LLM Inference." arXiv:2512.03024
*   Patterson, M. et al. (2011). "Water Usage Effectiveness (WUE™): A Green Grid Data Center Sustainability Metric." The Green Grid WP#35.
*   Google (2025). "Measuring the environmental impact of delivering AI at Google Scale." arXiv:2508.15734. ISO WUE Category 2 = 1.15 L/kWh (2023 and 2024).
*   Microsoft (FY25). "Measuring energy and water efficiency for Microsoft datacenters." https://datacenters.microsoft.com/sustainability/efficiency/
*   Amazon Web Services (2025). AWS Cloud sustainability, PUE and WUE tables. https://sustainability.aboutamazon.com/products-services/aws-cloud
