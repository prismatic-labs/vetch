# Vetch Quickstart

Stop runaway LLM inference. One call to `vetch.instrument()` observes every call to a supported LLM client, flags waste and attributes spend.

## Install

```bash
pip install "vetch[openai]"   # or vetch[anthropic], vetch[genai], vetch[vertexai], vetch[ollama]
export OPENAI_API_KEY=sk-...   # the example below calls OpenAI
```

The extras install the provider's SDK. Plain `pip install vetch` installs Vetch alone.

## Instrument (One Line)

```python
import vetch

# Call at the top of your entry point. Instruments all LLM clients automatically.
vetch.instrument(region="us-east-1", tags={"service": "chat-api"})

# Optional: keep call metadata (never prompts) in ~/.vetch/usage.db, for `vetch audit`.
vetch.configure_storage()

# Now use any LLM client normally — no other changes needed.
import openai
client = openai.OpenAI()
response = client.chat.completions.create(
    model="gpt-4o",
    messages=[{"role": "user", "content": "Hello"}]
)
# Each call is now observed: cost, energy, carbon, and waste advisory signals.
# Nothing is kept after the process ends unless storage is on (see above).
```

Works with: **OpenAI**, **Anthropic**, **Azure OpenAI**, **Vertex AI**, and any OpenAI-compatible endpoint (Ollama, vLLM, OpenRouter).

Exports, storage writes and live grid data are handled on background threads, so they don't add to your call's latency. Vetch is fail-open: if it fails for any reason, your LLM calls continue normally.

## Detect Waste

After letting Vetch observe real traffic, run the audit. It reads the calls kept by `vetch.configure_storage()`:

```bash
vetch audit              # last 7 days of stored metadata
vetch audit --window 24h # shorter window
vetch audit --format json
```

**Example output** (an excerpt, from 20 stalled calls to `gpt-4o`):

```
[WARNING] STALL-001 [security signal] - Agentic Stall Detected
Scope: session:67329baa-...
Signal strength: high
Description: 20 of last 20 calls produced <5 output tokens (100% of window), and 100%
had the same input length. This suggests a stalled agentic loop ...
Observed avoidable cost: $0.09
Action: Inspect the affected session, then consider warn -> kill or reroute only after
confirming the low-output loop is not expected behaviour.

[WARNING] CACHE-002 - Prompt caching opportunity not used
Scope: session:67329baa-...
Signal strength: high
Description: 100% of requests share identical input token counts, but 100% of recent
calls had no cache reads. ...
```

Vetch never stores or sends prompt or response text. It reads the model, token counts, latency, region and tags, and counts the characters of each response to estimate usage and spot empty answers.

## Stop Waste (Automatic Intervention)

Once you've seen the advisories and validated them, promote to automatic action:

```python
import vetch

vetch.instrument(region="us-east-1", tags={"service": "chat-api"})
vetch.set_stall_action("kill")   # or "warn" or "reroute"

# Your existing agent loop — unchanged.
# Vetch raises StallDetected before the next wasted call.
with vetch.Session() as session:
    try:
        response = client.chat.completions.create(...)
    except vetch.StallDetected:
        session.clear_stall()    # human-in-the-loop, then resume
```

**Reroute to a cheaper model automatically:**

```python
vetch.set_stall_action("reroute", fallback_model="gpt-4o-mini")
# On STALL-001, Vetch silently substitutes gpt-4o-mini for the stalled call.
```

## Attribute Spend

Tag every call to know which feature, customer, or team is driving cost:

```python
with vetch.wrap(tags={"feature": "rag-search", "customer": "acme"}) as ctx:
    response = client.chat.completions.create(
        model="gpt-4o",
        messages=[{"role": "user", "content": query}]
    )

print(f"Cost:   ${ctx.event['estimated_cost_usd']:.5f}")
print(f"Energy: {ctx.event['estimated_energy_wh']:.4f} Wh")
print(f"Carbon: {ctx.event['estimated_carbon_g']:.4f} gCO2e")
```

Tags accumulate in stored metadata — `vetch audit --tags feature=rag-search` shows you only that feature's waste patterns.

## Verify Setup

```bash
vetch status
vetch estimate --model gpt-4o --input-tokens 1000 --output-tokens 500
```

## Region & Carbon Accuracy

For accurate carbon estimates, specify the region where inference runs:

```python
vetch.instrument(region="us-east-1")   # AWS/Azure/Vertex regions work
vetch.instrument(region="europe-west4") # Match your actual deployment
```

Set via environment to keep code region-agnostic:

```bash
export VETCH_REGION=us-east-1
```

**If you don't specify region:** Vetch falls back to `AWS_REGION` and similar environment variables, then a timezone-based heuristic. Carbon estimates will be less accurate.

## Async Support

```python
from openai import AsyncOpenAI
from vetch import awrap

client = AsyncOpenAI()

async with awrap(region="us-east-1", tags={"feature": "search"}) as ctx:
    response = await client.chat.completions.create(
        model="gpt-4o",
        messages=[{"role": "user", "content": query}]
    )
```

## Several Calls in One Block

Each call gets its own event, and the context adds them up:

```python
with vetch.wrap(tags={"feature": "summarize"}) as ctx:
    for chunk in chunks:
        client.chat.completions.create(...)

print(ctx.call_count, ctx.total_cost_usd, ctx.total_energy_wh)
print(ctx.event["model"])     # the last call
print(ctx.unpriced_calls)     # calls the cost leaves out, because their price is unknown
```

## Configure Output

```bash
export VETCH_OUTPUT=/tmp/vetch.jsonl  # Log events to file
export VETCH_OUTPUT=none              # Silence event output
export VETCH_DISABLED=true           # Disable entirely
```

## Next Steps

1. **[Audit report](README.md#prove-savings-the-7-day-audit)**: full stored-event audit with filtering
2. **[Budget alerts](README.md#budget-alerts)**: cost/energy/carbon thresholds per session
3. **[Session aggregation](README.md#attribute-waste)**: track agentic workflows end-to-end
4. **[OTLP export](README.md#otlp-export-grafana-datadog)**: send to Datadog, Grafana, Honeycomb
5. **[Energy methodology](src/vetch/METHODOLOGY.md)**: uncertainty tiers and provenance

---

**Questions or issues?** [github.com/prismatic-labs/vetch/issues](https://github.com/prismatic-labs/vetch/issues)
