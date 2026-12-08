# 7-Day Inference Waste Audit

This document defines the Inference Waste Audit — a concrete adoption motion that produces a structured picture of where inference spend is going and what is wasting it.

**What `vetch audit` prints today:** the window's totals (requests, tokens, cost, energy and carbon) with the observed and projected monthly avoidable cost; a data-quality block (how many events are tagged and costed, and how many have no carbon figure); realized cache savings and circuit-breaker interventions; every finding with its scope, signal strength, description, avoidable cost, recommended action and how far it may be automated; and the top breakdowns by tag (requests, cost and tokens). `--format markdown` and `--format json` give the same report in those formats. The target format below goes further. Sections marked `[PARTLY BUILT]` say which part exists, and sections marked `[PLANNED]` are not produced yet.

Audit advisories are deterministic signals from metadata, not proof of waste. Signal-strength labels indicate how clearly the metadata matches a pattern and set the review priority; they are not a statistical certainty. Automatic kill and reroute are currently scoped to confirmed STALL-001 patterns; other advisories should feed a review and remediation queue.

---

## How to run the audit

### Step 1 — Instrument (Day 1)

```bash
pip install vetch
```

```python
import vetch
vetch.instrument(region="us-east-1", tags={"service": "my-service"})
vetch.configure_storage()       # keep call metadata for the audit
vetch.set_stall_action("warn")  # observe without blocking
```

Vetch now observes every call to a supported provider. `configure_storage()` writes the metadata, never prompts or completions, to `~/.vetch/usage.db` on this machine. It is off by default, and without it `vetch audit` has nothing to read.

Events are written on a background thread. If one can't be saved, because the queue is full or the database refuses the write, Vetch warns once, and `vetch audit` and `vetch report` say how many calls are missing from their totals. `vetch.flush_storage()` waits for the queue and returns the counts:

```python
result = vetch.flush_storage()
result.ok              # True if the queue drained and nothing has been lost
result.dropped_events  # dropped before queueing (queue full), since the process started
result.failed_writes   # refused by the database, since the process started
result.pending_events  # still queued when the flush timed out
```

Events still queued when the process is killed or the machine stops are lost without a count.

### Step 2 — Tag your calls (Days 1–7)

Add tags to attribute spend by feature, customer, or workflow:

```python
with vetch.wrap(tags={"feature": "rag-search", "customer": "acme", "env": "prod"}) as ctx:
    response = client.chat.completions.create(...)
```

You do not need tags on every call to run the audit — but tagged calls produce a richer report.

### Step 3 — Run the audit (Day 7)

```bash
vetch audit
```

### Step 4 — Act on the findings

Promote confirmed `STALL-001` findings from warn to kill or reroute after you have checked the workflow:

```python
vetch.set_stall_action("kill")
```

For non-stall advisories, fix the underlying workflow first: cache setup, retriever limits, response caps, context trimming, or attribution gaps.

---

## Target report format

The following is the target output format for `vetch audit`. Sections marked `[PLANNED]` are not produced by the current CLI but define the intended output.

---

### Executive summary `[PARTLY BUILT: totals and avoidable cost; no ranked list of sources yet]`

```
Inference Waste Audit — 7 days ending 2026-05-05
─────────────────────────────────────────────────
Estimated monthly inference spend:    $4,200
Estimated avoidable spend:            $1,050  (25%)
Estimated avoided tokens (potential): 42M
Estimated avoided energy (potential): 18.4 Wh
Estimated avoided carbon (potential): 8.0 gCO2e

Top waste sources:
  1. STALL-001   rag-search feature         $620/mo estimated avoidable
  2. CACHE-001   document-qa feature        $310/mo estimated avoidable
  3. RAG-001     enterprise-chat feature    $120/mo estimated avoidable
```

All figures are estimates with uncertainty. Energy, carbon, and water estimates use registry data at different confidence tiers depending on model and region. See the methodology note at the end of the report.

---

### Advisory events

An excerpt of `vetch audit` output for 20 stalled calls to `gpt-4o`:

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

---

### Session summary `[Current CLI produces this]`

```
Session Summary
──────────────────────────────
Total requests:            1,842
Total tokens:          2,847,000
Avg input:output ratio:    34.2:1
```

---

### Waste by dimension `[PARTLY BUILT: requests, cost and tokens per tag; no energy or carbon per row yet]`

```
Cost by feature (last 7 days)
─────────────────────────────────────────────────────────
Feature              Calls    Cost      Energy    Carbon
rag-search           8,420   $1,840    42.1 Wh   18.3 gCO2e
document-qa          4,210   $620      14.2 Wh    6.2 gCO2e
enterprise-chat      2,180   $380       8.7 Wh    3.8 gCO2e
(untagged)           1,100   $290       6.6 Wh    2.9 gCO2e
─────────────────────────────────────────────────────────
Total               15,910  $3,130     71.6 Wh   31.2 gCO2e

Cost by model (last 7 days)
─────────────────────────────────────────────────────────
Model                Calls    Cost      Energy    Carbon
gpt-4o              12,400   $2,480    56.4 Wh   24.6 gCO2e
claude-3.7-sonnet    2,800   $520      12.6 Wh    5.5 gCO2e
gpt-4o-mini            710   $130       2.6 Wh    1.1 gCO2e
─────────────────────────────────────────────────────────

Estimated avoidable spend by advisory
─────────────────────────────────────────────────────────
Advisory             Occurrences   Est. avoidable/month
STALL-001                    12            $620
CACHE-001                     6            $310
RAG-001                       3            $120
─────────────────────────────────────────────────────────
Total                        21          $1,050
```

---

### Recommended policies `[PARTLY BUILT: an action and an automation note on each finding]`

```
Based on advisory events, the following policies are recommended:

1. STALL-001 on rag-search (HIGH signal)
   Action: set_stall_action("kill")
   Rationale: 12 stall events over 7 days, avg cost per stall $8.20
   Expected monthly saving: $620

2. CACHE-001 on document-qa (MEDIUM signal)
   Action: Enable Anthropic prompt caching on system prompt
   Rationale: 71% of calls share identical input token counts
   Expected monthly saving: up to $310

3. RAG-001 on enterprise-chat (LOW signal)
   Action: Investigate retriever — consider relevance threshold of 0.7+
   Rationale: 82:1 average input:output ratio; verify this is not a
   legitimate summarization workload before acting
```

---

### Avoided estimates `[PLANNED]`

Estimates of what would have been avoided if recommended policies had been in effect for the full 7-day period.

```
If STALL-001 kill policy had been active:
  Calls stopped (est.):         ~145
  Tokens avoided (est.):        ~2.4M
  Cost avoided (est.):          $145
  Energy avoided (est.):        3.3 Wh  (Tier 1, ±50%)
  Carbon avoided (est.):        1.4 gCO2e  (±50%, global avg grid)

If CACHE-001 prompt caching had been enabled:
  Tokens cached (est.):         ~840k input tokens/day
  Cost avoided (est.):          ~$72/week
  Energy avoided (est.):        ~1.6 Wh/week  (Tier 1, ±50%)
```

All avoided estimates are directional — they assume the waste pattern continues unchanged without intervention, and do not account for changes in traffic or model behaviour.

---

### Methodology notes

The report ends with notes on what it rests on, for example:

```
This audit is deterministic and uses stored Vetch metadata only.
Prompt and completion text are not required or inspected.
Avoidable cost is only quantified where Vetch has direct observed evidence.
Energy and carbon figures are estimates from Vetch model and grid methodology.
```

Energy is estimated per model at a tier (see `vetch methodology`), and carbon is energy × PUE × grid intensity. Without an Electricity Maps key, grid intensity is Ember's annual average for 2025 (lifecycle gCO2e per kWh generated, CC BY 4.0) for the region's US state or country. Providers' renewable energy contracts are not reflected. Water is blank unless the host publishes a WUE. See [energy-methodology.md](energy-methodology.md) for what each figure covers.

---

### Sustainability appendix `[PLANNED]`

For teams preparing internal sustainability, FinOps, or engineering reduction inputs:

```
Inference emissions summary (7 days)
─────────────────────────────────────────────────────────
Total energy consumed (est.):       71.6 Wh  [Tier 1/3 mix]
Total carbon emitted (est.):        31.2 gCO2e
  — of which avoidable waste:        8.0 gCO2e  (26%)

Methodology: top-down estimation from token counts × energy intensity.
Uncertainty: ±50% for Tier 1 models; order-of-magnitude for Tier 3.
These figures are suitable for directional reduction tracking and internal
reporting. They are not suitable for regulatory disclosure, water accounting,
certification, or external carbon claims without independent verification.

Region used: us-east-1 (357 gCO2e/kWh, Virginia annual average, Ember 2025)
```
