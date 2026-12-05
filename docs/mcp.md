# MCP server

Vetch ships a [Model Context Protocol](https://modelcontextprotocol.io/) server that gives an AI agent live access to the same energy, cost, and carbon data the SDK produces. An agent can check its remaining budget, compare two models before choosing one, or look up the greenest region to run a workload, mid-conversation, without you wiring any of it by hand.

The server is read-and-estimate only. It reports numbers and reads session state; it does not intercept the agent's own LLM calls. To track an agent's calls, instrument the process it runs in (see the main README).

## Install and configure

```bash
pip install vetch[mcp]
```

Add the server to your MCP client. For Claude Desktop, in `claude_desktop_config.json`:

```json
{
  "mcpServers": {
    "vetch": {
      "command": "vetch-mcp",
      "env": {
        "VETCH_REGION": "us-east-1"
      }
    }
  }
}
```

`VETCH_REGION` sets the default grid region for any tool that computes carbon without an explicit `region` argument. Any other Vetch environment variable works here too.

## Tools

| Tool | Arguments | Returns |
|------|-----------|---------|
| `vetch_estimate` | `model`, `input_tokens`, `output_tokens`, `region?` | Energy, carbon, water, and cost for one call, with tier, uncertainty, grid `signal_quality`, and a cost breakdown |
| `vetch_compare` | `models[]`, `input_tokens`, `output_tokens`, `region?`, `sort_by?` | The same estimate per model, sorted, with `is_cheapest` and `is_greenest` flagged |
| `vetch_session_stats` | (none) | Energy, carbon, water, cost, models used and active waste advisories over the application's calls of the last 24 hours |
| `vetch_status` | (none) | Version, health, and budget status |
| `vetch_check_budget` | (none) | Remaining amount per budget set in the server's `VETCH_BUDGET_*` variables, measured against the application's stored calls |
| `vetch_grid_intensity` | `region` | Live carbon intensity for one region, with `signal_quality` |
| `vetch_cleanest_region` | `regions[]` | The lowest-carbon region from the candidate list, with its intensity |
| `vetch_registry_lookup` | `model` | Raw energy and pricing rows for a model, or an error if unknown |

Notes on behavior:

- The server runs in its own process, so it cannot see your application's calls directly. `vetch_session_stats` and `vetch_check_budget` read what the application keeps in local storage: call `vetch.configure_storage()` in the application. Without it they say so. Budgets set with `vetch.set_budget()` inside the application stay in its process; for this server, set `VETCH_BUDGET_COST_USD` (per call) or `VETCH_BUDGET_SESSION_COST_USD` (last 24 hours) in its `env`.

- `vetch_estimate` maps the energy tier to a `confidence` label (`high` / `medium` / `low`) so an agent can act on trust level without parsing tier numbers. Water is returned in liters and milliliters when a sourced WUE exists, otherwise `null`, with tier, basis, boundary, and accounting-kind provenance. `water_uncertainty_pct` is populated only when the caller supplied one with `wue_override`. Pass `provider_hint` to identify an AWS/Azure/Google host that cannot be inferred safely from the model name. `vetch_compare` accepts per-model `provider_hints` and does not rank water when definitions differ or are incomplete.
- `vetch_compare` calls `vetch_estimate` per model, drops any that error into a separate `errors` list, and sorts the rest by `sort_by` (default `cost_usd`). Cheapest and greenest are computed independently, so they can point at different models. No model is marked greenest when the comparison mixes measured energy figures (tier 0 to 2) with estimates (tier 3): a guess would win whenever it guessed low.
- `vetch_cleanest_region` and `vetch_grid_intensity` reflect live grid data only when `ELECTRICITY_MAPS_API_KEY` is set; otherwise they use annual-average intensity. See [region-config.md](region-config.md).
- Every tool is wrapped to fail safe: an internal error returns an `error` field rather than crashing the agent's turn.

## Resources

| URI | Returns |
|-----|---------|
| `vetch://registry/models` | Every model name in the registry |
| `vetch://registry/energy/{model}` | Energy coefficients for one model |
| `vetch://registry/pricing/{model}` | Pricing row for one model |
| `vetch://config` | Current configuration: region, output target, PUE, cache mode |
| `vetch://version` | Vetch version string |

## Example agent flow

A cost-aware agent deciding which model to run a batch job on:

1. Read `vetch://config` to learn the configured region.
2. Call `vetch_compare` with the candidate models and the expected token counts.
3. Pick the cheapest or greenest result, depending on the job's priority.
4. Call `vetch_check_budget` before committing, and skip or downshift if the run would blow the remaining budget.

Everything the agent needs to reason about cost and carbon is in the tool responses, so the decision happens in one turn.

## Related

- [region-config.md](region-config.md): what `region` and `signal_quality` mean
- [energy-methodology.md](energy-methodology.md): how to read the tier and confidence in `vetch_estimate`
- [model-resolution.md](model-resolution.md): why an unknown model may return low confidence
