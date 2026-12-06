# Region configuration

The `region` you pass to Vetch selects the electricity grid used for carbon intensity, and whether a water figure can be produced at all. Energy is a property of the model and the tokens; carbon is energy multiplied by how dirty the grid was at that moment. Water uses the same region string to look up a sourced WUE; without a matching `{provider}-{region}` or provider fleet key, `estimated_water_l` is `null`. Get the region wrong and the energy figure stays fine while the carbon figure drifts by a large factor, because grid intensity ranges from roughly 30 gCO2e/kWh (hydro, nuclear) to over 700 (coal-heavy).

Region determines carbon intensity and whether water is available. Cost and energy are region-independent.

## What a region string should be

Pass the region name your cloud provider uses, or an [Electricity Maps zone](https://api.electricitymaps.com/v3/zones) such as `DE` or `US-CAL-CISO`:

```python
vetch.instrument(region="us-east-1")   # AWS-style
vetch.instrument(region="eastus")      # Azure-style
vetch.instrument(region="europe-west4") # GCP-style
```

Electricity Maps does not accept cloud region names, so Vetch translates them to zones first. The table is [region_zones.json](../src/vetch/sensing/region_zones.json). A region that is not in it gets a default intensity, never a live one: Vetch logs this once, and the event is marked `blind` (see `signal_quality` below). Pass the zone itself to get live data there.

## Which providers expose a real region

Some providers pin inference to a datacenter you control. There the region you configure is the region the call actually ran in.

| Provider | How region is set | Example |
|----------|-------------------|---------|
| Azure OpenAI | Embedded in the endpoint URL | `eastus`, `westeurope` |
| Vertex AI (Google) | `vertexai.init(location=...)` | `us-central1`, `europe-west4` |
| AWS Bedrock | Standard AWS region parameter | `us-east-1`, `eu-west-1` |

For these, set `region` to match the datacenter and the carbon figure is as accurate as the grid data behind it.

**OpenAI and Anthropic do not expose per-call location.** Inference is routed across global infrastructure and the physical location of any one call is not visible to the client. Pass your best estimate based on where your account and users sit:

```python
vetch.instrument(region="us-east-1")  # reasonable default for US traffic
vetch.instrument(region="eu-west-1")  # reasonable default for EU traffic
```

The carbon number for these providers is a planning input, not a measurement of where the electrons came from. Treat it accordingly.

## Fallback order

If you never pass `region`, Vetch resolves one in this order and stops at the first hit:

1. **`region=` argument** to `instrument()` or `wrap()`.
2. **`VETCH_REGION`** environment variable.
3. **Cloud provider environment variables**, checked in order: `AWS_REGION`, `AWS_DEFAULT_REGION`, `GOOGLE_CLOUD_REGION`, `AZURE_REGION`.
4. **Timezone heuristic:** a coarse guess from the host's UTC offset.

The timezone heuristic is a last resort with roughly 30% accuracy, and it maps only a handful of offsets. It uses standard time, so the answer does not change with summer time:

| UTC offset (standard time) | Inferred region |
|------------|-----------------|
| 0 | `eu-west-2` (London) |
| +1 to +3 | `eu-central-1` (Europe) |
| −4 to −6 | `us-east-1` (US East and Central) |
| −7 to −8 | `us-west-2` (US West) |
| +8 to +9 | `asia-northeast-1` (Tokyo/Seoul) |

Any offset outside those bands yields no region at all, and Vetch falls back to a default grid intensity. When the heuristic does fire, the event carries a warning telling you it guessed. Do not ship a production service on the heuristic.

These bands are a deliberately coarse last resort; the mapping lives in `_infer_region` in [../src/vetch/wrapper.py](../src/vetch/wrapper.py) if you need the exact current values.

**Set `region` explicitly, or set `VETCH_REGION`, in every environment you care about.** It is one line and it removes the single largest source of error in the carbon figure.

## Live grid data

By default Vetch uses annual-average intensity for each zone. If you set `ELECTRICITY_MAPS_API_KEY`, it fetches live carbon intensity so the same model run at 2am on wind power reports lower carbon than at 6pm on gas peakers. The live lookup runs on a background thread, so it never delays a call: until it lands, calls use the cached or annual value.

The annual averages are [Ember](https://ember-energy.org/data/yearly-electricity-data/)'s figures for 2025 (CC BY 4.0): lifecycle emissions per kWh generated, for the cloud region's US state or otherwise its country, with the world average for anything else. They count where electricity is generated, not imports, so a region that imports much of its power can differ from the live figure, which Electricity Maps calculates for the electricity consumed. Ember publishes no provincial or state data for Canada or Australia, so the Montréal and Sydney regions use the national figure, which overstates Québec's mostly hydro grid. `src/vetch/sensing/global_averages.json` lists the area and year behind every value, and `scripts/build_grid_averages.py` rebuilds it from Ember's files.

Every event carries a `signal_quality` field so you can tell how fresh the grid data was:

| Value | Meaning |
|-------|---------|
| `live` | Grid data less than 5 minutes old |
| `delayed` | Grid data 5–30 minutes old |
| `blind` | Grid data older than 30 minutes, or the grid API failed and Vetch fell back to average intensity |
| `unknown` | Region could not be determined, or data age is unknown |

Values are refreshed after five minutes. If a refresh fails, Vetch keeps using the last value for up to a day, labelled with its real age, and then falls back to the annual average. It also leaves the API alone for five minutes after a failure, so an outage adds one timeout (about 1.5 seconds) and not one per call.

`blind` and `unknown` are not errors. Vetch is fail-open, so a grid outage never blocks your LLM call. They signal that the carbon number on those events is coarser than usual.

## Finding the cleanest region

If you have latitude to choose where a workload runs, the MCP server and CLI can rank candidate regions by current intensity. See [mcp.md](mcp.md) (`vetch_cleanest_region`) and `vetch compare`.

## Related

- [energy-methodology.md](energy-methodology.md): how the energy half of the calculation works
- [OPENTELEMETRY.md](OPENTELEMETRY.md): exporting carbon and `signal_quality` to your observability stack
