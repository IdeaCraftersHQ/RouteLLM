# Traces to quality

`endpoints.<name>.quality` is a hand-typed guess that drifts as upstream models change, yet every
`quality_desc` selector orders on it. This runbook replaces static guesses with measured `version:
1` sidecars (`quality.yaml`) in five steps: record traces, score offline, aggregate into a sidecar,
point config at it, and split by area.

Scoring and aggregation run offline against recorded traffic; nothing runs on the serving path.

## 1. Turn tracing on

Tracing is off by default. Enable it in server config (`/etc/routellm/config.yaml` or user/project
layer). The `traces:` section enforces `extra="forbid"` — copy key names verbatim:

```yaml
traces:
  enabled: true
  trace_dir: .routellm_traces   # relative to config file setting it, never CWD
  capture_content: true         # required for scoring; default false keeps digests only
  max_files: 10000              # 0 = unbounded
  max_bytes: 536870912          # 512 MiB; 0 = unbounded
```

Python SDK alternative:

```python
from routellm.controller import Controller
from routellm.quality import FineTuneConfig, QualityManager

controller = Controller(routers=["mf"], strong_model="gpt-4o", weak_model="ollama/qwen")
controller.quality_manager = QualityManager(
    fine_tune_config=FineTuneConfig(
        enabled=True,
        trace_dir=".routellm_traces",
        capture_content=True,
        max_files=10_000,
        max_bytes=512 * 1024 * 1024,
    )
)
```

Startup logs a `WARNING` whenever `capture_content: true` is active. `QualityManager` enforces
`0700` on `trace_dir` and `0600` on each trace file (`trace-<epoch_ms>-<hex>.json`), writing via
`.json.tmp` then `os.replace` so concurrent scorers never read partial files. Recording is best
effort: write errors log `WARNING` and never fail the request.

### Trace body (`routellm_trace_version: 2`)

Each file carries `fit`'s `trace-format-v1` envelope (`id`, `session_id`, `timestamp`, `input`,
`advice`, `frontier`, `reward`, `metadata`) plus a `routellm` block:

- `endpoint`, `request_model`, `tier`, `area`, `path`, `cached`, `is_canary`, `latency_ms`,
  `router`, `win_rate`, `cost_usd`, `cache_read_tokens`, `cache_write_tokens`
- optional `comparison` (`id`, `role` in `primary | shadow | candidate`, `trigger`, `experiment`,
  `error`, `metrics`, `score`)
- `metadata.routellm_trace_version: 2`, `metadata.content_captured: bool`, and optional
  `metadata.content_withheld_reason`

### Policy and transform content rules

- **Policy gate (`policy:` loaded)**: even with `traces.capture_content: true`, prompt and output
  text are stored **only** when the request's effective data class has `treatment: raw`. Any
  `redact`, `block`, `vault`, or unknown/unset class stores digests only (`input.prompt_sha256`,
  `prompt_len`, `frontier.output_sha256`, `output_len`, `metadata.content_captured: false`,
  `metadata.content_withheld_reason: "class_treatment:<t>"` or `"class_unknown"`).
- **Mixed-class trace directories**: `quality_scores score` aborts with `TraceContentError` on any
  pending digest-only trace. When `policy:` mixes `raw` and non-`raw` traffic in one `trace_dir`,
  stage captured traces before scoring:

```sh
mkdir -p .routellm_traces_raw && chmod 0700 .routellm_traces_raw
for f in .routellm_traces/*.json; do
  jq -e '.metadata.content_captured == true' "$f" >/dev/null 2>&1 \
    && cp -p "$f" .routellm_traces_raw/
done
```

- **Request transforms (`transforms:`)**: when text is captured, traces store the transformed
  prompt and reply exchanged with the upstream (never raw client secrets), while the caller
  receives the restored answer.

### Disk caps

Before each write, `QualityManager` enforces `max_files` and `max_bytes`, deleting oldest traces
first (`0` disables a cap). Directory listings are cached for 60s and refreshed on delete; the
first cap hit logs one `WARNING`. Digest-only traces average ~1 KB (`max_files: 10000` binds around
10 MB); with `capture_content: true`, full prompts and responses are larger so `max_bytes`
(512 MiB) can bind before `max_files` on long conversations.

### Gathering traces for unpicked endpoints

Endpoints not picked by the current selector still need `--min-samples` traces to enter
`quality.yaml`:

- **Canary (`canary:`)**: routes a random `weight` fraction of live traffic to `canary.endpoint`
  (`is_canary: true`, counted by `aggregate`).
- **Shadow comparison (`comparison:`)**: mirrors sampled live traffic to candidate endpoints in the
  background (`role: shadow`), writing one trace per target.
- **Offline dataset replay (`routellm.compare`)**: runs a JSONL dataset (`{"messages": [...]}` or
  `{"prompt": "..."}`) through N endpoints and writes `role: candidate` traces to `trace_dir`:

```sh
python -m routellm.compare replay \
  --dataset chats.jsonl \
  --models cloud_strong,local_fast \
  --config config.yaml
```

- **Cold-start benchmark sidecar (`routellm.evals.endpoint_quality`)**: writes the same
  `version: 1` sidecar (`source: evals`) directly before live traces exist (spends real tokens;
  start small with `--limit`):

```sh
python -m routellm.evals.endpoint_quality \
  --config config.yaml \
  --endpoints cloud_strong,local_fast \
  --limit 50 \
  --out quality.yaml
```

## 2. Score the traces

Only `score` requires `fit`; `aggregate` and server `quality_from:` loading work without it:

```sh
pip install 'routellm[fit]'
```

Start with a deterministic, zero-network regex rubric (`rubric.yaml`, exact schema):

```yaml
patterns:
  - ["\\bbecause\\b", 0.5]
  - ["\\bstep\\b", 0.3]
  - ["\\bfirst\\b", 0.2]
```

Score equals matched weight over total weight (case-insensitive, `[0, 1]`). Run `score` (if `--out`
is omitted, defaults to `scores.jsonl` beside `--traces`):

```sh
python -m routellm.quality_scores score \
  --traces .routellm_traces \
  --scorer rubric:./rubric.yaml \
  --out scores.jsonl
```

One JSONL row per scored trace:

```json
{
  "trace_id": "trace-1789949030797-b7f4f5",
  "endpoint": "local_fast",
  "request_model": "coding",
  "tier": "coding_fast",
  "area": "coding",
  "cached": false,
  "is_canary": false,
  "score": 1.0,
  "breakdown": {"\\bbecause\\b": 0.5, "\\bstep\\b": 0.3, "\\bfirst\\b": 0.2},
  "scorer": "rubric:./rubric.yaml",
  "scored_at": "2026-09-21T00:04:28Z",
  "prompt_hash": "6995801374f0e93f"
}
```

Behavior:

- Appends by default and skips any `trace_id` already present in `--out`; pass `--rescore` after
  changing the rubric, or `--limit N` to bound a run.
- Automatically skips failed comparison/replay traces (`routellm.comparison.error` non-null) so
  empty error outputs do not penalize an endpoint.
- Scorer exceptions write `"score": null` (preserving honest attempt counts; skipped on re-run
  unless `--rescore`, ignored by `aggregate`).

### Scorer specs

| Spec | Behavior | Calls an LLM |
|---|---|---|
| `rubric:<path.yaml>` | Weighted case-insensitive regex over answer | no |
| `module:<pkg.mod>:<factory>` | Custom zero-arg factory returning `score(output, context) -> Reward` | your choice |
| `composite:<dim>,<dim>` | `fit` `DimensionScorer` — constant `0.5` wiring smoke test only (logs `WARNING`) | no |
| `judge:<model>` | LLM judge once per trace; requires `--allow-llm`; applies Ollama lookup containment | yes |

Lead with `rubric:` or `module:`. `judge:<model>` fails without `--allow-llm`, printing the call
count before spend occurs, and calls `routellm.ollama_models.contain` so local Ollama judges avoid
out-of-band `/api/show` lookups.

## 3. Aggregate into the sidecar

Aggregate requires no `fit` extra and no network:

```sh
python -m routellm.quality_scores aggregate \
  --scores scores.jsonl \
  --config config.yaml \
  --out quality.yaml \
  --min-samples 30 \
  --transform linear
```

Output (`quality.yaml`, exact `version: 1` sidecar schema):

```yaml
version: 1
generated_at: '2026-09-21T00:04:28Z'
min_samples: 30
transform: linear
source: traces
area_source: config
endpoints:
  cloud_strong:
    quality: 100
    n: 40
    by_area:
      coding:
        quality: 100
        n: 40
  local_fast:
    quality: 39
    n: 66
    by_area:
      coding:
        quality: 81
        n: 32
      copywriting:
        quality: 0
        n: 34
```

Rules:

- **Transforms**: `--transform linear` (default) computes `round(100 * mean_score)` clamped to
  `[0, 100]`. `--transform percentile` rank-spreads overall `endpoints.<name>.quality` across
  `[0, 100]` (requires `>= 2` rated endpoints, else warns and falls back to `linear`), while
  `by_area.<area>.quality` always uses `linear`.
- **What counts**: rows with `cached: false` and `score != null`. Canary (`is_canary: true`) and
  comparison (`shadow` / `candidate`) rows count; cached hits are excluded.
- **Threshold omission**: endpoints with fewer than `--min-samples` counted rows are omitted from
  `endpoints:` (leaving YAML `quality:` intact). The same cutoff applies independently per area in
  `by_area`.
- **Area resolution**: `--config` is optional and read only for `areas:` (`area_source: config`).
  Without it, `by_area` keys on the trace's recorded `area` or raw `tier` (`area_source: tier`).

## 4. Point config at the sidecar

Add to `/etc/routellm/config.yaml` (or the layer defining your endpoints; copy keys verbatim):

```yaml
quality_from: ./quality.yaml
quality_from_override: true   # default
```

Relative paths resolve against the config layer file that set `quality_from`, never process CWD.

Precedence and validation:

- `quality_from_override: true` (default): sidecar beats static `endpoints.<name>.quality`, logging
  one `INFO` line per override (`quality: local_fast 60 -> 39 (n=66, from the sidecar)`).
- `quality_from_override: false`: explicit YAML `quality:` wins; sidecar fills only unset
  endpoints, logging declined overrides at `INFO`.
- Unknown endpoint names in `quality.yaml` log one `WARNING` and are ignored.
- Missing `quality.yaml` or wrong `version` fails startup (`exit 3`) and rejects `SIGHUP` reloads.
- Sidecars older than 30 days (`generated_at`) log one staleness `WARNING` and still load.

Selector resolution (`{select: ...}`) requires `pip install 'routellm[pairing]'`. Preview merged
`(measured)` vs `(manual)` numbers and selector picks before starting or reloading:

```sh
python -m routellm.pairing --config /etc/routellm/config.yaml
python -m routellm.pairing --config /etc/routellm/config.yaml --capabilities
```

## 5. Areas and `by_area`

Pairing resolves per tier, not per request. Group tiers into areas in config (copy keys verbatim):

```yaml
areas:
  coding:      [coding, coding_quality, coding_fast]
  copywriting: [copywriting, copywriting_quality, copywriting_fast]
```

- A tier in two areas fails config load naming both; a tier in no area orders on overall `quality`.
- Inside an area tier, `quality_desc` reads `by_area.<area>.quality` first (e.g.
  `local_fast(..., quality=81 [coding], ...)` instead of overall `39`) and falls back to overall
  `quality` when that area has no measurement.
- `Controller` stamps `routellm.area` onto every new trace from the deepest tier's area, so
  subsequent `aggregate` runs carry areas even without `--config`.

## Schedule and live reload

Regenerate `quality.yaml` from cron and hot-reload the gateway with `SIGHUP`:

```cron
0 4 * * * cd /srv/routellm && \
  /opt/routellm/venv/bin/python -m routellm.quality_scores score \
    --traces /var/lib/routellm/traces --scorer rubric:./rubric.yaml \
    --out /var/lib/routellm/scores.jsonl && \
  /opt/routellm/venv/bin/python -m routellm.quality_scores aggregate \
    --scores /var/lib/routellm/scores.jsonl --config /etc/routellm/config.yaml \
    --out /etc/routellm/quality.yaml.tmp && \
  mv /etc/routellm/quality.yaml.tmp /etc/routellm/quality.yaml && \
  systemctl reload routellm
```

- **Atomic reload on `SIGHUP`**: `kill -HUP <server_pid>` (or `systemctl reload routellm`) re-reads
  `quality_from:` (and `traces:`), re-merges endpoint quality, and re-resolves `{select: ...}`
  pairings atomically without dropping in-flight streams. A malformed sidecar is rejected while the
  previous runtime keeps serving.
- **Multi-worker (`--workers N`)**: signal child workers (`pkill -HUP -P <parent_pid>`), **not**
  the uvicorn supervisor parent (restarts every worker; see [deploy.md](../deploy.md)).
- Write to `quality.yaml.tmp` and `mv` into place before signalling so a worker never reads a
  half-written file. Scoring appends new trace IDs only; aggregation re-reads the full scores file
  every run to keep averages stable.

## Related

- [Deploying the server (SIGHUP reload, workers)](../deploy.md)
- [PII analysis, secrets scanning, and redaction](../redact.md)
- [Business deployment — LAN + VPN](business-deployment.md)
- `routellm/quality.py` — trace recording, policy capture gate, disk caps
- `routellm/quality_scores.py` — scoring, aggregation, sidecar loading
- `routellm/compare.py` — offline dataset replay into traces
- `routellm/evals/endpoint_quality.py` — cold-start benchmark sidecar generator
- `config.example.yaml` — `traces:`, `comparison:`, `quality_from`, and `areas:` samples
- `examples/multitier.yaml` — shipped `areas:` configuration
