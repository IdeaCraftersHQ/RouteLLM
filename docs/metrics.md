# Prometheus metrics

The server can expose its request counts, latencies, routing decisions,
breaker state and spend in the Prometheus text format at `GET /metrics`.
It is off by default; a server without a `metrics:` section serves no
such route (404) and never loads the client library.

## Enable it

Install the extra, then turn the section on:

```sh
pip install 'routellm[metrics]'
```

```yaml
metrics:
  enabled: true
  data_class_label: false   # see "Labels" below
```

Unknown keys are refused at startup, as for every other section. With
`enabled: true` and the package missing, the server refuses to start and
names the extra to install. In the container image, build with
`--build-arg EXTRAS=serve,metrics`.

The scrape is authenticated like every other route: with an `auth:`
section, Prometheus must send a bearer credential `auth:` accepts (a static
key, or a service key from `python -m routellm.admin keys issue`). Without
one, anyone who can reach the port can read the metrics.

## Scrape config

```yaml
scrape_configs:
  - job_name: routellm
    metrics_path: /metrics
    authorization:
      type: Bearer
      credentials_file: /etc/prometheus/routellm.key   # omit without `auth:`
    static_configs:
      - targets: ["routellm:6060"]
```

Give the scraper its own service key, so its access can be audited
and revoked on its own. Scrapes are not counted as requests.

## Metrics

Request series are recorded once per request, when its response has been
sent (a stream: when it ends). They cover every request answered through
the routing pipeline and every request refused for its key, caller or
body before routing (401, 403, 422, 508). Scrapes, `/health` and a
served `/v1/models` are not counted.

| Metric | Type | Labels | Meaning |
|--------|------|--------|---------|
| `routellm_requests_total` | counter | `tier`, `endpoint`, `outcome`, `status_class` | Requests answered |
| `routellm_request_duration_seconds` | histogram | same | Request received to response sent; a stream to its end |
| `routellm_router_win_rate` | histogram | `tier`, `router` | Strong-side win rate a router reported, per decision level |
| `routellm_router_picks_total` | counter | `tier`, `side` | Side picked per decision level (`strong`, `weak`), a traffic-rule or middleware pair included |
| `routellm_capability_forced_total` | counter | `tier` | Levels where only one side could serve the request |
| `routellm_fallbacks_total` | counter | `tier`, `endpoint` | Requests served by an endpoint other than the first one tried |
| `routellm_request_fallbacks_total` | counter | `outcome` | Requests whose walk reached fallbacks the request named: `served` (one answered) or `tried` (none did); see [request-fallbacks.md](request-fallbacks.md) |
| `routellm_candidate_failures_total` | counter | `endpoint`, `failure_class` | Candidates the fallback walk gave up on, by failure class (see [resilience.md](resilience.md)), `first_token_timeout` and `saturated` among them |
| `routellm_upstream_retries_total` | counter | `endpoint`, `reason` | Upstream calls retried in place (same endpoint, same key); `reason` is the failure class of the call retried |
| `routellm_sticky_routing_total` | counter | `outcome` | Session affinity: `hit`, `miss`, `rebound`, `off` |
| `routellm_cache_hits_total` | counter | `tier` | Requests answered from the response cache |
| `routellm_upstream_queue_wait_seconds` | histogram | `endpoint` | Queue wait the upstream reported, when it did |
| `routellm_input_tokens_total` | counter | `endpoint` | Prompt tokens the upstreams reported |
| `routellm_output_tokens_total` | counter | `endpoint` | Completion tokens the upstreams reported |
| `routellm_cost_usd_total` | counter | `endpoint` | List-price cost of priced requests, USD (a cache hit costs 0) |
| `routellm_unpriced_requests_total` | counter | `endpoint` | Requests whose cost is unknown (no price, or no usage reported) |
| `routellm_quota_refusals_total` | counter | `reason` | Requests refused by a quota: `rate`, `budget`, `group_budget`, `unavailable` (see [quotas.md](quotas.md)) |
| `routellm_circuit_breaker_state` | gauge | `endpoint`, `state` | 1 for the breaker's state (`closed`, `open`, `half_open`), 0 for the others |
| `routellm_endpoint_cooling` | gauge | `endpoint` | 1 while the endpoint is rate-limit cooling |
| `routellm_cooling_endpoints` | gauge | | Endpoints cooling now |
| `routellm_endpoint_slots_in_use` | gauge | `endpoint` | Calls holding one of the endpoint's `max_concurrency` slots; only endpoints with a limit |
| `routellm_endpoint_slots_waiting` | gauge | `endpoint` | Requests waiting for one of those slots |
| `routellm_session_affinity_bindings` | gauge | | Session bindings held (with `session_affinity:` enabled) |
| `routellm_config_reloads_total` | counter | `result` | Config reloads: `applied`, `rejected`, `restart_required` (see [deploy.md](deploy.md#reloading-the-config)) |
| `routellm_config_last_reload_success_timestamp_seconds` | gauge | | Unix time of the last reload that applied; absent until one has |
| `routellm_config_info` | gauge | `digest` | Always 1; `digest` identifies the config in force (also the files it names and the routing flags), secrets masked |

`outcome` on the request series is `served`, `refused` or `failed`; a
stream that breaks after its first chunk is `failed` with status class
`2xx`, since its 200 had already been sent. `status_class` is `2xx`,
`4xx` or `5xx`. `tier` on the request series is the entry tier; on the
per-level series, the tier of that level (`none` for a flat pair).

Token, cost and unpriced counts come from the app's cost ledger. The
breaker, cooling, slot and binding gauges and the config series are read
when the scrape arrives.

A retry is the resilience layer calling the same endpoint with the same
key again after a failure (see [resilience.md](resilience.md)); a
request retried twice adds 2. Its `reason` is the failure class of the
call that failed: `transient`, `timeout`, `rate_limit`, `caller_fault`,
... (`other` outside that set). A move to another endpoint is a
fallback, counted in `routellm_fallbacks_total` and never as a retry.
So is a move to the next key of the same endpoint (see
[keys-and-groups.md](keys-and-groups.md)): it is a step of the fallback
walk, with its own breaker and cooldown, not a repeat of the call. Retries
are counted with or without tracing.

## Labels

Every label value comes from a bounded set:

- `tier`, `endpoint`, `router`: names from the config (and the
  `--strong-model` / `--weak-model` pair). A name outside the config is
  `other`; a request that never reached routing has `none`.
- `outcome`, `status_class`, `side`, `state`, `reason`, `result`:
  fixed enums.
- `digest`, on `routellm_config_info` only: a one-way hash of the
  config in force, with secrets masked before hashing
  ([deploy.md](deploy.md#reloading-the-config)). Only the current one
  is exposed, so it is one series. Per worker, like every series.
- `data_class`, only with `data_class_label: true`, on the two request
  series: the request's validated data class (a class of the policy or
  of the decision classifier), else `other`, or `none` when it has none.

There is no label for the principal, the session id, the requested model
string or any prompt or response content, and none can be configured.

## Several workers

Each process keeps its own registry. With `--workers N` (or several
replicas), a scrape reaches one worker and reports that worker's counts
only; multiprocess aggregation is not supported. Scrape each process on
its own port, or run one worker per container and let Prometheus sum
across targets. Counters start from zero when a process restarts.

The cost ledger belongs to the app, like the registry: each app keeps its
own, built at startup, so its series count that app's requests only.
Per-principal and per-group spend is not a metric (no principal is ever a
label); read it with `python -m routellm.admin report` ([quotas.md](quotas.md)).

---

**Next:** [tracing.md](tracing.md) to follow one request end to end. · [Docs index](README.md)
