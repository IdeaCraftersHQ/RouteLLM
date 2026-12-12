# Performance: what the gateway adds to a request

This page gives one number the project did not publish before: the
latency and throughput cost of putting the RouteLLM server between a
client and a model. Every figure below comes from one run of the
harness in `benchmarks/overhead/`, and the raw results of that run are
in `benchmarks/overhead/results/` (`overhead.json`, `overhead.md`).
The section "After: router scoring off the event loop" adds later runs,
with their own raw results.

## Short version

- **About 6–7 ms added per request** at one connection (JSON and streams alike), from the
  pipeline, not the router.
- **One process saturates near 470–550 req/s** for JSON and **170–200 req/s** for streams;
  scale with `--workers` or replicas ([deploy.md](deploy.md#one-process-one-app)).
- **A cache hit answers in about 1 ms.** Metrics and session affinity are within noise;
  tracing costs about 1 ms at 8 connections.
- **Trained routers** (`bert`, `mf`) now score off the event loop, so their latency no longer
  stacks across connections ([After](#after-router-scoring-off-the-event-loop)).

The rest of the page is how these were measured.

## What is measured

The harness starts two processes on 127.0.0.1:

- a **fake upstream**, an OpenAI-compatible server that waits a fixed
  10 ms, then answers with a fixed 1 KiB of text, as one JSON body or as
  16 SSE chunks plus `[DONE]`. It also answers `/v1/embeddings` with a
  fixed 1536-wide vector and swallows OTLP exports on `/v1/traces`;
- the **gateway**, built with `create_app` from a config the harness
  generates, served by uvicorn with its defaults, as
  `python -m routellm.openai_server` does: one process, one worker,
  access log on.

A load generator (httpx, closed loop: each of N connections sends its
next request as soon as the last one ends) sends the same chat request
two ways: **direct** to the fake upstream, and **through the gateway**
to a tier whose two sides both point at that fake. Direct and gateway
batches alternate in 4 rounds so that drift in machine load falls on
both paths alike; 50 warm-up requests per path are not recorded.

- **Added latency** is the gateway's statistic minus the direct one,
  statistic by statistic: added p50 = gateway p50 − direct p50, and so
  on for p95, p99 and the mean. It is a difference of quantiles, not
  the quantile of a per-request difference, so a tail figure can be
  noisy and occasionally negative.
- **Added time to first chunk** (streams) is the same difference for
  the time until the first SSE event carrying content.
- **Throughput** is recorded requests divided by the wall time of
  their batches, per path, at each concurrency.

What it excludes: provider time (the 10 ms delay is on both paths and
cancels), real network (everything is loopback, no TLS, no DNS), and
the time of a real embedding service (the fake answers instantly, so
for `mf` only the gateway's side of that call is counted).

## Scenarios

Each scenario is one small generated config. Feature scenarios add one
section to the `random` baseline, so their difference from `random` is
that feature's cost.

| scenario | what is on |
|---|---|
| random | one tier, `random` router |
| constant | a router that always scores 1.0, registered through `register_router`: the pipeline without router cost |
| nested | two-level tier tree, constant router at both levels |
| cache_hit | response cache; after warm-up every request is a hit (JSON only: streams are never cached) |
| auth_audit | `auth:` keys file and `audit:` file sink |
| policy | `auth:`, `audit:` and a policy file with one data class (decision step off) |
| metrics | `metrics.enabled` |
| telemetry | `telemetry.enabled`, every span exported over OTLP/HTTP to the fake's no-op collector |
| session_affinity | `session_affinity.enabled`, one session id per connection |
| mf | trained `mf` router (`routellm/mf_gpt4_augmented`), embedding endpoint on the fake |
| bert | trained `bert` router (`routellm/bert_gpt4_augmented`) |

## The run

- Machine: one arm64 (Apple silicon) machine, 16 cores, macOS; CPython
  3.12.10. Fake upstream, gateway and load generator all ran on it.
- Date: 2026-11-30 (UTC). Load average (1, 5, 15 min) at the start
  2.29 / 3.20 / 3.41, at the end 4.12 / 3.33 / 3.21: the machine was
  shared with other work throughout.
- Exact command of this run (it wrote to a scratch directory; the two
  files were then copied into `benchmarks/overhead/results/`):
  `python -m benchmarks.overhead --out /tmp/routellm-overhead-full2`.
- Every request in every scenario succeeded (0 errors).

To reproduce, from the repository root, in an environment with the `serve`,
`metrics`, `telemetry` and `ml` extras installed (without `ml`, the
`mf` and `bert` scenarios are reported as not measured, with the
reason):

```sh
pip install -e '.[serve,metrics,telemetry,ml]'
python -m benchmarks.overhead --out benchmarks/overhead/results
```

That is the default parameter set: all scenarios, JSON and stream,
concurrency 1, 8 and 16, 1000 recorded requests per path and level, 50
warm-up, 4 rounds, 10 ms upstream delay, 1 KiB answer, 16 chunks. Every
parameter is a flag (`--help`); `--scenarios` picks a subset. The run
writes the machine description, Python version, date and load average
next to the numbers.

All times in milliseconds.

### Non-stream (JSON)

| scenario | conc | added p50 | added p95 | added p99 | added mean | gateway p50 | direct p50 | gateway req/s | direct req/s | errors |
|---|---|---|---|---|---|---|---|---|---|---|
| random | 1 | 6.39 | 8.36 | 10.55 | 6.74 | 20.62 | 14.24 | 48 | 70 | 0 |
| random | 8 | 2.64 | 7.79 | 14.96 | 3.47 | 15.57 | 12.94 | 476 | 598 | 0 |
| random | 16 | 17.12 | 13.72 | 12.74 | 16.04 | 28.20 | 11.07 | 551 | 1257 | 0 |
| constant | 1 | 7.06 | 8.58 | 11.43 | 7.15 | 21.32 | 14.25 | 47 | 70 | 0 |
| constant | 8 | 2.79 | 6.85 | 13.14 | 3.46 | 16.00 | 13.21 | 469 | 587 | 0 |
| constant | 16 | 18.81 | 15.71 | 13.65 | 17.62 | 29.77 | 10.96 | 522 | 1249 | 0 |
| nested | 1 | 6.89 | 8.65 | 11.14 | 6.94 | 21.47 | 14.58 | 46 | 69 | 0 |
| nested | 8 | 2.59 | 8.36 | 13.16 | 3.72 | 15.88 | 13.29 | 460 | 585 | 0 |
| nested | 16 | 17.24 | 15.14 | 12.62 | 16.38 | 28.54 | 11.31 | 539 | 1236 | 0 |
| cache_hit | 1 | -13.52 | -14.56 | -14.88 | -13.37 | 0.99 | 14.51 | 913 | 69 | 0 |
| cache_hit | 8 | -8.77 | -8.87 | -5.38 | -8.57 | 4.40 | 13.17 | 1662 | 587 | 0 |
| cache_hit | 16 | -3.02 | 16.64 | 151.95 | 1.64 | 8.18 | 11.20 | 1129 | 1272 | 0 |
| auth_audit | 1 | 7.04 | 8.75 | 9.19 | 6.98 | 21.46 | 14.43 | 47 | 69 | 0 |
| auth_audit | 8 | 7.67 | 10.14 | 11.80 | 7.36 | 20.74 | 13.07 | 384 | 596 | 0 |
| auth_audit | 16 | 27.70 | 24.83 | 86.70 | 27.34 | 39.02 | 11.31 | 391 | 1218 | 0 |
| policy | 1 | 6.61 | 8.60 | 10.74 | 6.72 | 21.14 | 14.53 | 47 | 68 | 0 |
| policy | 8 | 4.19 | 8.88 | 15.35 | 5.39 | 17.06 | 12.86 | 427 | 601 | 0 |
| policy | 16 | 18.80 | 14.49 | 11.84 | 17.40 | 30.04 | 11.23 | 526 | 1254 | 0 |
| metrics | 1 | 7.18 | 8.65 | 10.56 | 7.01 | 21.66 | 14.47 | 46 | 69 | 0 |
| metrics | 8 | 2.43 | 7.13 | 15.28 | 3.35 | 15.48 | 13.05 | 480 | 600 | 0 |
| metrics | 16 | 17.71 | 14.97 | 12.04 | 16.62 | 28.92 | 11.21 | 538 | 1251 | 0 |
| telemetry | 1 | 6.62 | 8.70 | 13.39 | 6.71 | 21.29 | 14.68 | 47 | 68 | 0 |
| telemetry | 8 | 3.70 | 10.49 | 20.49 | 5.28 | 16.70 | 13.00 | 428 | 596 | 0 |
| telemetry | 16 | 19.32 | 23.15 | 61.04 | 19.96 | 30.63 | 11.31 | 486 | 1260 | 0 |
| session_affinity | 1 | 6.93 | 7.99 | 10.09 | 6.75 | 21.48 | 14.56 | 47 | 68 | 0 |
| session_affinity | 8 | 2.53 | 7.65 | 13.95 | 3.35 | 15.78 | 13.25 | 471 | 586 | 0 |
| session_affinity | 16 | 17.90 | 14.93 | 12.53 | 16.87 | 29.02 | 11.12 | 535 | 1239 | 0 |
| mf | 1 | 7.02 | 7.01 | 7.45 | 6.92 | 21.57 | 14.55 | 47 | 69 | 0 |
| mf | 8 | 20.94 | 25.80 | 39.09 | 21.49 | 34.16 | 13.23 | 227 | 583 | 0 |
| mf | 16 | 56.55 | 67.78 | 129.99 | 57.89 | 67.91 | 11.36 | 224 | 1263 | 0 |
| bert | 1 | 14.16 | 14.06 | 15.16 | 14.36 | 28.80 | 14.63 | 34 | 68 | 0 |
| bert | 8 | 108.88 | 133.16 | 150.03 | 110.44 | 122.22 | 13.34 | 64 | 586 | 0 |
| bert | 16 | 231.26 | 294.63 | 306.14 | 230.66 | 242.48 | 11.22 | 65 | 1270 | 0 |

### Stream (SSE)

| scenario | conc | added p50 | added p95 | added p99 | added mean | added TTFC p50 | added TTFC p95 | gateway p50 | direct p50 | gateway req/s | direct req/s | errors |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| random | 1 | 5.86 | 5.38 | 5.05 | 5.61 | 1.94 | 1.02 | 21.67 | 15.81 | 46 | 63 | 0 |
| random | 8 | 31.43 | 36.33 | 81.74 | 32.42 | 20.41 | 25.69 | 44.38 | 12.95 | 174 | 604 | 0 |
| random | 16 | 64.24 | 112.53 | 118.76 | 67.20 | 43.37 | 56.10 | 75.66 | 11.43 | 197 | 1247 | 0 |
| constant | 1 | 5.77 | 5.79 | 6.33 | 5.60 | 1.83 | 1.04 | 21.56 | 15.80 | 46 | 63 | 0 |
| constant | 8 | 32.34 | 37.28 | 76.58 | 33.33 | 21.02 | 26.92 | 45.37 | 13.03 | 171 | 600 | 0 |
| constant | 16 | 65.81 | 111.93 | 127.97 | 68.30 | 44.12 | 56.44 | 77.38 | 11.57 | 194 | 1244 | 0 |
| nested | 1 | 5.61 | 6.20 | 6.88 | 5.41 | 1.72 | 1.21 | 21.54 | 15.92 | 47 | 62 | 0 |
| nested | 8 | 31.28 | 37.79 | 82.20 | 32.48 | 20.37 | 25.56 | 44.32 | 13.04 | 173 | 597 | 0 |
| nested | 16 | 63.87 | 109.28 | 114.52 | 66.00 | 44.06 | 57.16 | 75.29 | 11.42 | 200 | 1241 | 0 |
| auth_audit | 1 | 5.78 | 5.63 | 5.17 | 5.49 | 1.81 | 0.98 | 21.53 | 15.75 | 47 | 63 | 0 |
| auth_audit | 8 | 32.34 | 37.70 | 82.79 | 33.45 | 21.71 | 26.68 | 45.37 | 13.03 | 169 | 594 | 0 |
| auth_audit | 16 | 66.86 | 78.91 | 114.74 | 67.62 | 44.27 | 54.68 | 78.44 | 11.58 | 195 | 1234 | 0 |
| policy | 1 | 5.74 | 5.89 | 6.35 | 5.71 | 1.81 | 1.23 | 21.59 | 15.85 | 46 | 63 | 0 |
| policy | 8 | 32.13 | 37.16 | 79.68 | 33.10 | 21.25 | 26.06 | 45.29 | 13.16 | 170 | 594 | 0 |
| policy | 16 | 65.55 | 110.43 | 122.14 | 67.49 | 43.66 | 82.64 | 77.13 | 11.58 | 196 | 1233 | 0 |
| metrics | 1 | 5.87 | 5.70 | 5.41 | 5.76 | 2.01 | 1.16 | 21.60 | 15.74 | 46 | 63 | 0 |
| metrics | 8 | 31.60 | 37.25 | 81.10 | 32.68 | 21.04 | 26.45 | 44.63 | 13.04 | 172 | 597 | 0 |
| metrics | 16 | 64.27 | 109.80 | 138.03 | 67.00 | 43.29 | 53.19 | 75.85 | 11.58 | 197 | 1249 | 0 |
| telemetry | 1 | 5.68 | 5.89 | 8.06 | 5.49 | 1.81 | 1.36 | 21.51 | 15.82 | 47 | 63 | 0 |
| telemetry | 8 | 31.31 | 39.82 | 80.80 | 32.87 | 21.48 | 26.89 | 44.43 | 13.12 | 172 | 595 | 0 |
| telemetry | 16 | 66.08 | 110.85 | 114.84 | 68.22 | 44.98 | 57.97 | 77.64 | 11.56 | 194 | 1225 | 0 |
| session_affinity | 1 | 5.66 | 5.96 | 6.42 | 5.58 | 1.79 | 1.07 | 21.50 | 15.84 | 47 | 63 | 0 |
| session_affinity | 8 | 30.99 | 37.70 | 85.15 | 32.52 | 20.52 | 24.95 | 43.99 | 13.00 | 173 | 599 | 0 |
| session_affinity | 16 | 63.66 | 108.70 | 119.36 | 65.58 | 43.12 | 79.17 | 75.00 | 11.33 | 201 | 1252 | 0 |
| mf | 1 | 5.95 | 5.28 | 7.25 | 5.97 | 3.73 | 2.98 | 21.73 | 15.78 | 46 | 63 | 0 |
| mf | 8 | 46.80 | 58.21 | 116.59 | 48.80 | 38.14 | 45.39 | 59.95 | 13.15 | 128 | 590 | 0 |
| mf | 16 | 105.22 | 125.42 | 182.93 | 107.05 | 84.92 | 96.91 | 116.69 | 11.46 | 131 | 1234 | 0 |
| bert | 1 | 15.69 | 15.63 | 16.08 | 16.03 | 14.08 | 13.87 | 31.56 | 15.87 | 31 | 63 | 0 |
| bert | 8 | 139.18 | 162.81 | 213.75 | 139.21 | 120.55 | 138.47 | 152.08 | 12.90 | 52 | 600 | 0 |
| bert | 16 | 288.73 | 310.21 | 375.19 | 287.11 | 260.62 | 283.59 | 300.12 | 11.38 | 52 | 1252 | 0 |

## Reading the numbers

**The pipeline, not the router, is the cost.** At one connection the
gateway adds about 6–7 ms to a non-stream request (gateway p50 about
21 ms against 14 ms direct) and about 5.5–6 ms to a stream, of which
about 2 ms lands before the first chunk. At one connection a stream
costs no more than a JSON request (`random`: 5.86 ms added p50 for a
stream against 6.39 ms for JSON); the gap between the two opens at 8
connections and more, where the process saturates (below). `random`
and the constant router are within noise of each other, and a
two-level tier tree costs nothing measurable over one level: picking a
side is not where the time goes.

**Optional features are cheap at low concurrency.** `metrics` and
`session_affinity` are within noise of `random` at every level. `telemetry` (every span exported) costs about 1 ms at 8
connections and about 10% throughput at 16. In this run `auth_audit`
looked worse at 8 and 16 connections (7.7 ms added at c=8, 391 req/s at
c=16), but the `policy` scenario, which carries the same `auth:` and
`audit:` sections, did not. A back-to-back check of `random`,
`auth_audit` and `policy` alone (JSON, c=8 and 16, same parameters;
results in `benchmarks/overhead/results/check-auth-audit/`) put
auth + audit at about 1.5–3 ms over `random` at c=8 and about 5% less
throughput at c=16, with `policy` (the same plus the class check) at
the same level. The larger figure was the shared host, not the feature.

**A cache hit answers in about 1 ms** at one connection (it never
reaches the upstream, hence the negative "added"). Routing and request
inspection still run before the lookup.

**One process saturates early.** Non-stream throughput tops out near
470–550 requests/s; past that, added latency is queueing (about 17 ms
at 16 connections). **Streams saturate much sooner, near 170–200
requests/s**, so at 8 connections a stream already waits about 31 ms
extra. The constant router streams no faster than `random`: the time
is not in routing.

Where a stream's time goes was measured afterwards, in a separate
profiling pass, not in the run above: the gateway saturated (16
connections, 16-chunk streams whose upstream reported usage) and its
CPU time attributed per stream. Of about 8.4 ms of gateway CPU per
stream:

| part | ms per stream |
|---|---|
| LiteLLM cost calculation | 1.3 |
| LiteLLM success logging | 0.5 |
| LiteLLM's own end-of-stream rebuild of the answer | 1.3 |
| LiteLLM per-chunk wrapper (`CustomStreamWrapper`) and call setup | 1.7 |
| everything else: the gateway, the OpenAI SDK, the HTTP client, the server | 3.5 |

Of the last row, the gateway's own per-chunk work is about 3 µs a
chunk. LiteLLM's cost calculation on a non-streamed request, timed
without a profiler attached, is 0.12–0.24 ms; an earlier cProfile
reading of about 1.5 ms per request was inflated by the profiler
itself.

Two things have changed since the stream tables were measured. The
gateway now asks the upstream for usage on every streamed call
(`stream_options.include_usage`), so a stream is priced whether or not
its client asked; the run above sent no `stream_options`, so its
streams carried no usage (the attribution above had it). And the
gateway's own rebuild of a finished stream's answer, which serves the
trace alone, now runs only when trace recording (`traces.enabled`) is
on; with it off, as in every scenario above, it is skipped. Measured
separately, it cost about 0.27 ms per 16-chunk stream and 3.4 ms per
256-chunk stream, on a worker thread after the last chunk.

**Trained routers cost their inference, on the event loop** (in this
run; see [After](#after-router-scoring-off-the-event-loop) for the change). `mf` adds
about the same as `random` at one connection (its embedding call goes
to the instant fake, so a real embedding service's latency comes on
top) but halves throughput (about 225 req/s). `bert` adds about 14 ms
per request at one connection and caps the process near 65 req/s
(JSON) and 52 req/s (stream). Router scoring is called synchronously
from the request coroutine, so a CPU-bound model blocks every other
request while it runs: bert's added latency grows linearly with
connections (about 110 ms at 8, 230 ms at 16).

## Caveats

- **Shared, loaded host.** The machine was running other work during
  the run (load average shown above, on 16 cores). Treat the numbers as
  indicative, not as a lab measurement; compare scenarios within this
  run rather than against another machine's run.
- **Loopback and a fake upstream.** No network, no TLS, a provider that
  answers in exactly 10 ms. A real provider's variance is far larger
  than the differences between most scenarios here.
- **One gateway process.** uvicorn with one worker, as the CLI starts
  it by default. More workers multiply throughput on a multi-core host;
  per-request latency at low concurrency would not change much.
- **Access log on.** It is on in the default CLI, so it is in the
  numbers: one log line per request.
- **One load-generator process.** Concurrency stops at 16 because a
  single httpx client process degrades above about 20 connections: in
  a first run at 32 connections the *direct* path's p95 rose to about
  300–400 ms while two client processes of 16 connections each against
  the same fake stayed under 16 ms p95 at about 2,700 requests/s. The
  c=32 rows of that first run were discarded and the run repeated at
  1, 8 and 16.
- **Two per-request costs that are not routing are inside these
  numbers.** They are known and tracked separately; they are measured
  here as they are, not worked around:
  - at the end of every streamed response, rebuilding the answer for
    its trace (then done whether or not traces were recorded) asked
    LiteLLM to price it under the model name the upstream echoed back
    (`bench-a`). LiteLLM cannot map that bare name to a provider,
    raises internally and prints a "Provider List" banner to stdout.
    It ran after the last chunk, on a worker thread, off the request
    path; non-stream responses never paid it. This is fixed (the
    rebuild no longer prices or looks the name up, and runs only with
    traces on); the stream numbers above were measured before the fix.
  - the `random` router printed its score to stdout on every call,
    before the cache lookup (since removed). This affected every
    scenario that routes with `random`: all but `constant`, `nested`,
    `mf` and `bert`.
- **bert, non-stream, before the fix.** In the first run every
  non-stream `bert` request failed with HTTP 500: the bert router
  returns its score as `numpy.float32`, which the JSON response refused.
  That is fixed (the controller now turns every router score into a
  builtin float); the `bert` non-stream rows here were measured after
  the fix, in the same run as everything else.

## After: router scoring off the event loop

The tables above are the "before". Since then the async request path
(`Controller.acompletion`, which the server uses) runs only the router's
own scoring call in a worker thread; traffic rules, middleware, policy
and capability checks, session steering and span bookkeeping stay on the
event loop, and the sync `Controller.completion` path still scores
inline. A router scores one prompt at a time per instance unless its
class sets `CONCURRENT_SCORING = True`; `bert`, `mf` and `sw_ranking` do,
`random` and `causal_llm` do not (see `routellm/routers/base.py`).

To compare like with like, the "before" here was measured again in the
same session as the "after", on the same machine (the one described
above), from the parent commit's tree, with the same parameters as the
run above and `--scenarios random mf bert`. Raw results are in
`benchmarks/overhead/results/router-offload/`: `before/` and `after/`
for the table below, `repeat/` (mf and random again, back to back),
`bert-c1/` (bert at one connection again, back to back) and
`embed-delay-20ms/` (mf with `--embed-delay-ms 20`).

- Date: 2026-12-01 (UTC). Load average (1, 5, 15 min): before run
  4.66 / 4.07 / 3.43 at start, 3.81 / 3.50 / 3.30 at end; after run
  2.57 / 3.10 / 2.97 at start, 5.78 / 4.23 / 3.47 at end. The machine was
  still shared with other work, less than during the first run.
- Every request succeeded (0 errors) in every run.

All times in milliseconds; each cell is before → after.

| scenario | mode | conc | added p50 | added p95 | added p99 | gateway req/s |
|---|---|---|---|---|---|---|
| bert | json | 1 | 14.04 → 15.87 | 14.40 → 19.59 | 15.76 → 37.40 | 36 → 33 |
| bert | json | 8 | 110.61 → 56.21 | 138.34 → 72.37 | 153.29 → 99.60 | 64 → 111 |
| bert | json | 16 | 235.80 → 153.81 | 277.28 → 182.62 | 296.00 → 189.91 | 64 → 94 |
| bert | stream | 1 | 15.79 → 19.45 | 15.39 → 25.82 | 15.51 → 39.69 | 32 → 28 |
| bert | stream | 8 | 137.21 → 82.81 | 164.91 → 99.13 | 202.50 → 109.64 | 52 → 83 |
| bert | stream | 16 | 286.05 → 195.68 | 325.53 → 233.87 | 375.27 → 306.15 | 53 → 75 |
| mf | json | 1 | 6.07 → 5.91 | 6.40 → 6.52 | 6.75 → 7.04 | 50 → 50 |
| mf | json | 8 | 24.66 → 25.33 | 33.24 → 33.99 | 40.49 → 41.91 | 210 → 203 |
| mf | json | 16 | 57.12 → 60.62 | 62.79 → 89.33 | 116.78 → 116.91 | 228 → 207 |
| mf | stream | 1 | 4.95 → 5.92 | 4.89 → 5.41 | 6.12 → 6.97 | 49 → 46 |
| mf | stream | 8 | 46.88 → 50.00 | 55.43 → 73.96 | 113.87 → 120.43 | 131 → 120 |
| mf | stream | 16 | 108.08 → 125.04 | 129.72 → 159.84 | 186.38 → 174.82 | 128 → 112 |
| random | json | 1 | 5.60 → 5.72 | 7.72 → 7.52 | 9.04 → 7.05 | 50 → 50 |
| random | json | 8 | 3.59 → 4.22 | 8.77 → 8.16 | 11.23 → 16.58 | 465 → 455 |
| random | json | 16 | 17.39 → 19.10 | 14.27 → 18.47 | 11.53 → 15.68 | 555 → 515 |
| random | stream | 1 | 4.85 → 4.95 | 5.22 → 4.77 | 5.72 → 4.87 | 50 → 50 |
| random | stream | 8 | 30.37 → 30.84 | 36.04 → 35.35 | 76.40 → 77.22 | 180 → 179 |
| random | stream | 16 | 65.42 → 64.12 | 117.25 → 86.27 | 126.60 → 110.86 | 194 → 202 |

mf with a slower embedding service (`--embed-delay-ms 20`, otherwise the
same parameters; before and after back to back):

| scenario | mode | conc | added p50 | added p95 | added p99 | gateway req/s |
|---|---|---|---|---|---|---|
| mf | json | 1 | 42.86 → 42.92 | 45.71 → 45.48 | 50.86 → 48.40 | 17 → 18 |
| mf | json | 8 | 277.00 → 38.58 | 343.59 → 45.90 | 412.36 → 67.52 | 28 → 149 |
| mf | json | 16 | 562.90 → 77.65 | 662.17 → 109.14 | 762.47 → 134.45 | 28 → 171 |
| mf | stream | 1 | 42.18 → 41.90 | 45.16 → 44.50 | 46.20 → 45.38 | 17 → 17 |
| mf | stream | 8 | 276.66 → 57.73 | 333.87 → 74.42 | 371.68 → 93.65 | 27 → 109 |
| mf | stream | 16 | 568.18 → 117.08 | 622.32 → 158.57 | 730.42 → 192.22 | 28 → 118 |

**bert no longer serialises the process.** At 8 connections added
latency halves (p50 111 → 56 ms JSON, 137 → 83 ms stream) and throughput
rises from 64 to 111 req/s (JSON) and 52 to 83 req/s (stream); at 16,
p50 falls by a third and throughput rises by about 45%. It does not
scale linearly: each inference already runs on torch's own thread pool,
and 16 concurrent inferences on 16 cores compete for the same cores, so
16 connections get less throughput than 8. The one-connection rows
above are 2–4 ms worse after, with a p99 near 40 ms; that run ended
with the load average rising to 5.8. Measured again back to back on a
quieter machine (`bert-c1/`, load average 1.7–2.7), one connection is
the same before and after: added p50 14.19 → 14.18 ms (JSON) and
15.89 → 15.72 ms (stream), 34 and 32 req/s both times.

**mf with an instant embedding is slightly slower; with a real one it
is much faster.** Against the harness's instant fake, an mf score is
almost all Python (LiteLLM building and parsing the embedding call),
which holds the GIL whichever thread runs it, so moving it to a worker
thread adds a hand-off and wins nothing: about 10% less throughput at
16 connections, confirmed by the back-to-back repeat (`repeat/`:
225 → 201 req/s JSON, 130 → 124 stream). With 20 ms of embedding
latency the picture reverses: before, the sync embedding call held the
event loop for the whole round trip, so the process served about
28 req/s at any concurrency; after, the waits overlap: 149 req/s at 8
connections and 171 at 16, and added p50 at 16 falls from 563 to 78 ms.
A real embedding service is a network call, so this is the case that
matters in deployment.

**Routers that only do arithmetic pay a small hand-off.** `random`
scores in microseconds; after, each score still goes through a worker
thread. Within noise at 1 and 8 connections; at 16 (JSON), where the
process is saturated, about 6–7% less throughput in both the main run
and the repeat (555 → 515, 551 → 518 req/s). Streams are unchanged.

## The Triton ONNX export under `models/`

`models/export/` turns the `mf` and `bert` checkpoints into ONNX and
`models/triton/` holds Triton model configs; a CI workflow builds a
Triton image from them. Nothing in the server, the controller or the
routers calls it: no code under `routellm/` mentions Triton or ONNX, and
the routers load the PyTorch checkpoints in process. Recommendation, not a decision: **mark it standalone** and say so in
`models/README.md`, rather than wire it in now. These numbers do not
make the case for it. For `mf` the work Triton would take over is the
projection after the embedding, a small matrix product, and the
dominant cost of a real `mf` call is the embedding request, which stays
remote either way. For `bert` there is a case, since its inference is
what limits the process to about 65 req/s, but that limit comes as much
from running the model on the event loop as from the model itself, and
moving scoring off the loop (a thread or process pool) is a smaller
change to measure first. Wiring Triton would add a network hop, a
service to run and a second copy of each model to keep in step with
the checkpoint the router loads. Scoring has since left the event loop
(above); if bert throughput still matters, wire Triton as a router
variant, add it as a scenario here, and compare.

---

**Next:** [state.md](state.md) for what scales across workers; [metrics.md](metrics.md) to
watch your own numbers. · [Docs index](README.md)
