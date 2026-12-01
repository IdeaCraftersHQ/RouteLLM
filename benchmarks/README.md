# Benchmarks

## RouteLLM vs Commercial Offerings

In our [blog](https://lmsys.org/blog/2024-07-01-routellm/), we report MT Bench results comparing our routers to [Martian](https://withmartian.com) and [Unify AI](https://unify.ai), two commercial offerings for routing. We conduct these benchmarks using the official [FastChat](https://github.com/lm-sys/FastChat/tree/main/fastchat/llm_judge) repository, replacing model calls to either Martian or Unify AI using an OpenAI-compatible server.

<p align="center">
  <img src="../assets/indep-benchmarks.png" width="50%" />
</p>

For Unify AI, we pick the best-performing router on the user dashboard `router@q:1|c:1.71e-03|t:1.10e-05|i:1.09e-03` and use it for benchmarking, allowing calls to either GPT-4 Turbo or Mixtral 8x7B. Using this router, we obtain a MT Bench score of `8.757862` with `45.625%` of calls routed to GPT-4. In comparison, our best-performing router achieves the same performance with 25.40% GPT-4 calls.

```python
client = openai.OpenAI(
	base_url="https://api.unify.ai/v0/",
	api_key="UNIFY_API_KEY"
)
response = client.chat.completions.create(
        model="router@q:1|c:1.71e-03|t:1.10e-05|i:1.09e-03|models:gpt-4-turbo,mixtral-8x7b-instruct-v0.1",
		...
    )
```

<p align="center">
  <img src="../assets/indep-benchmarks-llama.png" width="50%" />
</p>

For Martian, we allow calls to either GPT-4 Turbo or Llama 2 70B Chat based on the [list of supported models](https://docs.withmartian.com/martian-model-router/model-router/supported-models-router). Because the API does not return which model each request is routed to, we use the `max_cost_per_million_tokens` parameter to estimate the % of GPT-4 calls. Specifically, we set the `max_cost_per_million_tokens` to be $10.45, a value approximated using public inference costs for `llama-2-70b-chat` and `gpt-4-turbo-2024-04-09` from [Together.AI](https://www.together.ai/pricing) and [OpenAI](https://openai.com/api/pricing/). Given a per M tokens cost of $0.90 for Llama 2 70B Chat and per M tokens cost of $20 for GPT-4 Turbo (assuming a 1:1 input:output ratio), we calculate `($20 + $0.90) / 2 = $10.45` so that approximately 50% of calls are routed to GPT-4. Using this, we obtain a MT Bench score of `8.3125`. In comparison, our best-performing router achieves the same performance with 29.66% GPT-4 calls.

```python
client = openai.OpenAI(
    base_url="https://withmartian.com/api/openai/v1",
    api_key="MARTIAN_API_KEY",
)
response = client.chat.completions.create(
        model="router",
        extra_body={
            "models": ["gpt-4-turbo-128k", "llama-2-70b-chat"],
            "max_cost_per_million_tokens": 10.45,
        },
		...
    )
```

The full MT Bench results and judgements are available in the `mt-bench/` directory.

## Gateway saturation (CPU per request)

`python -m benchmarks.overhead.saturation` drives the gateway alone, in
a closed loop at a fixed number of connections, against the overhead
harness's fake upstream. It answers "how much CPU does the gateway
spend on one request", which the latency rows of
`python -m benchmarks.overhead` cannot separate at 1 or 8 connections:
there the differences between two code variants drown in noise.

For each repetition and each variant, a fresh gateway starts; for each
mode (`json`, `stream`) it takes `--warmup` unrecorded requests, then
`--requests` recorded ones, then sits idle for as long as the recorded
batch took. Each cell reports requests per second, latency p50 and p99,
and two CPU figures:

- `CPU ms/req`: the gateway process's user plus system CPU time over
  the recorded window, all threads, divided by recorded requests.
- `idle CPU ms/req`: the same process over an equal window with no
  requests, divided by the same count. It is reported, not subtracted:
  a large idle figure means background work (timers, exporters, log
  flushing) inflates the first one.

CPU is read from outside the gateway, so the product carries no hook
for it: `/proc/<pid>/stat` on Linux (clock ticks, usually 10 ms),
`ps -o time=` on macOS (10 ms). Both count every thread of the process,
including exited ones; neither counts child processes, so a gateway
run with `--workers N` would not be measured this way. The harness's
gateway is one process. On other platforms the CPU columns are empty.

**Compare CPU only within one connection count.** At one connection a
process spends much of its time waking up, and on a machine with
performance and efficiency cores a lightly loaded process is often
scheduled on an efficiency core: CPU per request there has measured two
to three times the saturated figure for the same work. At saturation
the process stays busy on fast cores, and the figure is stable enough
to compare variants.

**Reading the numbers.** Each cell is the median over repetitions,
followed by the minimum and maximum and the range as a percentage of
the median. Treat two variants as different only when their ranges do
not overlap. The report lists, for each repetition, the order the
variants ran in and the host's load average when it started: a range
that widens with the load average is the host, not the code. Variants
run in a rotated order (the second repetition starts with the second
variant, and so on), so slow drift in host load falls on all of them.

```sh
# One configuration, three repetitions, defaults: 16 connections,
# 200 warm-up and 2000 recorded requests per cell, both modes.
python -m benchmarks.overhead.saturation

# Two configurations compared: a scenario and the same scenario with an
# environment difference, five repetitions, usage chunks on streams.
python -m benchmarks.overhead.saturation --repetitions 5 --include-usage \
  --variant base constant --variant other constant SOME_ENV=1

# A config file as a variant; its endpoints read the fake upstream from
# ${BENCH_UPSTREAM_BASE} and their key from BENCH_UPSTREAM_KEY.
python -m benchmarks.overhead.saturation --variant mine path/to/config.yaml
```

`--include-usage` sends `stream_options: {"include_usage": true}` on
streams; the fake upstream then adds a usage chunk before `[DONE]`, and
the report states whether it was on. Without it, streams carry no usage
chunk (non-streamed answers always carry `usage`). Results go to
`benchmarks/overhead/results/saturation/` (`saturation.json`,
`saturation.md`) unless `--out` says otherwise. Run it on a quiet
machine: on a shared host under heavy load (load average 9 to 23 on 16
cores) three repetitions of one configuration spread 20 to 27% on CPU
per request, which is host load, not the gateway's noise floor.
