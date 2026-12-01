# Gateway overhead

- date: 2026-12-01T01:14:06+00:00
- command: `python -m benchmarks.overhead --scenarios bert --concurrency 1 --out /tmp/rlo-b1-base`
- python: 3.12.10
- platform: macOS-27.0.1-arm64-arm-64bit
- cpus: 16
- load average (1, 5, 15 min) at start: [1.67, 2.38, 2.7], at end: [2.67, 2.63, 2.76]
- parameters: scenarios=['bert'], modes=['json', 'stream'], concurrency=[1], requests=1000, warmup=50, rounds=4, delay_ms=10.0, response_bytes=1024, stream_chunks=16, embed_delay_ms=0.0

Milliseconds. `added` is the gateway's statistic minus the direct one,
statistic by statistic, over the same requests count and concurrency.

## json

| scenario | conc | added p50 | added p95 | added p99 | added mean | gateway p50 | direct p50 | gateway req/s | direct req/s | errors |
|---|---|---|---|---|---|---|---|---|---|---|
| bert | 1 | 14.19 | 14.14 | 14.67 | 14.43 | 28.76 | 14.57 | 34 | 69 | 0 |

## stream

| scenario | conc | added p50 | added p95 | added p99 | added mean | added TTFC p50 | added TTFC p95 | gateway p50 | direct p50 | gateway req/s | direct req/s | errors |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| bert | 1 | 15.89 | 15.47 | 16.99 | 16.14 | 14.31 | 13.88 | 31.57 | 15.67 | 32 | 64 | 0 |
