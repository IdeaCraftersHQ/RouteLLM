# Gateway overhead

- date: 2026-12-01T01:15:46+00:00
- command: `python -m benchmarks.overhead --scenarios bert --concurrency 1 --out /tmp/rlo-b1-after`
- python: 3.12.10
- platform: macOS-27.0.1-arm64-arm-64bit
- cpus: 16
- load average (1, 5, 15 min) at start: [2.67, 2.63, 2.76], at end: [2.3, 2.54, 2.71]
- parameters: scenarios=['bert'], modes=['json', 'stream'], concurrency=[1], requests=1000, warmup=50, rounds=4, delay_ms=10.0, response_bytes=1024, stream_chunks=16, embed_delay_ms=0.0

Milliseconds. `added` is the gateway's statistic minus the direct one,
statistic by statistic, over the same requests count and concurrency.

## json

| scenario | conc | added p50 | added p95 | added p99 | added mean | gateway p50 | direct p50 | gateway req/s | direct req/s | errors |
|---|---|---|---|---|---|---|---|---|---|---|
| bert | 1 | 14.18 | 14.21 | 16.38 | 14.41 | 28.76 | 14.58 | 34 | 69 | 0 |

## stream

| scenario | conc | added p50 | added p95 | added p99 | added mean | added TTFC p50 | added TTFC p95 | gateway p50 | direct p50 | gateway req/s | direct req/s | errors |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| bert | 1 | 15.72 | 15.72 | 15.81 | 16.06 | 14.24 | 14.14 | 31.51 | 15.79 | 32 | 64 | 0 |
