# Gateway overhead

- date: 2026-12-01T01:10:06+00:00
- command: `python -m benchmarks.overhead --scenarios mf --embed-delay-ms 20 --out /tmp/rlo-mfd-after`
- python: 3.12.10
- platform: macOS-27.0.1-arm64-arm-64bit
- cpus: 16
- load average (1, 5, 15 min) at start: [1.78, 2.47, 2.79], at end: [2.52, 2.6, 2.79]
- parameters: scenarios=['mf'], modes=['json', 'stream'], concurrency=[1, 8, 16], requests=1000, warmup=50, rounds=4, delay_ms=10.0, response_bytes=1024, stream_chunks=16, embed_delay_ms=20.0

Milliseconds. `added` is the gateway's statistic minus the direct one,
statistic by statistic, over the same requests count and concurrency.

## json

| scenario | conc | added p50 | added p95 | added p99 | added mean | gateway p50 | direct p50 | gateway req/s | direct req/s | errors |
|---|---|---|---|---|---|---|---|---|---|---|
| mf | 1 | 42.92 | 45.48 | 48.40 | 42.60 | 57.54 | 14.62 | 18 | 68 | 0 |
| mf | 8 | 38.58 | 45.90 | 67.52 | 39.48 | 51.89 | 13.30 | 149 | 582 | 0 |
| mf | 16 | 77.65 | 109.14 | 134.45 | 79.02 | 88.79 | 11.14 | 171 | 1261 | 0 |

## stream

| scenario | conc | added p50 | added p95 | added p99 | added mean | added TTFC p50 | added TTFC p95 | gateway p50 | direct p50 | gateway req/s | direct req/s | errors |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| mf | 1 | 41.90 | 44.50 | 45.38 | 41.73 | 35.44 | 38.42 | 57.84 | 15.94 | 17 | 62 | 0 |
| mf | 8 | 57.73 | 74.42 | 93.65 | 58.97 | 50.89 | 66.83 | 70.84 | 13.11 | 109 | 597 | 0 |
| mf | 16 | 117.08 | 158.57 | 192.22 | 120.56 | 105.38 | 144.85 | 128.49 | 11.41 | 118 | 1235 | 0 |
