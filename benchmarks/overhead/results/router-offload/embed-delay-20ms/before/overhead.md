# Gateway overhead

- date: 2026-12-01T01:04:51+00:00
- command: `python -m benchmarks.overhead --scenarios mf --embed-delay-ms 20 --out /tmp/rlo-mfd-base`
- python: 3.12.10
- platform: macOS-27.0.1-arm64-arm-64bit
- cpus: 16
- load average (1, 5, 15 min) at start: [3.23, 2.84, 2.98], at end: [1.78, 2.47, 2.79]
- parameters: scenarios=['mf'], modes=['json', 'stream'], concurrency=[1, 8, 16], requests=1000, warmup=50, rounds=4, delay_ms=10.0, response_bytes=1024, stream_chunks=16, embed_delay_ms=20.0

Milliseconds. `added` is the gateway's statistic minus the direct one,
statistic by statistic, over the same requests count and concurrency.

## json

| scenario | conc | added p50 | added p95 | added p99 | added mean | gateway p50 | direct p50 | gateway req/s | direct req/s | errors |
|---|---|---|---|---|---|---|---|---|---|---|
| mf | 1 | 42.86 | 45.71 | 50.86 | 42.83 | 57.41 | 14.55 | 17 | 69 | 0 |
| mf | 8 | 277.00 | 343.59 | 412.36 | 274.82 | 289.95 | 12.96 | 28 | 591 | 0 |
| mf | 16 | 562.90 | 662.17 | 762.47 | 555.16 | 574.29 | 11.39 | 28 | 1201 | 0 |

## stream

| scenario | conc | added p50 | added p95 | added p99 | added mean | added TTFC p50 | added TTFC p95 | gateway p50 | direct p50 | gateway req/s | direct req/s | errors |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| mf | 1 | 42.18 | 45.16 | 46.20 | 42.10 | 35.70 | 38.69 | 57.85 | 15.67 | 17 | 63 | 0 |
| mf | 8 | 276.66 | 333.87 | 371.68 | 277.00 | 240.36 | 275.39 | 289.85 | 13.19 | 27 | 593 | 0 |
| mf | 16 | 568.18 | 622.32 | 730.42 | 563.44 | 520.54 | 560.21 | 579.65 | 11.47 | 28 | 1232 | 0 |
