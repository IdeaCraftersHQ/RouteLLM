# Gateway overhead

- date: 2026-12-01T00:57:32+00:00
- command: `python -m benchmarks.overhead --scenarios mf random --out /tmp/rlo-mf-base2`
- python: 3.12.10
- platform: macOS-27.0.1-arm64-arm-64bit
- cpus: 16
- load average (1, 5, 15 min) at start: [3.09, 3.35, 3.25], at end: [1.69, 2.75, 3.03]
- parameters: scenarios=['mf', 'random'], modes=['json', 'stream'], concurrency=[1, 8, 16], requests=1000, warmup=50, rounds=4, delay_ms=10.0, response_bytes=1024, stream_chunks=16, embed_delay_ms=0.0

Milliseconds. `added` is the gateway's statistic minus the direct one,
statistic by statistic, over the same requests count and concurrency.

## json

| scenario | conc | added p50 | added p95 | added p99 | added mean | gateway p50 | direct p50 | gateway req/s | direct req/s | errors |
|---|---|---|---|---|---|---|---|---|---|---|
| mf | 1 | 7.03 | 7.47 | 8.01 | 6.80 | 21.62 | 14.59 | 47 | 68 | 0 |
| mf | 8 | 21.76 | 28.30 | 41.06 | 22.61 | 34.98 | 13.22 | 221 | 588 | 0 |
| mf | 16 | 57.38 | 64.68 | 117.74 | 57.62 | 68.61 | 11.23 | 225 | 1240 | 0 |
| random | 1 | 6.86 | 8.49 | 15.14 | 6.92 | 21.37 | 14.51 | 47 | 69 | 0 |
| random | 8 | 2.12 | 6.96 | 14.72 | 3.09 | 15.40 | 13.29 | 476 | 582 | 0 |
| random | 16 | 17.03 | 13.98 | 11.12 | 16.03 | 28.34 | 11.32 | 551 | 1259 | 0 |

## stream

| scenario | conc | added p50 | added p95 | added p99 | added mean | added TTFC p50 | added TTFC p95 | gateway p50 | direct p50 | gateway req/s | direct req/s | errors |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| mf | 1 | 5.96 | 5.59 | 5.80 | 6.05 | 3.88 | 3.30 | 21.54 | 15.59 | 46 | 64 | 0 |
| mf | 8 | 46.05 | 55.91 | 109.88 | 47.88 | 37.39 | 45.05 | 59.13 | 13.07 | 130 | 598 | 0 |
| mf | 16 | 106.41 | 124.23 | 170.47 | 108.07 | 86.68 | 99.98 | 118.00 | 11.59 | 130 | 1232 | 0 |
| random | 1 | 5.78 | 5.33 | 5.58 | 5.71 | 1.97 | 1.10 | 21.55 | 15.76 | 47 | 63 | 0 |
| random | 8 | 30.13 | 35.35 | 80.15 | 31.28 | 19.98 | 24.12 | 43.02 | 12.89 | 178 | 604 | 0 |
| random | 16 | 61.94 | 104.89 | 114.28 | 64.23 | 42.51 | 55.59 | 73.69 | 11.75 | 204 | 1228 | 0 |
