# Gateway overhead

- date: 2026-12-01T00:44:24+00:00
- command: `python -m benchmarks.overhead --scenarios random mf bert --out /tmp/routellm-overhead-after`
- python: 3.12.10
- platform: macOS-27.0.1-arm64-arm-64bit
- cpus: 16
- load average (1, 5, 15 min) at start: [2.57, 3.1, 2.97], at end: [5.78, 4.23, 3.47]
- parameters: scenarios=['random', 'mf', 'bert'], modes=['json', 'stream'], concurrency=[1, 8, 16], requests=1000, warmup=50, rounds=4, delay_ms=10.0, response_bytes=1024, stream_chunks=16, embed_delay_ms=0.0

Milliseconds. `added` is the gateway's statistic minus the direct one,
statistic by statistic, over the same requests count and concurrency.

## json

| scenario | conc | added p50 | added p95 | added p99 | added mean | gateway p50 | direct p50 | gateway req/s | direct req/s | errors |
|---|---|---|---|---|---|---|---|---|---|---|
| random | 1 | 5.72 | 7.52 | 7.05 | 5.75 | 19.78 | 14.06 | 50 | 71 | 0 |
| random | 8 | 4.22 | 8.16 | 16.58 | 5.04 | 16.40 | 12.18 | 455 | 634 | 0 |
| random | 16 | 19.10 | 18.47 | 15.68 | 18.51 | 29.96 | 10.85 | 515 | 1313 | 0 |
| mf | 1 | 5.91 | 6.52 | 7.04 | 5.86 | 19.99 | 14.07 | 50 | 71 | 0 |
| mf | 8 | 25.33 | 33.99 | 41.91 | 26.26 | 37.84 | 12.51 | 203 | 617 | 0 |
| mf | 16 | 60.62 | 89.33 | 116.91 | 63.25 | 72.06 | 11.44 | 207 | 1240 | 0 |
| bert | 1 | 15.87 | 19.59 | 37.40 | 16.73 | 29.49 | 13.62 | 33 | 73 | 0 |
| bert | 8 | 56.21 | 72.37 | 99.60 | 58.06 | 69.19 | 12.98 | 111 | 599 | 0 |
| bert | 16 | 153.81 | 182.62 | 189.91 | 153.72 | 165.36 | 11.55 | 94 | 1145 | 0 |

## stream

| scenario | conc | added p50 | added p95 | added p99 | added mean | added TTFC p50 | added TTFC p95 | gateway p50 | direct p50 | gateway req/s | direct req/s | errors |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| random | 1 | 4.95 | 4.77 | 4.87 | 4.86 | 1.43 | 0.94 | 20.10 | 15.15 | 50 | 66 | 0 |
| random | 8 | 30.84 | 35.35 | 77.22 | 31.67 | 20.79 | 26.49 | 43.12 | 12.28 | 179 | 632 | 0 |
| random | 16 | 64.12 | 86.27 | 110.86 | 65.49 | 43.93 | 58.00 | 75.18 | 11.06 | 202 | 1292 | 0 |
| mf | 1 | 5.92 | 5.41 | 6.97 | 6.03 | 3.91 | 3.28 | 21.66 | 15.74 | 46 | 63 | 0 |
| mf | 8 | 50.00 | 73.96 | 120.43 | 52.91 | 41.23 | 60.77 | 63.12 | 13.12 | 120 | 594 | 0 |
| mf | 16 | 125.04 | 159.84 | 174.82 | 125.03 | 105.28 | 137.50 | 136.92 | 11.88 | 112 | 968 | 0 |
| bert | 1 | 19.45 | 25.82 | 39.69 | 20.59 | 17.38 | 23.59 | 34.05 | 14.60 | 28 | 68 | 0 |
| bert | 8 | 82.81 | 99.13 | 109.64 | 83.07 | 72.83 | 86.65 | 95.66 | 12.85 | 83 | 599 | 0 |
| bert | 16 | 195.68 | 233.87 | 306.15 | 196.26 | 177.33 | 211.79 | 207.41 | 11.73 | 75 | 1210 | 0 |
