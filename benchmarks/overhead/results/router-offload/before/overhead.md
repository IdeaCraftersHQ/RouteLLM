# Gateway overhead

- date: 2026-12-01T00:50:51+00:00
- command: `python -m benchmarks.overhead --scenarios random mf bert --out /tmp/routellm-overhead-base`
- python: 3.12.10
- platform: macOS-27.0.1-arm64-arm-64bit
- cpus: 16
- load average (1, 5, 15 min) at start: [4.66, 4.07, 3.43], at end: [3.81, 3.5, 3.3]
- parameters: scenarios=['random', 'mf', 'bert'], modes=['json', 'stream'], concurrency=[1, 8, 16], requests=1000, warmup=50, rounds=4, delay_ms=10.0, response_bytes=1024, stream_chunks=16, embed_delay_ms=0.0

Milliseconds. `added` is the gateway's statistic minus the direct one,
statistic by statistic, over the same requests count and concurrency.

## json

| scenario | conc | added p50 | added p95 | added p99 | added mean | gateway p50 | direct p50 | gateway req/s | direct req/s | errors |
|---|---|---|---|---|---|---|---|---|---|---|
| random | 1 | 5.60 | 7.72 | 9.04 | 5.78 | 19.90 | 14.30 | 50 | 70 | 0 |
| random | 8 | 3.59 | 8.77 | 11.23 | 4.64 | 15.83 | 12.24 | 465 | 635 | 0 |
| random | 16 | 17.39 | 14.27 | 11.53 | 16.39 | 28.26 | 10.87 | 555 | 1322 | 0 |
| mf | 1 | 6.07 | 6.40 | 6.75 | 6.00 | 19.96 | 13.89 | 50 | 71 | 0 |
| mf | 8 | 24.66 | 33.24 | 40.49 | 25.30 | 36.96 | 12.30 | 210 | 633 | 0 |
| mf | 16 | 57.12 | 62.79 | 116.78 | 57.24 | 68.05 | 10.92 | 228 | 1304 | 0 |
| bert | 1 | 14.04 | 14.40 | 15.76 | 14.29 | 27.77 | 13.73 | 36 | 73 | 0 |
| bert | 8 | 110.61 | 138.34 | 153.29 | 111.98 | 122.76 | 12.16 | 64 | 635 | 0 |
| bert | 16 | 235.80 | 277.28 | 296.00 | 233.72 | 246.72 | 10.92 | 64 | 1273 | 0 |

## stream

| scenario | conc | added p50 | added p95 | added p99 | added mean | added TTFC p50 | added TTFC p95 | gateway p50 | direct p50 | gateway req/s | direct req/s | errors |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| random | 1 | 4.85 | 5.22 | 5.72 | 4.77 | 1.34 | 0.81 | 20.07 | 15.22 | 50 | 65 | 0 |
| random | 8 | 30.37 | 36.04 | 76.40 | 31.45 | 20.37 | 25.84 | 42.71 | 12.34 | 180 | 629 | 0 |
| random | 16 | 65.42 | 117.25 | 126.60 | 68.58 | 44.46 | 55.05 | 76.75 | 11.33 | 194 | 1265 | 0 |
| mf | 1 | 4.95 | 4.89 | 6.12 | 5.10 | 3.05 | 2.77 | 20.01 | 15.06 | 49 | 66 | 0 |
| mf | 8 | 46.88 | 55.43 | 113.87 | 48.28 | 38.22 | 44.44 | 59.14 | 12.26 | 131 | 630 | 0 |
| mf | 16 | 108.08 | 129.72 | 186.38 | 110.39 | 88.08 | 98.98 | 119.28 | 11.21 | 128 | 1279 | 0 |
| bert | 1 | 15.79 | 15.39 | 15.51 | 15.96 | 14.30 | 13.77 | 31.20 | 15.42 | 32 | 65 | 0 |
| bert | 8 | 137.21 | 164.91 | 202.50 | 138.54 | 118.70 | 137.44 | 150.32 | 13.11 | 52 | 593 | 0 |
| bert | 16 | 286.05 | 325.53 | 375.27 | 285.29 | 257.66 | 277.77 | 297.50 | 11.45 | 53 | 1230 | 0 |
