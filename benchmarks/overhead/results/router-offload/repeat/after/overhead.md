# Gateway overhead

- date: 2026-12-01T01:01:04+00:00
- command: `python -m benchmarks.overhead --scenarios mf random --out /tmp/rlo-mf-after2`
- python: 3.12.10
- platform: macOS-27.0.1-arm64-arm-64bit
- cpus: 16
- load average (1, 5, 15 min) at start: [1.69, 2.75, 3.03], at end: [3.36, 2.85, 2.99]
- parameters: scenarios=['mf', 'random'], modes=['json', 'stream'], concurrency=[1, 8, 16], requests=1000, warmup=50, rounds=4, delay_ms=10.0, response_bytes=1024, stream_chunks=16, embed_delay_ms=0.0

Milliseconds. `added` is the gateway's statistic minus the direct one,
statistic by statistic, over the same requests count and concurrency.

## json

| scenario | conc | added p50 | added p95 | added p99 | added mean | gateway p50 | direct p50 | gateway req/s | direct req/s | errors |
|---|---|---|---|---|---|---|---|---|---|---|
| mf | 1 | 6.99 | 7.55 | 8.83 | 6.89 | 21.52 | 14.53 | 47 | 69 | 0 |
| mf | 8 | 24.04 | 28.03 | 37.60 | 24.39 | 37.04 | 13.00 | 211 | 594 | 0 |
| mf | 16 | 63.26 | 92.33 | 127.72 | 65.67 | 74.41 | 11.15 | 201 | 1275 | 0 |
| random | 1 | 7.34 | 8.48 | 10.26 | 7.01 | 21.80 | 14.46 | 46 | 69 | 0 |
| random | 8 | 2.29 | 6.29 | 13.98 | 3.26 | 15.76 | 13.47 | 470 | 577 | 0 |
| random | 16 | 18.04 | 15.31 | 59.90 | 17.74 | 29.30 | 11.27 | 518 | 1243 | 0 |

## stream

| scenario | conc | added p50 | added p95 | added p99 | added mean | added TTFC p50 | added TTFC p95 | gateway p50 | direct p50 | gateway req/s | direct req/s | errors |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| mf | 1 | 5.88 | 5.25 | 7.40 | 5.96 | 3.84 | 3.14 | 21.58 | 15.71 | 46 | 64 | 0 |
| mf | 8 | 48.62 | 65.31 | 78.66 | 49.76 | 39.88 | 54.54 | 61.57 | 12.94 | 126 | 605 | 0 |
| mf | 16 | 112.85 | 141.52 | 187.40 | 113.60 | 94.36 | 119.75 | 124.44 | 11.60 | 124 | 1229 | 0 |
| random | 1 | 5.55 | 5.66 | 6.83 | 5.50 | 1.85 | 1.24 | 21.55 | 16.00 | 46 | 62 | 0 |
| random | 8 | 30.87 | 36.21 | 74.72 | 31.97 | 19.86 | 25.57 | 43.87 | 13.00 | 175 | 599 | 0 |
| random | 16 | 64.24 | 82.36 | 125.33 | 67.13 | 44.05 | 57.89 | 75.86 | 11.62 | 196 | 1219 | 0 |
