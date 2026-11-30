# Gateway overhead

- date: 2026-11-30T21:21:36+00:00
- command: `python -m benchmarks.overhead --scenarios random auth_audit policy --modes json --concurrency 8 16 --out /tmp/routellm-overhead-authcheck`
- python: 3.12.10
- platform: macOS-27.0.1-arm64-arm-64bit
- cpus: 16
- load average (1, 5, 15 min) at start: [3.02, 3.12, 3.14], at end: [2.33, 2.95, 3.08]
- parameters: scenarios=['random', 'auth_audit', 'policy'], modes=['json'], concurrency=[8, 16], requests=1000, warmup=50, rounds=4, delay_ms=10.0, response_bytes=1024, stream_chunks=16, embed_delay_ms=0.0

Milliseconds. `added` is the gateway's statistic minus the direct one,
statistic by statistic, over the same requests count and concurrency.

## json

| scenario | conc | added p50 | added p95 | added p99 | added mean | gateway p50 | direct p50 | gateway req/s | direct req/s | errors |
|---|---|---|---|---|---|---|---|---|---|---|
| random | 8 | 2.10 | 7.58 | 15.00 | 3.39 | 15.45 | 13.34 | 469 | 587 | 0 |
| random | 16 | 18.92 | 17.54 | 14.97 | 18.21 | 29.89 | 10.96 | 515 | 1280 | 0 |
| auth_audit | 8 | 3.88 | 8.27 | 18.03 | 5.10 | 16.94 | 13.06 | 432 | 594 | 0 |
| auth_audit | 16 | 20.55 | 17.92 | 15.83 | 19.56 | 31.79 | 11.24 | 490 | 1257 | 0 |
| policy | 8 | 5.49 | 9.17 | 16.17 | 5.90 | 18.45 | 12.96 | 413 | 593 | 0 |
| policy | 16 | 20.07 | 16.46 | 17.10 | 19.00 | 31.47 | 11.40 | 496 | 1243 | 0 |
