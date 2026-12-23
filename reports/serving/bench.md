| model | workload | concurrency | p50 s | p95 s | req/s | output tok/s | per-request tok/s | errors |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| ledgar-base | classify | 1 | 0.622 | 0.747 | 1.614 | 7.1 | 7.048 | 0 |
| ledgar-base | classify | 4 | 2.379 | 2.523 | 1.634 | 7.2 | 1.873 | 0 |
| ledgar-base | generate | 1 | 13.133 | 20.332 | 0.069 | 8.8 | 8.836 | 0 |
| ledgar-base | generate | 4 | 53.341 | 62.559 | 0.07 | 8.9 | 2.252 | 0 |
| ledgar-clause | classify | 1 | 0.695 | 0.915 | 1.424 | 5.8 | 5.759 | 0 |
| ledgar-clause | classify | 4 | 2.705 | 2.933 | 1.401 | 5.7 | 1.429 | 0 |
| ledgar-clause | generate | 1 | 15.455 | 24.81 | 0.06 | 7.6 | 7.099 | 0 |
| ledgar-clause | generate | 4 | 42.519 | 62.336 | 0.084 | 10.6 | 2.717 | 0 |

- ledgar-base / classify: max concurrency with p95 <= 10.0s and no errors = **4**
- ledgar-base / generate: max concurrency with p95 <= 10.0s and no errors = **None**
- ledgar-clause / classify: max concurrency with p95 <= 10.0s and no errors = **4**
- ledgar-clause / generate: max concurrency with p95 <= 10.0s and no errors = **None**
