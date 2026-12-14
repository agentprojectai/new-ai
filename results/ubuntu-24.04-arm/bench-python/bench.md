# Benchmark results

## System

- **platform**: Linux-7.0.0-1020-azure-aarch64-with-glibc2.39
- **machine**: aarch64
- **processor**: aarch64
- **python**: 3.11.18
- **torch**: 2.15.0+cpu
- **torch_threads**: 1
- **cpu_count**: 4

## Results

| model | params | fp32 MB | ternary MB | prefill tok/s | decode tok/s | ms/tok | RSS MB |
|---|---:|---:|---:|---:|---:|---:|---:|
| tdr-tiny | 625,792 | 2.503 | 0.308 | 8456.5 | 268.40 | 3.73 | 292.2 |
| transformer-tiny | 754,816 | 3.019 | - | 17775.7 | 170.24 | 5.87 | 307.7 |
| tdr-small | 3,613,952 | 14.456 | 1.234 | 3833.6 | 88.19 | 11.34 | 332.1 |
| transformer-small | 4,132,096 | 16.528 | - | 7070.6 | 72.69 | 13.76 | 344.1 |

