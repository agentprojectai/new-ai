# Benchmark results

## System

- **platform**: Linux-6.8.0-1073-azure-aarch64-with-glibc2.35
- **machine**: aarch64
- **processor**: aarch64
- **python**: 3.11.18
- **torch**: 2.15.0+cpu
- **torch_threads**: 1
- **cpu_count**: 4

## Results

| model | params | fp32 MB | ternary MB | prefill tok/s | decode tok/s | ms/tok | RSS MB |
|---|---:|---:|---:|---:|---:|---:|---:|
| tdr-tiny | 625,792 | 2.503 | 0.308 | 7749.5 | 239.34 | 4.18 | 253.4 |
| transformer-tiny | 754,816 | 3.019 | - | 16626.1 | 148.14 | 6.75 | 271.4 |
| tdr-small | 3,613,952 | 14.456 | 1.234 | 3552.5 | 83.03 | 12.04 | 296.1 |
| transformer-small | 4,132,096 | 16.528 | - | 6787.4 | 71.16 | 14.05 | 308.7 |

