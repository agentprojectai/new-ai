# Benchmark results

## System

- **platform**: Linux-7.0.0-1018-aws-x86_64-with-glibc2.39
- **machine**: x86_64
- **processor**: x86_64
- **python**: 3.11.18
- **torch**: 2.15.0+cpu
- **torch_threads**: 1
- **cpu_count**: 4
- **cpu_model**: Intel(R) Xeon(R) 6975P-C

## Results

| model | params | fp32 MB | ternary MB | prefill tok/s | decode tok/s | ms/tok | RSS MB |
|---|---:|---:|---:|---:|---:|---:|---:|
| tdr-tiny | 625,792 | 2.503 | 0.308 | 19330.5 | 698.56 | 1.43 | 344.5 |
| transformer-tiny | 754,816 | 3.019 | - | 64484.5 | 645.36 | 1.55 | 347.9 |
| tdr-small | 3,613,952 | 14.456 | 1.234 | 6252.1 | 134.97 | 7.41 | 363.6 |
| transformer-small | 4,132,096 | 16.528 | - | 15571.2 | 175.94 | 5.68 | 363.6 |

