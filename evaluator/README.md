English | [简体中文](./README_cn.md)

# DINOv3 Evaluation

This document describes how the benchmark and accuracy figures in this repository are measured.

## Requirements

- Board: NX-3000-D08-M or NX-5000-D16-M with libbsnnrt `0.13.0` and PyBSNN.
- Model packages under `model/<chip>/` verified by `sh tools/verify.sh --chip <chip>`.

## NPU inference benchmark

2026-12-18 · libbsnnrt 0.13.0 · firmware master-v8.0.0 · automatic engine selection.

| Board | System | Kernel | bstnpu driver |
|---|---|---|---|
| NX-3000-D08-M | 2.1.0_20261117-001338_371859 | 5.10.59+2.0.0-rt52 | 0.1.5 |
| NX-5000-D16-M | V2.1.1_20261210-224245_391612 | 6.1.64-rt17 | 0.2.3 |

Each package runs with random inputs and batch size 1. After one warm-up, a monotonic clock on the board measures only `bsnn_run` and `bsnn_wait`. Input copies, explicit memory synchronization and CPU pre- and post-processing are excluded. Each of three rounds averages N calls. The reported latency is the median of the three round means. Equivalent FPS is 1000 divided by latency in milliseconds. For split models, each package contributes its independently measured latency once. This sum excludes inter-stage processing and repeated calls. It does not measure full task throughput.

An independent two-call probe sets N to 50 below 15 ms, 20 from 15 to under 80 ms, 8 from 80 to under 300 ms, or 3 at 300 ms and above. Single-package rates use unrounded latency. Split estimates add the reported millisecond values. A separate stability test runs for at least five seconds and counts calls by completion status. Numbered links lead to the reports. Timing does not verify accuracy.

| Model | Packages | NX-3000-D08-M (ms / FPS) | NX-5000-D16-M (ms / FPS) |
|---|---:|---:|---:|
| `dinov3-convnext-tiny` | 1 | 49.599 / 20.16 ([1](../benchmarks/a1000/dinov3_convnext_tiny-a1000/feature.md)) | 34.109 / 29.32 ([1](../benchmarks/c1200/dinov3_convnext_tiny-c1200/feature.md)) |
| `dinov3-vits16` | 2 | 82.279 / 12.15 ([1](../benchmarks/a1000/dinov3_vits16_part1-a1000/feature.md) [2](../benchmarks/a1000/dinov3_vits16_part2-a1000/feature.md)) | 62.651 / 15.96 ([1](../benchmarks/c1200/dinov3_vits16_part1-c1200/feature.md) [2](../benchmarks/c1200/dinov3_vits16_part2-c1200/feature.md)) |
| `dinov3-vits16-tokens` | 2 | 82.236 / 12.16 ([1](../benchmarks/a1000/dinov3_vits16_part1-a1000/feature.md) [2](../benchmarks/a1000/dinov3_vits16_part2_tokens-a1000/feature.md)) | 62.598 / 15.97 ([1](../benchmarks/c1200/dinov3_vits16_part1-c1200/feature.md) [2](../benchmarks/c1200/dinov3_vits16_part2_tokens-c1200/feature.md)) |

### Reproduce on the board

Install g++ with C++17 support and the libbsnnrt and libbsrpc development files on the board. Start Bash at the repository root and select the target platform.

```bash
CHIP=c1200  # NX-5000-D16-M: c1200, NX-3000-D08-M: a1000
sh tools/bench/build.sh
sh tools/verify.sh --chip "$CHIP" dinov3-convnext-tiny
sh tools/benchmark.sh dinov3-convnext-tiny --chip "$CHIP"
```

## Accuracy

| Model | Dataset | Metric | FP32 (ONNX Runtime) | NX-3000-D08-M (INT8) | NX-5000-D16-M (INT8) |
|-|-|-|-:|-:|-:|
| `dinov3-convnext-tiny` | ImageNet / Stage 301 | Feature cosine | 1.000 | 0.9516 | 0.940 |
| `dinov3-vits16` | ImageNet (58) / Stage 301 | CLS cosine | 1.000 | 0.9838 | 0.902 |
| `dinov3-vits16-tokens` | Stage 301 calib | Tokens cosine | 1.000 | 0.9911 | - |

Inspect the evaluation options from the repository root. Prepare the held-out data described in the script. Use the host for float references and scoring, and the board for PyBSNN inference.

```bash
python3 evaluator/eval_dinov3_feat.py --help
```
