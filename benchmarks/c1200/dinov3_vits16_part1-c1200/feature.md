# DINOv3 · `dinov3_vits16_part1-c1200`

Visual feature extraction · NX-5 (C1200) · BSTNNX `8.3.1-de1720ad` · model `dinov3-vits16-tokens`

## Test environment

| Item | Value |
|---|---|
| Board | Aura · NX-5 (C1200) |
| System | BST OS `V2.1.1_20261210-224245_391612`, kernel `6.1.64-rt17` |
| Runtime | libbsnnrt `0.13.0`, bstnpu `0.2.3`, firmware `master-v8.0.0`, auto engine |
| Tool | `tools/bench/bsnn_bench` (native C++17 build) |
| Method | Random input, batch 1. One untimed warm-up. Each of three rounds averages N synchronous `bsnn_run` + `bsnn_wait` calls. Report the median of the round means. Exclude input copies, explicit memory synchronization, CPU preprocessing and postprocessing. |
| Round length | A separate probe selects 50, 20, 8 or 3 calls per round at thresholds of 15, 80 and 300 ms. |
| Stability | Separate back-to-back run for at least 5 seconds after timing. |
| Date | 2026-12-18 |

## Results

| Item | Value |
|---|---|
| Timing status | Completed |
| Latency (median) | **34.920 ms** (rounds: 34.898, 34.920, 34.923 ms, 20 inferences per round) |
| Equivalent rate | **28.64 FPS** |
| Probe latency | 34.855 ms |
| NPU memory | 81.1 MiB (weights 26.4 MiB, internal 53.1 MiB, I/O 1.7 MiB) |
| Stability | 143 inferences in 5.03 s, 0 failures |
| `dinov3-vits16` (each package once) | **62.651 ms / 15.96 FPS** |
| `dinov3-vits16-tokens` (each package once) | **62.598 ms / 15.97 FPS** |
| Model UID | `0x769c585c` |

Equivalent FPS uses the unrounded package latency. A split-model estimate sums the displayed per-package latencies once each, excluding inter-stage work and repeated calls. Stability counts use a separate wall-clock interval. This timing test does not validate output accuracy.

## Inputs and outputs

| Tensor | Shape | Type | Format | Layout |
|-|-|-|-|-|
| input `input0` | 1x3x224x224 | INT16 | DEFAULT | DWH |
| outputs | 1 tensor | | | |

## Package

Directory `model/c1200/dinov3_vits16_part1-c1200/`, compiled from [`conversion/configs/c1200/dinov3_vits16_part1-c1200/feature.yaml`](../../../conversion/configs/c1200/dinov3_vits16_part1-c1200/feature.yaml).

| File | Size (bytes) | SHA256 |
|-|-:|-|
| `dinov3_vits16_part1.ModelGraph.bin` | 1,636 | `ab5f57971aa7124572ee5f09ffa6848e7079240ed3136df16614054cb6331eac` |
| `dinov3_vits16_part1.ModelGraph.bin.txt` | 28,779 | `795908365346daca5d2d7fb4def4f586a698c2c9aae784566a76ba39b38fdc16` |
| `dinov3_vits16_part1.meta` | 1,570 | `95ac74293a9af09e2c0e7bbb72c2d8a7f700b4783f6dc8548a51cea6fc611e9b` |
| `dinov3_vits16_part1.sdag.bin` | 180,480 | `f94eb1e48c0c8f07baa39bda9d41a6d1bf8d99ab48e4e033a9a96a1d3a4358f6` |
| `weights.bin` | 27,666,688 | `364178e5250156b0714dd2ad58236ec9516f6e7d8d24b7caf58396d0041952f3` |

## Reproduce

On the board, from the repository root:

```bash
sh tools/verify.sh --chip c1200 dinov3-vits16-tokens
sh tools/benchmark.sh dinov3-vits16-tokens --chip c1200
```
