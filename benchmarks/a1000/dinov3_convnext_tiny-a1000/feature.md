# DINOv3 · `dinov3_convnext_tiny-a1000`

Visual feature extraction · NX-3 (A1000) · BSTNNX `8.3.1-de1720ad` · model `dinov3-convnext-tiny`

## Test environment

| Item | Value |
|---|---|
| Board | Kalos · NX-3 (A1000) |
| System | BST OS `2.1.0_20261117-001338_371859`, kernel `5.10.59+2.0.0-rt52` |
| Runtime | libbsnnrt `0.13.0`, bstnpu `0.1.5`, firmware `master-v8.0.0`, auto engine |
| Tool | `tools/bench/bsnn_bench` (native C++17 build) |
| Method | Random input, batch 1. One untimed warm-up. Each of three rounds averages N synchronous `bsnn_run` + `bsnn_wait` calls. Report the median of the round means. Exclude input copies, explicit memory synchronization, CPU preprocessing and postprocessing. |
| Round length | A separate probe selects 50, 20, 8 or 3 calls per round at thresholds of 15, 80 and 300 ms. |
| Stability | Separate back-to-back run for at least 5 seconds after timing. |
| Date | 2026-12-18 |

## Results

| Item | Value |
|---|---|
| Timing status | Completed |
| Latency (median) | **49.599 ms** (rounds: 49.547, 49.859, 49.599 ms, 20 inferences per round) |
| Equivalent rate | **20.16 FPS** |
| Probe latency | 49.535 ms |
| NPU memory | 159.7 MiB (weights 80.6 MiB, internal 78.3 MiB, I/O 0.8 MiB) |
| Stability | 101 inferences in 5.02 s, 0 failures |
| Model UID | `0x54ae3b2a` |

Equivalent FPS uses the unrounded package latency. A split-model estimate sums the displayed per-package latencies once each, excluding inter-stage work and repeated calls. Stability counts use a separate wall-clock interval. This timing test does not validate output accuracy.

## Inputs and outputs

| Tensor | Shape | Type | Format | Layout |
|-|-|-|-|-|
| input `input0` | 1x3x224x224 | INT8 | DEFAULT | DWH |
| outputs | 1 tensor | | | |

## Package

Directory `model/a1000/dinov3_convnext_tiny-a1000/`, compiled from [`conversion/configs/a1000/dinov3_convnext_tiny-a1000/feature.yaml`](../../../conversion/configs/a1000/dinov3_convnext_tiny-a1000/feature.yaml).

| File | Size (bytes) | SHA256 |
|-|-:|-|
| `dinov3_convnext_tiny.ModelGraph.bin` | 1,328 | `4b57520ee042ca1a28c0b9dc00295ba59b1714927291015e30ee17de248b6836` |
| `dinov3_convnext_tiny.ModelGraph.bin.txt` | 23,737 | `e558911cb4909e2fc7b2183f13b174d695417b587f4fbb1a3a3187d881059df6` |
| `dinov3_convnext_tiny.meta` | 1,574 | `11b7205b8c56420cb642d0a579d5c30d2e576fe3a755c4ecf1e0bc0b1a843431` |
| `dinov3_convnext_tiny.sdag.bin` | 133,120 | `07f3d5e155c87789b0cb5bdee83373498e4339f115ec84f1c8994891ce98a190` |
| `weights.bin` | 84,471,936 | `313cf8d560933e48e8a6a4981b4db803055e263777979c044c630bf37ce202fe` |

## Reproduce

On the board, from the repository root:

```bash
sh tools/verify.sh --chip a1000 dinov3-convnext-tiny
sh tools/benchmark.sh dinov3-convnext-tiny --chip a1000
```
