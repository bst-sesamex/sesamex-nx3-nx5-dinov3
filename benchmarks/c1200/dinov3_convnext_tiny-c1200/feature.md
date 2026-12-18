# DINOv3 · `dinov3_convnext_tiny-c1200`

Visual feature extraction · NX-5 (C1200) · BSTNNX `8.3.1-6756c768` · model `dinov3-convnext-tiny`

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
| Latency (median) | **34.109 ms** (rounds: 34.109, 34.114, 34.106 ms, 20 inferences per round) |
| Equivalent rate | **29.32 FPS** |
| Probe latency | 34.114 ms |
| NPU memory | 165.2 MiB (weights 81.7 MiB, internal 82.7 MiB, I/O 0.8 MiB) |
| Stability | 147 inferences in 5.03 s, 0 failures |
| Model UID | `0x094974c9` |

Equivalent FPS uses the unrounded package latency. A split-model estimate sums the displayed per-package latencies once each, excluding inter-stage work and repeated calls. Stability counts use a separate wall-clock interval. This timing test does not validate output accuracy.

## Inputs and outputs

| Tensor | Shape | Type | Format | Layout |
|-|-|-|-|-|
| input `input0` | 1x3x224x224 | INT8 | DEFAULT | DWH |
| outputs | 1 tensor | | | |

## Package

Directory `model/c1200/dinov3_convnext_tiny-c1200/`, compiled from [`conversion/configs/c1200/dinov3_convnext_tiny-c1200/feature.yaml`](../../../conversion/configs/c1200/dinov3_convnext_tiny-c1200/feature.yaml).

| File | Size (bytes) | SHA256 |
|-|-:|-|
| `dinov3_convnext_tiny.ModelGraph.bin` | 1,328 | `4b57520ee042ca1a28c0b9dc00295ba59b1714927291015e30ee17de248b6836` |
| `dinov3_convnext_tiny.ModelGraph.bin.txt` | 23,737 | `e558911cb4909e2fc7b2183f13b174d695417b587f4fbb1a3a3187d881059df6` |
| `dinov3_convnext_tiny.meta` | 1,571 | `5772400b732f963b4bb1446e2afa8a9c8feea751c63bb86a479d3006d17c950a` |
| `dinov3_convnext_tiny.sdag.bin` | 129,280 | `f1265fc3cecc520410774460f00bbcb464ecc8b4c8e087117eda6b95fa0d1c7b` |
| `weights.bin` | 85,681,472 | `a380a67859294da3ffbd63f18f14a741d59b6f3ce77365b51961058c05032a73` |

## Reproduce

On the board, from the repository root:

```bash
sh tools/verify.sh --chip c1200 dinov3-convnext-tiny
sh tools/benchmark.sh dinov3-convnext-tiny --chip c1200
```
