# DINOv3 · `dinov3_vits16_part2-a1000`

Visual feature extraction · NX-3 (A1000) · BSTNNX `8.3.1-de1720ad` · model `dinov3-vits16`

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
| Latency (median) | **37.392 ms** (rounds: 37.392, 37.395, 37.389 ms, 20 inferences per round) |
| Equivalent rate | **26.74 FPS** |
| Probe latency | 37.434 ms |
| NPU memory | 69.2 MiB (weights 26.3 MiB, internal 42.7 MiB, I/O 0.1 MiB) |
| Stability | 134 inferences in 5.02 s, 0 failures |
| `dinov3-vits16` (each package once) | **82.279 ms / 12.15 FPS** |
| Model UID | `0x6dab7001` |

Equivalent FPS uses the unrounded package latency. A split-model estimate sums the displayed per-package latencies once each, excluding inter-stage work and repeated calls. Stability counts use a separate wall-clock interval. This timing test does not validate output accuracy.

## Inputs and outputs

| Tensor | Shape | Type | Format | Layout |
|-|-|-|-|-|
| input `mid0` | 1x1x201x384 | INT16 | DEFAULT | WHD |
| outputs | 1 tensor | | | |

## Package

Directory `model/a1000/dinov3_vits16_part2-a1000/`, compiled from [`conversion/configs/a1000/dinov3_vits16_part2-a1000/feature.yaml`](../../../conversion/configs/a1000/dinov3_vits16_part2-a1000/feature.yaml).

| File | Size (bytes) | SHA256 |
|-|-:|-|
| `dinov3_vits16_part2.ModelGraph.bin` | 1,392 | `3fec92dd4c2473cc83eb8e9a459ee088fbd957bc17a64bbafa31eeb5c8ebc406` |
| `dinov3_vits16_part2.ModelGraph.bin.txt` | 24,990 | `df9d95dbc7d5e00a8c50f62ffeecdb673ac4398151738d9305ac321665433ad0` |
| `dinov3_vits16_part2.meta` | 1,572 | `e74a71c3ace1f3a91b67e05a6a40b4cf3bdc5b03c43f276ffadced89c1251e4a` |
| `dinov3_vits16_part2.sdag.bin` | 202,496 | `9f09904d1295434278c7fc093d2047219eca05f3fa8af3a693998d7adcd3777e` |
| `weights.bin` | 27,624,960 | `442a1b644f7d12920626fc5f5ee84a5f31c07730431773f702aad72d83c8a89a` |

## Reproduce

On the board, from the repository root:

```bash
sh tools/verify.sh --chip a1000 dinov3-vits16
sh tools/benchmark.sh dinov3-vits16 --chip a1000
```
