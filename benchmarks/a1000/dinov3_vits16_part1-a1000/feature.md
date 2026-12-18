# DINOv3 · `dinov3_vits16_part1-a1000`

Visual feature extraction · NX-3 (A1000) · BSTNNX `8.3.1-de1720ad` · model `dinov3-vits16-tokens`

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
| Latency (median) | **44.887 ms** (rounds: 44.887, 44.968, 44.880 ms, 20 inferences per round) |
| Equivalent rate | **22.28 FPS** |
| Probe latency | 44.862 ms |
| NPU memory | 78.2 MiB (weights 26.6 MiB, internal 49.9 MiB, I/O 1.7 MiB) |
| Stability | 111 inferences in 5.03 s, 0 failures |
| `dinov3-vits16` (each package once) | **82.279 ms / 12.15 FPS** |
| `dinov3-vits16-tokens` (each package once) | **82.236 ms / 12.16 FPS** |
| Model UID | `0xcab49827` |

Equivalent FPS uses the unrounded package latency. A split-model estimate sums the displayed per-package latencies once each, excluding inter-stage work and repeated calls. Stability counts use a separate wall-clock interval. This timing test does not validate output accuracy.

## Inputs and outputs

| Tensor | Shape | Type | Format | Layout |
|-|-|-|-|-|
| input `input0` | 1x3x224x224 | INT16 | DEFAULT | DWH |
| outputs | 1 tensor | | | |

## Package

Directory `model/a1000/dinov3_vits16_part1-a1000/`, compiled from [`conversion/configs/a1000/dinov3_vits16_part1-a1000/feature.yaml`](../../../conversion/configs/a1000/dinov3_vits16_part1-a1000/feature.yaml).

| File | Size (bytes) | SHA256 |
|-|-:|-|
| `dinov3_vits16_part1.ModelGraph.bin` | 1,684 | `bc5838bf0ddec1d6183146fd35eec13bbac5f27f7a583ee48e4679490d70972e` |
| `dinov3_vits16_part1.ModelGraph.bin.txt` | 29,649 | `349ae491e939373df4024aa6e51027a87ed2d810d56d5478a7505589fa145bfb` |
| `dinov3_vits16_part1.meta` | 1,572 | `8346e7074c75c1d8a7c17830b32b4c8181a3f43d9089de2bbe7a7352535a8048` |
| `dinov3_vits16_part1.sdag.bin` | 238,592 | `23094b44483e5a698581fa4de513197efe3ab27d96db98393ddcba064c7ebaa7` |
| `weights.bin` | 27,929,344 | `25bb45331a9a6fc261175a80943e8f8bb833c77a05a6d06cbd8c606307e7161f` |

## Reproduce

On the board, from the repository root:

```bash
sh tools/verify.sh --chip a1000 dinov3-vits16-tokens
sh tools/benchmark.sh dinov3-vits16-tokens --chip a1000
```
