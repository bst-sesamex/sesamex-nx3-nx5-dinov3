# DINOv3 · `dinov3_vits16_part2-c1200`

Visual feature extraction · NX-5 (C1200) · BSTNNX `8.3.1-de1720ad` · model `dinov3-vits16`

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
| Latency (median) | **27.731 ms** (rounds: 27.731, 27.720, 27.742 ms, 20 inferences per round) |
| Equivalent rate | **36.06 FPS** |
| Probe latency | 27.735 ms |
| NPU memory | 65.1 MiB (weights 26.1 MiB, internal 38.9 MiB, I/O 0.1 MiB) |
| Stability | 181 inferences in 5.03 s, 0 failures |
| `dinov3-vits16` (each package once) | **62.651 ms / 15.96 FPS** |
| Model UID | `0x5e0e7827` |

Equivalent FPS uses the unrounded package latency. A split-model estimate sums the displayed per-package latencies once each, excluding inter-stage work and repeated calls. Stability counts use a separate wall-clock interval. This timing test does not validate output accuracy.

## Inputs and outputs

| Tensor | Shape | Type | Format | Layout |
|-|-|-|-|-|
| input `mid0` | 1x1x201x384 | INT16 | DEFAULT | WHD |
| outputs | 1 tensor | | | |

## Package

Directory `model/c1200/dinov3_vits16_part2-c1200/`, compiled from [`conversion/configs/c1200/dinov3_vits16_part2-c1200/feature.yaml`](../../../conversion/configs/c1200/dinov3_vits16_part2-c1200/feature.yaml).

| File | Size (bytes) | SHA256 |
|-|-:|-|
| `dinov3_vits16_part2.ModelGraph.bin` | 1,344 | `ae497c16192abab712e5a1074b1bc4d85b1aa81210b4a0195fde45213f6200db` |
| `dinov3_vits16_part2.ModelGraph.bin.txt` | 24,118 | `91f3f30cda7049b076a754c36108ed179f4d57c0eed0a199667b666d6fb1483b` |
| `dinov3_vits16_part2.meta` | 1,570 | `c9786deeddccf7afad54fff29703b630ee1d1cd4a5ae7f40e53580d73bc0fe70` |
| `dinov3_vits16_part2.sdag.bin` | 154,880 | `25c070c01384a1b89b1d79a690b073d4ac7341f6cc071f53401e76ce635cc99c` |
| `weights.bin` | 27,362,880 | `1ce74a9aaa0b67a4217b66da56b2aefddc170710f76ee9e043a62f0f6737a3eb` |

## Reproduce

On the board, from the repository root:

```bash
sh tools/verify.sh --chip c1200 dinov3-vits16
sh tools/benchmark.sh dinov3-vits16 --chip c1200
```
