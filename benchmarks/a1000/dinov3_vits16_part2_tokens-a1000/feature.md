# DINOv3 · `dinov3_vits16_part2_tokens-a1000`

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
| Latency (median) | **37.349 ms** (rounds: 37.354, 37.349, 37.346 ms, 20 inferences per round) |
| Equivalent rate | **26.77 FPS** |
| Probe latency | 37.371 ms |
| NPU memory | 69.2 MiB (weights 26.3 MiB, internal 42.5 MiB, I/O 0.3 MiB) |
| Stability | 134 inferences in 5.01 s, 0 failures |
| `dinov3-vits16-tokens` (each package once) | **82.236 ms / 12.16 FPS** |
| Model UID | `0x810c9b72` |

Equivalent FPS uses the unrounded package latency. A split-model estimate sums the displayed per-package latencies once each, excluding inter-stage work and repeated calls. Stability counts use a separate wall-clock interval. This timing test does not validate output accuracy.

## Inputs and outputs

| Tensor | Shape | Type | Format | Layout |
|-|-|-|-|-|
| input `mid0` | 1x1x201x384 | INT16 | DEFAULT | WHD |
| outputs | 1 tensor | | | |

## Package

Directory `model/a1000/dinov3_vits16_part2_tokens-a1000/`, compiled from [`conversion/configs/a1000/dinov3_vits16_part2_tokens-a1000/feature.yaml`](../../../conversion/configs/a1000/dinov3_vits16_part2_tokens-a1000/feature.yaml).

| File | Size (bytes) | SHA256 |
|-|-:|-|
| `dinov3_vits16_part2_tokens.ModelGraph.bin` | 1,384 | `c1dc63a0e97f3c6aaad0bbd74a43f05eee7fdd1428e737f2fa661f21a8f2f5e9` |
| `dinov3_vits16_part2_tokens.ModelGraph.bin.txt` | 24,845 | `7cfa95ff679806eb8ccec807de7fd0a7fe2f5758a11550c3de6fd5613d8ca88d` |
| `dinov3_vits16_part2_tokens.meta` | 1,576 | `74e6e4ec4ad7d4064bb1013ec669d5f920572f11c8998b820a7ab2655d95930b` |
| `dinov3_vits16_part2_tokens.sdag.bin` | 201,728 | `5f0e3d3684c6dd86291cee173c9bd7a93e8e9ee40b4fd0d765b263b6fff4fc0f` |
| `weights.bin` | 27,624,704 | `4e279d22cef984aef056c9607dc4b27c6597cdb5e52236933f1f9a1e48ae2a9a` |

## Reproduce

On the board, from the repository root:

```bash
sh tools/verify.sh --chip a1000 dinov3-vits16-tokens
sh tools/benchmark.sh dinov3-vits16-tokens --chip a1000
```
