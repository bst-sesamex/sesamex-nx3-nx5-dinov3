# DINOv3 · `dinov3_vits16_part2_tokens-c1200`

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
| Latency (median) | **27.678 ms** (rounds: 27.678, 27.696, 27.664 ms, 20 inferences per round) |
| Equivalent rate | **36.13 FPS** |
| Probe latency | 27.785 ms |
| NPU memory | 65.1 MiB (weights 26.1 MiB, internal 38.7 MiB, I/O 0.3 MiB) |
| Stability | 181 inferences in 5.02 s, 0 failures |
| `dinov3-vits16-tokens` (each package once) | **62.598 ms / 15.97 FPS** |
| Model UID | `0x078d4ed3` |

Equivalent FPS uses the unrounded package latency. A split-model estimate sums the displayed per-package latencies once each, excluding inter-stage work and repeated calls. Stability counts use a separate wall-clock interval. This timing test does not validate output accuracy.

## Inputs and outputs

| Tensor | Shape | Type | Format | Layout |
|-|-|-|-|-|
| input `mid0` | 1x1x201x384 | INT16 | DEFAULT | WHD |
| outputs | 1 tensor | | | |

## Package

Directory `model/c1200/dinov3_vits16_part2_tokens-c1200/`, compiled from [`conversion/configs/c1200/dinov3_vits16_part2_tokens-c1200/feature.yaml`](../../../conversion/configs/c1200/dinov3_vits16_part2_tokens-c1200/feature.yaml).

| File | Size (bytes) | SHA256 |
|-|-:|-|
| `dinov3_vits16_part2_tokens.ModelGraph.bin` | 1,336 | `580966610afd85481e69e306e5c3dd94769842e19ff470837f0308e885edb47b` |
| `dinov3_vits16_part2_tokens.ModelGraph.bin.txt` | 23,973 | `8303de272701bf4890660922d77e1b949e145e7167baa26e61dc0456e17e67b7` |
| `dinov3_vits16_part2_tokens.meta` | 1,573 | `632c61f332af80794cf880b2c7924832794ab9f496ee785f093f4792cd89bffd` |
| `dinov3_vits16_part2_tokens.sdag.bin` | 154,112 | `a05d472e13087d419ae3ca345d1c3d5135e513621621f84e7ea09fd1ee69a577` |
| `weights.bin` | 27,362,048 | `83a8748358a46b0ef09bd3807fb900f5871337c3e21dea7b4f18e75061bdfecc` |

## Reproduce

On the board, from the repository root:

```bash
sh tools/verify.sh --chip c1200 dinov3-vits16-tokens
sh tools/benchmark.sh dinov3-vits16-tokens --chip c1200
```
