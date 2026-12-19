English | [简体中文](./README_cn.md)

# DINOv3

Supported platforms: **NX-3000-D08-M** and **NX-5000-D16-M**.

Self-supervised vision foundation feature extractors DINOv3 (`convnext_tiny`, `vits16` CLS and `vits16` dense patch tokens, 224x224 input). Models are compiled with BSTNNX 8.3.1 for both platforms. This repository provides the compiled packages, Python and C++ samples, conversion configs and test reports.

## Overview

- **Task**: Visual feature extraction
- **Paper / Reference**: https://github.com/facebookresearch/dinov3
- **Upstream**: [facebookresearch/dinov3](https://github.com/facebookresearch/dinov3)
- **Toolchain**: BSTNNX 8.3.1 (`8.3.1-de1720ad`)
- **Board runtime**: libbsnnrt 0.13.0

Training code is not part of this repository.

### Deployment notes

- `dinov3-convnext-tiny`: single-part model (224x224 DWH INT8/INT16 input), outputs 768-dim pooled embedding.
- `dinov3-vits16` / `dinov3-vits16-tokens`: two-part split (`part1` blocks 0–5 + `part2` blocks 6–11 outputting 384-dim CLS or `[1, 196, 384]` patch tokens).

## Supported models

| Model | Task | Input | Parts | NX-3000-D08-M (FPS) | NX-5000-D16-M (FPS) |
|-|-|-|-:|-:|-:|
| `dinov3-convnext-tiny` | Visual feature extraction | 1x3x224x224 | 1 | [20.16](benchmarks/a1000/dinov3_convnext_tiny-a1000/feature.md) | [29.32](benchmarks/c1200/dinov3_convnext_tiny-c1200/feature.md) |
| `dinov3-vits16` | Visual feature extraction | 1x3x224x224 | 2 | 12.15 ([1](benchmarks/a1000/dinov3_vits16_part1-a1000/feature.md) + [2](benchmarks/a1000/dinov3_vits16_part2-a1000/feature.md)) | 15.96 ([1](benchmarks/c1200/dinov3_vits16_part1-c1200/feature.md) + [2](benchmarks/c1200/dinov3_vits16_part2-c1200/feature.md)) |
| `dinov3-vits16-tokens` | Visual feature extraction | 1x3x224x224 | 2 | 12.16 ([1](benchmarks/a1000/dinov3_vits16_part1-a1000/feature.md) + [2](benchmarks/a1000/dinov3_vits16_part2_tokens-a1000/feature.md)) | 15.97 ([1](benchmarks/c1200/dinov3_vits16_part1-c1200/feature.md) + [2](benchmarks/c1200/dinov3_vits16_part2_tokens-c1200/feature.md)) |

Each package runs with random inputs and batch size 1. After one warm-up, a monotonic clock on the board measures only `bsnn_run` and `bsnn_wait`. Input copies, explicit memory synchronization and CPU pre- and post-processing are excluded. Each of three rounds averages N calls. The reported latency is the median of the three round means. Equivalent FPS is 1000 divided by latency in milliseconds. Single-package rates use the unrounded latency. Split-model sums use the displayed millisecond values. Stability is measured separately. For split models, each package contributes its independently measured latency once. This sum excludes inter-stage processing and repeated calls. It does not measure full task throughput. [Method](./evaluator/README.md)

## Accuracy

| Model | Dataset | Metric | FP32 (ONNX Runtime) | NX-3000-D08-M (INT8) | NX-5000-D16-M (INT8) |
|-|-|-|-:|-:|-:|
| `dinov3-convnext-tiny` | ImageNet / Stage 301 | Feature cosine | 1.000 | 0.9516 | 0.940 |
| `dinov3-vits16` | ImageNet (58) / Stage 301 | CLS cosine | 1.000 | 0.9838 | 0.902 |
| `dinov3-vits16-tokens` | Stage 301 calib | Tokens cosine | 1.000 | 0.9911 | - |

For the evaluation method, see [evaluator/README.md](./evaluator/README.md).

## Model packages

| Platform | Model | Package directories (execution order) | Size | Config | Report |
|-|-|-|-:|-|-|
| NX-3000-D08-M | `dinov3-convnext-tiny` | `dinov3_convnext_tiny-a1000` | 80.7 MiB | [1](conversion/configs/a1000/dinov3_convnext_tiny-a1000/feature.yaml) | [1](benchmarks/a1000/dinov3_convnext_tiny-a1000/feature.md) |
| NX-5000-D16-M | `dinov3-convnext-tiny` | `dinov3_convnext_tiny-c1200` | 81.9 MiB | [1](conversion/configs/c1200/dinov3_convnext_tiny-c1200/feature.yaml) | [1](benchmarks/c1200/dinov3_convnext_tiny-c1200/feature.md) |
| NX-3000-D08-M | `dinov3-vits16` | `dinov3_vits16_part1-a1000`, `dinov3_vits16_part2-a1000` | 53.5 MiB | [1](conversion/configs/a1000/dinov3_vits16_part1-a1000/feature.yaml) [2](conversion/configs/a1000/dinov3_vits16_part2-a1000/feature.yaml) | [1](benchmarks/a1000/dinov3_vits16_part1-a1000/feature.md) [2](benchmarks/a1000/dinov3_vits16_part2-a1000/feature.md) |
| NX-5000-D16-M | `dinov3-vits16` | `dinov3_vits16_part1-c1200`, `dinov3_vits16_part2-c1200` | 52.9 MiB | [1](conversion/configs/c1200/dinov3_vits16_part1-c1200/feature.yaml) [2](conversion/configs/c1200/dinov3_vits16_part2-c1200/feature.yaml) | [1](benchmarks/c1200/dinov3_vits16_part1-c1200/feature.md) [2](benchmarks/c1200/dinov3_vits16_part2-c1200/feature.md) |
| NX-3000-D08-M | `dinov3-vits16-tokens` | `dinov3_vits16_part1-a1000`, `dinov3_vits16_part2_tokens-a1000` | 53.5 MiB | [1](conversion/configs/a1000/dinov3_vits16_part1-a1000/feature.yaml) [2](conversion/configs/a1000/dinov3_vits16_part2_tokens-a1000/feature.yaml) | [1](benchmarks/a1000/dinov3_vits16_part1-a1000/feature.md) [2](benchmarks/a1000/dinov3_vits16_part2_tokens-a1000/feature.md) |
| NX-5000-D16-M | `dinov3-vits16-tokens` | `dinov3_vits16_part1-c1200`, `dinov3_vits16_part2_tokens-c1200` | 52.9 MiB | [1](conversion/configs/c1200/dinov3_vits16_part1-c1200/feature.yaml) [2](conversion/configs/c1200/dinov3_vits16_part2_tokens-c1200/feature.yaml) | [1](benchmarks/c1200/dinov3_vits16_part1-c1200/feature.md) [2](benchmarks/c1200/dinov3_vits16_part2_tokens-c1200/feature.md) |

The model packages are stored in this repository under `model/<chip>/<package>/` and can be used on the board right after cloning. Run `sh tools/verify.sh --chip <chip> <model>` to check every file against the SHA256 in `manifest.yaml`.

## Layout

```text
.
├── README.md / README_cn.md
├── LICENSE                                # MIT
├── manifest.yaml                          # model index and per-file SHA256
├── model/<chip>/<package>/                # compiled model packages
├── conversion/                            # export assets and compile configs
├── benchmarks/<chip>/<package>/<task>.md  # per-package test report
├── runtime/{common,cpp*,python}/          # Python and C++ samples, shared headers
├── evaluator/                             # benchmark and accuracy instructions
├── test_data/                             # sample inputs and reference outputs
└── tools/                                 # zoo.py, verify / run / benchmark scripts, bsnn_bench
```

## Quick start

Requirements on the board: libbsnnrt 0.13.0 with PyBSNN, Python 3 with numpy, opencv-python and PyYAML, and g++ / CMake for the C++ sample.

Check the board installation with `python3 -c "import pybsnn"`. To install PyBSNN, obtain a wheel matching the board image, Python ABI and libbsnnrt from the corresponding SDK release. Copy it to the board. The repository does not include a wheel.

```bash
read -r -p "PyBSNN wheel path: " PYBSNN_WHEEL
sh tools/install_pybsnn.sh "$PYBSNN_WHEEL"
```

Start at the repository root on the board. The C++ demo requires CMake, a C++17 compiler and development files for OpenCV, libbsnnrt and libbsrpc. The build directory uses the chip suffix expected by the launcher. Use `CHIP=a1000` on NX-3000-D08-M or `CHIP=c1200` on NX-5000-D16-M. The command-line tools demonstrate ConvNeXt Tiny. The C++ sample runs the two ViT-S/16 packages.

```bash
# On the board, from the repository root (use --chip a1000 on NX-3000-D08-M where supported)
CHIP=c1200
python3 tools/zoo.py list
sh tools/verify.sh --chip "$CHIP" dinov3-convnext-tiny
sh tools/run.sh dinov3-convnext-tiny --chip "$CHIP"
sh tools/benchmark.sh dinov3-convnext-tiny --chip "$CHIP"

# Python sample (PyBSNN)
(cd runtime/python && python3 pybsnn_demo.py)

# C++ sample (native build on the board)
cmake -S runtime/cpp -B "runtime/cpp/build-$CHIP" -DCMAKE_BUILD_TYPE=Release
cmake --build "runtime/cpp/build-$CHIP" -j2
(cd runtime/cpp && bash run_demo.sh "$CHIP")
```

To compile the models yourself, see [conversion/README.md](./conversion/README.md).

## License

The code and documentation in this repository are licensed under the MIT License, see [LICENSE](./LICENSE).

The models are derived from the third-party projects and datasets below. Use and redistribution of the compiled models must also follow their licenses:

| Component | Source | License |
|-|-|-|
| Model code and weights | [facebookresearch/dinov3](https://github.com/facebookresearch/dinov3) | DINOv3 License |
