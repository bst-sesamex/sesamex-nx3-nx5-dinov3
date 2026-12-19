English | [简体中文](./README_cn.md)

# DINOv3 C++ Inference (C1200)

Runs two-stage DINOv3 ViT-S/16 (`part1` + `part2` / `part2_tokens`) in a single process on NX-5000-D16-M, reading images directly with OpenCV and chaining the intermediate `mid0` buffer in memory.


Run from the repository root on NX-5000-D16-M with CMake, a C++17 compiler and development files for OpenCV, libbsnnrt and libbsrpc.

```bash
cmake -S runtime/cpp -B runtime/cpp/build-c1200 -DCMAKE_BUILD_TYPE=Release
cmake --build runtime/cpp/build-c1200 -j2
(cd runtime/cpp && sh run_demo.sh c1200)
```

Use the following second package to export all `[201, 384]` tokens.

```bash
runtime/cpp/build-c1200/dinov3_infer \
  --part1 model/c1200/dinov3_vits16_part1-c1200/dinov3_vits16_part1.meta \
  --part2 model/c1200/dinov3_vits16_part2_tokens-c1200/dinov3_vits16_part2_tokens.meta \
  --output tokens --out runtime/cpp/out_cpp -v test_data/sample.jpg
```

The `--bench 200` option times the demo loop. See the [benchmark method](../../evaluator/README.md) for package timing.
