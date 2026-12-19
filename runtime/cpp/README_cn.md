[English](./README.md) | 简体中文

# DINOv3 C++ 推理（C1200）

在 NX-5000-D16-M 板端单进程中串联运行两段式 DINOv3 ViT-S/16（`part1` + `part2` / `part2_tokens`），直接使用 OpenCV 读图并在内存中传递中间张量 `mid0`。


在 NX-5000-D16-M 板端仓库根目录运行。安装 CMake、C++17 编译器和 OpenCV、libbsnnrt、libbsrpc 开发文件。

```bash
cmake -S runtime/cpp -B runtime/cpp/build-c1200 -DCMAKE_BUILD_TYPE=Release
cmake --build runtime/cpp/build-c1200 -j2
(cd runtime/cpp && sh run_demo.sh c1200)
```

如需全部 `[201, 384]` token，改用下列第二段。

```bash
runtime/cpp/build-c1200/dinov3_infer \
  --part1 model/c1200/dinov3_vits16_part1-c1200/dinov3_vits16_part1.meta \
  --part2 model/c1200/dinov3_vits16_part2_tokens-c1200/dinov3_vits16_part2_tokens.meta \
  --output tokens --out runtime/cpp/out_cpp -v test_data/sample.jpg
```

`--bench 200` 统计示例循环。统一计时见[评测说明](../../evaluator/README_cn.md)。
