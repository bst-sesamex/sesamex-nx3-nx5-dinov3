English | [简体中文](./README_cn.md)

# DINOv3 Model Conversion

The packages under `model/` are compiled from the configs under `configs/` with BSTNNX 8.3.1 (`bstnnx_run`, compiler `8.3.1-de1720ad`). Training code is not part of this repository.

## Steps

1. **Float ONNX**: Float ONNX models used by the published packages are placed under `assets/` and referenced by `model_path` in each config.
2. **Calibration data**: Calibration datasets are not bundled; prepare the folder referenced by `input_data_set_path` in the target YAML.
3. **Compile**　Run the following commands from the repository root on a host with BSTNNX 8.3.1.

```bash
cd conversion
bstnnx_run --config configs/c1200/dinov3_convnext_tiny-c1200/feature.yaml
```

4. **Verify the output**　Test the new package in a separate directory. Keep the distributed files and checksums intact. When publishing a new version, update the packages, configs, checksum records and test reports together.

## Compile configs

| Platform | Package | Config | Float model (`model_path`) | Included | Calibration input |
|-|-|-|-|-|-|
| NX-3000-D08-M | `dinov3_convnext_tiny-a1000` | [configs/a1000/dinov3_convnext_tiny-a1000/feature.yaml](configs/a1000/dinov3_convnext_tiny-a1000/feature.yaml) | `./assets/dinov3_convnext_tiny/dinov3_convnext_tiny_optimized.onnx` | Yes | `./calibration_npy/dinov3_convnext_tiny` |
| NX-5000-D16-M | `dinov3_convnext_tiny-c1200` | [configs/c1200/dinov3_convnext_tiny-c1200/feature.yaml](configs/c1200/dinov3_convnext_tiny-c1200/feature.yaml) | `./assets/dinov3_convnext_tiny/dinov3_convnext_tiny_optimized.onnx` | Yes | `./calibration_npy/dinov3_convnext_tiny` |
| NX-3000-D08-M | `dinov3_vits16_part1-a1000` | [configs/a1000/dinov3_vits16_part1-a1000/feature.yaml](configs/a1000/dinov3_vits16_part1-a1000/feature.yaml) | `./assets/dinov3_vits16/part1.onnx` | Yes | `./calibration_npy/dinov3_vits16_part1` |
| NX-3000-D08-M | `dinov3_vits16_part2-a1000` | [configs/a1000/dinov3_vits16_part2-a1000/feature.yaml](configs/a1000/dinov3_vits16_part2-a1000/feature.yaml) | `./assets/dinov3_vits16/part2.onnx` | Yes | `./calibration_npy/dinov3_vits16_part2` |
| NX-5000-D16-M | `dinov3_vits16_part1-c1200` | [configs/c1200/dinov3_vits16_part1-c1200/feature.yaml](configs/c1200/dinov3_vits16_part1-c1200/feature.yaml) | `./assets/dinov3_vits16/part1.onnx` | Yes | `./calibration_npy/dinov3_vits16_part1` |
| NX-5000-D16-M | `dinov3_vits16_part2-c1200` | [configs/c1200/dinov3_vits16_part2-c1200/feature.yaml](configs/c1200/dinov3_vits16_part2-c1200/feature.yaml) | `./assets/dinov3_vits16/part2.onnx` | Yes | `./calibration_npy/dinov3_vits16_part2` |
| NX-3000-D08-M | `dinov3_vits16_part1-a1000` | [configs/a1000/dinov3_vits16_part1-a1000/feature.yaml](configs/a1000/dinov3_vits16_part1-a1000/feature.yaml) | `./assets/dinov3_vits16/part1.onnx` | Yes | `./calibration_npy/dinov3_vits16_part1` |
| NX-3000-D08-M | `dinov3_vits16_part2_tokens-a1000` | [configs/a1000/dinov3_vits16_part2_tokens-a1000/feature.yaml](configs/a1000/dinov3_vits16_part2_tokens-a1000/feature.yaml) | `./assets/dinov3_vits16/part2_tokens.onnx` | Yes | `./calibration_npy/dinov3_vits16_part2` |
| NX-5000-D16-M | `dinov3_vits16_part1-c1200` | [configs/c1200/dinov3_vits16_part1-c1200/feature.yaml](configs/c1200/dinov3_vits16_part1-c1200/feature.yaml) | `./assets/dinov3_vits16/part1.onnx` | Yes | `./calibration_npy/dinov3_vits16_part1` |
| NX-5000-D16-M | `dinov3_vits16_part2_tokens-c1200` | [configs/c1200/dinov3_vits16_part2_tokens-c1200/feature.yaml](configs/c1200/dinov3_vits16_part2_tokens-c1200/feature.yaml) | `./assets/dinov3_vits16/part2_tokens.onnx` | Yes | `./calibration_npy/dinov3_vits16_part2` |
