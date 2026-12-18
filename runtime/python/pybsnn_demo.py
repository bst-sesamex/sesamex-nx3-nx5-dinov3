"""On-board PyBSNN inference demo for 224x224 DINOv3 (ConvNeXt-Tiny and ViT-S/16)."""

import argparse
import os
import time
import numpy as np
from PIL import Image
from pybsnn import BSNNLite

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def preprocess_float(img_path, mode="crop"):
    img = Image.open(img_path).convert("RGB")
    if mode == "resize":
        img = img.resize((224, 224), Image.BICUBIC)
    else:
        w, h = img.size
        s = 256.0 / min(w, h)
        img = img.resize((max(256, round(w * s)), max(256, round(h * s))), Image.BICUBIC)
        w, h = img.size
        left, top = (w - 224) // 2, (h - 224) // 2
        img = img.crop((left, top, left + 224, top + 224))
    x = (np.asarray(img, dtype=np.float32) / 255.0 - MEAN) / STD
    return x  # HWC float32 [224, 224, 3]


def pack_dwh16(x_hwc, scale, dtype):
    if dtype == np.int8:
        q = np.clip(np.floor(x_hwc / scale), -128, 127).astype(np.int8)
    else:
        q = np.clip(np.round(x_hwc / scale), -32768, 32767).astype(np.int16)
    buf = np.zeros((224, 224, 16), dtype=dtype)
    buf[:, :, :3] = q
    return np.ascontiguousarray(buf).view(np.uint8).reshape(-1)


class DinoV3ConvNeXtDemo:
    def __init__(self, model_dir):
        self.model = BSNNLite(model_dir)

    def run(self, img_path, out_npy):
        x = preprocess_float(img_path, mode="crop")
        tensor = pack_dwh16(x, 2.0 ** -5, np.int8)
        _ = self.model.inference([tensor])  # warm-up
        t0 = time.perf_counter()
        outputs = self.model.inference([tensor])
        infer_ms = (time.perf_counter() - t0) * 1000.0
        feat = np.asarray(outputs[0], dtype=np.float32).reshape(-1)[:768]
        np.save(out_npy, feat)
        norm = float(np.linalg.norm(feat))
        print(f"[convnext] shape={feat.shape}, l2_norm={norm:.4f}, infer={infer_ms:.2f} ms -> {out_npy}")


class DinoV3ViTS16Demo:
    def __init__(self, part1_dir, part2_dir, tokens=False):
        self.part1 = BSNNLite(part1_dir)
        self.part2 = BSNNLite(part2_dir)
        self.tokens = tokens

    def _infer_once(self, tensor):
        mid = np.asarray(self.part1.inference([tensor])[0])
        if np.issubdtype(mid.dtype, np.floating):
            mid_q = np.clip(np.round(mid / (2.0 ** -6)), -32768, 32767).astype(np.int16)
        else:
            mid_q = mid.astype(np.int16, copy=False)
        mid_bytes = np.ascontiguousarray(mid_q).view(np.uint8).reshape(-1)
        out = np.asarray(self.part2.inference([mid_bytes])[0], dtype=np.float32)
        if self.tokens:
            return out.reshape(201, 384)
        return out.reshape(-1)[:384]

    def run(self, img_path, out_npy, mode="crop"):
        x = preprocess_float(img_path, mode=mode)
        tensor = pack_dwh16(x, 2.0 ** -13, np.int16)
        _ = self._infer_once(tensor)  # warm-up
        t0 = time.perf_counter()
        feat = self._infer_once(tensor)
        infer_ms = (time.perf_counter() - t0) * 1000.0
        np.save(out_npy, feat)
        cls_feat = feat[0] if self.tokens else feat
        norm = float(np.linalg.norm(cls_feat))
        print(f"[vits16] shape={feat.shape}, cls_l2_norm={norm:.4f}, infer={infer_ms:.2f} ms -> {out_npy}")


def detect_chip():
    """自动检测板端芯片型号（a1000 或 c1200）。"""
    for path in ("/proc/device-tree/model", "/proc/device-tree/compatible", "/etc/os-release"):
        try:
            with open(path, "rb") as f:
                text = f.read().decode("utf-8", errors="ignore").lower()
            if "a1000" in text:
                return "a1000"
            if "c1200" in text:
                return "c1200"
        except OSError:
            pass
    return "c1200"


def main():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser(description="PyBSNN demo for 224x224 DINOv3")
    ap.add_argument("--chip", choices=["a1000", "c1200"], default=None, help="Target chip (auto-detected if omitted)")
    ap.add_argument("--variant", choices=["convnext", "vits16"], default="convnext")
    ap.add_argument("--tokens", action="store_true", help="Output all [201, 384] tokens (vits16 only)")
    ap.add_argument("--mode", choices=["crop", "resize"], default="crop")
    ap.add_argument("--image", default=os.path.join(script_dir, "../../test_data/sample.jpg"))
    ap.add_argument("--out", default=None, help="Output .npy feature path")
    args = ap.parse_args()

    chip = args.chip or detect_chip()
    model_root = os.path.join(script_dir, f"../../model/{chip}")
    if args.out is None:
        args.out = os.path.join(script_dir, f"pybsnn_{args.variant}_feat.npy")

    if args.variant == "convnext":
        demo = DinoV3ConvNeXtDemo(os.path.join(model_root, f"dinov3_convnext_tiny-{chip}"))
        demo.run(args.image, args.out)
    else:
        p1 = os.path.join(model_root, f"dinov3_vits16_part1-{chip}")
        p2_name = f"dinov3_vits16_part2_tokens-{chip}" if args.tokens else f"dinov3_vits16_part2-{chip}"
        p2 = os.path.join(model_root, p2_name)
        demo = DinoV3ViTS16Demo(p1, p2, tokens=args.tokens)
        demo.run(args.image, args.out, mode=args.mode)


if __name__ == "__main__":
    main()
