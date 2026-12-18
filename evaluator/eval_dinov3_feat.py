"""Compare exported DINOv3 board features (.npy) against float ONNX reference."""

import argparse
import os
import numpy as np
from PIL import Image

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def preprocess_tensor(path, mode="crop"):
    img = Image.open(path).convert("RGB")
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
    return x.transpose(2, 0, 1)[None].astype(np.float32)


def main():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser(description="Compare board DINOv3 features against float ONNX")
    ap.add_argument("--variant", choices=["vits16", "convnext"], default="vits16")
    ap.add_argument("--features", required=True, help="Directory containing <image_stem>.npy features")
    ap.add_argument("--images", nargs="+", required=True, help="Input image paths")
    ap.add_argument("--onnx", default=None, help="Optional override path to float ONNX")
    ap.add_argument("--mode", choices=["crop", "resize"], default="crop")
    args = ap.parse_args()

    import onnxruntime as ort

    if args.onnx is None:
        if args.variant == "vits16":
            args.onnx = os.path.join(script_dir, "../conversion/assets/dinov3_vits16/dinov3_vits16_full.onnx")
        else:
            args.onnx = os.path.join(
                script_dir, "../conversion/assets/dinov3_convnext_tiny/dinov3_convnext_tiny_optimized.onnx"
            )

    sess = ort.InferenceSession(args.onnx, providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name

    cos_list = []
    for img_path in args.images:
        stem = os.path.splitext(os.path.basename(img_path))[0]
        feat_path = os.path.join(args.features, stem + ".npy")
        if not os.path.exists(feat_path):
            print(f"[skip] missing {feat_path}")
            continue
        board_feat = np.load(feat_path).astype(np.float32)
        if board_feat.ndim == 2:
            board_feat = board_feat[0]
        ref = sess.run(None, {in_name: preprocess_tensor(img_path, args.mode)})[0].ravel().astype(np.float32)
        cos = float(ref @ board_feat / (np.linalg.norm(ref) * np.linalg.norm(board_feat) + 1e-12))
        cos_list.append(cos)
        print(f"{stem}: cosine = {cos:.4f}")

    if cos_list:
        print(f"Summary ({len(cos_list)} images): mean cosine = {np.mean(cos_list):.4f}, min = {np.min(cos_list):.4f}")


if __name__ == "__main__":
    main()
