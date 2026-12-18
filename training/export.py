"""Export trained weights to ONNX for the edge node.

Usage:
    python training/export.py runs/yolo11n-640/weights/best.pt --imgsz 640
Writes models/<name>.onnx (default models/best.onnx).
"""
import argparse
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("weights")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--half", action="store_true", help="FP16 (GPU / Jetson)")
    ap.add_argument("--out", default=ROOT / "models/best.onnx", type=Path)
    args = ap.parse_args()

    from ultralytics import YOLO

    path = YOLO(args.weights).export(format="onnx", imgsz=args.imgsz, half=args.half, simplify=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(path, args.out)
    print(f"Exported {args.out}")
    # On a Jetson, build a TensorRT engine from this ONNX with trtexec, or use
    # format="engine" here; the edge node also picks TensorRT via ONNX Runtime.


if __name__ == "__main__":
    main()
