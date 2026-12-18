"""Train a YOLO detector on the merged dataset, logging to MLflow.

Usage:
    python training/train.py --model yolo11n.pt --imgsz 640 --epochs 50
    MLFLOW_TRACKING_URI=http://localhost:5000 python training/train.py ...
"""
import argparse
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=ROOT / "data/merged/data.yaml")
    ap.add_argument("--model", default="yolo11n.pt", help="pretrained weights or model yaml")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--device", default=None, help="0, cpu, mps ...")
    ap.add_argument("--name", default=None, help="run name (default: <model>-<imgsz>)")
    args = ap.parse_args()

    from ultralytics import YOLO, settings

    # Ultralytics' built-in MLflow callback logs params, metrics and weights.
    settings.update({"mlflow": True})
    os.environ.setdefault("MLFLOW_TRACKING_URI", str(ROOT / "mlruns"))
    os.environ.setdefault("MLFLOW_EXPERIMENT_NAME", "shark-patrol")

    name = args.name or f"{Path(args.model).stem}-{args.imgsz}"
    YOLO(args.model).train(
        data=str(args.data),
        imgsz=args.imgsz,
        epochs=args.epochs,
        batch=args.batch,
        device=args.device,
        project=str(ROOT / "runs"),
        name=name,
        # aerial sea imagery: any orientation is valid, colours shift with light
        flipud=0.5,
        degrees=10,
        hsv_v=0.5,
    )


if __name__ == "__main__":
    main()
