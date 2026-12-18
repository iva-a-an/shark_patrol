"""Detection quality: precision, recall, mAP on the merged val/test split.

Usage:
    python eval/evaluate.py models/best.onnx --imgsz 640 --split test
Writes eval/results/<model>-<imgsz>-<split>.json
"""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("model", help=".pt or .onnx")
    ap.add_argument("--data", default=ROOT / "data/merged/data.yaml")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--split", default="val")
    ap.add_argument("--conf", type=float, default=0.001)
    args = ap.parse_args()

    from ultralytics import YOLO

    m = YOLO(args.model, task="detect").val(data=str(args.data), imgsz=args.imgsz, split=args.split, conf=args.conf)
    names = m.names
    per_class = {
        names[c]: {
            "precision": float(m.box.p[i]),
            "recall": float(m.box.r[i]),
            "miss_rate": 1 - float(m.box.r[i]),
            "map50": float(m.box.ap50[i]),
        }
        for i, c in enumerate(m.box.ap_class_index)
    }
    out = {
        "model": str(args.model),
        "imgsz": args.imgsz,
        "split": args.split,
        "precision": float(m.box.mp),
        "recall": float(m.box.mr),
        "map50": float(m.box.map50),
        "map50_95": float(m.box.map),
        "per_class": per_class,
        "speed_ms": m.speed,
    }
    dest = ROOT / "eval/results" / f"{Path(args.model).stem}-{args.imgsz}-{args.split}.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
