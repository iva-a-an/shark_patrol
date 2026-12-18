"""Speed: FPS and latency, either offline on a video or from edge node logs.

Offline (compare models / resolutions on this machine):
    python eval/benchmark.py video data/videos/clip.mp4 --models models/n640.onnx models/n1280.onnx
From a live edge run:
    python eval/benchmark.py log logs/edge_metrics.jsonl
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


def summarize(lat_ms: list[float], wall_s: float | None = None) -> dict:
    a = np.array(lat_ms)
    out = {
        "frames": len(a),
        "latency_ms_p50": round(float(np.percentile(a, 50)), 2),
        "latency_ms_p95": round(float(np.percentile(a, 95)), 2),
        "max_fps_compute": round(1000 / a.mean(), 1),
    }
    if wall_s:
        out["observed_fps"] = round(len(a) / wall_s, 1)
    return out


def bench_video(video: str, models: list[str], frames: int, width: int, height: int, tile: bool) -> None:
    import cv2

    from shark_patrol.detector import Detector

    for path in models:
        det = Detector(path, tile=tile)
        cap = cv2.VideoCapture(video)
        lat = []
        for _ in range(frames):
            ok, frame = cap.read()
            if not ok:
                break
            frame = cv2.resize(frame, (width, height))
            t0 = time.perf_counter()
            det(frame)
            lat.append((time.perf_counter() - t0) * 1000)
        cap.release()
        print(json.dumps({"model": path, "input": det.size, "frame": f"{width}x{height}", "passes": det.last_passes, **summarize(lat[5:])}))


def bench_log(path: str) -> None:
    rows = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
    wall = rows[-1]["ts"] - rows[0]["ts"] if len(rows) > 1 else None
    print(json.dumps({"log": path, **summarize([r["total_ms"] for r in rows], wall)}, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="mode", required=True)
    v = sub.add_parser("video")
    v.add_argument("video")
    v.add_argument("--models", nargs="+", default=["models/best.onnx"])
    v.add_argument("--frames", type=int, default=200)
    v.add_argument("--width", type=int, default=1280)
    v.add_argument("--height", type=int, default=720)
    v.add_argument("--tile", action="store_true", help="tiled inference (see Detector)")
    lg = sub.add_parser("log")
    lg.add_argument("path")
    args = ap.parse_args()
    if args.mode == "video":
        bench_video(args.video, args.models, args.frames, args.width, args.height, args.tile)
    else:
        bench_log(args.path)


if __name__ == "__main__":
    main()
