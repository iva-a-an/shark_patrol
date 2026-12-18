"""Simulated drone camera: replay a video as an RTSP stream through MediaMTX.

Frames are resized to the target resolution, optionally degraded with sea
effects, and piped into FFmpeg, which publishes H.264 over RTSP.

Usage:
    python sim/stream.py data/videos/clip.mp4 --url rtsp://localhost:8554/drone \
        --fps 10 --width 1280 --height 720 --effects glare waves
"""
import argparse
import subprocess
import sys
import time
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from shark_patrol.augment import EFFECTS, apply  # noqa: E402


def ffmpeg_cmd(url: str, w: int, h: int, fps: float) -> list[str]:
    return [
        "ffmpeg", "-loglevel", "warning",
        "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}", "-r", str(fps), "-i", "-",
        "-c:v", "libx264", "-preset", "ultrafast", "-tune", "zerolatency",
        "-g", str(int(fps * 2)), "-pix_fmt", "yuv420p",
        "-f", "rtsp", "-rtsp_transport", "tcp", url,
    ]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("--url", default="rtsp://localhost:8554/drone")
    ap.add_argument("--fps", type=float, default=10)
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--effects", nargs="*", default=[], choices=list(EFFECTS))
    ap.add_argument("--no-loop", action="store_true")
    args = ap.parse_args()

    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        raise SystemExit(f"Cannot open {args.video}")
    ff = subprocess.Popen(ffmpeg_cmd(args.url, args.width, args.height, args.fps), stdin=subprocess.PIPE)
    period = 1.0 / args.fps
    t0, n = time.monotonic(), 0
    print(f"Streaming {args.video} -> {args.url} at {args.width}x{args.height}@{args.fps} {args.effects}")
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                if args.no_loop:
                    break
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                continue
            frame = cv2.resize(frame, (args.width, args.height))
            frame = apply(frame, n * period, args.effects)
            ff.stdin.write(frame.tobytes())
            n += 1
            # pace to real time
            sleep = t0 + n * period - time.monotonic()
            if sleep > 0:
                time.sleep(sleep)
    except (BrokenPipeError, KeyboardInterrupt):
        pass
    finally:
        cap.release()
        if ff.stdin:
            ff.stdin.close()
        ff.wait()


if __name__ == "__main__":
    main()
