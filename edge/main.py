"""Edge node: read the drone stream, detect, track, and publish alerts over MQTT.

Every processed frame is logged to logs/edge_metrics.jsonl (latency, detections)
so eval/benchmark.py can report FPS and latency afterwards.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from shark_patrol.alerts import ALERT_TOPIC, TELEMETRY_TOPIC, MqttPublisher, alert_payload, should_alert  # noqa: E402
from shark_patrol.detector import Detector  # noqa: E402
from shark_patrol.tracker import IoUTracker  # noqa: E402

CLASSES = ["shark", "swimmer", "boat"]


def open_stream(url: str) -> cv2.VideoCapture:
    while True:
        cap = cv2.VideoCapture(url, cv2.CAP_FFMPEG)
        if cap.isOpened():
            print(f"Connected to {url}")
            return cap
        print(f"Waiting for stream {url} ...")
        time.sleep(2)


def main() -> None:
    env = os.environ.get
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default=env("EDGE_SOURCE", "rtsp://localhost:8554/drone"))
    ap.add_argument("--model", default=env("EDGE_MODEL_PATH", "models/best.onnx"))
    ap.add_argument("--conf", type=float, default=float(env("EDGE_CONF", "0.35")))
    ap.add_argument("--tile", action="store_true", default=env("EDGE_TILE", "0") == "1",
                    help="also run on overlapping native-resolution tiles (small sharks)")
    ap.add_argument("--min-hits", type=int, default=int(env("ALERT_MIN_HITS", "5")))
    ap.add_argument("--mqtt-host", default=env("MQTT_HOST", "localhost"))
    ap.add_argument("--log", default=env("EDGE_LOG", "logs/edge_metrics.jsonl"))
    ap.add_argument("--snapshots", default=env("EDGE_SNAPSHOTS", "logs/snapshots"))
    args = ap.parse_args()

    detector = Detector(args.model, conf=args.conf, tile=args.tile)
    tracker = IoUTracker()
    mqtt = MqttPublisher(args.mqtt_host)
    alert_classes = {CLASSES.index("shark")}
    Path(args.log).parent.mkdir(parents=True, exist_ok=True)
    Path(args.snapshots).mkdir(parents=True, exist_ok=True)
    log = open(args.log, "a", buffering=1)

    cap = open_stream(args.source)
    frames, t_window = 0, time.monotonic()
    while True:
        ok, frame = cap.read()
        if not ok:
            cap.release()
            cap = open_stream(args.source)
            continue
        t0 = time.perf_counter()
        dets = detector(frame)
        t_inf = time.perf_counter()
        tracks = tracker.update(dets)
        for t in tracks:
            if should_alert(t, alert_classes, args.min_hits):
                t.alerted = True
                payload = alert_payload(t, CLASSES[t.cls], frame.shape, args.source)
                mqtt.publish(ALERT_TOPIC, payload)
                x1, y1, x2, y2 = map(int, t.box)
                snap = frame.copy()
                cv2.rectangle(snap, (x1, y1), (x2, y2), (0, 0, 255), 2)
                cv2.imwrite(f"{args.snapshots}/alert_{t.id}_{int(payload['ts'])}.jpg", snap)
                print("ALERT", json.dumps(payload))
        t_end = time.perf_counter()
        log.write(json.dumps({
            "ts": time.time(),
            "infer_ms": round((t_inf - t0) * 1000, 2),
            "total_ms": round((t_end - t0) * 1000, 2),
            "n_dets": len(dets),
            "passes": detector.last_passes,
            "tracks": [[t.id, CLASSES[t.cls], round(t.score, 3)] for t in tracks],
        }) + "\n")

        frames += 1
        if time.monotonic() - t_window >= 5:
            fps = frames / (time.monotonic() - t_window)
            mqtt.publish(TELEMETRY_TOPIC, {"ts": time.time(), "fps": round(fps, 2)}, qos=0)
            print(f"fps={fps:.1f} active_tracks={len(tracks)}")
            frames, t_window = 0, time.monotonic()


if __name__ == "__main__":
    main()
