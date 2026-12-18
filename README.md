# shark_patrol

An autonomous drone patrols a stretch of sea and streams video to an edge node.
The edge node detects sharks and sends alerts to swimmers' devices.

This repo is **Stage 1**: a laptop environment that runs the whole chain end to
end, with the drone and network simulated, so we can answer:

- How confidently can a model detect sharks from the air?
- What frame rate and resolution are actually needed?
- How much compute does the edge node need (and which hardware)?

## Architecture

```
 video file ──► sim (FFmpeg) ──RTSP──► MediaMTX ──RTSP──► edge node ──MQTT──► Mosquitto ──► subscriber
 (+glare/waves/murk)                                     ONNX YOLO + tracker                (console / ntfy push)
                                                          logs/edge_metrics.jsonl
```

| Folder | What |
|---|---|
| `data/` | Dataset download + merge scripts, Label Studio for your own footage |
| `training/` | Ultralytics YOLO training with MLflow tracking, ONNX export |
| `sim/` | Replays a video as the drone's RTSP feed, with synthetic sea effects |
| `edge/` | Inference service: stream → detector → tracker → alerts |
| `alerts/` | Subscriber that stands in for a swimmer's watch/phone |
| `eval/` | Precision/recall/mAP and FPS/latency benchmarks |
| `src/shark_patrol/` | Shared code (detector, tracker, alert policy, augmentations) |

Classes: `shark`, `swimmer`, `boat`. Only `shark` raises alerts; the others
help the model learn what isn't a shark.

## Quick start

Requirements: Docker with Compose, Python 3.10+, an NVIDIA GPU (8 GB+) for
training (or rent one, see below).

```bash
cp .env.example .env                       # add ROBOFLOW_API_KEY
python -m venv .venv && . .venv/bin/activate
pip install -e ".[train,dev]"

# 1. Data
python data/scripts/download.py
python data/scripts/merge.py

# 2. Train + export (MLflow UI: mlflow ui, or the compose service)
python training/train.py --model yolo11n.pt --imgsz 640 --epochs 50
python training/export.py runs/yolo11n-640/weights/best.pt --imgsz 640

# 3. Run the simulated pipeline
cp /path/to/drone_clip.mp4 data/videos/sample.mp4
docker compose up --build
#   watch "SHARK ALERT" lines from the subscriber service

# 4. Evaluate
python eval/evaluate.py models/best.onnx --split test
python eval/benchmark.py log logs/edge_metrics.jsonl
python eval/benchmark.py video data/videos/sample.mp4 --models models/best.onnx
```

### Small, distant sharks

`EDGE_TILE=1` (or `--tile` in `eval/benchmark.py`) runs the model on
overlapping native-resolution tiles as well as the full frame, SAHI-style.
Better recall on small objects, several times the compute. See
[docs/sources.md](docs/sources.md) for this and a review of other external
datasets, models and papers.

### Tuning the simulated feed

Set in `.env`: `SIM_FPS`, `SIM_WIDTH`, `SIM_HEIGHT`, and
`SIM_EFFECTS="glare waves murk"`. Run the same clip through combinations of
these to find the lowest frame rate and resolution that still catches sharks.

### Phone / watch alerts

`NTFY_TOPIC=<random-name> docker compose up subscriber` forwards each alert to
[ntfy](https://ntfy.sh). Subscribe to the topic in the ntfy phone app; most
smartwatches mirror the notification.

### Training on rented GPUs

`docker compose --profile train run --rm trainer python training/train.py ...`
runs the same training in a CUDA container, so the image works as-is on
RunPod, Lambda, or any machine with Docker and an NVIDIA GPU. Point
`MLFLOW_TRACKING_URI` at a reachable MLflow server to collect all runs in one place.

### Labelling your own footage

`docker compose --profile label up label-studio`, then see `data/README.md`.

## What to measure

| Question | Metric | Where |
|---|---|---|
| Can we detect sharks? | shark recall (miss rate), precision | `eval/evaluate.py` |
| False alarms? | alerts per hour on shark-free footage | subscriber output / edge log |
| Frame rate & resolution | recall vs `SIM_FPS` / `SIM_WIDTH` / `--imgsz` | sweep sim + eval |
| Edge compute | p95 latency, FPS (and watts on real hardware) | `eval/benchmark.py` |

The edge code runs unchanged on a Jetson Orin: ONNX Runtime picks TensorRT or
CUDA when available. That gives the real FPS-per-watt numbers for Stage 2.

## Tests

```bash
pytest
```
