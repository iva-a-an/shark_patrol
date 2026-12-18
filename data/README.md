# Data

| Step | Command |
|---|---|
| Download open datasets | `ROBOFLOW_API_KEY=... python data/scripts/download.py` |
| Merge into unified classes (`shark`, `swimmer`, `boat`) | `python data/scripts/merge.py` |
| Label your own drone frames | `docker compose --profile label up label-studio` then open http://localhost:8080 |

Sources (all via Roboflow Universe, YOLO export, check each licence):

- SeaDronesSee v2: swimmers, boats, jetskis from drone altitude.
- Shark Drone and UAV Shark Detection: aerial shark images.

Edit `configs/datasets.yaml` to add datasets or change versions.

For your own clips: extract frames with
`ffmpeg -i clip.mp4 -vf fps=2 data/own/frames/%06d.jpg`, import them into
Label Studio, export as "YOLO", and drop the export into `data/raw/own/`
(with a `data.yaml`) so `merge.py` picks it up.

Put videos to replay as the simulated drone feed in `data/videos/`.
