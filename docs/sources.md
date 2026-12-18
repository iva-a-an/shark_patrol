# External sources: review

A second opinion (an AI-generated list) suggested the sources below. Each was
checked on 2026-12-18 before anything entered the repo. "Unverified" means the
page could not be read; treat the claim as a lead, not a fact.

## Verdict at a glance

| Source | Claim | Checked | Use here |
|---|---|---|---|
| [SharkEye_App](https://github.com/BenioffOceanInitiative/SharkEye_App) | Apache-2.0 app, YOLOv8, weights script | Exists, Apache-2.0 (repo sidebar), desktop app (PyInstaller). README does not name the model or classes. Weights come from GCS bucket `sharkeye-app-models` or a sign-up Cloud Function returning signed URLs. | Baseline to compare against, not a dependency |
| [sharkeye_padaro_study](https://github.com/jackrogers47/sharkeye_padaro_study) | Companion inference study | Exists. A fork of the whole YOLOv8 repo, **AGPL-3.0**. Juvenile white sharks, Padaro Beach transects; ~0.70 / ~0.40 confidence bands with human review. | Read for ideas (confidence bands, tracker logic); copy no code |
| [SAHI](https://github.com/obss/sahi) | Tiling for small objects | Exists, MIT, supports Ultralytics YOLO11. No ONNX Runtime backend in the README. | Idea reimplemented in `Detector(tile=True)` |
| Roboflow `shark-detection-dataset` | 4 projects, ~4,840 images; `marine-sharks` 3.42k, `sharkwatch` 1.09k, `shark drone` 164 | **Unverified** (Roboflow returned 403 to automated fetches). `shark-drone-pzakx` was already in `configs/datasets.yaml`. | Commented out in `configs/datasets.yaml` until checked by hand |
| [arXiv 2501.05717](https://arxiv.org/abs/2501.05717) | Zero-shot aerial shark tracking | Exists: FLAIR (SAM2 + CLIP), ~18k drone images of Pacific nurse sharks, beats trained detectors on their data, Dice 0.81. No code link on the abstract page. | Offline auto-labelling idea, not edge inference |

## Critical notes

**Image counts are not data.** Roboflow projects often hold augmented copies
(flips, crops) of the same photos, and public shark sets overlap each other.
Merging them inflates the count and leaks near-duplicates between train and
test, which makes `eval/evaluate.py` look better than reality. Before trusting
a test score: dedupe across sources (perceptual hash), and keep a test set of
our own footage that no training set has seen.

**Domain matters more than size.** A shark photographed underwater or from a
boat looks nothing like a dark shape under glare from 30-60 m up. A large
non-aerial set can hurt. Only add a dataset after looking at a sample of its
images.

**The 164-image drone set is the useful part, mostly for its negatives.**
Surfers, bodyboarders and paddleboarders are what cause false alarms near a
beach. Their names are mapped to `swimmer` in `class_map`. Also missing from
every list: dolphins, seals, kelp, rocks, wave shadows. Collect those as
hard negatives (images with empty label files are fine).

**SharkEye weights.** Useful as a reference point: run them on our test split
and our clips, and compare recall with our model. Caveats: the weights'
licence is not stated anywhere we read (the app is Apache-2.0, but that does
not automatically cover weights); they target juvenile white sharks off
California; their class list is unknown, so check it before any class mapping;
and Ultralytics YOLO itself is AGPL-3.0, which matters for any product, ours
included.

**Tiling is a trade, not a free win.** SAHI-style tiling raises recall on small
objects by running the model several times per frame: a 1280x720 frame at
640 input is 6 tiles + 1 full pass, so about 7x the compute; 4K is far more.
On the edge node that competes with FPS. Measure both sides:

```bash
python eval/benchmark.py video data/videos/sample.mp4 --models models/best.onnx
python eval/benchmark.py video data/videos/sample.mp4 --models models/best.onnx --tile
```

and in the live pipeline set `EDGE_TILE=1` in `.env`. Cheaper alternatives to
compare: a larger `--imgsz` (e.g. 1280) in one pass, or tiling only every
Nth frame while the tracker carries tracks in between.
We reimplemented tiling (~40 lines in `src/shark_patrol/detector.py`) instead
of depending on SAHI because SAHI runs PyTorch models, while the edge node
runs ONNX Runtime / TensorRT.

**Zero-shot (FLAIR) is not a real-time option.** SAM2 + CLIP per frame is far
beyond an edge budget. Its value is offline: pre-label our own drone footage
so a human only corrects boxes in Label Studio.

**"YOLO11s on an RTX 3050."** Workable for 640 px with a small batch
(`--batch 8`, or `-1` for auto); the README's 8 GB+ is the comfortable
figure. Training at 1280 px on 4-6 GB will need batch 2-4 or a rented GPU.

## Next steps

1. Open the Roboflow pages by hand; if a set is aerial and the licence fits,
   uncomment it in `configs/datasets.yaml` with the real slug and version.
2. Add a dedupe step to `data/scripts/merge.py` before mixing more sources.
3. Get SharkEye weights, read their class list and licence, and add them to
   the comparison in `eval/`.
4. Benchmark tiled vs. untiled vs. 1280 px on the same clips.
