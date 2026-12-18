"""Download the open datasets listed in configs/datasets.yaml (YOLO format).

Usage:
    ROBOFLOW_API_KEY=... python data/scripts/download.py [--only seadronessee]
"""
import argparse
import os
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=ROOT / "configs/datasets.yaml")
    ap.add_argument("--out", default=ROOT / "data/raw")
    ap.add_argument("--only", nargs="*", help="dataset keys to download")
    args = ap.parse_args()

    key = os.environ.get("ROBOFLOW_API_KEY")
    if not key:
        raise SystemExit("Set ROBOFLOW_API_KEY (free account at roboflow.com).")

    from roboflow import Roboflow  # imported late so --help works without it

    cfg = yaml.safe_load(Path(args.config).read_text())
    rf = Roboflow(api_key=key)
    for name, ds in cfg["datasets"].items():
        if args.only and name not in args.only:
            continue
        dest = Path(args.out) / name
        print(f"==> {name}: {ds['workspace']}/{ds['project']} v{ds['version']} -> {dest}")
        project = rf.workspace(ds["workspace"]).project(ds["project"])
        project.version(ds["version"]).download("yolov8", location=str(dest), overwrite=True)


if __name__ == "__main__":
    main()
