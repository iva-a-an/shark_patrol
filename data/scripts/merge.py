"""Merge downloaded YOLO datasets into one dataset with unified classes.

Reads data/raw/<name>/{data.yaml,train,valid,test}, remaps class ids using
configs/datasets.yaml:class_map and writes data/merged/ plus data/merged/data.yaml.
"""
import argparse
import shutil
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
SPLITS = {"train": "train", "valid": "val", "val": "val", "test": "test"}


def remap_label_file(src: Path, dst: Path, id_map: dict[int, int]) -> int:
    kept = []
    for line in src.read_text().splitlines():
        parts = line.split()
        if not parts:
            continue
        new_id = id_map.get(int(parts[0]))
        if new_id is not None:
            kept.append(" ".join([str(new_id), *parts[1:]]))
    dst.write_text("\n".join(kept) + ("\n" if kept else ""))
    return len(kept)


def merge(raw: Path, out: Path, cfg: dict) -> None:
    classes = cfg["classes"]
    class_map = {k.lower(): v for k, v in cfg["class_map"].items()}
    if out.exists():
        shutil.rmtree(out)

    for ds_dir in sorted(p for p in raw.iterdir() if (p / "data.yaml").exists()):
        names = yaml.safe_load((ds_dir / "data.yaml").read_text())["names"]
        if isinstance(names, dict):
            names = [names[i] for i in sorted(names)]
        id_map = {
            i: classes.index(class_map[n.lower()])
            for i, n in enumerate(names)
            if n.lower() in class_map
        }
        print(f"{ds_dir.name}: {names} -> {id_map}")
        for src_split, split in SPLITS.items():
            img_dir = ds_dir / src_split / "images"
            if not img_dir.exists():
                continue
            (out / split / "images").mkdir(parents=True, exist_ok=True)
            (out / split / "labels").mkdir(parents=True, exist_ok=True)
            for img in img_dir.iterdir():
                stem = f"{ds_dir.name}__{img.stem}"
                shutil.copy2(img, out / split / "images" / f"{stem}{img.suffix}")
                lbl = ds_dir / src_split / "labels" / f"{img.stem}.txt"
                dst = out / split / "labels" / f"{stem}.txt"
                if lbl.exists():
                    remap_label_file(lbl, dst, id_map)
                else:
                    dst.write_text("")

    data_yaml = {
        "path": str(out.resolve()),
        "train": "train/images",
        "val": "val/images",
        "names": dict(enumerate(classes)),
    }
    if (out / "test").exists():
        data_yaml["test"] = "test/images"
    (out / "data.yaml").write_text(yaml.safe_dump(data_yaml, sort_keys=False))
    print(f"Wrote {out / 'data.yaml'}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default=ROOT / "data/raw", type=Path)
    ap.add_argument("--out", default=ROOT / "data/merged", type=Path)
    ap.add_argument("--config", default=ROOT / "configs/datasets.yaml", type=Path)
    args = ap.parse_args()
    merge(args.raw, args.out, yaml.safe_load(args.config.read_text()))


if __name__ == "__main__":
    main()
