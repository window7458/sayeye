"""Create a scooter-device-only teacher dataset from the Roboflow scooter labels.

The 614 labels include the rider. This view deliberately uses only the device-only
Roboflow split so a small teacher can propose consistent scooter-only boxes.
"""
import argparse
import os
import shutil
from collections import Counter
from pathlib import Path


def link_or_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ds", type=Path)
    ap.add_argument("out", type=Path)
    args = ap.parse_args()
    counts = Counter()
    for split in ("train", "val"):
        image_root = args.ds / "images" / split
        label_root = args.ds / "labels" / split
        for image in sorted(image_root.glob("rf_electricscooter*.jpg")):
            label = label_root / f"{image.stem}.txt"
            if not label.exists():
                continue
            rows = [line for line in label.read_text().splitlines() if line.split() and line.split()[0] == "2"]
            if not rows:
                continue
            out_image = args.out / "images" / split / image.name
            link_or_copy(image, out_image)
            out_label = args.out / "labels" / split / label.name
            out_label.parent.mkdir(parents=True, exist_ok=True)
            out_label.write_text("\n".join(rows) + "\n", encoding="utf-8")
            counts[f"{split}_images"] += 1
            counts[f"{split}_boxes"] += len(rows)
    names = ["person", "bicycle", "scooter", "motorcycle", "car", "bus", "other_vehicle", "obstacle", "stairs", "traffic_light"]
    yaml = [f"path: {args.out.resolve()}", "train: images/train", "val: images/val", "names:"]
    yaml.extend(f"  {i}: {name}" for i, name in enumerate(names))
    (args.out / "data.yaml").write_text("\n".join(yaml) + "\n", encoding="utf-8")
    print(dict(counts))


if __name__ == "__main__":
    main()
