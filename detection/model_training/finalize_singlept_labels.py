"""Exclude 614 images with unresolved scooter boxes and audit YOLO labels."""
import csv
import json
from collections import Counter
from pathlib import Path


def main(root):
    root = Path(root)
    csv_path = root / "review_614_rebox.csv"
    with csv_path.open(encoding="utf-8-sig", newline="") as f:
        records = list(csv.DictReader(f))
    good = {"matched_device_box", "matched_crop_device_box"}
    unresolved = {r["image"] for r in records if r["status"] not in good}
    original_list = root / "train_list.txt"
    lines = [x.strip() for x in original_list.read_text().splitlines() if x.strip()]
    ready = [x for x in lines if Path(x).name not in unresolved]
    ready_path = root / "train_list_ready.txt"
    ready_path.write_text("\n".join(ready) + "\n", encoding="utf-8")
    yaml_path = root / "data.yaml"
    y = yaml_path.read_text(encoding="utf-8").splitlines()
    y = [f"train: {ready_path.resolve()}" if line.startswith("train:") else line for line in y]
    yaml_path.write_text("\n".join(y) + "\n", encoding="utf-8")

    unique_images = sorted({Path(x) for x in ready})
    class_boxes = Counter()
    bad_rows = []
    for image in unique_images:
        label = root / "labels" / "train" / f"{image.stem}.txt"
        for n, line in enumerate(label.read_text(encoding="utf-8").splitlines(), 1):
            p = line.split()
            try:
                cls = int(p[0])
                vals = [float(x) for x in p[1:]]
                if cls < 0 or cls > 9 or len(vals) < 6 or len(vals) % 2 or any(v < 0 or v > 1 for v in vals):
                    raise ValueError("invalid class or normalized polygon")
                class_boxes[cls] += 1
            except (ValueError, IndexError):
                bad_rows.append({"image": image.name, "line": n, "text": line})
    audit = {
        "original_train_list_lines": len(lines), "ready_train_list_lines": len(ready),
        "unique_ready_images": len(unique_images), "excluded_unresolved_614_images": len(unresolved),
        "excluded_train_list_lines": len(lines) - len(ready),
        "614_rebox_status_counts": dict(Counter(r["status"] for r in records)),
        "label_boxes_by_class_id": dict(sorted(class_boxes.items())),
        "invalid_label_rows": bad_rows,
        "training_yaml": str(yaml_path.resolve()),
    }
    (root / "dataset_audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    counts_path = root / "label_counts.json"
    counts = json.loads(counts_path.read_text(encoding="utf-8"))
    counts["train_list_lines_ready"] = len(ready)
    counts["excluded_unresolved_614_images"] = len(unresolved)
    counts["invalid_label_rows"] = len(bad_rows)
    counts_path.write_text(json.dumps(counts, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(audit, ensure_ascii=False, indent=2), flush=True)
    if bad_rows:
        raise SystemExit(f"invalid label rows found: {len(bad_rows)}")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    main(ap.parse_args().root)
