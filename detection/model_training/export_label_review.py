"""Export compact visual review sheets for pseudo labels and 614 reboxing."""
import argparse
import csv
import json
import random
from collections import defaultdict
from pathlib import Path

import cv2
from PIL import Image, ImageDraw

NAMES = ["person", "bicycle", "scooter", "motorcycle", "car", "bus",
         "other_vehicle", "obstacle", "stairs", "traffic_light"]
COLORS = [(255, 80, 40), (40, 200, 255), (0, 220, 100), (255, 120, 220),
          (40, 80, 255), (255, 180, 40), (180, 120, 40), (160, 80, 220),
          (80, 220, 220), (0, 200, 255)]


def rows(path):
    return path.read_text(encoding="utf-8").splitlines() if path.exists() else []


def box_from_row(line, width, height):
    p = line.split()
    if len(p) < 5:
        return None
    vals = [float(x) for x in p[1:]]
    if len(vals) == 4:
        cx, cy, w, h = vals
        return ((cx - w / 2) * width, (cy - h / 2) * height,
                (cx + w / 2) * width, (cy + h / 2) * height)
    if len(vals) >= 6 and len(vals) % 2 == 0:
        xs, ys = vals[0::2], vals[1::2]
        return min(xs) * width, min(ys) * height, max(xs) * width, max(ys) * height
    return None


def draw_label_rows(image, label_path, classes=None):
    h, w = image.shape[:2]
    for line in rows(label_path):
        p = line.split()
        if not p:
            continue
        cls = int(p[0])
        if classes is not None and cls not in classes:
            continue
        b = box_from_row(line, w, h)
        if b:
            x1, y1, x2, y2 = [int(round(v)) for v in b]
            color = COLORS[cls]
            cv2.rectangle(image, (x1, y1), (x2, y2), color, max(2, w // 800))
            cv2.putText(image, NAMES[cls], (x1, max(20, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX,
                        max(.45, w / 1800), color, 2, cv2.LINE_AA)


def write_sheet(paths, dest, title):
    thumb_w, thumb_h, cols = 320, 220, 4
    rows_n = max(1, (len(paths) + cols - 1) // cols)
    canvas = Image.new("RGB", (thumb_w * cols, (thumb_h + 30) * rows_n), "white")
    draw = ImageDraw.Draw(canvas)
    for i, (path, caption) in enumerate(paths):
        im = Image.open(path).convert("RGB")
        im.thumbnail((thumb_w, thumb_h))
        x, y = (i % cols) * thumb_w, (i // cols) * (thumb_h + 30)
        canvas.paste(im, (x, y))
        draw.text((x + 3, y + thumb_h + 3), caption[:54], fill="black")
    canvas.save(dest, quality=88)
    print(f"{title}: {dest} ({len(paths)}장)", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ds", type=Path)
    ap.add_argument("pseudo_ds", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--per-class", type=int, default=12)
    ap.add_argument("--rebox-sample", type=int, default=80)
    args = ap.parse_args()
    rng = random.Random(20261010)
    args.out.mkdir(parents=True, exist_ok=True)

    candidates = defaultdict(list)
    for image_path in sorted((args.pseudo_ds / "images" / "train").glob("*.jpg")):
        src_label = args.ds / "labels" / "train" / f"{image_path.stem}.txt"
        out_label = args.pseudo_ds / "labels" / "train" / f"{image_path.stem}.txt"
        old = {int(r.split()[0]) for r in rows(src_label) if r.split()}
        new = {int(r.split()[0]) for r in rows(out_label) if r.split()}
        source = next((p[:-1] for p in ("189_", "188_", "614_", "71579_", "rf_")
                       if image_path.name.startswith(p)), "other")
        for cls in new - old:
            if source == "189" or (source == "614" and cls == 2):
                continue
            candidates[cls].append((image_path, out_label))

    class_sheets = []
    for cls in range(10):
        pool = candidates[cls]
        rng.shuffle(pool)
        selected = pool[:args.per_class]
        saved = []
        folder = args.out / f"class_{cls}_{NAMES[cls]}"
        folder.mkdir(exist_ok=True)
        for i, (image_path, label_path) in enumerate(selected, 1):
            image = cv2.imread(str(image_path))
            if image is None:
                continue
            draw_label_rows(image, label_path, {cls})
            cv2.imwrite(str(folder / f"{i:02d}_{image_path.name}"), image)
            saved.append((folder / f"{i:02d}_{image_path.name}", image_path.name))
        if saved:
            sheet = args.out / f"pseudo_{cls}_{NAMES[cls]}.jpg"
            write_sheet(saved, sheet, NAMES[cls])
            class_sheets.append((sheet, f"{cls} {NAMES[cls]}"))

    if class_sheets:
        write_sheet(class_sheets, args.out / "pseudo_labels_overview.jpg", "pseudo label classes")

    csv_path = args.pseudo_ds / "review_614_rebox.csv"
    with csv_path.open(encoding="utf-8-sig", newline="") as f:
        all_rows = list(csv.DictReader(f))
    matched = [r for r in all_rows if r["status"] in ("matched_device_box", "matched_crop_device_box")]
    unresolved = [r for r in all_rows if r["status"] not in ("matched_device_box", "matched_crop_device_box")]
    rng.shuffle(matched)
    matched = matched[:args.rebox_sample]
    compare_dir = args.out / "614_rebox_compare"
    compare_dir.mkdir(exist_ok=True)
    compare_sheet = []
    for i, row in enumerate(matched, 1):
        source = args.ds / "images" / "train" / row["image"]
        image = cv2.imread(str(source))
        if image is None:
            continue
        h, w = image.shape[:2]
        old = json.loads(row["old_xyxy_normalized"])
        new = json.loads(row["device_xyxy_normalized"])
        ox = [int(round(old[0] * w)), int(round(old[1] * h)), int(round(old[2] * w)), int(round(old[3] * h))]
        nx = [int(round(new[0] * w)), int(round(new[1] * h)), int(round(new[2] * w)), int(round(new[3] * h))]
        cv2.rectangle(image, tuple(ox[:2]), tuple(ox[2:]), (0, 0, 255), 3)
        cv2.putText(image, "old: rider + scooter", (ox[0], max(22, ox[1] - 8)), cv2.FONT_HERSHEY_SIMPLEX, .6, (0, 0, 255), 2)
        cv2.rectangle(image, tuple(nx[:2]), tuple(nx[2:]), (0, 220, 0), 3)
        cv2.putText(image, "new: scooter device", (nx[0], max(44, nx[1] - 8)), cv2.FONT_HERSHEY_SIMPLEX, .6, (0, 180, 0), 2)
        dest = compare_dir / f"{i:03d}_{row['image']}"
        cv2.imwrite(str(dest), image)
        compare_sheet.append((dest, row["image"]))
    if compare_sheet:
        write_sheet(compare_sheet, args.out / "614_rebox_compare.jpg", "614 old vs new")

    unresolved_dir = args.out / "614_unresolved"
    unresolved_dir.mkdir(exist_ok=True)
    by_image = defaultdict(list)
    for row in unresolved:
        by_image[row["image"]].append(row)
    unresolved_sheet = []
    for i, (name, rows_for_image) in enumerate(sorted(by_image.items()), 1):
        source = args.ds / "images" / "train" / name
        image = cv2.imread(str(source))
        if image is None:
            continue
        h, w = image.shape[:2]
        for row in rows_for_image:
            old = json.loads(row["old_xyxy_normalized"])
            box = [int(round(old[0] * w)), int(round(old[1] * h)), int(round(old[2] * w)), int(round(old[3] * h))]
            cv2.rectangle(image, tuple(box[:2]), tuple(box[2:]), (0, 0, 255), 3)
        cv2.putText(image, "NO DEVICE BOX: REVIEW", (12, 28), cv2.FONT_HERSHEY_SIMPLEX, .8, (0, 0, 255), 2)
        dest = unresolved_dir / f"{i:05d}_{name}"
        cv2.imwrite(str(dest), image)
        unresolved_sheet.append((dest, name))
    if unresolved_sheet:
        write_sheet(unresolved_sheet[:80], args.out / "614_unresolved_overview.jpg", "614 unresolved")
    stats = {"pseudo_examples_by_class": {NAMES[c]: len(candidates[c]) for c in range(10)},
             "614_matched_review_sample": len(compare_sheet), "614_unresolved_boxes": len(unresolved),
             "614_unresolved_images": len(by_image), "review_images_directory": str(args.out.resolve())}
    (args.out / "review_stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(stats, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
