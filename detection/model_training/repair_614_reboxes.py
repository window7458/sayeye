"""Second-pass crop inference for 614 scooter boxes missed at full-frame scale."""
import argparse
import csv
import json
from pathlib import Path

import cv2
from ultralytics import YOLO


def box_row(box, width, height):
    x1, y1, x2, y2 = box
    x1, x2 = sorted((max(0.0, min(float(width), x1)), max(0.0, min(float(width), x2))))
    y1, y2 = sorted((max(0.0, min(float(height), y1)), max(0.0, min(float(height), y2))))
    if x2 - x1 < 1 or y2 - y1 < 1:
        return None
    x1, x2, y1, y2 = x1 / width, x2 / width, y1 / height, y2 / height
    return f"2 {x1:.6f} {y1:.6f} {x2:.6f} {y1:.6f} {x2:.6f} {y2:.6f} {x1:.6f} {y2:.6f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ds", type=Path)
    ap.add_argument("pseudo_ds", type=Path)
    ap.add_argument("weights", type=Path)
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--device", default="0")
    ap.add_argument("--conf", type=float, default=0.05)
    args = ap.parse_args()

    csv_path = args.pseudo_ds / "review_614_rebox.csv"
    with csv_path.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    targets = [r for r in rows if r["status"] != "matched_device_box"]
    work = []
    for row in targets:
        src = args.ds / "images" / "train" / row["image"]
        image = cv2.imread(str(src))
        if image is None:
            continue
        h, w = image.shape[:2]
        gt = json.loads(row["old_xyxy_normalized"])
        gx1, gy1, gx2, gy2 = gt[0] * w, gt[1] * h, gt[2] * w, gt[3] * h
        # Crop the original rider-inclusive region with a little surrounding context.
        margin_x, margin_y = max(12, (gx2 - gx1) * .12), max(12, (gy2 - gy1) * .12)
        cx1, cy1 = max(0, int(gx1 - margin_x)), max(0, int(gy1 - margin_y))
        cx2, cy2 = min(w, int(gx2 + margin_x)), min(h, int(gy2 + margin_y))
        crop = image[cy1:cy2, cx1:cx2]
        if crop.size:
            work.append({"row": row, "crop": crop, "offset": (cx1, cy1), "shape": (w, h), "gt": gt})

    model = YOLO(str(args.weights))
    recovered = 0
    for start in range(0, len(work), args.batch):
        group = work[start:start + args.batch]
        results = model.predict([x["crop"] for x in group], imgsz=args.imgsz, conf=args.conf,
                                classes=[2], batch=args.batch, max_det=30,
                                device=args.device, verbose=False)
        for item, result in zip(group, results):
            row = item["row"]
            w, h = item["shape"]
            ox, oy = item["offset"]
            gt = item["gt"]
            gx1, gy1, gx2, gy2 = gt
            margin_x, margin_y = .05 * (gx2 - gx1), .05 * (gy2 - gy1)
            candidates = []
            if result.boxes is not None:
                for box, score in zip(result.boxes.xyxy.tolist(), result.boxes.conf.tolist()):
                    full = [box[0] + ox, box[1] + oy, box[2] + ox, box[3] + oy]
                    cx = (full[0] + full[2]) / (2 * w)
                    cy = (full[1] + full[3]) / (2 * h)
                    if gx1 - margin_x <= cx <= gx2 + margin_x and gy1 - margin_y <= cy <= gy2 + margin_y:
                        candidates.append((float(score), full))
            if not candidates:
                continue
            score, full = max(candidates, key=lambda x: x[0])
            text = box_row(full, w, h)
            if not text:
                continue
            label = args.pseudo_ds / "labels" / "train" / f"{Path(row['image']).stem}.txt"
            with label.open("a", encoding="utf-8") as f:
                f.write(text + "\n")
            row["status"] = "matched_crop_device_box"
            row["teacher_conf"] = f"{score:.6f}"
            row["device_xyxy_normalized"] = json.dumps(
                [round(full[0] / w, 6), round(full[1] / h, 6), round(full[2] / w, 6), round(full[3] / h, 6)])
            recovered += 1
        print(f"614 crop fallback: {min(start + len(group), len(work))}/{len(work)}; recovered={recovered}", flush=True)

    with csv_path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys() if rows else [])
        writer.writeheader()
        writer.writerows(rows)
    counts_path = args.pseudo_ds / "label_counts.json"
    counts = json.loads(counts_path.read_text(encoding="utf-8"))
    rebox = counts.setdefault("614_scooter_reboxing", {})
    rebox["crop_matched"] = recovered
    rebox["unresolved"] = sum(r["status"] not in ("matched_device_box", "matched_crop_device_box") for r in rows)
    pseudo = counts.setdefault("pseudo_boxes_by_class", {})
    pseudo["scooter"] = pseudo.get("scooter", 0) + recovered
    by_source = counts.setdefault("pseudo_boxes_by_source_and_class", {})
    by_source["614_reboxed:scooter"] = by_source.get("614_reboxed:scooter", 0) + recovered
    counts_path.write_text(json.dumps(counts, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(rebox, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
