"""Build a reviewable, pseudo-labeled 10-class YOLO-seg training set.

Images from the full-label 189 source retain their original labels. Other sources
keep existing class labels, receive teacher boxes for classes that were not
labeled, and 614 scooter labels are replaced with matched device-only boxes.
"""
import argparse
import csv
import json
import os
import shutil
from collections import Counter
from pathlib import Path

from ultralytics import YOLO

NAMES = ["person", "bicycle", "scooter", "motorcycle", "car", "bus",
         "other_vehicle", "obstacle", "stairs", "traffic_light"]
GENERAL = [0, 1, 3, 4, 5, 6, 7, 8]


def source_of(path):
    for prefix in ("189_", "188_", "614_", "71579_", "rf_"):
        if path.name.startswith(prefix):
            return prefix[:-1]
    return "other"


def label_classes(lines):
    out = set()
    for line in lines:
        parts = line.split()
        if parts:
            try:
                out.add(int(parts[0]))
            except ValueError:
                pass
    return out


def parse_label_box(line):
    """Return normalized xyxy for either YOLO xywh or polygon rows."""
    parts = line.split()
    if len(parts) < 5:
        return None
    try:
        v = [float(x) for x in parts[1:]]
    except ValueError:
        return None
    if len(v) == 4:
        cx, cy, w, h = v
        return cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2
    if len(v) >= 6 and len(v) % 2 == 0:
        xs, ys = v[0::2], v[1::2]
        return min(xs), min(ys), max(xs), max(ys)
    return None


def polygon_row(cls, xyxy, width, height):
    x1, y1, x2, y2 = xyxy
    x1, x2 = sorted((max(0.0, min(float(width), x1)), max(0.0, min(float(width), x2))))
    y1, y2 = sorted((max(0.0, min(float(height), y1)), max(0.0, min(float(height), y2))))
    if x2 - x1 < 1 or y2 - y1 < 1:
        return None
    x1, x2 = x1 / width, x2 / width
    y1, y2 = y1 / height, y2 / height
    return f"{cls} {x1:.6f} {y1:.6f} {x2:.6f} {y1:.6f} {x2:.6f} {y2:.6f} {x1:.6f} {y2:.6f}"


def link_or_copy(src, dst):
    dst.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def predict(model, records, classes, conf, imgsz, batch, device, label):
    found = {}
    for start in range(0, len(records), batch):
        group = records[start:start + batch]
        results = model.predict(
            [str(r["src"]) for r in group], imgsz=imgsz, conf=conf,
            classes=classes, batch=batch, max_det=300, device=device,
            verbose=False,
        )
        for rec, result in zip(group, results):
            rows = []
            h, w = result.orig_shape
            if result.boxes is not None:
                for box, cls, score in zip(
                    result.boxes.xyxy.tolist(), result.boxes.cls.tolist(),
                    result.boxes.conf.tolist(),
                ):
                    rows.append((int(cls), float(score), box, w, h))
            found[rec["src"]] = rows
        done = min(start + len(group), len(records))
        if done == len(records) or done % max(batch * 100, batch) == 0:
            print(f"{label}: {done}/{len(records)}", flush=True)
    return found


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ds", type=Path, help="원본 YOLO 데이터셋")
    ap.add_argument("train_list", type=Path, help="중복 반복을 포함한 학습 이미지 목록")
    ap.add_argument("out", type=Path, help="새 데이터셋 경로; 기존 경로는 덮어쓰지 않음")
    ap.add_argument("general_weights", type=Path, help="기존 10-class 모델")
    ap.add_argument("target_weights", type=Path, help="킥보드/신호등 대상 모델")
    ap.add_argument("scooter_weights", type=Path, help="장치 전용 킥보드 교사 모델")
    ap.add_argument("--val-list", type=Path, required=True, help="완전 라벨 189 검증 목록")
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--device", default="0")
    ap.add_argument("--general-conf", type=float, default=0.25)
    ap.add_argument("--target-conf", type=float, default=0.15)
    ap.add_argument("--scooter-conf", type=float, default=0.12)
    args = ap.parse_args()

    if args.out.exists():
        raise SystemExit(f"출력 폴더가 이미 있습니다. 원본 보호를 위해 중단합니다: {args.out}")
    lines = [x.strip() for x in args.train_list.read_text().splitlines() if x.strip()]
    unique = sorted({Path(x).resolve() for x in lines})
    records, names_seen = [], set()
    for src in unique:
        if not src.exists():
            raise FileNotFoundError(src)
        label = args.ds / "labels" / "train" / f"{src.stem}.txt"
        original = label.read_text(encoding="utf-8").splitlines() if label.exists() else []
        out_image = args.out / "images" / "train" / src.name
        out_label = args.out / "labels" / "train" / f"{src.stem}.txt"
        if out_image.name in names_seen:
            raise ValueError(f"서로 다른 이미지의 파일명이 겹칩니다: {out_image.name}")
        names_seen.add(out_image.name)
        link_or_copy(src, out_image)
        records.append({"src": src, "source": source_of(src), "original": original,
                        "classes": label_classes(original), "out_image": out_image,
                        "out_label": out_label})
    args.out.mkdir(parents=True, exist_ok=True)
    print(f"선택한 고유 학습 이미지: {len(records)} (반복 포함 {len(lines)}줄)", flush=True)

    eligible = [r for r in records if r["source"] != "189"]
    models = [YOLO(str(p)) for p in (args.general_weights, args.target_weights, args.scooter_weights)]
    for label, model in zip(("general", "target", "scooter"), models):
        names = [model.names[i] for i in range(len(model.names))] if isinstance(model.names, dict) else list(model.names)
        if names != NAMES:
            raise ValueError(f"{label} 모델 클래스 순서가 다릅니다: {names}")

    general_rows = predict(models[0], eligible, GENERAL, args.general_conf,
                           args.imgsz, args.batch, args.device, "기존 8개 클래스")
    target_need = [r for r in eligible if 9 not in r["classes"]]
    target_rows = predict(models[1], target_need, [9], args.target_conf,
                          args.imgsz, args.batch, args.device, "신호등")
    scooter_need = [r for r in eligible if 2 not in r["classes"] or r["source"] == "614"]
    scooter_rows = predict(models[2], scooter_need, [2], args.scooter_conf,
                           args.imgsz, args.batch, args.device, "킥보드")

    pseudo, source_pseudo, rebox = Counter(), Counter(), Counter()
    review_path = args.out / "review_614_rebox.csv"
    with review_path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=["image", "gt_index", "status", "teacher_conf",
            "old_xyxy_normalized", "device_xyxy_normalized"])
        writer.writeheader()
        for rec in records:
            result_rows = list(rec["original"])
            if rec["source"] == "189":
                rec["out_label"].parent.mkdir(parents=True, exist_ok=True)
                rec["out_label"].write_text("\n".join(result_rows) + ("\n" if result_rows else ""), encoding="utf-8")
                continue
            if rec["source"] == "614":
                result_rows = [line for line in result_rows if not line.split() or line.split()[0] != "2"]

            for cls, score, box, width, height in general_rows.get(rec["src"], []):
                if cls not in rec["classes"]:
                    row = polygon_row(cls, box, width, height)
                    if row:
                        result_rows.append(row)
                        pseudo[cls] += 1
                        source_pseudo[(rec["source"], cls)] += 1
            for cls, score, box, width, height in target_rows.get(rec["src"], []):
                if cls not in rec["classes"]:
                    row = polygon_row(cls, box, width, height)
                    if row:
                        result_rows.append(row)
                        pseudo[cls] += 1
                        source_pseudo[(rec["source"], cls)] += 1

            scooters = scooter_rows.get(rec["src"], [])
            if rec["source"] == "614":
                old = [b for line in rec["original"] if line.split() and line.split()[0] == "2"
                       if (b := parse_label_box(line)) is not None]
                unused = set(range(len(scooters)))
                for idx, gt in enumerate(old):
                    gx1, gy1, gx2, gy2 = gt
                    mx, my = 0.05 * (gx2 - gx1), 0.05 * (gy2 - gy1)
                    candidates = []
                    for j in unused:
                        _, score, box, width, height = scooters[j]
                        cx, cy = (box[0] + box[2]) / (2 * width), (box[1] + box[3]) / (2 * height)
                        if gx1 - mx <= cx <= gx2 + mx and gy1 - my <= cy <= gy2 + my:
                            candidates.append((score, j))
                    if candidates:
                        score, j = max(candidates)
                        unused.remove(j)
                        _, _, box, width, height = scooters[j]
                        row = polygon_row(2, box, width, height)
                        if row:
                            result_rows.append(row)
                            rebox["matched"] += 1
                            pseudo[2] += 1
                            source_pseudo[("614_reboxed", 2)] += 1
                            device = [round(box[0] / width, 6), round(box[1] / height, 6),
                                      round(box[2] / width, 6), round(box[3] / height, 6)]
                            status = "matched_device_box"
                        else:
                            status, score, device = "invalid_teacher_box", "", ""
                            rebox["unresolved"] += 1
                    else:
                        status, score, device = "no_teacher_box_review", "", ""
                        rebox["unresolved"] += 1
                    writer.writerow({"image": rec["src"].name, "gt_index": idx, "status": status,
                        "teacher_conf": score, "old_xyxy_normalized": json.dumps([round(v, 6) for v in gt]),
                        "device_xyxy_normalized": json.dumps(device) if device != "" else ""})
            elif 2 not in rec["classes"]:
                for _, _, box, width, height in scooters:
                    row = polygon_row(2, box, width, height)
                    if row:
                        result_rows.append(row)
                        pseudo[2] += 1
                        source_pseudo[(rec["source"], 2)] += 1

            rec["out_label"].parent.mkdir(parents=True, exist_ok=True)
            rec["out_label"].write_text("\n".join(result_rows) + ("\n" if result_rows else ""), encoding="utf-8")

    mapped = {r["src"]: r["out_image"] for r in records}
    out_list = args.out / "train_list.txt"
    out_list.write_text("\n".join(str(mapped[Path(x).resolve()]) for x in lines) + "\n", encoding="utf-8")
    data_yaml = args.out / "data.yaml"
    data_yaml.write_text(f"path: {args.out.resolve()}\ntrain: {out_list.resolve()}\nval: {args.val_list.resolve()}\nnames:\n" +
        "".join(f"  {i}: {n}\n" for i, n in enumerate(NAMES)), encoding="utf-8")
    counts = {"unique_train_images": len(records), "train_list_lines_with_repeats": len(lines),
        "pseudo_boxes_by_class": {NAMES[k]: v for k, v in sorted(pseudo.items())},
        "pseudo_boxes_by_source_and_class": {f"{s}:{NAMES[c]}": v for (s, c), v in sorted(source_pseudo.items())},
        "614_scooter_reboxing": dict(rebox), "614_rebox_review_csv": str(review_path.resolve()),
        "validation": str(args.val_list.resolve())}
    (args.out / "label_counts.json").write_text(json.dumps(counts, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(counts, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
