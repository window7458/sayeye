"""Compare the final single PT on complete and target-class validation sets."""
import argparse
import json
from pathlib import Path

from ultralytics import YOLO

NAMES = ["person", "bicycle", "scooter", "motorcycle", "car", "bus",
         "other_vehicle", "obstacle", "stairs", "traffic_light"]


def label_classes(path):
    out = set()
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.split():
                out.add(int(line.split()[0]))
    return out


def evaluate(tag, weights, data_yaml, imgsz, batch, classes=None):
    model = YOLO(str(weights))
    result = model.val(data=str(data_yaml), imgsz=imgsz, batch=batch,
                       plots=False, verbose=False, classes=classes)
    per = {}
    for i, cls in enumerate(result.box.ap_class_index.tolist()):
        per[NAMES[int(cls)]] = {
            "mAP50": float(result.box.ap50[i]), "mAP50_95": float(result.box.ap[i])
        }
    return {"model": tag, "mAP50": float(result.box.map50),
            "mAP50_95": float(result.box.map), "per_class": per}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ds", type=Path)
    ap.add_argument("baseline", type=Path)
    ap.add_argument("target", type=Path)
    ap.add_argument("scooter_teacher", type=Path)
    ap.add_argument("candidate", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--batch", type=int, default=16)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    images = sorted((a.ds / "images" / "val").glob("*.jpg"))
    groups = {
        "189_full": ([p for p in images if p.name.startswith("189_")], None,
                     [("original", a.baseline), ("single_pt", a.candidate)]),
        "188_traffic_light": ([p for p in images if p.name.startswith("188_")], [9],
                     [("original", a.baseline), ("target_teacher", a.target), ("single_pt", a.candidate)]),
        "roboflow_scooter_device": ([p for p in images if p.name.startswith("rf_") and
                     2 in label_classes(a.ds / "labels" / "val" / f"{p.stem}.txt")], [2],
                     [("original", a.baseline), ("scooter_teacher", a.scooter_teacher), ("single_pt", a.candidate)]),
        "roboflow_traffic_light": ([p for p in images if p.name.startswith("rf_") and
                     9 in label_classes(a.ds / "labels" / "val" / f"{p.stem}.txt")], [9],
                     [("original", a.baseline), ("target_teacher", a.target), ("single_pt", a.candidate)]),
    }
    report = {
        "note": "All metrics use box predictions. The 614 scooter validation labels include riders, so they are excluded from like-for-like device-only mAP comparison.",
        "sets": {},
    }
    for key, (paths, classes, models) in groups.items():
        if not paths:
            report["sets"][key] = {"images": 0, "results": []}
            continue
        listing = a.out / f"{key}.txt"
        listing.write_text("\n".join(str(p.resolve()) for p in paths) + "\n", encoding="utf-8")
        yaml = a.out / f"{key}.yaml"
        yaml.write_text(f"path: {a.ds.resolve()}\ntrain: {listing.resolve()}\nval: {listing.resolve()}\nnames:\n" +
                        "".join(f"  {i}: {n}\n" for i, n in enumerate(NAMES)), encoding="utf-8")
        results = []
        for tag, weights in models:
            results.append(evaluate(tag, weights, yaml, a.imgsz, a.batch, classes))
        report["sets"][key] = {"images": len(paths), "classes_evaluated": classes or "all", "results": results}
        print(key, len(paths), json.dumps(results, ensure_ascii=False), flush=True)
    (a.out / "evaluation.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"saved {a.out / 'evaluation.json'}", flush=True)


if __name__ == "__main__":
    main()
