"""Run the single 10-class PT and save annotated images plus pixel boxes."""
import argparse
import json
from pathlib import Path

import cv2
from ultralytics import YOLO

NAMES = ["person", "bicycle", "scooter", "motorcycle", "car", "bus",
         "other_vehicle", "obstacle", "stairs", "traffic_light"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model", type=Path, help="단일 10-class .pt")
    ap.add_argument("source", type=Path, help="이미지 한 장 또는 이미지 폴더")
    ap.add_argument("--save", type=Path, default=Path("singlept_out"))
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--device", default=None, help="예: 0 (GPU), cpu; 생략하면 자동 선택")
    a = ap.parse_args()
    model = YOLO(str(a.model))
    names = [model.names[i] for i in range(len(model.names))] if isinstance(model.names, dict) else list(model.names)
    if names != NAMES:
        raise ValueError(f"모델 클래스 순서가 다릅니다: {names}")
    files = sorted(p for p in a.source.rglob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"}) if a.source.is_dir() else [a.source]
    if not files:
        raise FileNotFoundError(f"이미지 파일이 없습니다: {a.source}")
    a.save.mkdir(parents=True, exist_ok=True)
    output = {}
    for i, path in enumerate(files, 1):
        image = cv2.imread(str(path))
        if image is None:
            print(f"건너뜀(열 수 없음): {path}")
            continue
        kwargs = {"imgsz": a.imgsz, "conf": a.conf, "verbose": False}
        if a.device is not None:
            kwargs["device"] = a.device
        result = model.predict(image, **kwargs)[0]
        rows = []
        if result.boxes is not None:
            for box, cls, score in zip(result.boxes.xyxy.tolist(), result.boxes.cls.tolist(), result.boxes.conf.tolist()):
                cls = int(cls)
                xyxy = [round(float(v), 1) for v in box]
                rows.append({"class": NAMES[cls], "class_id": cls,
                             "confidence": round(float(score), 3), "xyxy": xyxy})
                x1, y1, x2, y2 = [int(round(v)) for v in xyxy]
                cv2.rectangle(image, (x1, y1), (x2, y2), (0, 220, 255), 2)
                cv2.putText(image, f"{NAMES[cls]} {float(score):.2f}", (x1, max(16, y1 - 5)),
                            cv2.FONT_HERSHEY_SIMPLEX, .5, (0, 220, 255), 1, cv2.LINE_AA)
        if a.source.is_dir():
            rel = path.relative_to(a.source)
            save_path = a.save / rel
            key = str(rel)
        else:
            save_path = a.save / path.name
            key = path.name
        save_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(save_path), image)
        output[key] = rows
        print(f"[{i}/{len(files)}] {key}: {len(rows)} detections")
    (a.save / "detections.json").write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
