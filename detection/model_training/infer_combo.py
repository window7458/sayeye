"""방법 A: seg10(기존 클래스) + 새 모델(traffic_light, scooter) 결합 + 신호 상태 분류.
- seg10 결과에서 traffic_light(9), scooter(2)를 버리고 새 모델의 traffic_light/scooter 결과로 채운다
  → 기존 8개 클래스 성능은 seg10과 동일, 신호등/킥보드는 새 모델 성능
- traffic_light 영역은 상태 분류(red/green/off/vehicle)
사용(파이썬): from infer_combo import Combo; c = Combo(seg10, new); dets = c(img_bgr)
사용(CLI):   python3 infer_combo.py <seg10 best.pt> <새 best.pt> <이미지|폴더> [--save out]
신호 상태 분류도 원하면 --cls <cls best.pt> 를 추가한다.
두 탐지 모델의 클래스 순서는 고정된 10개 이름과 같아야 한다."""
import argparse
import json
from pathlib import Path

import cv2
from ultralytics import YOLO

NEW_CLASSES = {2, 9}  # scooter, traffic_light
NAMES = ["person", "bicycle", "scooter", "motorcycle", "car", "bus", "other_vehicle", "obstacle", "stairs",
         "traffic_light"]


class Combo:
    def __init__(self, seg10, new, cls=None, imgsz=1280, conf=0.25):
        self.old, self.new = YOLO(seg10), YOLO(new)
        self.cls = YOLO(cls) if cls else None
        self.imgsz, self.conf = imgsz, conf
        for label, model in (("seg10", self.old), ("new", self.new)):
            names = model.names
            names = [names[i] for i in range(len(names))] if isinstance(names, dict) else list(names)
            if names != NAMES:
                raise ValueError(f"{label} 모델 클래스 순서가 다릅니다: {names}")

    def __call__(self, img):
        """img: BGR ndarray -> [(class_name, conf, [x1,y1,x2,y2], state or None)]"""
        out = []
        for model, keep in ((self.old, lambda c: c not in NEW_CLASSES), (self.new, lambda c: c in NEW_CLASSES)):
            r = model.predict(img, imgsz=self.imgsz, conf=self.conf, verbose=False)[0]
            for b, c, s in zip(r.boxes.xyxy.tolist(), r.boxes.cls.tolist(), r.boxes.conf.tolist()):
                c = int(c)
                if not keep(c):
                    continue
                state = None
                if c == 9 and self.cls is not None:
                    x1, y1, x2, y2 = b
                    w, h = x2 - x1, y2 - y1
                    crop = img[max(0, int(y1 - .3 * h)):int(y2 + .3 * h), max(0, int(x1 - .3 * w)):int(x2 + .3 * w)]
                    if crop.size:
                        q = self.cls.predict(crop, imgsz=96, verbose=False)[0]
                        state = q.names[q.probs.top1]
                out.append((NAMES[c], round(s, 3), [round(v, 1) for v in b], state))
        out.sort(key=lambda det: det[1], reverse=True)
        return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("seg10")
    ap.add_argument("new")
    ap.add_argument("source")
    ap.add_argument("--save", default="combo_out")
    ap.add_argument("--cls", help="선택: 신호 상태 분류 모델")
    a = ap.parse_args()
    combo = Combo(a.seg10, a.new, a.cls)
    out = Path(a.save)
    out.mkdir(parents=True, exist_ok=True)
    COL = {"red": (0, 0, 255), "green": (0, 200, 0), "off": (150, 150, 150), "vehicle": (255, 128, 0)}
    src = Path(a.source)
    files = sorted(p for p in src.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}) if src.is_dir() else [src]
    all_dets = {}
    for i, f in enumerate(files):
        img = cv2.imread(str(f))
        dets = combo(img)
        all_dets[f.name] = [
            {"class": name, "confidence": conf, "xyxy": box, "state": state}
            for name, conf, box, state in dets
        ]
        for name, conf, (x1, y1, x2, y2), state in dets:
            col = COL.get(state, (255, 255, 0))
            label = f"{name}:{state}" if state else name
            cv2.rectangle(img, (int(x1), int(y1)), (int(x2), int(y2)), col, 2)
            cv2.putText(img, f"{label} {conf:.2f}", (int(x1), max(12, int(y1) - 4)), cv2.FONT_HERSHEY_SIMPLEX, .5, col, 1)
        cv2.imwrite(str(out / f.name), img)
        print(f.name, len(dets), "detections")
    (out / "detections.json").write_text(json.dumps(all_dets, ensure_ascii=False, indent=2), encoding="utf-8")
