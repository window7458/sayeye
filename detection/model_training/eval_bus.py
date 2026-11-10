"""독립 시험지(학습 미사용 189 P2)에서 모델별 클래스별 Box mAP + 정답 객체 수. CPU 가능.
사용: python eval_bus.py <data.yaml> <이름=가중치> ... [--out 결과.md]"""
import sys
from collections import Counter
from pathlib import Path

from ultralytics import YOLO

args = [a for a in sys.argv[1:] if not a.startswith("--out")]
out = next((a.split("=", 1)[1] for a in sys.argv[1:] if a.startswith("--out=")), None)
data = Path(args[0])
names = ["person", "bicycle", "scooter", "motorcycle", "car", "bus", "other_vehicle", "obstacle", "stairs",
         "traffic_light"]
root = data.parent
cnt, imgs_with = Counter(), Counter()
labs = list((root / "labels" / "test").glob("*.txt"))
for lab in labs:
    seen = set()
    for l in lab.read_text().splitlines():
        if l.strip():
            c = int(l.split()[0])
            cnt[c] += 1
            seen.add(c)
    imgs_with.update(seen)
res = {}
for spec in args[1:]:
    tag, w = spec.split("=", 1)
    m = YOLO(w).val(data=str(data), split="val", imgsz=1280, batch=4, device="cpu", plots=False, verbose=False,
                    workers=4)
    res[tag] = {names[c]: (m.box.ap50[i], m.box.ap[i]) for i, c in enumerate(m.box.ap_class_index)}
    res[tag]["all"] = (m.box.map50, m.box.map)
lines = [f"독립 시험지: 학습에 쓰지 않은 189 폴리곤 P2 묶음, 이미지 {len(labs)}장 (버스 포함 이미지 전부 + 일반 이미지 무작위)", "",
         "| 클래스 | 정답 객체(이미지) | " + " | ".join(f"{t} mAP50 | {t} mAP50-95" for t in res) + " |",
         "|---|---|" + "---|---|" * len(res)]
for c in ["all"] + names:
    n = f"{sum(cnt.values())} ({len(labs)})" if c == "all" else f"{cnt[names.index(c)]} ({imgs_with[names.index(c)]})"
    vals = " | ".join(f"{res[t].get(c, (0, 0))[0]:.3f} | {res[t].get(c, (0, 0))[1]:.3f}" for t in res)
    lines.append(f"| {c} | {n} | {vals} |")
text = "\n".join(lines)
print(text)
if out:
    Path(out).write_text(text + "\n", encoding="utf-8")
