"""189 검증셋에서 여러 모델 클래스별 Box mAP50 비교 + 클래스별 검증 객체 수.
사용: python3 eval_189.py <ds> <이름=가중치> [<이름=가중치> ...]"""
import sys
from collections import Counter
from pathlib import Path

from ultralytics import YOLO

ds = Path(sys.argv[1])
names = ["person", "bicycle", "scooter", "motorcycle", "car", "bus", "other_vehicle", "obstacle", "stairs",
         "traffic_light"]
imgs = sorted(p for p in (ds / "images" / "val").glob("189_*.jpg"))
lst = ds / "val_189only.txt"
lst.write_text("\n".join(str(p) for p in imgs) + "\n")
y = ds / "val_189only.yaml"
y.write_text(f"path: {ds}\ntrain: {lst}\nval: {lst}\nnames:\n" + "".join(f"  {i}: {n}\n" for i, n in enumerate(names)))
cnt = Counter()
for p in imgs:
    for l in (ds / "labels" / "val" / (p.stem + ".txt")).read_text().splitlines():
        if l.strip():
            cnt[int(l.split()[0])] += 1
res = {}
for spec in sys.argv[2:]:
    tag, w = spec.split("=", 1)
    m = YOLO(w).val(data=str(y), imgsz=1280, batch=8, plots=False, verbose=False)
    res[tag] = {names[c]: m.box.ap50[i] for i, c in enumerate(m.box.ap_class_index)}
    res[tag]["all"] = m.box.map50
print("| 클래스 | 검증 객체 수 | " + " | ".join(res) + " |")
print("|---|---|" + "---|" * len(res))
for c in ["all"] + names:
    n = sum(cnt.values()) if c == "all" else cnt[names.index(c)]
    print(f"| {c} | {n} | " + " | ".join(f"{res[t].get(c, 0):.3f}" for t in res) + " |")
