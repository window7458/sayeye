"""학습에 쓰지 않은 189 폴리곤 묶음(P2 등)에서 독립 시험지 만들기 (드라이브 zip을 Range로 읽어 필요한 이미지만 추출).
- bus 포함 이미지 전부 + (선택) 일반 이미지 무작위 N장
- 라벨: CVAT polygon/box → 기존 10클래스(build_dataset.py MAP과 동일), YOLO seg 폴리곤 형식
사용: python build_bus_test.py <출력 폴더> [--zips P2] [--extra 200]"""
import argparse
import io
import random
import xml.etree.ElementTree as ET
import zipfile
from collections import Counter
from pathlib import Path

from gdrive_zip import DriveFile
from PIL import Image

NAMES = ["person", "bicycle", "scooter", "motorcycle", "car", "bus", "other_vehicle", "obstacle", "stairs",
         "traffic_light"]
MAP = {"person": 0, "bicycle": 1, "scooter": 2, "motorcycle": 3, "car": 4, "bus": 5,
       "truck": 6, "carrier": 6, "stroller": 6, "wheelchair": 6, "traffic_light": 9,
       **{k: 7 for k in ["bollard", "pole", "tree_trunk", "potted_plant", "barricade", "fire_hydrant", "kiosk",
                         "bench", "chair", "table", "power_controller", "traffic_light_controller",
                         "parking_meter", "stop", "movable_signage"]}}

ap = argparse.ArgumentParser()
ap.add_argument("out", type=Path)
ap.add_argument("--zips", nargs="+", default=["P2"])
ap.add_argument("--extra", type=int, default=200, help="버스 없는 일반 이미지 추가 수")
ap.add_argument("--max-side", type=int, default=1280)
a = ap.parse_args()
(a.out / "images" / "test").mkdir(parents=True, exist_ok=True)
(a.out / "labels" / "test").mkdir(parents=True, exist_ok=True)
cnt, n_img = Counter(), 0
random.seed(0)
for zname in a.zips:
    f = DriveFile(f"sideguide/polygon/{zname}.zip")
    z = zipfile.ZipFile(io.BufferedReader(f, 1 << 20))
    members = {n.lower(): n for n in z.namelist()}
    recs = []  # (folder, image name, w, h, [(cls, pts)])
    for x in [n for n in z.namelist() if n.lower().endswith(".xml")]:
        folder = x.rsplit("/", 1)[0]
        root = ET.fromstring(z.read(x))
        for im in root.iter("image"):
            w, h = float(im.get("width")), float(im.get("height"))
            objs = []
            for sh in im:
                c = MAP.get(sh.get("label", ""))
                if c is None:
                    continue
                if sh.tag == "polygon":
                    pts = [tuple(map(float, p.split(","))) for p in sh.get("points").split(";")]
                elif sh.tag == "box":
                    x1, y1, x2, y2 = (float(sh.get(k)) for k in ("xtl", "ytl", "xbr", "ybr"))
                    pts = [(x1, y1), (x2, y1), (x2, y2), (x1, y2)]
                else:
                    continue
                objs.append((c, pts))
            recs.append((folder, im.get("name"), w, h, objs))
    bus = [r for r in recs if any(c == 5 for c, _ in r[4])]
    rest = [r for r in recs if r not in bus and r[4]]
    chosen = bus + random.sample(rest, min(a.extra, len(rest)))
    print(zname, "이미지", len(recs), "버스 포함", len(bus), "선택", len(chosen), "| 읽은 MB", f.bytes_read // 10**6,
          flush=True)
    for i, (folder, name, w, h, objs) in enumerate(chosen):
        key = f"{folder}/{name}".lower()
        mem = members.get(key) or members.get(f"{folder}/{Path(name).name}".lower())
        if mem is None:
            continue
        im = Image.open(io.BytesIO(z.read(mem))).convert("RGB")
        if max(im.size) > a.max_side:
            im.thumbnail((a.max_side, a.max_side))
        stem = f"{zname}_{Path(folder).name}_{Path(name).stem}"
        im.save(a.out / "images" / "test" / f"{stem}.jpg", quality=92)
        lines = []
        for c, pts in objs:
            lines.append(f"{c} " + " ".join(f"{min(1, max(0, x / w)):.6f} {min(1, max(0, y / h)):.6f}" for x, y in pts))
            cnt[NAMES[c]] += 1
        (a.out / "labels" / "test" / f"{stem}.txt").write_text("\n".join(lines))
        n_img += 1
        if i % 100 == 0:
            print(f"  {i}/{len(chosen)} 읽은 MB {f.bytes_read // 10**6}", flush=True)
(a.out / "data.yaml").write_text(f"path: {a.out}\ntrain: images/test\nval: images/test\nnames:\n" +
                                 "".join(f"  {i}: {n}\n" for i, n in enumerate(NAMES)), encoding="utf-8")
print("완료 이미지", n_img, "객체", dict(cnt))
