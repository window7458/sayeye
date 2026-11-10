"""train_masked 패치 시험: 출처별 클래스 판정 + 1 epoch 극소량 학습이 오류 없이 도는지, 마스크가 실제로 적용되는지."""
import sys

import torch
import train_masked as T  # 패치 적용
from ultralytics import YOLO

for f in ["189_Polygon_x.jpg", "188_신_s1.jpg", "614_개_C1.jpg", "rf_robothsuip_a.jpg", "rf_electricscootercd7hw_b.jpg",
          "71579_512_ND_0000_CF_001.jpg"]:
    print(f, T.labeled_classes(f))

hits = {"n": 0, "masked": 0}
orig = T.MaskedBCE.__call__


def spy(self, pred, target):
    m = getattr(self.owner, "_cls_mask", None)
    hits["n"] += 1
    if m is not None and (m == 0).any():
        hits["masked"] += 1
    return orig(self, pred, target)


T.MaskedBCE.__call__ = spy
YOLO(sys.argv[1]).train(data=sys.argv[2], imgsz=640, epochs=1, batch=4, fraction=0.003, mosaic=0.0, val=False,
                        project="/home/ubuntu/work/smoke3", name="m", exist_ok=True, workers=2, plots=False)
print("BCE calls", hits["n"], "with mask", hits["masked"])
print("MASKED_SMOKE_OK")
