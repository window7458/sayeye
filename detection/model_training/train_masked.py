"""v3: 부분 라벨 문제 해결 — 출처별로 '라벨이 있는 클래스만' 분류 손실을 계산(나머지 클래스는 채점 안 함).
  188_/71579_/rf_(보행신호) 이미지 → traffic_light(9)만, 614_/rf_electricscooter 이미지 → scooter(2)만, 189_ → 10개 전부.
  라벨이 없는 사람·자전거 등이 '배경'으로 학습되는 것을 막는다. 재라벨링 없음, 클래스 10개 유지, seg10 best.pt에서 이어서.
  mosaic은 끔(4장을 섞으면 출처별 마스크가 틀어지므로).
사용: python3 train_masked.py <seg10 best.pt> <data.yaml> <결과폴더> [--name ..] [--epochs 20] [--lr0 0.005]"""
import argparse
from pathlib import Path

import torch
import torch.nn.functional as F
import ultralytics.utils.loss as L
from ultralytics import YOLO

NC = 10
SCOOTER, TL = 2, 9


def labeled_classes(fname: str):
    n = Path(fname).name
    if n.startswith("189_"):
        return None  # 전부 채점
    if n.startswith("614_") or n.startswith("rf_electricscooter"):
        return [SCOOTER]
    if n.startswith(("188_", "71579_", "rf_")):
        return [TL]
    return None


class MaskedBCE:
    def __init__(self, owner):
        self.owner = owner

    def __call__(self, pred, target):
        loss = F.binary_cross_entropy_with_logits(pred, target, reduction="none")
        m = getattr(self.owner, "_cls_mask", None)
        if m is not None and m.shape[0] == loss.shape[0]:
            loss = loss * m.to(loss.dtype)
        return loss


_orig_init = L.v8SegmentationLoss.__init__
_orig_loss = L.v8SegmentationLoss.loss


def _init(self, *a, **k):
    _orig_init(self, *a, **k)
    self.bce = MaskedBCE(self)


def _loss(self, preds, batch):
    files = batch.get("im_file", [])
    m = torch.ones(len(files), 1, NC, device=self.device)
    for i, f in enumerate(files):
        keep = labeled_classes(f)
        if keep is not None:
            m[i, 0, :] = 0
            m[i, 0, keep] = 1
    self._cls_mask = m
    return _orig_loss(self, preds, batch)


L.v8SegmentationLoss.__init__ = _init
L.v8SegmentationLoss.loss = _loss

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("weights")
    ap.add_argument("data")
    ap.add_argument("project")
    ap.add_argument("--name", default="seg10_v3_masked")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--lr0", type=float, default=0.005)
    ap.add_argument("--imgsz", type=int, default=1280)
    a = ap.parse_args()
    last = Path(a.project) / a.name / "weights" / "last.pt"
    if last.exists():
        YOLO(str(last)).train(resume=True)
    else:
        YOLO(a.weights).train(data=a.data, imgsz=a.imgsz, epochs=a.epochs, batch=-1, patience=8, lr0=a.lr0,
                              warmup_epochs=1, mosaic=0.0, close_mosaic=0, project=a.project, name=a.name,
                              exist_ok=True, save_period=1, workers=16)
