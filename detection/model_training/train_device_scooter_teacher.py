"""Train a box-teacher on device-only scooter labels (class 2 only)."""
import argparse
from pathlib import Path

import torch
import torch.nn.functional as F
import ultralytics.utils.loss as L
from ultralytics import YOLO

NC, SCOOTER = 10, 2
_orig_init = L.v8SegmentationLoss.__init__
_orig_loss = L.v8SegmentationLoss.loss


class MaskedBCE:
    def __init__(self, owner):
        self.owner = owner

    def __call__(self, pred, target):
        loss = F.binary_cross_entropy_with_logits(pred, target, reduction="none")
        mask = getattr(self.owner, "_class_mask", None)
        if mask is not None and mask.shape[0] == loss.shape[0]:
            loss = loss * mask.to(loss.dtype)
        return loss


def _init(self, *args, **kwargs):
    _orig_init(self, *args, **kwargs)
    self.bce = MaskedBCE(self)


def _loss(self, preds, batch):
    n = len(batch.get("im_file", []))
    mask = torch.zeros(n, 1, NC, device=self.device)
    mask[:, :, SCOOTER] = 1
    self._class_mask = mask
    return _orig_loss(self, preds, batch)


L.v8SegmentationLoss.__init__ = _init
L.v8SegmentationLoss.loss = _loss


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("weights")
    ap.add_argument("data")
    ap.add_argument("project")
    ap.add_argument("--name", default="scooter_device_teacher")
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--lr0", type=float, default=0.003)
    a = ap.parse_args()
    run = Path(a.project) / a.name
    last = run / "weights" / "last.pt"
    if last.exists():
        YOLO(str(last)).train(resume=True)
    else:
        YOLO(a.weights).train(
            data=a.data,
            imgsz=a.imgsz,
            epochs=a.epochs,
            batch=-1,
            patience=4,
            lr0=a.lr0,
            warmup_epochs=1,
            mosaic=0.0,
            close_mosaic=0,
            project=a.project,
            name=a.name,
            exist_ok=True,
            save_period=1,
            workers=12,
        )


if __name__ == "__main__":
    main()
