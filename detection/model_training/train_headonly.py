"""seg10 best.pt에서 scooter(2)·traffic_light(9) 출력 줄만 바꾸기.
1) seg10 전체를 얼리고(BN 통계 포함) 마지막 분류 1x1 conv(model.23.cv3[i][2], 3개 스케일)만 학습
2) 학습 후 seg10 원본 파일에 그 conv의 2번·9번 줄(weight, bias)만 복사 → 나머지 8개 클래스는 seg10과 완전히 동일
사용: python3 train_headonly.py <seg10 best.pt> <data.yaml> <결과폴더> [--epochs 8] [--name seg10_tl_scooter_headonly]"""
import argparse
from pathlib import Path

import torch
from ultralytics import YOLO

KEEP_ROWS = [2, 9]  # scooter, traffic_light


def head_convs(model):
    det = model.model[-1]
    return [det.cv3[i][-1] for i in range(len(det.cv3))]


def freeze_cb(trainer):
    """학습 시작 직후: 마지막 분류 conv만 학습, 나머지 고정"""
    m = trainer.model
    trainable = {id(p) for c in head_convs(m) for p in c.parameters()}
    for p in m.parameters():
        p.requires_grad = id(p) in trainable
    n = sum(p.numel() for p in m.parameters() if p.requires_grad)
    print(f"[headonly] 학습 파라미터 {n}개 (마지막 분류 conv만)")


def bn_eval_cb(trainer):
    """매 epoch: BN을 eval 모드로(러닝 통계가 새 데이터로 바뀌지 않게)"""
    for mod in trainer.model.modules():
        if isinstance(mod, torch.nn.BatchNorm2d):
            mod.eval()


def surgery(seg10_path, trained_path, out_path):
    base = torch.load(seg10_path, map_location="cpu", weights_only=False)
    tr = torch.load(trained_path, map_location="cpu", weights_only=False)
    bm = (base.get("ema") or base["model"]).float()
    tm = (tr.get("ema") or tr["model"]).float()
    for cb, ct in zip(head_convs(bm), head_convs(tm)):
        with torch.no_grad():
            cb.weight[KEEP_ROWS] = ct.weight[KEEP_ROWS]
            cb.bias[KEEP_ROWS] = ct.bias[KEEP_ROWS]
    bm = bm.half()
    base["model"], base["ema"] = bm, None
    base["optimizer"], base["train_results"] = None, None
    torch.save(base, out_path)
    print("저장:", out_path)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("weights")
    ap.add_argument("data")
    ap.add_argument("project")
    ap.add_argument("--name", default="seg10_tl_scooter_headonly")
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--imgsz", type=int, default=1280)
    a = ap.parse_args()
    run = Path(a.project) / a.name
    model = YOLO(a.weights)
    model.add_callback("on_pretrain_routine_end", freeze_cb)
    model.add_callback("on_train_batch_start", bn_eval_cb)  # trainer가 epoch마다 model.train()을 하므로 batch마다 다시 eval
    model.train(data=a.data, imgsz=a.imgsz, epochs=a.epochs, batch=16, lr0=0.01, warmup_epochs=0.5,
                project=a.project, name=a.name, exist_ok=True, save_period=1, workers=12, amp=True)
    surgery(a.weights, run / "weights" / "best.pt", run / "weights" / "seg10_plus_tl_scooter_rows.pt")
