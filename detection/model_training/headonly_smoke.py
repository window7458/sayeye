"""train_headonly 시험: 극소량 1 epoch → 이식 → 2·9번 줄 외 모든 가중치가 seg10과 동일한지 검사."""
import sys
from pathlib import Path

import torch
import train_headonly as H
from ultralytics import YOLO

s10, data = sys.argv[1], sys.argv[2]
proj, name = "/home/ubuntu/work/smoke_h", "h"
m = YOLO(s10)
m.add_callback("on_pretrain_routine_end", H.freeze_cb)
m.add_callback("on_train_batch_start", H.bn_eval_cb)
m.train(data=data, imgsz=640, epochs=1, batch=4, fraction=0.003, val=False, project=proj, name=name,
        exist_ok=True, workers=2, plots=False)
w = Path(proj) / name / "weights"
src = w / "last.pt"
H.surgery(s10, src, w / "rows.pt")
a = torch.load(s10, map_location="cpu", weights_only=False)
b = torch.load(w / "rows.pt", map_location="cpu", weights_only=False)
sa = (a.get("ema") or a["model"]).float().state_dict()
sb = (b.get("ema") or b["model"]).float().state_dict()
diff_other, diff_rows = [], 0
heads = {f"model.23.cv3.{i}.2.{p}" for i in range(3) for p in ("weight", "bias")}
for k in sa:
    if k in heads:
        rows = [r for r in range(sa[k].shape[0]) if r not in H.KEEP_ROWS]
        if not torch.equal(sa[k][rows], sb[k][rows]):
            diff_other.append(k)
        diff_rows += int(not torch.equal(sa[k][H.KEEP_ROWS], sb[k][H.KEEP_ROWS]))
    elif not torch.equal(sa[k], sb[k]):
        diff_other.append(k)
print("다른 클래스/나머지 가중치 차이:", diff_other[:5], len(diff_other))
print("2·9번 줄이 바뀐 텐서 수:", diff_rows, "/ 6")
print("names", b["model"].names)
print("HEADONLY_SMOKE_OK" if not diff_other and diff_rows > 0 else "HEADONLY_SMOKE_FAIL")
