#!/usr/bin/env bash
# 방법 A(seg10 + 새 모델) 결합 추론 시험: 189/188/614 검증 이미지 몇 장
cd ~/work
rm -rf combo_test combo_out; mkdir -p combo_test
for p in 189_ 188_ 614_; do
  ls ds/images/val | grep "^$p" | head -2 | while read f; do cp "ds/images/val/$f" combo_test/; done
done
python3 code/infer_combo.py drive/aihub189_yolo/runs/seg10/weights/best.pt runs/seg10_plus_tl_scooter/weights/best.pt \
  runs/signal_state_cls/weights/best.pt combo_test --save combo_out
ls combo_out | wc -l
