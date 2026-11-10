#!/usr/bin/env bash
# v3: 출처별 마스크 손실(부분 라벨 해결)로 seg10 best.pt에서 이어 학습 → 평가 → 드라이브
# v2(server_v2.sh)가 끝날 때까지 기다렸다가 시작
export PATH=$HOME/bin:$HOME/.local/bin:$PATH
W=~/work; C=$W/code; DS=$W/ds
while pgrep -f server_v2.sh > /dev/null; do sleep 60; done
set -e
python3 $C/make_list.py $DS "$W/drive/aihub_신호등_킥보드/71579_신호등신호정보/Validation" $DS/data_v3.yaml \
  --repeat 189_=5 --cap 188_=15000 --cap 614_=8000 --hot 5
python3 $C/train_masked.py $W/drive/aihub189_yolo/runs/seg10/weights/best.pt $DS/data_v3.yaml $W/runs \
  --name seg10_v3_masked --epochs 20 --lr0 0.005
mkdir -p $W/docs_v3
python3 $C/eval_189.py $DS seg10=$W/drive/aihub189_yolo/runs/seg10/weights/best.pt \
  v1=$W/runs/seg10_plus_tl_scooter/weights/best.pt v2=$W/runs/seg10_v2_balanced/weights/best.pt \
  v3=$W/runs/seg10_v3_masked/weights/best.pt 2>/dev/null | grep '^|' > $W/docs_v3/compare_189.md
python3 $C/eval_all.py $DS $W/runs/seg10_v3_masked/weights/best.pt \
  $W/drive/aihub189_yolo/runs/seg10/weights/best.pt $W/runs/signal_state_cls/weights/best.pt $W/docs_v3
python3 $C/show_results.py $W/runs/seg10_v3_masked/results.csv 20 > $W/docs_v3/epochs.txt
rclone copy $W/runs/seg10_v3_masked "gdrive:aihub_ped_kick_yolo/runs_server/seg10_v3_masked" --transfers 4
rclone copy $W/docs_v3 "gdrive:aihub_traffic_code/docs_v3" --transfers 4
echo V3_DONE
