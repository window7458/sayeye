#!/usr/bin/env bash
# seg10에서 scooter·traffic_light 출력 줄만 학습 → seg10 파일에 두 줄만 이식 → 189 비교 평가 → 드라이브
export PATH=$HOME/bin:$HOME/.local/bin:$PATH
W=~/work; C=$W/code; DS=$W/ds; S10=$W/drive/aihub189_yolo/runs/seg10/weights/best.pt
set -e
python3 $C/train_headonly.py $S10 $DS/data_v2.yaml $W/runs --name seg10_tl_scooter_headonly --epochs 8
OUT=$W/runs/seg10_tl_scooter_headonly/weights/seg10_plus_tl_scooter_rows.pt
mkdir -p $W/docs_headonly
python3 $C/eval_189.py $DS seg10=$S10 v1=$W/runs/seg10_plus_tl_scooter/weights/best.pt rows=$OUT 2>/dev/null \
  | grep '^|' > $W/docs_headonly/compare_189.md
python3 $C/eval_all.py $DS $OUT $S10 $W/runs/signal_state_cls/weights/best.pt $W/docs_headonly
rclone copy $W/runs/seg10_tl_scooter_headonly "gdrive:aihub_ped_kick_yolo/runs_server/seg10_tl_scooter_headonly" --transfers 4
rclone copy $W/docs_headonly "gdrive:aihub_traffic_code/docs_headonly" --transfers 4
echo HEADONLY_DONE
