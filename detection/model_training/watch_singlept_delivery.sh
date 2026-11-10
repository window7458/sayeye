#!/usr/bin/env bash
set -u
export PATH="$HOME/bin:$HOME/.local/bin:$PATH"
W="$HOME/work"
PID_FILE="$W/logs/seg10_singlept_pseudo_v1.pid"
WATCH_LOG="$W/logs/watch_singlept_delivery.log"
TRAIN_PID="$(cat "$PID_FILE")"
echo "waiting for training PID $TRAIN_PID" >> "$WATCH_LOG"
while kill -0 "$TRAIN_PID" 2>/dev/null; do sleep 60; done
echo "training process ended at $(date -u +%FT%TZ)" >> "$WATCH_LOG"
BEST="$(find "$W/runs_singlept" -type f -path '*/seg10_singlept_pseudo_v1/weights/best.pt' -print -quit)"
if [ -z "$BEST" ]; then
  echo "ERROR: best.pt not found; inspect logs/seg10_singlept_pseudo_v1.log" >> "$WATCH_LOG"
  exit 1
fi
OUT="$W/docs_singlept_v1"
python3 "$W/code/eval_singlept.py" "$W/ds" \
  "$W/runs/seg10_combo/weights/legacy_seg10.pt" \
  "$W/runs/seg10_combo/weights/targets_scooter_traffic_light.pt" \
  "$W/runs/segment/runs/scooter_device_teacher/weights/best.pt" \
  "$BEST" "$OUT" --imgsz 1280 --batch 16 \
  > "$W/logs/eval_singlept.log" 2>&1
python3 "$W/code/write_singlept_report.py" "$OUT/evaluation.json" \
  "$W/ds_singlept_pseudo_v1/label_counts.json" \
  "$W/ds_singlept_pseudo_v1/dataset_audit.json" "$OUT/RESULTS_KO.md" \
  >> "$W/logs/eval_singlept.log" 2>&1
DELIVERY="$W/singlept_delivery"
mkdir -p "$DELIVERY"
cp "$BEST" "$DELIVERY/singlept_10class_best.pt"
cp "$W/code/infer_singlept.py" "$DELIVERY/"
cp "$OUT/evaluation.json" "$OUT/RESULTS_KO.md" "$DELIVERY/"
cp "$W/ds_singlept_pseudo_v1/label_counts.json" "$W/ds_singlept_pseudo_v1/dataset_audit.json" "$DELIVERY/"
cp "$W/singlept_review_bundle.tar" "$DELIVERY/"
sha256sum "$DELIVERY/singlept_10class_best.pt" > "$DELIVERY/SHA256SUMS"
~/bin/rclone copy "$DELIVERY" \
  "gdrive:aihub_ped_kick_yolo/runs_server/seg10_singlept_pseudo_v1" --transfers 4 \
  >> "$WATCH_LOG" 2>&1
~/bin/rclone ls "gdrive:aihub_ped_kick_yolo/runs_server/seg10_singlept_pseudo_v1" \
  >> "$WATCH_LOG" 2>&1
echo "delivery finished at $(date -u +%FT%TZ)" >> "$WATCH_LOG"
